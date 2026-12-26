#pragma OPENCL EXTENSION cl_khr_fp16 : enable

// [tongyi P13 2026-12-26] iq3_xxs 专家权重 GPU 友好布局（bit-plane repack）——设备侧三核。
// 立项 = docs/立项_iq3xxs_gpu_repack探针_20261226.md（G1 n1 面 ≥15% 预注册不许改）。
// 格式唯一定义处 = ../moe_iq3_xxs_repack.h（宿主权威参考实现 + 字节守恒机检 + 逐权重指令账）。
// 本文件的常量与那枚头**必须逐值相同**；不同步的代价由 SO 建池时的 bytecheck 机检当场抓出
// （[P13-REPACK]BUILT ... bytecheck=N → 弃用重排、落回现路），不是靠人眼对齐。
//
// 为什么不是派工单写的「3bit 索引三平面」：block_iq3_xxs 里没有每权重 3bit 字段——
//   qs[0..63] = 8bit **码本索引**（一索引管 4 权重，iq3xxs_grid 一个 uint32 装 4 个幅值），
//   qs[64..95] = 8×aux32（bit31..28 = 4bit 子块 scale，低 28bit = 4 段 7bit **符号码**）。
//   摊平幅值 = 7bit/权重 = 224B/块（+129%）→ 违「位宽守恒」+ 炸 G3 内存门，不做；
//   本格式做**字段级去交错**（gi / aux / d 各归各的平面，全部自然对齐；aux 整字**逐位照搬**，
//   不拆 scale、不摊符号 ⇒ dequant 侧同式同序，数值零改动面）。
//   详细字节账/指令账见头 §2-§4（含「plane 态估算省 ~24% < 派工单 30% 线」的如实标注）。
//
// lane 亲和由（位序设计）：本核 gws={cols, M}、lws={8,4}，**一个 work-item 独占一整行 K
// 的点积**，x 方向 8 lane 是 8 个不同列而非 8 个权重 ⇒ 亲和单位 = "同一 work-item 读的位在
// 同一字节"：① 一个 8 值组的 8 个符号位同在一个 uint（aux[ib]，寄存器取段，零跨字节，且免掉
// 现路 aux32 的两个 ushort 拼读）；② 一个子块的 8 个码本索引同在一个 8B 字（gi 8 对齐，
// 1×vload8 取全 8 索引，免现路 8×LD.U8＋逐字节地址加）；③ 码本反打包成 256×8B（低 4B =
// 原 uint32 的 4 个幅值字节），vload8 一次拿 4 个幅值当寄存器分量，免掉现路 14 条拆位。
//
// 数值契约（G2）：与 gemv_moe_iq3_xxs_batched.cl 逐位同——同 dequant 式
//   db = d*(0.5f+(float)sc)*0.5f、同 ksigns 恒等式 code|((popcount(code)&1)<<7)、
//   同幅值字节来源（同一枚 iq3_xxs_grid_image 派生）、同乘加序
//   sum += (db*(float)val)*(signs&bit ? -1.f : 1.f)*y，且只换存储布局。

#define IQ3XXS_RAW_BLOCK_BYTES   98    // sizeof(block_iq3_xxs) = 2 + 3*QK_K/8（重排**前**）
#define IQ3XXS_PLANE_STRIDE      104   // 重排**后**（8×13，块基址恒 8B 对齐）
#define IQ3XXS_PLANE_OFF_GI       0    // 64B 码本索引平面（8B 对齐）
#define IQ3XXS_PLANE_OFF_AUX     64    // 32B aux32 整字照搬（8×uint32，8B 对齐）
#define IQ3XXS_PLANE_OFF_D       96    //  2B fp16 块 scale（原生字节照搬）
#define IQ3XXS_GRID8_STRIDE       8    // 反打包码本步长（低 4B = 原 uint32 字节，高 4B 补零）

inline uint iq3_xxs_bsigns(uint code) {
    // ksigns_iq2xs 恒等式（与 gemv_moe_iq3_xxs_batched.cl:29-32 / iq3_xxs_grid.cl:36-38 同式）
    return code | ((popcount(code) & 1u) << 7);
}

// ---------------------------------------------------------------------------
// 1) 反打包码本派生核（一次性 256 项，2KB）：backend 常驻 iq3_xxs_grid_image → 256×8B。
//    表源唯一（同一枚 image，不复制第二份码本），故幅值字节与现路逐位同。
// ---------------------------------------------------------------------------
__kernel void kernel_moe_iq3xxs_pad_grid(__read_only image1d_buffer_t grid_img,
                                         __global uchar * restrict dst) {
    const int i = get_global_id(0);
    if (i >= 256) {
        return;
    }
    const uint g = read_imageui(grid_img, i).x;
    __global uchar * p = dst + (ulong)i * IQ3XXS_GRID8_STRIDE;
    p[0] = (uchar)( g        & 0xFFu);
    p[1] = (uchar)((g >>   8) & 0xFFu);
    p[2] = (uchar)((g >>  16) & 0xFFu);
    p[3] = (uchar)((g >>  24) & 0xFFu);
    p[4] = 0; p[5] = 0; p[6] = 0; p[7] = 0;
}

// ---------------------------------------------------------------------------
// 2) 装载期重排核：GGUF 原生块 [E][M][nblk×98B] → plane [.. ][104B]。
//    一 work-item = 一块（256 权重）；总块数 = E*M*nblk（gateup2048×512×E160 = 2.62M 块）。
//    tiled != 0 时按 16 行 tile 的 [tile][sb][r] 序落块（要求 M%16==0，派发侧已闸）。
//    写侧全部对齐（vstore8/vstore1），读侧原生块只 2B 对齐 ⇒ 逐字节读（一次性成本，
//    非热路径；产品路 6.8GB 级靠本核把 G3 的 ≤30s 墙钟门守住，宿主参考实现只作对拍/兜底）。
// ---------------------------------------------------------------------------
__kernel void kernel_moe_iq3xxs_repack(__global const uchar * restrict raw,
                                       ulong raw_off,
                                       __global uchar * restrict dst,
                                       int nblk, int M, int E, int tiled) {
    const ulong item = get_global_id(0);
    const ulong total = (ulong)E * (ulong)M * (ulong)nblk;
    if (item >= total) {
        return;
    }
    const ulong em = item / (ulong)nblk;
    const int   sb = (int)(item - em * (ulong)nblk);
    const int    m = (int)(em % (ulong)M);
    const int    e = (int)(em / (ulong)M);

    __global const uchar * rb = raw + raw_off + item * IQ3XXS_RAW_BLOCK_BYTES;
    // 块序映射（与宿主 iq3xxs_plane_block_index() 逐值同）
    const ulong di = (tiled == 0)
        ? (((ulong)e * (ulong)M + (ulong)m) * (ulong)nblk + (ulong)sb)
        : (((((ulong)e * (ulong)(M >> 4) + (ulong)(m >> 4)) * (ulong)nblk + (ulong)sb) * 16u)
           + (ulong)(m & 15));
    __global uchar * pb = dst + di * IQ3XXS_PLANE_STRIDE;
    // aux 字段区基址（4B 对齐：OFF_AUX=64 且 stride=8 的倍数）
    __global uint * auxp = (__global uint *)(pb + IQ3XXS_PLANE_OFF_AUX);

    // d：逐位照搬；尾部 padding 清零（纯对齐填充）
    pb[IQ3XXS_PLANE_OFF_D]     = rb[0];
    pb[IQ3XXS_PLANE_OFF_D + 1] = rb[1];
    pb[IQ3XXS_PLANE_OFF_D + 2] = 0; pb[IQ3XXS_PLANE_OFF_D + 3] = 0;
    pb[IQ3XXS_PLANE_OFF_D + 4] = 0; pb[IQ3XXS_PLANE_OFF_D + 5] = 0;
    pb[IQ3XXS_PLANE_OFF_D + 6] = 0; pb[IQ3XXS_PLANE_OFF_D + 7] = 0;
    for (int ib = 0; ib < 8; ++ib) {
        // gi：原生 qs[2+8ib .. +8)（只 2B 对齐 → 逐字节读），对齐 vstore8 写
        __global const uchar * gs = rb + 2 + 8 * ib;
        uchar8 g;
        g.s0 = gs[0]; g.s1 = gs[1]; g.s2 = gs[2]; g.s3 = gs[3];
        g.s4 = gs[4]; g.s5 = gs[5]; g.s6 = gs[6]; g.s7 = gs[7];
        vstore8(g, 0, pb + IQ3XXS_PLANE_OFF_GI + 8 * ib);
        // aux32：**整字逐位照搬**（两个 ushort 拼读同现路核手法；不拆、不改一个 bit，
        //         4B 对齐整字写 ⇒ dequant 侧读到的字与现路在设备上拼出来的字是同一个字）
        __global const uchar * as = rb + 2 + 64 + 4 * ib;
        const uint lo = (uint)as[0] | ((uint)as[1] << 8);
        const uint hi = (uint)as[2] | ((uint)as[3] << 8);
        auxp[ib] = lo | (hi << 16);
    }
}

// ---------------------------------------------------------------------------
// 3) gather 内核（n1 面主武器）：骨架 = gemv_moe_iq3_xxs_batched.cl（同几何同契约），
//    只把「现拉原生块 + 现拆位」换成「plane 平面读」。
//    一个 8 值组用宏展开（分量名必须是字面量 ⇒ 不用变量下标 .s[i]，免编译器翻车判例）。
// ---------------------------------------------------------------------------
#define IQ3_PLANE_GROUP(SH, IDX0, IDX1, YP)                                            \
    do {                                                                               \
        const uint   _sg = iq3_xxs_bsigns((uint)((aux32 >> (SH)) & 127u));           \
        const uchar8 _m0 = vload8(0, grid8 + (ulong)(IDX0) * IQ3XXS_GRID8_STRIDE);     \
        const uchar8 _m1 = vload8(0, grid8 + (ulong)(IDX1) * IQ3XXS_GRID8_STRIDE);     \
        const int    _yp = (int)(YP);                                                  \
        const float4 _yA = read_imagef(src1, _yp);                                     \
        const float4 _yB = read_imagef(src1, _yp + 1);                                 \
        sum += (db * (float)( _m0.s0)) * ((_sg & 0x01u) ? -1.f : 1.f) * _yA.s0;        \
        sum += (db * (float)((_m0.s1))) * ((_sg & 0x02u) ? -1.f : 1.f) * _yA.s1;       \
        sum += (db * (float)((_m0.s2))) * ((_sg & 0x04u) ? -1.f : 1.f) * _yA.s2;       \
        sum += (db * (float)((_m0.s3))) * ((_sg & 0x08u) ? -1.f : 1.f) * _yA.s3;       \
        sum += (db * (float)( _m1.s0)) * ((_sg & 0x10u) ? -1.f : 1.f) * _yB.s0;        \
        sum += (db * (float)((_m1.s1))) * ((_sg & 0x20u) ? -1.f : 1.f) * _yB.s1;       \
        sum += (db * (float)((_m1.s2))) * ((_sg & 0x40u) ? -1.f : 1.f) * _yB.s2;       \
        sum += (db * (float)((_m1.s3))) * ((_sg & 0x80u) ? -1.f : 1.f) * _yB.s3;       \
    } while (0)

inline float iq3xxs_plane_row_dot(__global const uchar * restrict plane,
                                  ulong plane_off,
                                  int e, int m, int M, int nblk, const int tiled,
                                  __read_only image1d_buffer_t src1, uint ybase,
                                  __global const uchar * restrict grid8) {
    float sum = 0.0f;
    for (int sb = 0; sb < nblk; ++sb) {
        // 块基址（与宿主 iq3xxs_plane_block_index() 逐值同）
        const ulong di = (tiled == 0)
            ? (((ulong)e * (ulong)M + (ulong)m) * (ulong)nblk + (ulong)sb)
            : (((((ulong)e * (ulong)(M >> 4) + (ulong)(m >> 4)) * (ulong)nblk + (ulong)sb) * 16u)
               + (ulong)(m & 15));
        __global const uchar * pb = plane + plane_off + di * IQ3XXS_PLANE_STRIDE;
        // aux 字段区（4B 对齐；内容与原生 aux32 逐位同）
        __global const uint * auxp = (__global const uint *)(pb + IQ3XXS_PLANE_OFF_AUX);
        const float d = (float)vload_half(0, (__global const half *)(pb + IQ3XXS_PLANE_OFF_D));
        for (int ib = 0; ib < 8; ++ib) {
            const uint  aux32 = auxp[ib];
            // 与现路逐字符同式：d*(0.5f+(float)(aux32>>28))*0.5f
            const float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
            const uchar8 gi = vload8(0, pb + IQ3XXS_PLANE_OFF_GI + 8 * ib);   // 8 索引/子块，一次取全
            const uint yb = ybase + (uint)(sb * 8 + ib) * 8;
            IQ3_PLANE_GROUP(0,  gi.s0, gi.s1, yb + 0);
            IQ3_PLANE_GROUP(7,  gi.s2, gi.s3, yb + 2);
            IQ3_PLANE_GROUP(14, gi.s4, gi.s5, yb + 4);
            IQ3_PLANE_GROUP(21, gi.s6, gi.s7, yb + 6);
        }
    }
    return sum;
}

// 共用外壳（几何/零填/perm 契约与 gemv_moe_iq3_xxs_batched.cl:54-113 逐行同）
inline void iq3xxs_plane_entry(__global const uchar * plane, ulong plane_off,
                               __global const uchar * grid8,
                               __read_only image1d_buffer_t src1,
                               __global const int * ids, int ids_elem_off,
                               __global float * dst, ulong offsetd,
                               int ne00, int ne01, int n_used, int n_tok, int ne11,
                               int n_expert, int ids_row, ulong dst_nb1, ulong dst_nb2,
                               global const int * restrict perm, const int tiled) {
    uint colp = get_global_id(0);              // permuted slot in n_used * n_tok
    uint col  = (uint)perm[colp];              // dispatcher contract: perm never NULL
    uint m    = get_global_id(1);              // ne01
    if (col >= (uint)(n_used * n_tok) || m >= (uint)ne01) {
        return;
    }

    uint t = col / (uint)n_used;
    uint j = col - t * (uint)n_used;

    int e = ids[ids_elem_off + (int)t * ids_row + (int)j];
    bool valid = (e >= 0) && (e < n_expert);

    __global float * dstc = (__global float *)((__global char *)dst + offsetd
                            + (ulong)j * dst_nb1 + (ulong)t * dst_nb2);

    if (!valid) {
        dstc[m] = 0.0f;                        // ids 无效 → 零填（族契约，同现路）
        return;
    }

    // 激活列：f4 像素 (K/4) 每列（与现路同式）
    uint ybase = ((j % (uint)ne11) + t * (uint)ne11) * (uint)(ne00 / 4);

    dstc[m] = iq3xxs_plane_row_dot(plane, plane_off, e, (int)m, ne01, ne00 / 256, tiled,
                                   src1, ybase, grid8);
}

__kernel void kernel_mul_mat_id_iq3_xxs_f32_plane(
        __global const uchar * plane,          // 重排后的专家权重（身份键池里的驻留物）
        ulong          plane_off,
        __global const uchar * grid8,          // 反打包码本（256×8B，从常驻 image 派生）
        __read_only image1d_buffer_t src1,     // B: (ne11*n_tok) 列 × K floats（f4 像素）
        __global const int * ids,
        int ids_elem_off,
        __global float * dst,
        ulong offsetd,
        int ne00, int ne01, int n_used, int n_tok, int ne11, int n_expert, int ids_row,
        ulong dst_nb1, ulong dst_nb2,
        global const int * restrict perm)      // tok==1 面 = identity 表（永不 NULL）
{
    iq3xxs_plane_entry(plane, plane_off, grid8, src1, ids, ids_elem_off, dst, offsetd,
                       ne00, ne01, n_used, n_tok, ne11, n_expert, ids_row,
                       dst_nb1, dst_nb2, perm, 0);
}

// tiled 态：plane 位序不变，只换行级块序（16 行 tile 内 [sb][r] 连续）——双因子对照第二臂
__kernel void kernel_mul_mat_id_iq3_xxs_f32_plane_tiled(
        __global const uchar * plane,
        ulong          plane_off,
        __global const uchar * grid8,
        __read_only image1d_buffer_t src1,
        __global const int * ids,
        int ids_elem_off,
        __global float * dst,
        ulong offsetd,
        int ne00, int ne01, int n_used, int n_tok, int ne11, int n_expert, int ids_row,
        ulong dst_nb1, ulong dst_nb2,
        global const int * restrict perm)
{
    iq3xxs_plane_entry(plane, plane_off, grid8, src1, ids, ids_elem_off, dst, offsetd,
                       ne00, ne01, n_used, n_tok, ne11, n_expert, ids_row,
                       dst_nb1, dst_nb2, perm, 1);
}
