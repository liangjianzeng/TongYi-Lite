#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#ifdef cl_qcom_subgroup_uniform_load
#pragma OPENCL EXTENSION cl_qcom_subgroup_uniform_load: enable
#endif
#ifdef cl_qcom_subgroup_constant_load
#pragma OPENCL EXTENSION cl_qcom_subgroup_constant_load: enable
#endif
#ifdef cl_qcom_extra_vector_types
#pragma OPENCL EXTENSION cl_qcom_extra_vector_types : enable
#endif
// gemm_moe_iq3_s_f32.cl — [tongyi R12 2026-12-18] iq3_s MoE prefill gemm（token-tile，
// raw 直读，down×3 = 3 张 ≈3.6% 权重，prefill 欠账最后一块）。骨架与
// gemm_moe_iq2_xs_f32.cl/iq3_xxs 版逐行同构（判例继承）；差异仅 dequant 层：
//   block_iq3_s 110B/256 值 = d(half@0 恒偶)+qs[64]+qh[8]+signs[32]+scales[4]。
//   grid 表 = backend 常驻 iq3_s_grid_image（IMAGE1D_BUFFER u32 像素，读法与
//   gemv_moe_iq3_s_batched.cl 同 = 一像素 4 值，g1/g2 对 = 8 值组）——免内嵌表
//   （对照 iq2_xs 无现成 image 才内嵌；同族三形态各按表源分流）。
//   32 值 = 4 l 组 × (grid1[4]+grid2[4])：idx = qs[8ib+2l|(qh[ib]<<(8-2l))&256]；
//   db = d*(1+2*nib)（nib 每 32 值一个 = 比 iq2_xs 块内双 nib 更简）。
//   CPU dequantize_row_iq3_s:2794 位同。

// [tongyi R11d-audit3 2026-12-18] E031.47 崩科 ×2（CLBUILD 分段探针破案，活核对照
// err=0 校准）：①独立 inline 函数返回 half8 装配 = err=-11（本编译器崩科家族，
// 与 dotx8_reduce4 同方判例：half8 装配必须宏内联形态）；②签名参数序 grid/src1
// 互换于活核 = err=-11（Adreno 参数序敏感 bug 未深究，对齐即绕）。绕行 = 宏形 +
// 参数序照抄 gemm_moe_iq3_xxs_f32.cl。
// [tongyi R11d-audit3 2026-12-18] R12 克隆漏抄案（第三次"漏抄/截断"判例，CLBUILD
// 分段探针破案）：REGC_* 宏组与 TILESIZE_* 组整块缺失 = 出生即 err=-11。以下整块照抄
// 已注册同族核 gemm_moe_q6k_f32.cl（err=0 实证）。float32 为 Adreno qcom
// extra_vector_types 原生（活核 typedef 在 #ifdef GGML_GENERIC_SUBGROUP_SHUFFLE 内，
// 设备编译不依赖）。
#ifdef GGML_MESA_SPIRV
#define REGC_Q00 reg_c_lo.lo
#define REGC_Q01 reg_c_lo.hi
#define REGC_Q10 reg_c_hi.lo
#define REGC_Q11 reg_c_hi.hi
#define REGC_LO  reg_c_lo
#define REGC_HI  reg_c_hi
#else
#define REGC_Q00 reg_c.lo.lo
#define REGC_Q01 reg_c.lo.hi
#define REGC_Q10 reg_c.hi.lo
#define REGC_Q11 reg_c.hi.hi
#define REGC_LO  (reg_c.lo)
#define REGC_HI  (reg_c.hi)
#endif

#define TILESIZE_K 16
#define TILESIZE_M 64
#define TILESIZE_N 32

#define I3S_DEQ8(dst8, g1, g2, signs, db) do { \
    (dst8).s0 = (half)((db * (float)( g1        & 0xFFu)) * (((signs) & 0x01u) ? -1.f : 1.f)); \
    (dst8).s1 = (half)((db * (float)((g1 >>   8) & 0xFFu)) * (((signs) & 0x02u) ? -1.f : 1.f)); \
    (dst8).s2 = (half)((db * (float)((g1 >>  16) & 0xFFu)) * (((signs) & 0x04u) ? -1.f : 1.f)); \
    (dst8).s3 = (half)((db * (float)((g1 >>  24) & 0xFFu)) * (((signs) & 0x08u) ? -1.f : 1.f)); \
    (dst8).s4 = (half)((db * (float)( g2        & 0xFFu)) * (((signs) & 0x10u) ? -1.f : 1.f)); \
    (dst8).s5 = (half)((db * (float)((g2 >>   8) & 0xFFu)) * (((signs) & 0x20u) ? -1.f : 1.f)); \
    (dst8).s6 = (half)((db * (float)((g2 >>  16) & 0xFFu)) * (((signs) & 0x40u) ? -1.f : 1.f)); \
    (dst8).s7 = (half)((db * (float)((g2 >>  24) & 0xFFu)) * (((signs) & 0x80u) ? -1.f : 1.f)); \
} while (0)

// [tongyi R11d-audit3 2026-12-18] dotx8_reduce4 = 从活核 gemm_moe_iq3_xxs_f32.cl 整块
// 照抄（32 dot 四象限 + c_reg drain 收尾）。R12 预置时只写了调用没带定义 = 出生即
// err=-11（宏截断判例的"漏抄"变体，CLBUILD 探针破案）。依赖调用方局部 half8 acc8。
#define dotx8_reduce4(a_reg, b_lm, c_reg, lm_offset) \
    acc8.s0 = dot(a_reg.s0123, b_lm[lm_offset + 0]); \
    acc8.s1 = dot(a_reg.s0123, b_lm[lm_offset + 1]); \
    acc8.s2 = dot(a_reg.s0123, b_lm[lm_offset + 2]); \
    acc8.s3 = dot(a_reg.s0123, b_lm[lm_offset + 3]); \
    acc8.s4 = dot(a_reg.s0123, b_lm[lm_offset + 4]); \
    acc8.s5 = dot(a_reg.s0123, b_lm[lm_offset + 5]); \
    acc8.s6 = dot(a_reg.s0123, b_lm[lm_offset + 6]); \
    acc8.s7 = dot(a_reg.s0123, b_lm[lm_offset + 7]); \
    acc8.s0 += dot(a_reg.s4567, b_lm[lm_offset + 32]); \
    acc8.s1 += dot(a_reg.s4567, b_lm[lm_offset + 33]); \
    acc8.s2 += dot(a_reg.s4567, b_lm[lm_offset + 34]); \
    acc8.s3 += dot(a_reg.s4567, b_lm[lm_offset + 35]); \
    acc8.s4 += dot(a_reg.s4567, b_lm[lm_offset + 36]); \
    acc8.s5 += dot(a_reg.s4567, b_lm[lm_offset + 37]); \
    acc8.s6 += dot(a_reg.s4567, b_lm[lm_offset + 38]); \
    acc8.s7 += dot(a_reg.s4567, b_lm[lm_offset + 39]); \
    acc8.s0 += dot(a_reg.s89ab, b_lm[lm_offset + 64]); \
    acc8.s1 += dot(a_reg.s89ab, b_lm[lm_offset + 65]); \
    acc8.s2 += dot(a_reg.s89ab, b_lm[lm_offset + 66]); \
    acc8.s3 += dot(a_reg.s89ab, b_lm[lm_offset + 67]); \
    acc8.s4 += dot(a_reg.s89ab, b_lm[lm_offset + 68]); \
    acc8.s5 += dot(a_reg.s89ab, b_lm[lm_offset + 69]); \
    acc8.s6 += dot(a_reg.s89ab, b_lm[lm_offset + 70]); \
    acc8.s7 += dot(a_reg.s89ab, b_lm[lm_offset + 71]); \
    acc8.s0 += dot(a_reg.scdef, b_lm[lm_offset + 96]); \
    acc8.s1 += dot(a_reg.scdef, b_lm[lm_offset + 97]); \
    acc8.s2 += dot(a_reg.scdef, b_lm[lm_offset + 98]); \
    acc8.s3 += dot(a_reg.scdef, b_lm[lm_offset + 99]); \
    acc8.s4 += dot(a_reg.scdef, b_lm[lm_offset + 100]); \
    acc8.s5 += dot(a_reg.scdef, b_lm[lm_offset + 101]); \
    acc8.s6 += dot(a_reg.scdef, b_lm[lm_offset + 102]); \
    acc8.s7 += dot(a_reg.scdef, b_lm[lm_offset + 103]); \
    c_reg += convert_float8(acc8);

kernel void kernel_gemm_moe_iq3_s_f32(
        __global     const uchar *    src0,        // raw [E][M][ne00/256*110B]
        __read_only  image1d_buffer_t grid_img,
        __read_only  image1d_buffer_t src1,
        __global     const uint  *    src2,
        __global     const ushort *   src2_emap,
        __write_only image1d_buffer_t dst,
        __global     int *            total_tiles,
        uint ne00,                                  // K
        uint ne01,                                  // M
        uint is_ragged,
        uint skip_gran
) {
    uint block_id_m = get_global_id(1); // m_tile
    uint block_id_n = get_global_id(2); // n_tile（32 token/tile）

    if (block_id_n >= (uint)total_tiles[0]) {
        return;
    }

    uint n_active = TILESIZE_N;
    if (is_ragged && skip_gran < TILESIZE_N) {
        uint n_valid = TILESIZE_N;
        for (uint _t = 0; _t < TILESIZE_N; ++_t) {
            if (src2[block_id_n * TILESIZE_N + _t] == 0xFFFFFFFFu) { n_valid = _t; break; }
        }
        n_active = min((uint)TILESIZE_N, ((n_valid + skip_gran - 1) / skip_gran) * skip_gran);
    }
    bool skip_g1 = (8u  >= n_active);
    bool skip_g2 = (16u >= n_active);
    bool skip_g3 = (24u >= n_active);

    __private float32 reg_c = (float32)(0);
    __local half4 shared_b[128];

    const uint col = block_id_n * TILESIZE_N;

    uint sub_block_id_m = get_local_id(0);          // 0..63：行内相位（y 装载用）
    uint2 b_global_offset;
    b_global_offset.x = ((sub_block_id_m & 3) << 2) + (sub_block_id_m >> 2) * ne00;
    b_global_offset.y = b_global_offset.x + (16 * ne00);
    __local half4 * blm = (__local half4 *)&shared_b[(sub_block_id_m & 3) * 32
                                                     + (sub_block_id_m >> 2)];

    const uint row_idx = block_id_m * TILESIZE_M + get_local_id(0);
    const uint row_clamped = min(row_idx, ne01 - 1u);

    // raw 行基址（块行主序；eid 漏乘判例守护）
    const uint   eid       = src2_emap[block_id_n];
    const ulong  row_bytes = (ne00 / 256) * 110;
    const __global const uchar * wrow =
        src0 + ((ulong)eid * ne01 + row_clamped) * row_bytes;

    for (uint sub = 0; sub < ne00 / 32; ++sub) {
        const uint sb = sub >> 3;
        const __global const uchar * blk = wrow + (ulong)sb * 110;
        const uint ib = sub & 7;
        const float d = convert_float(vload_half(0, (__global const half *)blk));   // d@0 恒偶
        const __global const uchar * qs = blk + 2 + 8 * ib;
        const uint qhb = (uint)blk[66 + ib];
        const __global const uchar * sg = blk + 74 + 4 * ib;
        const uint nib = (ib & 1) ? ((uint)blk[106 + (ib >> 1)] >> 4) : ((uint)blk[106 + (ib >> 1)] & 0xFu);
        const float db = d * (float)(1 + 2 * (int)nib);
        // [tongyi R11d-audit3 2026-12-18] E031.47 崩科绕行（gemv 崩科案同族变体）：
        // 同作用域平铺 8 个独立 shift-mask-or 装配 = 编译器崩（err=-11 无 log，CLBUILD
        // 分段定位）。安全形 = 每迭代单装配 + 数据相关移位量（阻 ×4 展开）。数值逐位同。
        uint idx[8];
        for (uint l8 = 0; l8 < 8; ++l8) {
            const uint shl = (l8 & 1u) ? (7u - (l8 >> 1) * 2u) : (8u - (l8 >> 1) * 2u);
            idx[l8] = (uint)qs[l8] | ((qhb << shl) & 256u);
        }

        // ---- 前 16 值（码 c0,c1 × 8 值，scale 低 nibble）----
        {
            const uint step = sub * 32;
            float8 bx8_f32;
            bx8_f32.lo = read_imagef(src1, (col * ne00 + step + b_global_offset.x) / 4);
            bx8_f32.hi = read_imagef(src1, (col * ne00 + step + b_global_offset.y) / 4);
            half8 bx8_f16 = convert_half8(bx8_f32);
            blm[0]  = bx8_f16.lo;
            blm[16] = bx8_f16.hi;
        }
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        {
            half16 ra;
            I3S_DEQ8(ra.lo, read_imageui(grid_img, (int)idx[0]).x, read_imageui(grid_img, (int)idx[1]).x, sg[0], db);
            I3S_DEQ8(ra.hi, read_imageui(grid_img, (int)idx[2]).x, read_imageui(grid_img, (int)idx[3]).x, sg[1], db);
            half8 acc8;
            dotx8_reduce4(ra, shared_b, REGC_Q00, 0);
            if (!skip_g1) { dotx8_reduce4(ra, shared_b, REGC_Q01, 8); }
            if (!skip_g2) { dotx8_reduce4(ra, shared_b, REGC_Q10, 16); }
            if (!skip_g3) { dotx8_reduce4(ra, shared_b, REGC_Q11, 24); }
        }

        // ---- 后 16 值（码 c2,c3 × 8 值，scale 高 nibble）----
        {
            const uint step2 = sub * 32 + TILESIZE_K;
            float8 bx8_f32;
            bx8_f32.lo = read_imagef(src1, (col * ne00 + step2 + b_global_offset.x) / 4);
            bx8_f32.hi = read_imagef(src1, (col * ne00 + step2 + b_global_offset.y) / 4);
            half8 bx8_f16 = convert_half8(bx8_f32);
            blm[0]  = bx8_f16.lo;
            blm[16] = bx8_f16.hi;
        }
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        {
            half16 rb;
            I3S_DEQ8(rb.lo, read_imageui(grid_img, (int)idx[4]).x, read_imageui(grid_img, (int)idx[5]).x, sg[2], db);
            I3S_DEQ8(rb.hi, read_imageui(grid_img, (int)idx[6]).x, read_imageui(grid_img, (int)idx[7]).x, sg[3], db);
            half8 acc8;
            dotx8_reduce4(rb, shared_b, REGC_Q00, 0);
            if (!skip_g1) { dotx8_reduce4(rb, shared_b, REGC_Q01, 8); }
            if (!skip_g2) { dotx8_reduce4(rb, shared_b, REGC_Q10, 16); }
            if (!skip_g3) { dotx8_reduce4(rb, shared_b, REGC_Q11, 24); }
        }
    }

    if (row_idx >= ne01) {
        return;
    }

    __local uint out_idx[TILESIZE_N];
    if (get_local_id(0) < TILESIZE_N) {
        uint idx = src2[block_id_n * TILESIZE_N + get_local_id(0)];
        if (idx == 0xFFFFFFFF) {
            idx = src2[block_id_n * TILESIZE_N + 0];
        }
        out_idx[get_local_id(0)] = idx * ne01;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    uint m_offset = block_id_m * TILESIZE_M + get_local_id(0);
    #define WR(lane, q) write_imagef(dst, out_idx[q] + m_offset, (float4)((lane), 0.0f, 0.0f, 0.0f));
    WR(REGC_LO.s1, 1)  WR(REGC_LO.s2, 2)  WR(REGC_LO.s3, 3)  WR(REGC_LO.s4, 4)
    WR(REGC_LO.s5, 5)  WR(REGC_LO.s6, 6)  WR(REGC_LO.s7, 7)  WR(REGC_LO.s8, 8)
    WR(REGC_LO.s9, 9)  WR(REGC_LO.sa, 10) WR(REGC_LO.sb, 11) WR(REGC_LO.sc, 12)
    WR(REGC_LO.sd, 13) WR(REGC_LO.se, 14) WR(REGC_LO.sf, 15)
    WR(REGC_HI.s0, 16) WR(REGC_HI.s1, 17) WR(REGC_HI.s2, 18) WR(REGC_HI.s3, 19)
    WR(REGC_HI.s4, 20) WR(REGC_HI.s5, 21) WR(REGC_HI.s6, 22) WR(REGC_HI.s7, 23)
    WR(REGC_HI.s8, 24) WR(REGC_HI.s9, 25) WR(REGC_HI.sa, 26) WR(REGC_HI.sb, 27)
    WR(REGC_HI.sc, 28) WR(REGC_HI.sd, 29) WR(REGC_HI.se, 30) WR(REGC_HI.sf, 31)
    barrier(CLK_GLOBAL_MEM_FENCE);
    write_imagef(dst, out_idx[0] + m_offset, (float4)((REGC_LO.s0), 0.0f, 0.0f, 0.0f));
    #undef WR
}
