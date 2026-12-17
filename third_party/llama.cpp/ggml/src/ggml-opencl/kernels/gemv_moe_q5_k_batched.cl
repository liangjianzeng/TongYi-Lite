#pragma OPENCL EXTENSION cl_khr_fp16 : enable

// [tongyi 2026-12-17] q5_K batched MoE gather — 全 GPU 卸载 R3：
// MiniCPM5-15B blk.27.ffn_up_exps/ffn_down_exps（q5_K×2，~1.45GB）此前 batched
// 名单无行（RTYPE_Q5_K 枚举预置但 kSpecs 无行）→ no_route → CPU 去量化 +
// 同步泡（buft-probe 08:51 实证，与 iq3_s 并列唯二 CPU 族）。做完这张
// MUL_MAT_ID 全模型 81 专家张量 100% GPU。
// 骨架 = gemv_moe_iq3_xxs_batched.cl（S1③ 已验收母本；本核无 grid 表，参数表
// 比 iq3_s 支少一格 grid_img，同 iq4_xs M1 支构）。
// 验收 = moe_probe4 NMSE≈0 vs CPU dequantize_row_q5_K（E031 纪律：740/K90
// 各自实测，免检不存在）。
//
// 语义与 ggml-quants.c:1796 dequantize_row_q5_K 位同：
//   block 176B = d(half@0) dmin(half@2) scales[12]@4 qh[32]@16 qs[128]@48。
//   每 64 组（j64=0..3）两个 32 组：get_scale_min_k4(is+0/is+1)（ggml-quants.c:944
//   同款：j<4 直取 6bit；j>=4 跨字节拼 (q[j+4]&0xF)|((q[j-4]>>6)<<4) 与
//   (q[j+4]>>4)|((q[j]>>6)<<4)）；d1=d*sc, m1=dmin*m（int×float 舍入序同 CPU）。
//   值 = d1*(nib + (qh[l]&u ? 16:0)) - m1：64 组内两 32 组共用 qs 字节
//   （低 4bit→前 32，高 4bit→后 32）与 qh[l]（低 4bit 组吃 bit 2*(g>>1)，
//   高 4bit 组吃 2*(g>>1)+1，g=组号 0..7）；qh 每 256 块 32B 不推进。
//   d1*(...)-m1 先成形再乘 y（与 CPU 去量化→f32 点积序一致）。

#define Q5K_ROW_BYTES 176  // sizeof(block_q5_K) = 2*half + K_SCALE_SIZE(12) + QK_K/8(32) + QK_K/2(128) = 5.5 bpw

// 注意：scale/min 解码在循环体内手写展开，不提 helper——E031.47 编译器对
// 「私有指针出参的 inline 函数」有崩编译器先科（本核首版异步带死进程，非干净报错）。
// vendor 核全部零 helper 风格，从之。

__kernel void kernel_mul_mat_id_q5_k_f32_batched(
        __global const uchar * src0,              // raw [E][M][K/256 * 176B] 专家权重
        ulong          src0_off,                  // 张量起点在 src0 内的字节偏移
        __read_only image1d_buffer_t src1,        // B: (ne11*n_tok) 列 × K floats（f4 像素）
        __global const int * ids,                 // MUL_MAT_ID ids (I32)
        int ids_elem_off,
        __global float * dst,
        ulong offsetd,
        int ne00,                                 // K
        int ne01,                                 // M
        int n_used,
        int n_tok,
        int ne11,
        int n_expert,
        int ids_row,
        ulong dst_nb1,
        ulong dst_nb2,
        global const int * restrict perm)   // [R6] never NULL: identity(decode)/expert-sorted(prefill)
{
    uint colp = get_global_id(0);                 // permuted slot in n_used * n_tok
    uint col  = (uint)perm[colp];                 // dispatcher contract: perm never NULL
    uint m   = get_global_id(1);                  // ne01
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
        dstc[m] = 0.0f;                           // ids 无效 → 零填（族契约）
        return;
    }

    // 专家层基址（原始布局，行主序 [M][K/256 blocks]）
    __global const uchar * row = src0 + src0_off
            + ((ulong)e * ne01 + m) * Q5K_ROW_BYTES * (ne00 / 256);

    // 激活列：f4 像素 (K/4) 每列
    uint ybase = ((j % (uint)ne11) + t * (uint)ne11) * (uint)(ne00 / 4);

    float sum = 0.0f;

    for (int sb = 0; sb < ne00 / 256; ++sb) {
        __global const uchar * blk = row + (ulong)sb * Q5K_ROW_BYTES;
        // d/dmin 直读：vload_half(0/1) = 与已装机验收的 iq3_s 核同款用法。
        // 判例两层（K90 2026-12-17）：① 越界挂 GPU＝vload4 offset 语义（已修 l>>2）；
        // ② `&vector_elem`（如 &dm.x）Adreno 编译器直接 BUILD 拒（address of vector
        //   element requested，err=-11 整 program 陪葬）——禁止取向量元素地址。
        const float d    = (float)vload_half(0, (__global const half *)blk);
        const float dmin = (float)vload_half(1, (__global const half *)blk);
        __global const uchar * scb = blk + 4;     // scales[12]
        __global const uchar * qh  = blk + 16;    // qh[32]  第 5bit（每 32 组一字节）
        __global const uchar * qs  = blk + 48;    // qs[128] 低 4bit（字节供同 64 组两半）
        for (int g = 0; g < 8; ++g) {             // 8×32 组（j=组号，同 CPU is 序）
            uint sc, mm;
            if (g < 4) {
                sc = (uint)scb[g] & 63u;           mm = (uint)scb[g + 4] & 63u;
            } else {
                sc = ((uint)scb[g + 4] & 0xFu) | (((uint)scb[g - 4] >> 6) << 4);
                mm = ((uint)scb[g + 4] >>  4)  | (((uint)scb[g]      >> 6) << 4);
            }
            const float d1 = d * (float)sc;
            const float m1 = dmin * (float)mm;
            const int   qbit = 2 * (g >> 1) + (g & 1);
            const uchar qmask = (uchar)(1 << qbit);
            __global const uchar * qg = qs + 32 * (g >> 1);   // 两 32 组共用 32 字节
            for (int l = 0; l < 32; l += 4) {
                const int ypix = (int)(ybase + (uint)(sb * 256 + g * 32 + l) / 4u);
                const float4 y4 = read_imagef(src1, ypix);
                // 4 字节显式一次装载。**OpenCL vload4(offset) 读 p[4*offset..4*offset+3]**——
                // l 已是元素/字节号，offset 必须 l>>2（错写 vload4(l) = 读 qg+4l，越 32B 窗
                // 至块尾外 ~115B：张量末块跨页 = GPU 总线挂死，即 K90 三冻结根因，ASan 同判）
                const uchar4 qq = vload4((int)(l >> 2), (const __global uchar *)qg);
                const uint b0 = (uint)qq.s0, b1 = (uint)qq.s1, b2 = (uint)qq.s2, b3 = (uint)qq.s3;
                const uint n0 = (g & 1) ? (b0 >> 4) : (b0 & 0xFu);
                const uint n1 = (g & 1) ? (b1 >> 4) : (b1 & 0xFu);
                const uint n2 = (g & 1) ? (b2 >> 4) : (b2 & 0xFu);
                const uint n3 = (g & 1) ? (b3 >> 4) : (b3 & 0xFu);
                const uint h0 = ((uint)qh[l + 0] & qmask) ? 16u : 0u;
                const uint h1 = ((uint)qh[l + 1] & qmask) ? 16u : 0u;
                const uint h2 = ((uint)qh[l + 2] & qmask) ? 16u : 0u;
                const uint h3 = ((uint)qh[l + 3] & qmask) ? 16u : 0u;
                sum += (d1 * (float)(n0 + h0) - m1) * y4.s0;
                sum += (d1 * (float)(n1 + h1) - m1) * y4.s1;
                sum += (d1 * (float)(n2 + h2) - m1) * y4.s2;
                sum += (d1 * (float)(n3 + h3) - m1) * y4.s3;
            }
        }
    }

    dstc[m] = sum;
}
