#pragma OPENCL EXTENSION cl_khr_fp16 : enable

// [tongyi R11b 2026-12-18] q6_K batched MoE gather（decode/小图臂）——q6_K×2
// （down+up ≈2.4%）的 decode GPU 化：gemm（R11）只吃 tok≥min_tok，此臂补全
// decode 路（否则 decode 落 CPU = 家族判例里最后的 CPU 尾巴）。
// 骨架 = gemv_moe_q5_k_batched.cl（判例继承：vload4 offset=字节号>>2 语义雷、
// 禁 &vector_elem、零 helper 风格——E031.47 编译器崩科三条全在此核踩过）。
//
// 语义与 ggml-quants.c:2004 dequantize_row_q6_K 位同：
//   block 210B = ql[128]@0 + qh[64]@128 + scales[16](int8)@192 + d(half)@208。
//   vload_half offset=104（字节 208 = 2*104 恒偶 ✓，对照 iq2_xs 74B 奇数 stride
//   全字节组装——同族两形态判例见 gemm_moe_q6k_f32.cl 头注）。
//   256 值 = 2×128(n) × 4×32(series)：值 = d * sc(int8) * (q6-32)，
//   q6 = (ql[n*64+(series&1)*32+l] >> (series&1?4:0)) & 0xF
//      | ((qh[128+n*32+l] >> (series*2)) & 3) << 4
//   sc idx = 192 + n*8 + series*2 + (l>>4)（每 16 值一 scale）。
//   值先成形（dsc*(q6-32)）再乘 y（与 CPU 去量化→f32 点积舍入序一致，族判例）。

#define Q6K_ROW_BYTES 210  // sizeof(block_q6_K) = 128+64+16+2 = 6.5625 bpw

__kernel void kernel_mul_mat_id_q6_k_f32_batched(
        __global const uchar * src0,              // raw [E][M][K/256 * 210B] 专家权重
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
        global const int * restrict perm)         // [R6] never NULL: identity(decode)/expert-sorted(prefill)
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

    __global const uchar * row = src0 + src0_off
            + ((ulong)e * ne01 + m) * Q6K_ROW_BYTES * (ne00 / 256);

    uint ybase = ((j % (uint)ne11) + t * (uint)ne11) * (uint)(ne00 / 4);

    float sum = 0.0f;

    for (int sb = 0; sb < ne00 / 256; ++sb) {
        __global const uchar * blk = row + (ulong)sb * Q6K_ROW_BYTES;
        const float d = (float)vload_half(104, (__global const half *)blk);  // d@208=2*104 恒偶
        for (int n = 0; n < 2; ++n) {             // 2×128 值半块
            for (int series = 0; series < 4; ++series) {   // q1..q4 系（32 值/系）
                const int   sh4   = (series & 1) ? 4 : 0;
                const int   shh   = 2 * series;
                const float dsc   = d * (float)((int8_t)blk[192 + n * 8 + series * 2 + 0]);  // l<16
                const float dsc1  = d * (float)((int8_t)blk[192 + n * 8 + series * 2 + 1]);  // l>=16
                __global const uchar * ql = blk + n * 64 + (series & 1) * 32;
                __global const uchar * qh = blk + 128 + n * 32;
                for (int l = 0; l < 32; l += 4) {
                    const float dsl = (l < 16) ? dsc : dsc1;
                    const int ypix = (int)(ybase + (uint)(sb * 256 + n * 128 + series * 32 + l) / 4u);
                    const float4 y4 = read_imagef(src1, ypix);
                    // vload4 offset = 字节号>>2（判例：错写 vload4(l) 越窗 = GPU 挂死根因）
                    const uchar4 qq = vload4((int)(l >> 2), (const __global uchar *)ql);
                    const uchar4 hh = vload4((int)(l >> 2), (const __global uchar *)qh);
                    const uint b0 = (uint)qq.s0, b1 = (uint)qq.s1, b2 = (uint)qq.s2, b3 = (uint)qq.s3;
                    const uint h0 = (uint)hh.s0, h1 = (uint)hh.s1, h2 = (uint)hh.s2, h3 = (uint)hh.s3;
                    const uint q0 = ((b0 >> sh4) & 0xFu) | (((h0 >> shh) & 3u) << 4);
                    const uint q1 = ((b1 >> sh4) & 0xFu) | (((h1 >> shh) & 3u) << 4);
                    const uint q2 = ((b2 >> sh4) & 0xFu) | (((h2 >> shh) & 3u) << 4);
                    const uint q3 = ((b3 >> sh4) & 0xFu) | (((h3 >> shh) & 3u) << 4);
                    sum += dsl * (float)((int)q0 - 32) * y4.s0;
                    sum += dsl * (float)((int)q1 - 32) * y4.s1;
                    sum += dsl * (float)((int)q2 - 32) * y4.s2;
                    sum += dsl * (float)((int)q3 - 32) * y4.s3;
                }
            }
        }
    }

    dstc[m] = sum;
}
