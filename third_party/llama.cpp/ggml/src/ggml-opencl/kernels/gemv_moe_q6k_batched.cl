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

    // [E031.47 崩科绕行判例 2026-12-18] 本编译器对「同一 l-迭代内 ×4 独立
    // shift-mask-or 值装配」pattern 崩 Custom lowering（instruction 90，无诊断；
    // clbuild_probe 二分 12 发定位：单发过/常量移位过/select 形崩/同式复用=被 DCE 后过）。
    // q5_k 母核的 ×4 select 形在此核仍崩 = pattern 触发面比母核宽。对策 = scalar-l
    // 结构（每迭代 1 像素 + 1 q 装配 + 1 乘积 = 已验证安全形），代价 4× 同像素
    // read_imagef（纹理缓存吸收；decode 带宽 bound，正确性优先）。
    for (int sb = 0; sb < ne00 / 256; ++sb) {
        __global const uchar * blk = row + (ulong)sb * Q6K_ROW_BYTES;
        const float d = convert_float(as_half((ushort)((uint)blk[208] | ((uint)blk[209] << 8))));
        for (int n = 0; n < 2; ++n) {
            for (int series = 0; series < 4; ++series) {
                const int   sh4   = (series >> 1) ? 4 : 0;   // q3/q4 高 4bit（(series&1) 初版方向反 = 定罪修复）
                const int   shh   = 2 * series;
                const uint s0r = (uint)blk[192 + n * 8 + series * 2 + 0];
                const uint s1r = (uint)blk[192 + n * 8 + series * 2 + 1];
                const float dsc   = d * (float)((int)(s0r ^ 0x80u) - 128);
                const float dsc1  = d * (float)((int)(s1r ^ 0x80u) - 128);
                __global const uchar * ql = blk + n * 64 + (series & 1) * 32;
                __global const uchar * qh = blk + 128 + n * 32;
                for (int l = 0; l < 32; ++l) {
                    const int ypix = (int)(ybase + (uint)(sb * 256 + n * 128 + series * 32 + l) / 4u);
                    const float4 y4 = read_imagef(src1, ypix);
                    const uint rem = (uint)l & 3u;
                    const float yv = (rem == 0u) ? y4.s0 : ((rem == 1u) ? y4.s1 : ((rem == 2u) ? y4.s2 : y4.s3));
                    const uint b = (uint)ql[l];
                    const uint h = (uint)qh[l];
                    const uint q = ((b >> sh4) & 0xFu) | (((h >> shh) & 3u) << 4);
                    const float dsl = (l < 16) ? dsc : dsc1;
                    sum += dsl * ((float)q - 32.0f) * yv;
                }
            }
        }
    }

    dstc[m] = sum;
}
