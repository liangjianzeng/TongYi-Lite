#pragma OPENCL EXTENSION cl_khr_fp16 : enable

// [tongyi 2026-12-17] iq3_xxs batched MoE gather — S1 归因③ 落地：
// MiniCPM5-15B IQ3_XXS 专家此前三条 GPU 路全无行（dense_loop 只认 Q4_*、batched
// quant 名单无 iq3_xxs、vendor MoE 仅诊断）→ resolve_admission no_route →
// 84% 权重（6.38GB）专家在 CPU 去量化（K90 实测 decode 1.7 t/s，majflt 71/s 非
// thrash —— 墙是 CPU 去量化本身，不是 I/O）。
// 骨架 = gemv_noshuffle_iq4_xs_plane_f32.cl（M1 raw 直读哲学：[E][M][K/256×98B]
// 直读原始 GGUF 块，无平面无 repack；set_tensor 已加 2D 门让 3D 专家走 raw+generic
// extra，派发侧 raw0->data_device 即此）。
// 验收 = moe_probe4 NMSE≈0 vs CPU dequant（E031 纪律：740/K90 各自实测，免检不存在）。
//
// 语义与 ggml-quants.c:2760 dequantize_row_iq3_xxs 位同：
//   block 98B = d(half 2B) + qs[96]：[0..63]=iq3xxs_grid 索引（每 uint32 = 4 个
//   无符号幅值），[64..95]=8×aux32：bits31..28=4bit 子块 scale，其后每 7bit =
//   一个 8 值组的符号码（4 组/子块）。
//   32 值子块：db = d*(0.5+(aux32>>28))*0.5；
//   8 值组 l：signs = ksigns_iq2xs[(aux32>>(7l))&127] = code|((popcount(code)&1)<<7)；
//   grid1→值 0..3、grid2→值 4..7（字节 j = (g>>(8j))&0xFF）。
//   98B 块仅 2B 对齐 → aux32 用两个 ushort 拼读（同 mul_mv_iq3_xxs 手法）。
//   db 逐元素折叠后再乘 y（与 CPU 参考的 (db*grid)*sign 再 *y 舍入序一致）。
//
// grid 表不走 __constant 热区索引（Adreno 误编前科：PTQ1_0 案 pow3 第 5 项 81→0；
// gemv_noshuffle 家族统一吃 image）→ 复用 backend 一次性导出的
// iq3_xxs_grid_image（CL_R/CL_UNSIGNED_INT32 IMAGE1D_BUFFER，ggml-opencl.cpp:7205-7210）。

#define IQ3XXS_ROW_BYTES 98   // sizeof(block_iq3_xxs) = 2 + 3*QK_K/8 = 3.0625 bpw

inline uint iq3_xxs_bsigns(uint code) {
    // ksigns_iq2xs 恒等式（与 iq3_xxs_grid.cl:36-38 iq3_xxs_signs 同式）
    return code | ((popcount(code) & 1u) << 7);
}

__kernel void kernel_mul_mat_id_iq3_xxs_f32_batched(
        __global const uchar * src0,           // raw [E][M][K/256 * 98B] 专家权重
        ulong          src0_off,               // 张量起点在 src0 内的字节偏移
        __read_only image1d_buffer_t grid_img, // 256×uint32 iq3xxs_grid（backend 常驻）
        __read_only image1d_buffer_t src1,     // B: (ne11*n_tok) 列 × K floats（f4 像素）
        __global const int * ids,              // MUL_MAT_ID ids (I32)
        int ids_elem_off,
        __global float * dst,
        ulong offsetd,
        int ne00,                              // K
        int ne01,                              // M
        int n_used,
        int n_tok,
        int ne11,
        int n_expert,
        int ids_row,
        ulong dst_nb1,
        ulong dst_nb2,
        global const int * restrict perm)   // [R6] never NULL: identity(decode)/expert-sorted(prefill)
{
    uint colp = get_global_id(0);              // permuted slot in n_used * n_tok
    uint col  = (uint)perm[colp];              // dispatcher contract: perm never NULL
    uint m   = get_global_id(1);               // ne01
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
        dstc[m] = 0.0f;                        // ids 无效 → 零填（族契约，不再走 zero_dst）
        return;
    }

    // 专家层基址（原始布局，行主序 [M][K/256 blocks]）
    __global const uchar * row = src0 + src0_off
            + ((ulong)e * ne01 + m) * IQ3XXS_ROW_BYTES * (ne00 / 256);

    // 激活列：f4 像素 (K/4) 每列
    uint ybase = ((j % (uint)ne11) + t * (uint)ne11) * (uint)(ne00 / 4);

    float sum = 0.0f;

    for (int sb = 0; sb < ne00 / 256; ++sb) {
        __global const uchar * blk = row + (ulong)sb * IQ3XXS_ROW_BYTES;
        const float d = (float)vload_half(0, (__global const half *)blk);
        __global const uchar * gb = blk + 2;                            // 64 grid 索引字节
        __global const ushort * sw = (__global const ushort *)(blk + 2 + 64); // 8×aux32（2B 对齐）
        for (int ib = 0; ib < 8; ++ib) {
            const uint aux32 = (uint)sw[2 * ib] | ((uint)sw[2 * ib + 1] << 16);
            const float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint signs = iq3_xxs_bsigns((aux32 >> (7 * l)) & 127u);
                const uint g1 = read_imageui(grid_img, (int)gb[8 * ib + 2 * l + 0]).x;
                const uint g2 = read_imageui(grid_img, (int)gb[8 * ib + 2 * l + 1]).x;
                // 8 值组 = 2 个 f4 像素：元素 0..3←grid1 字节 0..3，4..7←grid2 字节 0..3
                const int ypix = (int)(ybase + (uint)(sb * 8 + ib) * 8 + 2 * l);
                const float4 yA = read_imagef(src1, ypix);
                const float4 yB = read_imagef(src1, ypix + 1);
                sum += (db * (float)( g1         & 0xFFu)) * (signs & 0x01u ? -1.f : 1.f) * yA.s0;
                sum += (db * (float)((g1 >>   8) & 0xFFu)) * (signs & 0x02u ? -1.f : 1.f) * yA.s1;
                sum += (db * (float)((g1 >>  16) & 0xFFu)) * (signs & 0x04u ? -1.f : 1.f) * yA.s2;
                sum += (db * (float)((g1 >>  24) & 0xFFu)) * (signs & 0x08u ? -1.f : 1.f) * yA.s3;
                sum += (db * (float)( g2         & 0xFFu)) * (signs & 0x10u ? -1.f : 1.f) * yB.s0;
                sum += (db * (float)((g2 >>   8) & 0xFFu)) * (signs & 0x20u ? -1.f : 1.f) * yB.s1;
                sum += (db * (float)((g2 >>  16) & 0xFFu)) * (signs & 0x40u ? -1.f : 1.f) * yB.s2;
                sum += (db * (float)((g2 >>  24) & 0xFFu)) * (signs & 0x80u ? -1.f : 1.f) * yB.s3;
            }
        }
    }

    dstc[m] = sum;
}
