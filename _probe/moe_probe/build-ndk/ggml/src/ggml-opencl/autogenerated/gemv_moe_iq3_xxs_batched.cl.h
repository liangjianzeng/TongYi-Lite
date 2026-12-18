R"(#pragma OPENCL EXTENSION cl_khr_fp16 : enable
)"
R"(
)"
R"(// [tongyi 2026-12-17] iq3_xxs batched MoE gather — S1 归因③ 落地：
)"
R"(// MiniCPM5-15B IQ3_XXS 专家此前三条 GPU 路全无行（dense_loop 只认 Q4_*、batched
)"
R"(// quant 名单无 iq3_xxs、vendor MoE 仅诊断）→ resolve_admission no_route →
)"
R"(// 84% 权重（6.38GB）专家在 CPU 去量化（K90 实测 decode 1.7 t/s，majflt 71/s 非
)"
R"(// thrash —— 墙是 CPU 去量化本身，不是 I/O）。
)"
R"(// 骨架 = gemv_noshuffle_iq4_xs_plane_f32.cl（M1 raw 直读哲学：[E][M][K/256×98B]
)"
R"(// 直读原始 GGUF 块，无平面无 repack；set_tensor 已加 2D 门让 3D 专家走 raw+generic
)"
R"(// extra，派发侧 raw0->data_device 即此）。
)"
R"(// 验收 = moe_probe4 NMSE≈0 vs CPU dequant（E031 纪律：740/K90 各自实测，免检不存在）。
)"
R"(//
)"
R"(// 语义与 ggml-quants.c:2760 dequantize_row_iq3_xxs 位同：
)"
R"(//   block 98B = d(half 2B) + qs[96]：[0..63]=iq3xxs_grid 索引（每 uint32 = 4 个
)"
R"(//   无符号幅值），[64..95]=8×aux32：bits31..28=4bit 子块 scale，其后每 7bit =
)"
R"(//   一个 8 值组的符号码（4 组/子块）。
)"
R"(//   32 值子块：db = d*(0.5+(aux32>>28))*0.5；
)"
R"(//   8 值组 l：signs = ksigns_iq2xs[(aux32>>(7l))&127] = code|((popcount(code)&1)<<7)；
)"
R"(//   grid1→值 0..3、grid2→值 4..7（字节 j = (g>>(8j))&0xFF）。
)"
R"(//   98B 块仅 2B 对齐 → aux32 用两个 ushort 拼读（同 mul_mv_iq3_xxs 手法）。
)"
R"(//   db 逐元素折叠后再乘 y（与 CPU 参考的 (db*grid)*sign 再 *y 舍入序一致）。
)"
R"(//
)"
R"(// grid 表不走 __constant 热区索引（Adreno 误编前科：PTQ1_0 案 pow3 第 5 项 81→0；
)"
R"(// gemv_noshuffle 家族统一吃 image）→ 复用 backend 一次性导出的
)"
R"(// iq3_xxs_grid_image（CL_R/CL_UNSIGNED_INT32 IMAGE1D_BUFFER，ggml-opencl.cpp:7205-7210）。
)"
R"(
)"
R"(#define IQ3XXS_ROW_BYTES 98   // sizeof(block_iq3_xxs) = 2 + 3*QK_K/8 = 3.0625 bpw
)"
R"(
)"
R"(inline uint iq3_xxs_bsigns(uint code) {
)"
R"(    // ksigns_iq2xs 恒等式（与 iq3_xxs_grid.cl:36-38 iq3_xxs_signs 同式）
)"
R"(    return code | ((popcount(code) & 1u) << 7);
)"
R"(}
)"
R"(
)"
R"(__kernel void kernel_mul_mat_id_iq3_xxs_f32_batched(
)"
R"(        __global const uchar * src0,           // raw [E][M][K/256 * 98B] 专家权重
)"
R"(        ulong          src0_off,               // 张量起点在 src0 内的字节偏移
)"
R"(        __read_only image1d_buffer_t grid_img, // 256×uint32 iq3xxs_grid（backend 常驻）
)"
R"(        __read_only image1d_buffer_t src1,     // B: (ne11*n_tok) 列 × K floats（f4 像素）
)"
R"(        __global const int * ids,              // MUL_MAT_ID ids (I32)
)"
R"(        int ids_elem_off,
)"
R"(        __global float * dst,
)"
R"(        ulong offsetd,
)"
R"(        int ne00,                              // K
)"
R"(        int ne01,                              // M
)"
R"(        int n_used,
)"
R"(        int n_tok,
)"
R"(        int ne11,
)"
R"(        int n_expert,
)"
R"(        int ids_row,
)"
R"(        ulong dst_nb1,
)"
R"(        ulong dst_nb2,
)"
R"(        global const int * restrict perm)   // [R6] never NULL: identity(decode)/expert-sorted(prefill)
)"
R"({
)"
R"(    uint colp = get_global_id(0);              // permuted slot in n_used * n_tok
)"
R"(    uint col  = (uint)perm[colp];              // dispatcher contract: perm never NULL
)"
R"(    uint m   = get_global_id(1);               // ne01
)"
R"(    if (col >= (uint)(n_used * n_tok) || m >= (uint)ne01) {
)"
R"(        return;
)"
R"(    }
)"
R"(
)"
R"(    uint t = col / (uint)n_used;
)"
R"(    uint j = col - t * (uint)n_used;
)"
R"(
)"
R"(    int e = ids[ids_elem_off + (int)t * ids_row + (int)j];
)"
R"(    bool valid = (e >= 0) && (e < n_expert);
)"
R"(
)"
R"(    __global float * dstc = (__global float *)((__global char *)dst + offsetd
)"
R"(                            + (ulong)j * dst_nb1 + (ulong)t * dst_nb2);
)"
R"(
)"
R"(    if (!valid) {
)"
R"(        dstc[m] = 0.0f;                        // ids 无效 → 零填（族契约，不再走 zero_dst）
)"
R"(        return;
)"
R"(    }
)"
R"(
)"
R"(    // 专家层基址（原始布局，行主序 [M][K/256 blocks]）
)"
R"(    __global const uchar * row = src0 + src0_off
)"
R"(            + ((ulong)e * ne01 + m) * IQ3XXS_ROW_BYTES * (ne00 / 256);
)"
R"(
)"
R"(    // 激活列：f4 像素 (K/4) 每列
)"
R"(    uint ybase = ((j % (uint)ne11) + t * (uint)ne11) * (uint)(ne00 / 4);
)"
R"(
)"
R"(    float sum = 0.0f;
)"
R"(
)"
R"(    for (int sb = 0; sb < ne00 / 256; ++sb) {
)"
R"(        __global const uchar * blk = row + (ulong)sb * IQ3XXS_ROW_BYTES;
)"
R"(        const float d = (float)vload_half(0, (__global const half *)blk);
)"
R"(        __global const uchar * gb = blk + 2;                            // 64 grid 索引字节
)"
R"(        __global const ushort * sw = (__global const ushort *)(blk + 2 + 64); // 8×aux32（2B 对齐）
)"
R"(        for (int ib = 0; ib < 8; ++ib) {
)"
R"(            const uint aux32 = (uint)sw[2 * ib] | ((uint)sw[2 * ib + 1] << 16);
)"
R"(            const float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
)"
R"(            #pragma unroll
)"
R"(            for (int l = 0; l < 4; ++l) {
)"
R"(                const uint signs = iq3_xxs_bsigns((aux32 >> (7 * l)) & 127u);
)"
R"(                const uint g1 = read_imageui(grid_img, (int)gb[8 * ib + 2 * l + 0]).x;
)"
R"(                const uint g2 = read_imageui(grid_img, (int)gb[8 * ib + 2 * l + 1]).x;
)"
R"(                // 8 值组 = 2 个 f4 像素：元素 0..3←grid1 字节 0..3，4..7←grid2 字节 0..3
)"
R"(                const int ypix = (int)(ybase + (uint)(sb * 8 + ib) * 8 + 2 * l);
)"
R"(                const float4 yA = read_imagef(src1, ypix);
)"
R"(                const float4 yB = read_imagef(src1, ypix + 1);
)"
R"(                sum += (db * (float)( g1         & 0xFFu)) * (signs & 0x01u ? -1.f : 1.f) * yA.s0;
)"
R"(                sum += (db * (float)((g1 >>   8) & 0xFFu)) * (signs & 0x02u ? -1.f : 1.f) * yA.s1;
)"
R"(                sum += (db * (float)((g1 >>  16) & 0xFFu)) * (signs & 0x04u ? -1.f : 1.f) * yA.s2;
)"
R"(                sum += (db * (float)((g1 >>  24) & 0xFFu)) * (signs & 0x08u ? -1.f : 1.f) * yA.s3;
)"
R"(                sum += (db * (float)( g2         & 0xFFu)) * (signs & 0x10u ? -1.f : 1.f) * yB.s0;
)"
R"(                sum += (db * (float)((g2 >>   8) & 0xFFu)) * (signs & 0x20u ? -1.f : 1.f) * yB.s1;
)"
R"(                sum += (db * (float)((g2 >>  16) & 0xFFu)) * (signs & 0x40u ? -1.f : 1.f) * yB.s2;
)"
R"(                sum += (db * (float)((g2 >>  24) & 0xFFu)) * (signs & 0x80u ? -1.f : 1.f) * yB.s3;
)"
R"(            }
)"
R"(        }
)"
R"(    }
)"
R"(
)"
R"(    dstc[m] = sum;
)"
R"(}
)"
