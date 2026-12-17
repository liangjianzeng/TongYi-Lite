#pragma OPENCL EXTENSION cl_khr_fp16 : enable

// [tongyi 2026-12-17] iq3_s batched MoE gather — 全 GPU 卸载 R1：
// MiniCPM5-15B blk.2/3/4.ffn_down_exps（iq3_s，1.35GB/81 专家张量里的 3 张）此前
// batched 名单无行 → resolve no_route → CPU 去量化 + 每 token GPU↔CPU 同步泡
//（buft-probe 实证 08:51 加载窗唯二 CPU 族之一）。
// 骨架 = gemv_moe_iq3_xxs_batched.cl（S1③ 同日核，raw 直读哲学：[E][M][K/256×110B]
// 直读原始 GGUF 块，无平面无 repack；set_tensor 已加 2D 门让 3D 专家走 raw+generic
// extra，派发侧 raw0->data_device 即此）。
// 验收 = moe_probe4 NMSE≈0 vs CPU dequantize_row_iq3_s（E031 纪律：740/K90
// 各自实测，免检不存在）。
//
// 语义与 ggml-quants.c:2794 dequantize_row_iq3_s 位同：
//   block 110B = d(half 2B) + qs[64] + qh[8] + signs[32] + scales[4]。
//   32 值子块 ib（每 256 块 8 个）：nib = (ib&1)?scales[ib>>1]>>4:scales[ib>>1]&0xf；
//   db = d*(1+2*nib)（整数先算再乘 float，CPU 舍入序）。
//   8 值组 l：10bit grid 索引 i1=qs[8ib+2l]|((qh[ib]<<(8-2l))&256)、
//   i2=qs[8ib+2l+1]|((qh[ib]<<(7-2l))&256)（qh[ib] 的 (bit1,bit0)(bit3,bit2)
//   (bit5,bit4)(bit7,bit6) 依次供 (i2,i1) 高位——与 mul_mv_iq3_s_f32.cl 同式）；
//   signs = signs[4ib+l] 直接取码（无 popcount 派生，异于 iq3_xxs）：
//   bit j → g1 字节 j，bit j+4 → g2 字节 j。
//   db 逐元素折叠后再乘 y（与 CPU (db*grid)*sign 舍入序一致）。
//
// grid 表不走 __constant 热区索引（Adreno 误编前科：PTQ1_0 案；gemv_noshuffle
// 家族统一吃 image）→ 复用 backend 一次性导出的 iq3_s_grid_image
//（CL_R/CL_UNSIGNED_INT32 IMAGE1D_BUFFER 1024 条目，ggml-opencl.cpp:7122，
// 与 gemv_noshuffle_iq3_s_f32.cl:45 的 IQ3_S_GRID(i) 同源）。

#define IQ3S_ROW_BYTES 110  // sizeof(block_iq3_s) = 2 + QK_K/4 + QK_K/32 + QK_K/8 + QK_K/64 = 3.4375 bpw

__kernel void kernel_mul_mat_id_iq3_s_f32_batched(
        __global const uchar * src0,              // raw [E][M][K/256 * 110B] 专家权重
        ulong          src0_off,                  // 张量起点在 src0 内的字节偏移
        __read_only image1d_buffer_t grid_img,    // 1024×uint32 iq3s_grid（backend 常驻）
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
            + ((ulong)e * ne01 + m) * IQ3S_ROW_BYTES * (ne00 / 256);

    // 激活列：f4 像素 (K/4) 每列
    uint ybase = ((j % (uint)ne11) + t * (uint)ne11) * (uint)(ne00 / 4);

    float sum = 0.0f;

    for (int sb = 0; sb < ne00 / 256; ++sb) {
        __global const uchar * blk = row + (ulong)sb * IQ3S_ROW_BYTES;
        const float d = (float)vload_half(0, (__global const half *)blk);
        __global const uchar * qs = blk + 2;      // [64] 低 8bit grid 索引
        __global const uchar * qh = blk + 66;     // [8]  每子块 8 个高位
        __global const uchar * sg = blk + 74;     // [32] 符号码（每 8 值一字节）
        __global const uchar * sc = blk + 106;    // [4]  两子块共享一字节（低/高 nibble）
        for (int ib = 0; ib < 8; ++ib) {          // 8×32 值子块
            const uint nib = (ib & 1) ? ((uint)sc[ib >> 1] >> 4) : ((uint)sc[ib >> 1] & 0xfu);
            const float db = d * (float)(1 + 2 * (int)nib);
            const uint qhb = (uint)qh[ib];
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint i1 = (uint)qs[8 * ib + 2 * l + 0] | ((qhb << (8 - 2 * l)) & 256u);
                const uint i2 = (uint)qs[8 * ib + 2 * l + 1] | ((qhb << (7 - 2 * l)) & 256u);
                const uint g1 = read_imageui(grid_img, (int)i1).x;
                const uint g2 = read_imageui(grid_img, (int)i2).x;
                const uchar signs = sg[4 * ib + l];
                // 8 值组 = 2 个 f4 像素：元素 0..3←grid1 字节 0..3，4..7←grid2 字节 0..3
                const int ypix = (int)(ybase + (uint)(sb * 8 + ib) * 8 + 2 * l);
                const float4 yA = read_imagef(src1, ypix);
                const float4 yB = read_imagef(src1, ypix + 1);
                sum += (db * (float)( g1         & 0xFFu)) * (signs & 0x01u ? -1.f : 1.f) * yA.s0;
                sum += (db * (float)((g1 >>    8) & 0xFFu)) * (signs & 0x02u ? -1.f : 1.f) * yA.s1;
                sum += (db * (float)((g1 >>   16) & 0xFFu)) * (signs & 0x04u ? -1.f : 1.f) * yA.s2;
                sum += (db * (float)((g1 >>   24) & 0xFFu)) * (signs & 0x08u ? -1.f : 1.f) * yA.s3;
                sum += (db * (float)( g2         & 0xFFu)) * (signs & 0x10u ? -1.f : 1.f) * yB.s0;
                sum += (db * (float)((g2 >>    8) & 0xFFu)) * (signs & 0x20u ? -1.f : 1.f) * yB.s1;
                sum += (db * (float)((g2 >>   16) & 0xFFu)) * (signs & 0x40u ? -1.f : 1.f) * yB.s2;
                sum += (db * (float)((g2 >>   24) & 0xFFu)) * (signs & 0x80u ? -1.f : 1.f) * yB.s3;
            }
        }
    }

    dstc[m] = sum;
}
