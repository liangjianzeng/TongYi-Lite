#pragma OPENCL EXTENSION cl_khr_fp16 : enable

// [tongyi R8 2026-12-17 v5] gemv batched 核的 grid 维度对调版 —— prefill 战役第二击。
// 战役全程（台账 R7-KERNEL + 本段）：v1 local 协作 604ms、v3 wave-local 914ms、
// v4 寄存器复用 6857ms —— Adreno(E031) 编译器对 local-barrier / 大寄存器复用形态
// 全线毒杀（spill/scheduler 墙），tiled 家族暂毙入册。
// 复盘流量账找到真凶：gemv 版 (col,m) 每 block 读同一 y 列 8KB，M=512 个 m-block
// 各读各的 —— y 流 = 8192 col × 512 m × 8KB = 34GB，权重流才 3.3GB —— **y 是 10×
// 主流量**。grid dim0=col 最快 → 并发 block 同 col 的 m 被甩到不同调度窗，L2 接不住。
// v5 = 数学与 gemv_moe_iq3_xxs_batched.cl 完全同（逐式一致），仅 get_global_id 两维
// 对调：dim0=m（快维，lws0=4/8 让同 col 相邻 m 落同 wavefront → y 行 L1/L2 命中），
// dim1=col（perm 维，同专家段相邻 → 权重行 L2 复用）。
// 派发：GGML_OPENCL_MOE_TILED=1 且 n_tok>1 走本核；gws=(M, cols8对齐) lws=(8,4)。

#define IQ3XXS_ROW_BYTES 98

inline uint iq3_xxs_v5_bsigns(uint code) {
    return code | ((popcount(code) & 1u) << 7);
}

__kernel void kernel_mul_mat_id_iq3_xxs_f32_tiled(
        __global const uchar * src0,
        ulong          src0_off,
        __read_only image1d_buffer_t grid_img,
        __read_only image1d_buffer_t src1,
        __global const int * ids,
        int ids_elem_off,
        __global float * dst,
        ulong offsetd,
        int ne00,
        int ne01,
        int n_used,
        int n_tok,
        int ne11,
        int n_expert,
        int ids_row,
        ulong dst_nb1,
        ulong dst_nb2,
        global const int * restrict perm)   // never NULL（dispatcher 契约）
{
    // ★ 唯一差异：两维对调（对照 gemv batched 核）
    const uint m    = get_global_id(0);            // 快维：同 col 的相邻 m 并发 → y 复用
    const uint colp = get_global_id(1);            // 慢维：perm 同专家段
    if (colp >= (uint)(n_used * n_tok) || m >= (uint)ne01) {
        return;
    }
    const uint col = (uint)perm[colp];
    const uint t = col / (uint)n_used;
    const uint j = col - t * (uint)n_used;

    int e = ids[ids_elem_off + (int)t * ids_row + (int)j];
    bool valid = (e >= 0) && (e < n_expert);

    __global float * dstc = (__global float *)((__global char *)dst + offsetd
                            + (ulong)j * dst_nb1 + (ulong)t * dst_nb2);

    if (!valid) {
        dstc[m] = 0.0f;
        return;
    }

    __global const uchar * row = src0 + src0_off
            + ((ulong)e * ne01 + m) * IQ3XXS_ROW_BYTES * (ne00 / 256);
    const uint ybase = ((j % (uint)ne11) + t * (uint)ne11) * (uint)(ne00 / 4);

    float sum = 0.0f;

    for (int sb = 0; sb < ne00 / 256; ++sb) {
        __global const uchar * blk = row + (ulong)sb * IQ3XXS_ROW_BYTES;
        const float d = (float)vload_half(0, (__global const half *)blk);
        __global const uchar * gb = blk + 2;
        __global const ushort * sw = (__global const ushort *)(blk + 2 + 64);
        for (int ib = 0; ib < 8; ++ib) {
            const uint aux32 = (uint)sw[2 * ib] | ((uint)sw[2 * ib + 1] << 16);
            const float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint signs = iq3_xxs_v5_bsigns((aux32 >> (7 * l)) & 127u);
                const uint g1 = read_imageui(grid_img, (int)gb[8 * ib + 2 * l + 0]).x;
                const uint g2 = read_imageui(grid_img, (int)gb[8 * ib + 2 * l + 1]).x;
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
