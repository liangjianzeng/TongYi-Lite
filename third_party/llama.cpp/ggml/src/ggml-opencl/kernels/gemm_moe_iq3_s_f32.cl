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

inline half8 i3s_deq8(__read_only image1d_buffer_t grid_img, const uint i1, const uint i2,
                      const uchar signs, const float db) {
    const uint g1 = read_imageui(grid_img, (int)i1).x;
    const uint g2 = read_imageui(grid_img, (int)i2).x;
    half8 r;
    r.s0 = (half)((db * (float)( g1        & 0xFFu)) * (((signs) & 0x01u) ? -1.f : 1.f)); \
    r.s1 = (half)((db * (float)((g1 >>   8) & 0xFFu)) * (((signs) & 0x02u) ? -1.f : 1.f));
    r.s2 = (half)((db * (float)((g1 >>  16) & 0xFFu)) * (((signs) & 0x04u) ? -1.f : 1.f));
    r.s3 = (half)((db * (float)((g1 >>  24) & 0xFFu)) * (((signs) & 0x08u) ? -1.f : 1.f));
    r.s4 = (half)((db * (float)( g2        & 0xFFu)) * (((signs) & 0x10u) ? -1.f : 1.f));
    r.s5 = (half)((db * (float)((g2 >>   8) & 0xFFu)) * (((signs) & 0x20u) ? -1.f : 1.f));
    r.s6 = (half)((db * (float)((g2 >>  16) & 0xFFu)) * (((signs) & 0x40u) ? -1.f : 1.f));
    r.s7 = (half)((db * (float)((g2 >>  24) & 0xFFu)) * (((signs) & 0x80u) ? -1.f : 1.f));
    return r;
}

kernel void kernel_gemm_moe_iq3_s_f32(
        __global     const uchar *    src0,        // raw [E][M][ne00/256*110B]
        __read_only  image1d_buffer_t src1,
        __read_only  image1d_buffer_t grid_img,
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
        const uint i1a = (uint)qs[0] | ((qhb << 8) & 256u);
        const uint i1b = (uint)qs[1] | ((qhb << 7) & 256u);
        const uint i1c = (uint)qs[2] | ((qhb << 6) & 256u);
        const uint i1d = (uint)qs[3] | ((qhb << 5) & 256u);
        const uint i2a = (uint)qs[4] | ((qhb << 4) & 256u);
        const uint i2b = (uint)qs[5] | ((qhb << 3) & 256u);
        const uint i2c = (uint)qs[6] | ((qhb << 2) & 256u);
        const uint i2d = (uint)qs[7] | ((qhb << 1) & 256u);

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
            ra.lo = i3s_deq8(grid_img, i1a, i1b, sg[0], db);
            ra.hi = i3s_deq8(grid_img, i1c, i1d, sg[1], db);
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
            rb.lo = i3s_deq8(grid_img, i2a, i2b, sg[2], db);
            rb.hi = i3s_deq8(grid_img, i2c, i2d, sg[3], db);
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


