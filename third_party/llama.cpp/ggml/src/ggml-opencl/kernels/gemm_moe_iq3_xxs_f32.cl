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
// [tongyi R9 2026-12-17] iq3_xxs MoE prefill GEMM — gemm_moe_q4_k_f32_ns 家族移植。
// 战役（台账 R8-TILED）：gemv 式核 tok512 dequant/FMA-bound（42% ALU 峰值，K 比例
// 实验定罪），token 维 tile 复用是唯一解；四轮原创 tiled 全灭于 Adreno 调度墙，本核
// 走 E031 已接纳的家族先例：TILE M64×N32(tokens)×K16 + __local half4 shared_b +
// half8 dot + float32 寄存器累加（qcom extra_vector_types；generic 后端 ext_vector 替身）。
// 权重侧：iq3_xxs 三平面 {qs, sas, d}（load 期 convert_block+inplace transpose，k-major，
// dense noshuffle 家族同款基建）+ backend 常驻 grid image（__constant 误编判例规避）。
// 平面契约（cvt.cl kernel_convert_block_iq3_xxs 为准）：
//   qs  : 1B/值，qs[row + (k/4)*ne01]（转置后）—— 一次 vload4 = 4 值
//   sas : 1 uint/32值子块，[31:28]=aux，[27:0]=4×7bit 符号码组（第 l 组 = >>7l &127，
//         组内 8 值 bit0..7 + parity<<7）——与 gemv batched 核 aux32 逐位同
//   d   : 1 half/256值块，d[row + (k/256)*ne01]
// 数学镜像 gemv batched：scale=d*(0.5+aux/2^28)*0.5；w=grid[byte]*sign*scale（half 舍入，
// 金标 NMSE 口径，族内 q4_K gemm 同）。
// 打包契约同 q4_K：src2=post_router（token 按专家聚簇，0xFFFFFFFF 尾填充），
// src2_emap=每 32-col tile 专家 id，total_tiles[0]=有效 tile 数。

#ifdef GGML_GENERIC_SUBGROUP_SHUFFLE
typedef float __attribute__((ext_vector_type(8))) float8;
#ifndef GGML_MESA_SPIRV
typedef float __attribute__((ext_vector_type(32))) float32;
#endif
#endif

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

// 半块（16 值）dequant：g0..g3=4×uint4（16 字节 grid 索引），sg=8bit 符号码
//（组选择+parity 已在上游完成）；lane 值 = grid[byte]*sign*scale。
#define IQ3_DEQ16(gl0, gl1, gl2, gl3, sg, scale, ra) \
    do { \
        ra.s0  = (half)((float)read_imageui(grid_img, (int)(gl0).s0).x * ((((sg) >> 0) & 1u) ? -scale : scale)); \
        ra.s1  = (half)((float)read_imageui(grid_img, (int)(gl0).s1).x * ((((sg) >> 1) & 1u) ? -scale : scale)); \
        ra.s2  = (half)((float)read_imageui(grid_img, (int)(gl0).s2).x * ((((sg) >> 2) & 1u) ? -scale : scale)); \
        ra.s3  = (half)((float)read_imageui(grid_img, (int)(gl0).s3).x * ((((sg) >> 3) & 1u) ? -scale : scale)); \
        ra.s4  = (half)((float)read_imageui(grid_img, (int)(gl1).s0).x * ((((sg) >> 4) & 1u) ? -scale : scale)); \
        ra.s5  = (half)((float)read_imageui(grid_img, (int)(gl1).s1).x * ((((sg) >> 5) & 1u) ? -scale : scale)); \
        ra.s6  = (half)((float)read_imageui(grid_img, (int)(gl1).s2).x * ((((sg) >> 6) & 1u) ? -scale : scale)); \
        ra.s7  = (half)((float)read_imageui(grid_img, (int)(gl1).s3).x * ((((sg) >> 7) & 1u) ? -scale : scale)); \
        ra.s8  = (half)((float)read_imageui(grid_img, (int)(gl2).s0).x * ((((sg) >> 0) & 1u) ? -scale : scale)); \
        ra.s9  = (half)((float)read_imageui(grid_img, (int)(gl2).s1).x * ((((sg) >> 1) & 1u) ? -scale : scale)); \
        ra.sa  = (half)((float)read_imageui(grid_img, (int)(gl2).s2).x * ((((sg) >> 2) & 1u) ? -scale : scale)); \
        ra.sb  = (half)((float)read_imageui(grid_img, (int)(gl2).s3).x * ((((sg) >> 3) & 1u) ? -scale : scale)); \
        ra.sc  = (half)((float)read_imageui(grid_img, (int)(gl3).s0).x * ((((sg) >> 4) & 1u) ? -scale : scale)); \
        ra.sd  = (half)((float)read_imageui(grid_img, (int)(gl3).s1).x * ((((sg) >> 5) & 1u) ? -scale : scale)); \
        ra.se  = (half)((float)read_imageui(grid_img, (int)(gl3).s2).x * ((((sg) >> 6) & 1u) ? -scale : scale)); \
        ra.sf  = (half)((float)read_imageui(grid_img, (int)(gl3).s3).x * ((((sg) >> 7) & 1u) ? -scale : scale)); \
    } while (0)

kernel void kernel_gemm_moe_iq3_xxs_f32(
        __global     const uchar *    src0_qs,
        __global     const uint  *    src0_sas,
        __global     const half  *    src0_d,
        __read_only  image1d_buffer_t grid_img,
        __read_only  image1d_buffer_t src1,
        __global     const uint  *    src2,
        __global     const ushort *   src2_emap,
        __write_only image1d_buffer_t dst,
        __global     int *            total_tiles,
        uint ne00,
        uint ne01,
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

    const uint row = block_id_m * TILESIZE_M;
    const uint col = block_id_n * TILESIZE_N;

    uint sub_block_id_m = get_local_id(0);          // 0..63：本 lane 的行内相位
    uint2 b_global_offset;
    b_global_offset.x = ((sub_block_id_m & 3) << 2) + (sub_block_id_m >> 2) * ne00;
    b_global_offset.y = b_global_offset.x + (16 * ne00);
    __local half4 * blm = (__local half4 *)&shared_b[(sub_block_id_m & 3) * 32
                                                     + (sub_block_id_m >> 2)];

    const uint row_idx = row + get_global_id(0);
    const uint row_clamped = min(row_idx, ne01 - 1u);   // M 非 64 倍数：读 clamp 行，值弃

    for (uint sub = 0; sub < ne00 / 32; ++sub) {
        const uint step = sub * 32;
        const uint sb   = sub >> 3;
        const uint jsb  = sub & 7;

        const half d_val = src0_d[row_clamped + sb * ne01];
        const uint sas   = src0_sas[row_clamped + sub * ne01];
        const float scale = (float)d_val * (0.5f + (float)(sas >> 28)) * 0.5f;
        const uint  sg   = (sas >> (7 * (jsb & 3))) & 127u;
        const uint  sgn  = sg | ((popcount(sg) & 1u) << 7);
        // 8bit 码组 → 前后两 16 值半块共享（组内 8 值循环符号位；bitidx&7 展开）

        const __global const uint * qsb = src0_qs + row_clamped + (step >> 2) * ne01;
        uint4 a0 = vload4(0, qsb + 0 * ne01);
        uint4 a1 = vload4(0, qsb + 1 * ne01);
        uint4 a2 = vload4(0, qsb + 2 * ne01);
        uint4 a3 = vload4(0, qsb + 3 * ne01);
        uint4 b0 = vload4(0, qsb + 4 * ne01);
        uint4 b1 = vload4(0, qsb + 5 * ne01);
        uint4 b2 = vload4(0, qsb + 6 * ne01);
        uint4 b3 = vload4(0, qsb + 7 * ne01);

        // ---- 前 16 值半块 ----
        half16 ra;
        IQ3_DEQ16(a0, a1, a2, a3, sgn, scale, ra);
        {
            float8 bx8_f32;
            bx8_f32.lo = read_imagef(src1, (col * ne00 + step + b_global_offset.x) / 4);
            bx8_f32.hi = read_imagef(src1, (col * ne00 + step + b_global_offset.y) / 4);
            half8 bx8_f16 = convert_half8(bx8_f32);
            blm[0]  = bx8_f16.lo;
            blm[16] = bx8_f16.hi;
        }
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        {
            half8 acc8;
            dotx8_reduce4(ra, shared_b, REGC_Q00, 0);
            if (!skip_g1) { dotx8_reduce4(ra, shared_b, REGC_Q01, 8); }
            if (!skip_g2) { dotx8_reduce4(ra, shared_b, REGC_Q10, 16); }
            if (!skip_g3) { dotx8_reduce4(ra, shared_b, REGC_Q11, 24); }
        }

        // ---- 后 16 值半块（同 sub 同 sg）----
        half16 rb;
        IQ3_DEQ16(b0, b1, b2, b3, sgn, scale, rb);
        {
            const uint step2 = step + TILESIZE_K;
            float8 bx8_f32;
            bx8_f32.lo = read_imagef(src1, (col * ne00 + step2 + b_global_offset.x) / 4);
            bx8_f32.hi = read_imagef(src1, (col * ne00 + step2 + b_global_offset.y) / 4);
            half8 bx8_f16 = convert_half8(bx8_f32);
            blm[0]  = bx8_f16.lo;
            blm[16] = bx8_f16.hi;
        }
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        {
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

    uint m_offset = row + get_local_id(0);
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
