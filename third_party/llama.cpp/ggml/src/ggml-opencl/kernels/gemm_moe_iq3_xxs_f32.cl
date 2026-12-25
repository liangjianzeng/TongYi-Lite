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
// [tongyi R9 2026-12-18 v3 RAW-DIRECT] iq3_xxs MoE prefill GEMM —— raw 直读版。
// v2（平面版）判死：{qs,sas,d} 平面 = 权重全量副本（98B/blk≈raw 本身），整模 68
// 专家张量 ≈ +6.4GB → K90 app OOM 崩（probe 少张量测不出 = 金标盲区，台账
// R9-RAW-DIRECT）。q4_K gemm 家族本就直读 raw（块行主序），gemv batched 核同款
// 寻址——平面是从 dense 家族错搬的伪前提。零额外内存，4.2× 提速保留。
// 块布局（gemv_moe_iq3_xxs_batched.cl 真身同款）：98B = d(half) + qs[64]（4bit
// grid 索引 —— 1 字节查 256 表返 uint = 4 值幅度）+ aux/signs[32]（uint/32值子块
// = [31:28]aux + 4×7bit 码组，8 值/组 parity<<7）。块行主序 row-stride 读，lane
// 各占一行（b 的 32-token tile 复用摊薄权重流量 = gemm 的存在意义）。
// 骨架 = gemm_moe_q4_k_f32_ns 家族：TILE M64×N32tok×K16 + __local half4 shared_b
// + dotx8_reduce4 + float32 reg_c 四象限（qcom extra_vector_types）+ total_tiles
// guard + ragged skip + out_idx scatter 写回。数学镜像 gemv 核：db 折叠 ×(±1)。
// 打包契约：src2=post_router（host 侧 kernel_moe_i3x_tilebase/scatter 产），
// src2_emap[tile]=专家，洞列 = host dst ZERO-FILL 语义。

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

inline uint iq3_moe_bsigns(uint code) {
    return code | ((popcount(code) & 1u) << 7);
}

// 半块 16 值 = 2 个 8 值组（码组 l0, l0+1）。qb0..qb3 = 4 个 grid 字节（每字节
// 查 256 表出 4 值幅度 8bit）；sgnA/sgnB = 两组展开符号码。值 = (db*grid)*(±1)
// （gemv 核舍入序：db 先乘 grid 再乘 sign）。
#define IQ3_DEQ16H(qb0, qb1, qb2, qb3, sgnA, sgnB, db, ra) \
    do { \
        const uint gA = read_imageui(grid_img, (int)(qb0)).x; \
        const uint gB = read_imageui(grid_img, (int)(qb1)).x; \
        const uint gC = read_imageui(grid_img, (int)(qb2)).x; \
        const uint gD = read_imageui(grid_img, (int)(qb3)).x; \
        ra.s0  = (half)((db * (float)( gA        & 0xFFu)) * (((sgnA) & 0x01u) ? -1.f : 1.f)); \
        ra.s1  = (half)((db * (float)((gA >>   8) & 0xFFu)) * (((sgnA) & 0x02u) ? -1.f : 1.f)); \
        ra.s2  = (half)((db * (float)((gA >>  16) & 0xFFu)) * (((sgnA) & 0x04u) ? -1.f : 1.f)); \
        ra.s3  = (half)((db * (float)((gA >>  24) & 0xFFu)) * (((sgnA) & 0x08u) ? -1.f : 1.f)); \
        ra.s4  = (half)((db * (float)( gB        & 0xFFu)) * (((sgnA) & 0x10u) ? -1.f : 1.f)); \
        ra.s5  = (half)((db * (float)((gB >>   8) & 0xFFu)) * (((sgnA) & 0x20u) ? -1.f : 1.f)); \
        ra.s6  = (half)((db * (float)((gB >>  16) & 0xFFu)) * (((sgnA) & 0x40u) ? -1.f : 1.f)); \
        ra.s7  = (half)((db * (float)((gB >>  24) & 0xFFu)) * (((sgnA) & 0x80u) ? -1.f : 1.f)); \
        ra.s8  = (half)((db * (float)( gC        & 0xFFu)) * (((sgnB) & 0x01u) ? -1.f : 1.f)); \
        ra.s9  = (half)((db * (float)((gC >>   8) & 0xFFu)) * (((sgnB) & 0x02u) ? -1.f : 1.f)); \
        ra.sa  = (half)((db * (float)((gC >>  16) & 0xFFu)) * (((sgnB) & 0x04u) ? -1.f : 1.f)); \
        ra.sb  = (half)((db * (float)((gC >>  24) & 0xFFu)) * (((sgnB) & 0x08u) ? -1.f : 1.f)); \
        ra.sc  = (half)((db * (float)( gD        & 0xFFu)) * (((sgnB) & 0x10u) ? -1.f : 1.f)); \
        ra.sd  = (half)((db * (float)((gD >>   8) & 0xFFu)) * (((sgnB) & 0x20u) ? -1.f : 1.f)); \
        ra.se  = (half)((db * (float)((gD >>  16) & 0xFFu)) * (((sgnB) & 0x40u) ? -1.f : 1.f)); \
        ra.sf  = (half)((db * (float)((gD >>  24) & 0xFFu)) * (((sgnB) & 0x80u) ? -1.f : 1.f)); \
    } while (0)

kernel void kernel_gemm_moe_iq3_xxs_f32(
        __global     const uchar *    src0,        // raw [E][M][ne00/256*98B]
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

    // raw 行基址（块行主序；eid 漏乘 = v1 初版错值根因，勿再犯）
    const uint   eid       = src2_emap[block_id_n];
    const ulong  row_bytes = (ne00 / 256) * 98;
    const __global const uchar * wrow =
        src0 + ((ulong)eid * ne01 + row_clamped) * row_bytes;

    for (uint sub = 0; sub < ne00 / 32; ++sub) {
        const uint sb = sub >> 3;
        const __global const uchar * blk = wrow + (ulong)sb * 98;
        const float d = (float)vload_half(0, (__global const half *)blk);
        const __global const uchar * gb = blk + 2;
        const __global const ushort * sw = (__global const ushort *)(blk + 2 + 64);
        const uint ib = sub & 7;
        const uint aux32 = (uint)sw[2 * ib] | ((uint)sw[2 * ib + 1] << 16);
        const float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;

        const uint qb = ib << 3;   // 块内 grid 字节基（8B/32值）
        const uchar q0 = gb[qb + 0], q1 = gb[qb + 1], q2 = gb[qb + 2], q3 = gb[qb + 3];
        const uchar q4 = gb[qb + 4], q5 = gb[qb + 5], q6 = gb[qb + 6], q7 = gb[qb + 7];
        const uint sA = iq3_moe_bsigns((aux32 >> (7 * 0)) & 127u);
        const uint sB = iq3_moe_bsigns((aux32 >> (7 * 1)) & 127u);
        const uint sC = iq3_moe_bsigns((aux32 >> (7 * 2)) & 127u);
        const uint sD = iq3_moe_bsigns((aux32 >> (7 * 3)) & 127u);

        // ---- 前 16 值（8 值组 0,1 = 码组 sA,sB）----
        half16 ra;
        IQ3_DEQ16H(q0, q1, q2, q3, sA, sB, db, ra);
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
            half8 acc8;
            dotx8_reduce4(ra, shared_b, REGC_Q00, 0);
            if (!skip_g1) { dotx8_reduce4(ra, shared_b, REGC_Q01, 8); }
            if (!skip_g2) { dotx8_reduce4(ra, shared_b, REGC_Q10, 16); }
            if (!skip_g3) { dotx8_reduce4(ra, shared_b, REGC_Q11, 24); }
        }

        // ---- 后 16 值（8 值组 2,3 = 码组 sC,sD）----
        half16 rb;
        IQ3_DEQ16H(q4, q5, q6, q7, sC, sD, db, rb);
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

// ============================================================================
// [tongyi P4 2026-12-24] ragfix 变体核 —— 线B P4 A/B 定罪工具（台账 L164 GO 分支，
// 立项_线B_expert-gather内核线 §2）。与基核唯一差异三处，数学逐位等价，dst 预期
// bit-identical（P4d 对拍判据）：
//   ① n_active 精确化靠 host：派发 skip_gran=1（基核恒 skip=8 圆整到 8 倍数）→
//      n_active = n_valid。洞恒在 tile 尾（moe_i3x_pack.cl :8 契约：桶起点 32 对齐、
//      atomic 追加、填充恒尾），每 tile 必 ≥1 实列（cnt=0 专家不占 tile）→ n_active
//      ∈ 1..32，无全洞 tile。
//   ② n_active==1 → 单列路径：只算 col0 的 4 个 dot（基核 Q00 恒算 8 列 ×4 相位
//      = 32 dot/半块）。n1 解码 16 tile 各 G_e=1 → 基核 8× FMA 浪费全中；ragfix
//      单列 4 dot。累加链与 dotx8_reduce4 的 s0 链逐项同（half 累加序/convert/
//      float8 加零 lane）→ col0 逐位等；reg_c 其余 lane 不参与写回（见③）。
//   ③ WR 写回守卫 if (q < n_active)：洞列写回裁掉。基核洞写 col0 行（out_idx 洞
//      映射）再被 :259 真值覆写，终态等价；ragfix 直接不写。q=0 真值仍在
//      barrier 后最后写（结构不动）。
// n_active 2..7：Q00 仍恒算 8 列（单列路径只救 ==1；2..7 只省洞写回）= v2 候选。
// b 装载（协作 half4 fill）与 dequant 不动（已是 per-(expert,m) 行最优）。
// 派发：GGML_OPENCL_MOE_GEMM_RAGFIX=1（默认 0 = 基核 = 生产不变）。一 build 双核
// （同一 program 内 clCreateKernel 两次），运行时切换。
kernel void kernel_gemm_moe_iq3_xxs_f32_ragfix(
        __global     const uchar *    src0,        // raw [E][M][ne00/256*98B]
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

    // raw 行基址（块行主序；eid 漏乘 = v1 初版错值根因，勿再犯）
    const uint   eid       = src2_emap[block_id_n];
    const ulong  row_bytes = (ne00 / 256) * 98;
    const __global const uchar * wrow =
        src0 + ((ulong)eid * ne01 + row_clamped) * row_bytes;

    for (uint sub = 0; sub < ne00 / 32; ++sub) {
        const uint sb = sub >> 3;
        const __global const uchar * blk = wrow + (ulong)sb * 98;
        const float d = (float)vload_half(0, (__global const half *)blk);
        const __global const uchar * gb = blk + 2;
        const __global const ushort * sw = (__global const ushort *)(blk + 2 + 64);
        const uint ib = sub & 7;
        const uint aux32 = (uint)sw[2 * ib] | ((uint)sw[2 * ib + 1] << 16);
        const float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;

        const uint qb = ib << 3;   // 块内 grid 字节基（8B/32值）
        const uchar q0 = gb[qb + 0], q1 = gb[qb + 1], q2 = gb[qb + 2], q3 = gb[qb + 3];
        const uchar q4 = gb[qb + 4], q5 = gb[qb + 5], q6 = gb[qb + 6], q7 = gb[qb + 7];
        const uint sA = iq3_moe_bsigns((aux32 >> (7 * 0)) & 127u);
        const uint sB = iq3_moe_bsigns((aux32 >> (7 * 1)) & 127u);
        const uint sC = iq3_moe_bsigns((aux32 >> (7 * 2)) & 127u);
        const uint sD = iq3_moe_bsigns((aux32 >> (7 * 3)) & 127u);

        // ---- 前 16 值（8 值组 0,1 = 码组 sA,sB）----
        half16 ra;
        IQ3_DEQ16H(q0, q1, q2, q3, sA, sB, db, ra);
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
            half8 acc8;
            if (n_active == 1u) {
                // [P4 ragfix] 单列路径：仅 col0，4 dot。与 dotx8_reduce4 s0 链
                // 逐项同序（= 赋值 + 3 次 +=，同相位序）→ col0 逐位等基核。
                // float8 零 lane 加：reg_c 初值 (float32)(0)=+0，+0+dot 链不
                // 受零 lane 影响（IEEE round-nearest：x+0=x；-0 边不现于 s0 链，
                // 因 c_reg 自 +0 起累加）；s1..s7 lane 不参与写回（WR 守卫）。
                half acc1 = dot(ra.s0123, shared_b[0]);
                acc1 += dot(ra.s4567, shared_b[32]);
                acc1 += dot(ra.s89ab, shared_b[64]);
                acc1 += dot(ra.scdef, shared_b[96]);
                float8 accf8 = (float8)(0);
                accf8.s0 = convert_float(acc1);
                REGC_Q00 += accf8;
            } else {
                dotx8_reduce4(ra, shared_b, REGC_Q00, 0);
                if (!skip_g1) { dotx8_reduce4(ra, shared_b, REGC_Q01, 8); }
                if (!skip_g2) { dotx8_reduce4(ra, shared_b, REGC_Q10, 16); }
                if (!skip_g3) { dotx8_reduce4(ra, shared_b, REGC_Q11, 24); }
            }
        }

        // ---- 后 16 值（8 值组 2,3 = 码组 sC,sD）----
        half16 rb;
        IQ3_DEQ16H(q4, q5, q6, q7, sC, sD, db, rb);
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
            half8 acc8;
            if (n_active == 1u) {
                half acc1 = dot(rb.s0123, shared_b[0]);
                acc1 += dot(rb.s4567, shared_b[32]);
                acc1 += dot(rb.s89ab, shared_b[64]);
                acc1 += dot(rb.scdef, shared_b[96]);
                float8 accf8 = (float8)(0);
                accf8.s0 = convert_float(acc1);
                REGC_Q00 += accf8;
            } else {
                dotx8_reduce4(rb, shared_b, REGC_Q00, 0);
                if (!skip_g1) { dotx8_reduce4(rb, shared_b, REGC_Q01, 8); }
                if (!skip_g2) { dotx8_reduce4(rb, shared_b, REGC_Q10, 16); }
                if (!skip_g3) { dotx8_reduce4(rb, shared_b, REGC_Q11, 24); }
            }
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
    // [P4 ragfix] 写回守卫：q < n_active 才写（洞列裁掉；基核洞写 col0 行再被
    // 真值覆写，终态等价——moe_i3x_pack.cl :8 洞恒尾契约保证 q<n_active 即实列）。
    #define WR(lane, q) if ((q) < n_active) { write_imagef(dst, out_idx[q] + m_offset, (float4)((lane), 0.0f, 0.0f, 0.0f)); }
    WR(REGC_LO.s1, 1)  WR(REGC_LO.s2, 2)  WR(REGC_LO.s3, 3)  WR(REGC_LO.s4, 4)
    WR(REGC_LO.s5, 5)  WR(REGC_LO.s6, 6)  WR(REGC_LO.s7, 7)  WR(REGC_LO.s8, 8)
    WR(REGC_LO.s9, 9)  WR(REGC_LO.sa, 10) WR(REGC_LO.sb, 11) WR(REGC_LO.sc, 12)
    WR(REGC_LO.sd, 13) WR(REGC_LO.se, 14) WR(REGC_LO.sf, 15)
    WR(REGC_HI.s0, 16) WR(REGC_HI.s1, 17) WR(REGC_HI.s2, 18) WR(REGC_HI.s3, 19)
    WR(REGC_HI.s4, 20) WR(REGC_HI.s5, 21) WR(REGC_HI.s6, 22) WR(REGC_HI.s7, 23)
    WR(REGC_HI.s8, 24) WR(REGC_HI.s9, 25) WR(REGC_HI.sa, 26) WR(REGC_HI.sb, 27)
    WR(REGC_HI.sc, 28) WR(REGC_HI.sd, 29) WR(REGC_HI.se, 30) WR(REGC_HI.sf, 31)
    barrier(CLK_GLOBAL_MEM_FENCE);
    if (n_active > 0u) {
        write_imagef(dst, out_idx[0] + m_offset, (float4)((REGC_LO.s0), 0.0f, 0.0f, 0.0f));
    }
    #undef WR
}
