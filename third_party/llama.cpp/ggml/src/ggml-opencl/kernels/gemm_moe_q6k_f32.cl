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
// [tongyi R10 2026-12-18] iq2_xs device tables, verbatim from
// ggml-webgpu/wgsl-shaders/common_decls.tmpl (authoritative dump of GGML_TABLE
// gemm_moe_q6k_f32.cl — [tongyi R11 2026-12-18] q6_K MoE prefill gemm（token-tile，
// raw 直读，8 专家家族收尾件）。骨架同族（iq3_xxs/iq2_xs 版逐行同构，判例继承），
// 仅 dequant 层为 q6_K 三乘语义（见下 q6k_deq16 注释）。

// [tongyi R11 2026-12-18] q6_K token-tile gemm——8 专家家族最后一块（down×1+up×1，
// 2.4% 权重，OpenCL 此前 no_route 判例同 iq2_xs：路由表无行 = CPU 静默回落，
// buft-probe 盲区）。骨架与 gemm_moe_iq2_xs_f32.cl 逐行同构（dotx8/REGC/TILE
// M64×N32tok×K16/emap/ragged skip/WR），差异仅 dequant 层：
//   block_q6_K 210B/256 值 = ql[128] + qh[64] + scales[16](int8) + d(half@208)。
//   d@208 + 210i 恒偶偏移（210=2·105）→ vload_half 合法（对照 iq2_xs 74B 奇数
//   stride 字节组装雷——同族两形态，判例注释各留各家）。
//   值 = d * sc(int8) * (q6-32)，q6 = ql 半字节 | qh 双比特<<4（CPU
//   dequantize_row_q6_K:2004 位同）：32 值系 series∈{q1..q4}：ql idx=n*64+
//   (series&1)*32+l，qh idx=n*32+l，bit 对 >>（series*2），hi 4bit 用于 q3/q4；
//   sc idx = n*8 + series*2 + l/16。16 连续 y 值 = 同 series 同 scale 块
//   （dot half16 直接喂）。
inline half16 q6k_deq16(const __global const uchar * blk, const uint k16, const float d) {
    const uint n      = k16 >> 3;                 // 128 值半块（n 循环 0/1）
    const uint series = (k16 >> 1) & 3u;           // 32 值系（q1..q4）
    const uint is     = k16 & 1u;                  // 16 值 scale 块
    const char sc   = (char)blk[192 + n * 8 + series * 2 + is];
    const __global const uchar * ql = blk + n * 64 + (series & 1u) * 32 + is * 16;
    const __global const uchar * qh = blk + 128 + n * 32 + is * 16;
    const uint sh4    = (series >> 1u) ? 4u : 0u;  // q3/q4 取高 4bit（CPU :2004 q3=ql[l]>>4 同——初版 (series&1) 方向反 = gemm1.0/gemv0.06 案定罪）
    const uint shh    = series * 2u;               // qh 双比特位置
    const float dsc   = d * (float)sc;
    // OpenCL 编号组件单字符规则：r.s10 = s1+s0 拼接（duplicate components 被
    // E031.47 拒 = half16 直写双位号不可行，拆 lo/hi half8 各 0..7，族法同 iq2_xs 核）
    half8 rl, rh;
    #define Q6K_V8(v,i,idx) { const uint q6 = ((ql[idx] >> sh4) & 0xFu) | (((qh[idx] >> shh) & 3u) << 4); \
        v.s##i = (half)(dsc * (float)((int)q6 - 32)); }
    Q6K_V8(rl,0,0) Q6K_V8(rl,1,1) Q6K_V8(rl,2,2) Q6K_V8(rl,3,3)
    Q6K_V8(rl,4,4) Q6K_V8(rl,5,5) Q6K_V8(rl,6,6) Q6K_V8(rl,7,7)
    Q6K_V8(rh,0,8) Q6K_V8(rh,1,9) Q6K_V8(rh,2,10) Q6K_V8(rh,3,11)
    Q6K_V8(rh,4,12) Q6K_V8(rh,5,13) Q6K_V8(rh,6,14) Q6K_V8(rh,7,15)
    #undef Q6K_V8
    half16 r; r.lo = rl; r.hi = rh;
    return r;
}

kernel void kernel_gemm_moe_q6k_f32(
        __global     const uchar *    src0,        // raw [E][M][ne00/256*210B]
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

    // raw 行基址（块行主序；eid 漏乘判例守护）
    const uint   eid       = src2_emap[block_id_n];
    const ulong  row_bytes = (ne00 / 256) * 210;
    const __global const uchar * wrow =
        src0 + ((ulong)eid * ne01 + row_clamped) * row_bytes;

    for (uint sub = 0; sub < ne00 / 32; ++sub) {
        const uint sb = sub >> 3;
        const __global const uchar * blk = wrow + (ulong)sb * 210;
        const float d = convert_float(as_half((ushort)((uint)blk[208] | ((uint)blk[209] << 8))));  // gemv 真机验证形（vload_half 版 got 全 0 = got-all-zero 案换形二分）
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
            half16 ra = q6k_deq16(blk, (sub & 7u) * 2u, d);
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
            half16 rb = q6k_deq16(blk, (sub & 7u) * 2u + 1u, d);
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
