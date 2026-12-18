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
// iq2xs_grid[512][8] int8 + ksigns_iq2xs[128] uint8). grid2[c*2+{0,1}] = 8 magnitudes.
static const uint IQ2X_GRID2[1024] = {
0x08080808, 0x08080808, 0x0808082B, 0x08080808, 0x08081919, 0x08080808, 0x08082B08, 0x08080808,
0x08082B2B, 0x08080808, 0x08190819, 0x08080808, 0x08191908, 0x08080808, 0x0819192B, 0x08080808,
0x08192B19, 0x08080808, 0x082B0808, 0x08080808, 0x082B082B, 0x08080808, 0x082B1919, 0x08080808,
0x082B2B08, 0x08080808, 0x19080819, 0x08080808, 0x19081908, 0x08080808, 0x1908192B, 0x08080808,
0x19082B19, 0x08080808, 0x19190808, 0x08080808, 0x1919082B, 0x08080808, 0x19191919, 0x08080808,
0x19192B08, 0x08080808, 0x192B0819, 0x08080808, 0x192B1908, 0x08080808, 0x2B080808, 0x08080808,
0x2B08082B, 0x08080808, 0x2B081919, 0x08080808, 0x2B082B08, 0x08080808, 0x2B190819, 0x08080808,
0x2B191908, 0x08080808, 0x2B192B19, 0x08080808, 0x2B2B0808, 0x08080808, 0x08080819, 0x08080819,
0x08081908, 0x08080819, 0x0808192B, 0x08080819, 0x08082B19, 0x08080819, 0x08190808, 0x08080819,
0x0819082B, 0x08080819, 0x08191919, 0x08080819, 0x08192B08, 0x08080819, 0x08192B2B, 0x08080819,
0x082B0819, 0x08080819, 0x082B1908, 0x08080819, 0x19080808, 0x08080819, 0x1908082B, 0x08080819,
0x19081919, 0x08080819, 0x19082B08, 0x08080819, 0x19190819, 0x08080819, 0x19191908, 0x08080819,
0x192B0808, 0x08080819, 0x192B2B08, 0x08080819, 0x2B080819, 0x08080819, 0x2B081908, 0x08080819,
0x2B190808, 0x08080819, 0x08080808, 0x0808082B, 0x0808082B, 0x0808082B, 0x08081919, 0x0808082B,
0x08082B08, 0x0808082B, 0x08190819, 0x0808082B, 0x08191908, 0x0808082B, 0x082B0808, 0x0808082B,
0x19080819, 0x0808082B, 0x19081908, 0x0808082B, 0x19190808, 0x0808082B, 0x19191919, 0x0808082B,
0x2B080808, 0x0808082B, 0x2B082B2B, 0x0808082B, 0x08080819, 0x08081908, 0x08081908, 0x08081908,
0x0808192B, 0x08081908, 0x08082B19, 0x08081908, 0x08190808, 0x08081908, 0x0819082B, 0x08081908,
0x08191919, 0x08081908, 0x08192B08, 0x08081908, 0x082B0819, 0x08081908, 0x082B1908, 0x08081908,
0x19080808, 0x08081908, 0x1908082B, 0x08081908, 0x19081919, 0x08081908, 0x19082B08, 0x08081908,
0x19190819, 0x08081908, 0x19191908, 0x08081908, 0x1919192B, 0x08081908, 0x192B0808, 0x08081908,
0x2B080819, 0x08081908, 0x2B081908, 0x08081908, 0x2B190808, 0x08081908, 0x08080808, 0x08081919,
0x0808082B, 0x08081919, 0x08081919, 0x08081919, 0x08082B08, 0x08081919, 0x08190819, 0x08081919,
0x08191908, 0x08081919, 0x082B0808, 0x08081919, 0x19080819, 0x08081919, 0x19081908, 0x08081919,
0x19190808, 0x08081919, 0x192B0819, 0x08081919, 0x2B080808, 0x08081919, 0x08080819, 0x0808192B,
0x08081908, 0x0808192B, 0x08190808, 0x0808192B, 0x082B192B, 0x0808192B, 0x19080808, 0x0808192B,
0x1908082B, 0x0808192B, 0x2B081908, 0x0808192B, 0x08080808, 0x08082B08, 0x0808082B, 0x08082B08,
0x08081919, 0x08082B08, 0x08082B08, 0x08082B08, 0x08082B2B, 0x08082B08, 0x08190819, 0x08082B08,
0x08191908, 0x08082B08, 0x082B0808, 0x08082B08, 0x082B1919, 0x08082B08, 0x19080819, 0x08082B08,
0x19081908, 0x08082B08, 0x19190808, 0x08082B08, 0x19192B08, 0x08082B08, 0x2B080808, 0x08082B08,
0x2B2B0808, 0x08082B08, 0x2B2B2B2B, 0x08082B08, 0x08080819, 0x08082B19, 0x08081908, 0x08082B19,
0x08190808, 0x08082B19, 0x19080808, 0x08082B19, 0x2B080819, 0x08082B19, 0x2B082B19, 0x08082B19,
0x08080808, 0x08082B2B, 0x082B0808, 0x08082B2B, 0x082B2B08, 0x08082B2B, 0x2B19192B, 0x08082B2B,
0x2B2B0808, 0x08082B2B, 0x08080819, 0x08190808, 0x08081908, 0x08190808, 0x0808192B, 0x08190808,
0x08082B19, 0x08190808, 0x08190808, 0x08190808, 0x0819082B, 0x08190808, 0x08191919, 0x08190808,
0x08192B08, 0x08190808, 0x082B0819, 0x08190808, 0x082B1908, 0x08190808, 0x19080808, 0x08190808,
0x1908082B, 0x08190808, 0x19081919, 0x08190808, 0x19082B08, 0x08190808, 0x19190819, 0x08190808,
0x19191908, 0x08190808, 0x192B0808, 0x08190808, 0x192B2B2B, 0x08190808, 0x2B080819, 0x08190808,
0x2B081908, 0x08190808, 0x2B190808, 0x08190808, 0x08080808, 0x08190819, 0x0808082B, 0x08190819,
0x08081919, 0x08190819, 0x08082B08, 0x08190819, 0x08190819, 0x08190819, 0x08191908, 0x08190819,
0x082B0808, 0x08190819, 0x19080819, 0x08190819, 0x19081908, 0x08190819, 0x19190808, 0x08190819,
0x2B080808, 0x08190819, 0x2B191908, 0x08190819, 0x2B19192B, 0x08190819, 0x08080819, 0x0819082B,
0x08081908, 0x0819082B, 0x0808192B, 0x0819082B, 0x08190808, 0x0819082B, 0x19080808, 0x0819082B,
0x192B0808, 0x0819082B, 0x08080808, 0x08191908, 0x0808082B, 0x08191908, 0x08081919, 0x08191908,
0x08082B08, 0x08191908, 0x08190819, 0x08191908, 0x08191908, 0x08191908, 0x082B0808, 0x08191908,
0x19080819, 0x08191908, 0x19081908, 0x08191908, 0x19082B19, 0x08191908, 0x19190808, 0x08191908,
0x192B1908, 0x08191908, 0x2B080808, 0x08191908, 0x08080819, 0x08191919, 0x08081908, 0x08191919,
0x08190808, 0x08191919, 0x19080808, 0x08191919, 0x08080808, 0x0819192B, 0x08191908, 0x0819192B,
0x19082B19, 0x0819192B, 0x08080819, 0x08192B08, 0x08081908, 0x08192B08, 0x08190808, 0x08192B08,
0x0819082B, 0x08192B08, 0x19080808, 0x08192B08, 0x19191908, 0x08192B08, 0x2B08192B, 0x08192B08,
0x08080808, 0x08192B19, 0x08081919, 0x08192B19, 0x192B192B, 0x08192B19, 0x19190819, 0x08192B2B,
0x2B2B2B19, 0x08192B2B, 0x08080808, 0x082B0808, 0x0808082B, 0x082B0808, 0x08081919, 0x082B0808,
0x08082B08, 0x082B0808, 0x08082B2B, 0x082B0808, 0x08190819, 0x082B0808, 0x08191908, 0x082B0808,
0x082B0808, 0x082B0808, 0x19080819, 0x082B0808, 0x19081908, 0x082B0808, 0x19190808, 0x082B0808,
0x2B080808, 0x082B0808, 0x2B2B0808, 0x082B0808, 0x08080819, 0x082B0819, 0x08081908, 0x082B0819,
0x08190808, 0x082B0819, 0x19080808, 0x082B0819, 0x19082B08, 0x082B0819, 0x192B1919, 0x082B0819,
0x08080808, 0x082B082B, 0x082B082B, 0x082B082B, 0x2B080808, 0x082B082B, 0x2B2B2B08, 0x082B082B,
0x08080819, 0x082B1908, 0x08081908, 0x082B1908, 0x08190808, 0x082B1908, 0x082B2B19, 0x082B1908,
0x19080808, 0x082B1908, 0x08080808, 0x082B1919, 0x19080819, 0x082B1919, 0x1919082B, 0x082B1919,
0x2B192B19, 0x082B1919, 0x08080819, 0x082B192B, 0x08192B2B, 0x082B192B, 0x2B2B192B, 0x082B192B,
0x08080808, 0x082B2B08, 0x08082B08, 0x082B2B08, 0x08082B2B, 0x082B2B08, 0x082B0808, 0x082B2B08,
0x19191919, 0x082B2B08, 0x2B082B08, 0x082B2B08, 0x2B2B082B, 0x082B2B08, 0x192B2B08, 0x082B2B19,
0x2B190808, 0x082B2B19, 0x08082B08, 0x082B2B2B, 0x082B0808, 0x082B2B2B, 0x2B08082B, 0x082B2B2B,
0x2B082B08, 0x082B2B2B, 0x2B082B2B, 0x082B2B2B, 0x08080819, 0x19080808, 0x08081908, 0x19080808,
0x0808192B, 0x19080808, 0x08082B19, 0x19080808, 0x08190808, 0x19080808, 0x0819082B, 0x19080808,
0x08191919, 0x19080808, 0x08192B08, 0x19080808, 0x082B0819, 0x19080808, 0x082B1908, 0x19080808,
0x19080808, 0x19080808, 0x1908082B, 0x19080808, 0x19081919, 0x19080808, 0x19082B08, 0x19080808,
0x19082B2B, 0x19080808, 0x19190819, 0x19080808, 0x19191908, 0x19080808, 0x192B0808, 0x19080808,
0x192B1919, 0x19080808, 0x2B080819, 0x19080808, 0x2B081908, 0x19080808, 0x2B190808, 0x19080808,
0x08080808, 0x19080819, 0x0808082B, 0x19080819, 0x08081919, 0x19080819, 0x08082B08, 0x19080819,
0x08190819, 0x19080819, 0x08191908, 0x19080819, 0x082B0808, 0x19080819, 0x19080819, 0x19080819,
0x19081908, 0x19080819, 0x19190808, 0x19080819, 0x2B080808, 0x19080819, 0x2B081919, 0x19080819,
0x2B2B082B, 0x19080819, 0x08080819, 0x1908082B, 0x08081908, 0x1908082B, 0x08190808, 0x1908082B,
0x0819082B, 0x1908082B, 0x082B2B19, 0x1908082B, 0x19080808, 0x1908082B, 0x08080808, 0x19081908,
0x0808082B, 0x19081908, 0x08081919, 0x19081908, 0x08082B08, 0x19081908, 0x08190819, 0x19081908,
0x08191908, 0x19081908, 0x08192B19, 0x19081908, 0x082B0808, 0x19081908, 0x19080819, 0x19081908,
0x19081908, 0x19081908, 0x19190808, 0x19081908, 0x2B080808, 0x19081908, 0x2B191908, 0x19081908,
0x08080819, 0x19081919, 0x08081908, 0x19081919, 0x08190808, 0x19081919, 0x082B1908, 0x19081919,
0x19080808, 0x19081919, 0x2B192B2B, 0x19081919, 0x08080808, 0x1908192B, 0x08082B2B, 0x1908192B,
0x19081908, 0x1908192B, 0x19190808, 0x1908192B, 0x08080819, 0x19082B08, 0x08081908, 0x19082B08,
0x08190808, 0x19082B08, 0x19080808, 0x19082B08, 0x19081919, 0x19082B08, 0x19191908, 0x19082B08,
0x192B082B, 0x19082B08, 0x08080808, 0x19082B19, 0x08190819, 0x19082B19, 0x19081908, 0x19082B19,
0x19190808, 0x19082B19, 0x192B2B19, 0x19082B19, 0x08081908, 0x19082B2B, 0x08080808, 0x19190808,
0x0808082B, 0x19190808, 0x08081919, 0x19190808, 0x08082B08, 0x19190808, 0x08190819, 0x19190808,
0x08191908, 0x19190808, 0x082B0808, 0x19190808, 0x082B2B08, 0x19190808, 0x19080819, 0x19190808,
0x19081908, 0x19190808, 0x19190808, 0x19190808, 0x2B080808, 0x19190808, 0x08080819, 0x19190819,
0x08081908, 0x19190819, 0x08190808, 0x19190819, 0x08191919, 0x19190819, 0x19080808, 0x19190819,
0x1908082B, 0x19190819, 0x08080808, 0x1919082B, 0x19081908, 0x1919082B, 0x2B2B2B2B, 0x1919082B,
0x08080819, 0x19191908, 0x08081908, 0x19191908, 0x08190808, 0x19191908, 0x082B0819, 0x19191908,
0x19080808, 0x19191908, 0x192B0808, 0x19191908, 0x2B080819, 0x19191908, 0x2B2B0819, 0x19191908,
0x08080808, 0x19191919, 0x08082B08, 0x19191919, 0x2B080808, 0x19191919, 0x2B082B08, 0x19191919,
0x082B0819, 0x1919192B, 0x192B2B08, 0x1919192B, 0x2B2B0819, 0x1919192B, 0x08080808, 0x19192B08,
0x08191908, 0x19192B08, 0x19080819, 0x19192B08, 0x19190808, 0x19192B08, 0x2B192B19, 0x19192B08,
0x08192B2B, 0x19192B19, 0x19080808, 0x19192B19, 0x1908082B, 0x19192B19, 0x2B081919, 0x19192B2B,
0x08080819, 0x192B0808, 0x08081908, 0x192B0808, 0x08190808, 0x192B0808, 0x19080808, 0x192B0808,
0x19191908, 0x192B0808, 0x192B082B, 0x192B0808, 0x2B08192B, 0x192B0808, 0x2B2B2B19, 0x192B0808,
0x08080808, 0x192B0819, 0x082B1908, 0x192B082B, 0x19082B2B, 0x192B082B, 0x2B19082B, 0x192B082B,
0x08080808, 0x192B1908, 0x0819192B, 0x192B1908, 0x08190808, 0x192B1919, 0x19080808, 0x192B1919,
0x19081919, 0x192B1919, 0x2B2B1908, 0x192B1919, 0x08080819, 0x192B2B08, 0x192B2B2B, 0x192B2B08,
0x082B1919, 0x192B2B19, 0x0808192B, 0x192B2B2B, 0x19191908, 0x192B2B2B, 0x192B082B, 0x192B2B2B,
0x08080808, 0x2B080808, 0x0808082B, 0x2B080808, 0x08081919, 0x2B080808, 0x08082B08, 0x2B080808,
0x08190819, 0x2B080808, 0x08191908, 0x2B080808, 0x082B0808, 0x2B080808, 0x082B2B2B, 0x2B080808,
0x19080819, 0x2B080808, 0x19081908, 0x2B080808, 0x19190808, 0x2B080808, 0x2B080808, 0x2B080808,
0x2B08082B, 0x2B080808, 0x2B2B2B08, 0x2B080808, 0x2B2B2B2B, 0x2B080808, 0x08080819, 0x2B080819,
0x08081908, 0x2B080819, 0x0808192B, 0x2B080819, 0x08190808, 0x2B080819, 0x19080808, 0x2B080819,
0x19190819, 0x2B080819, 0x19192B19, 0x2B080819, 0x08080808, 0x2B08082B, 0x082B0808, 0x2B08082B,
0x2B080808, 0x2B08082B, 0x2B08082B, 0x2B08082B, 0x2B2B0808, 0x2B08082B, 0x2B2B2B08, 0x2B08082B,
0x08080819, 0x2B081908, 0x08081908, 0x2B081908, 0x08190808, 0x2B081908, 0x0819082B, 0x2B081908,
0x08191919, 0x2B081908, 0x19080808, 0x2B081908, 0x192B0808, 0x2B081908, 0x2B082B19, 0x2B081908,
0x08080808, 0x2B081919, 0x19081908, 0x2B081919, 0x2B2B1919, 0x2B081919, 0x08192B08, 0x2B08192B,
0x192B2B2B, 0x2B08192B, 0x08080808, 0x2B082B08, 0x08082B08, 0x2B082B08, 0x082B1919, 0x2B082B08,
0x19192B2B, 0x2B082B08, 0x2B080808, 0x2B082B08, 0x2B08082B, 0x2B082B08, 0x2B2B2B08, 0x2B082B08,
0x0808192B, 0x2B082B19, 0x082B082B, 0x2B082B2B, 0x2B080808, 0x2B082B2B, 0x2B082B08, 0x2B082B2B,
0x2B19192B, 0x2B082B2B, 0x2B2B2B08, 0x2B082B2B, 0x08080819, 0x2B190808, 0x08081908, 0x2B190808,
0x08190808, 0x2B190808, 0x19080808, 0x2B190808, 0x1919192B, 0x2B190808, 0x2B081908, 0x2B190808,
0x08080808, 0x2B190819, 0x082B082B, 0x2B190819, 0x192B1908, 0x2B190819, 0x1919192B, 0x2B19082B,
0x2B082B19, 0x2B19082B, 0x08080808, 0x2B191908, 0x08081919, 0x2B191908, 0x19081908, 0x2B191908,
0x19190808, 0x2B191908, 0x19192B08, 0x2B191908, 0x082B2B19, 0x2B191919, 0x2B190808, 0x2B191919,
0x2B19082B, 0x2B191919, 0x19080819, 0x2B19192B, 0x19190819, 0x2B192B08, 0x2B2B192B, 0x2B192B08,
0x19082B19, 0x2B192B19, 0x08191919, 0x2B192B2B, 0x192B0808, 0x2B192B2B, 0x08080808, 0x2B2B0808,
0x0808082B, 0x2B2B0808, 0x08082B08, 0x2B2B0808, 0x08082B2B, 0x2B2B0808, 0x082B0808, 0x2B2B0808,
0x082B2B2B, 0x2B2B0808, 0x2B2B0808, 0x2B2B0808, 0x19190819, 0x2B2B0819, 0x19192B19, 0x2B2B0819,
0x2B2B192B, 0x2B2B0819, 0x08080808, 0x2B2B082B, 0x0808082B, 0x2B2B082B, 0x08082B08, 0x2B2B082B,
0x082B2B2B, 0x2B2B082B, 0x2B080808, 0x2B2B082B, 0x2B2B0808, 0x2B2B082B, 0x19080808, 0x2B2B1908,
0x2B191919, 0x2B2B1908, 0x192B1919, 0x2B2B192B, 0x2B192B08, 0x2B2B192B, 0x08082B2B, 0x2B2B2B08,
0x082B0808, 0x2B2B2B08, 0x082B082B, 0x2B2B2B08, 0x082B2B08, 0x2B2B2B08, 0x2B2B0808, 0x2B2B2B08,
0x2B2B2B08, 0x2B2B2B08, 0x08081908, 0x2B2B2B19, 0x2B081908, 0x2B2B2B19, 0x2B08192B, 0x2B2B2B19,
0x082B2B08, 0x2B2B2B2B, 0x082B2B2B, 0x2B2B2B2B, 0x2B190819, 0x2B2B2B2B, 0x2B2B2B2B, 0x2B2B2B2B,
};
static const uchar IQ2X_KSIGNS[128] = {
0x00, 0x81, 0x82, 0x03, 0x84, 0x05, 0x06, 0x87, 0x88, 0x09, 0x0A, 0x8B, 0x0C, 0x8D, 0x8E, 0x0F,
0x90, 0x11, 0x12, 0x93, 0x14, 0x95, 0x96, 0x17, 0x18, 0x99, 0x9A, 0x1B, 0x9C, 0x1D, 0x1E, 0x9F,
0xA0, 0x21, 0x22, 0xA3, 0x24, 0xA5, 0xA6, 0x27, 0x28, 0xA9, 0xAA, 0x2B, 0xAC, 0x2D, 0x2E, 0xAF,
0x30, 0xB1, 0xB2, 0x33, 0xB4, 0x35, 0x36, 0xB7, 0xB8, 0x39, 0x3A, 0xBB, 0x3C, 0xBD, 0xBE, 0x3F,
0xC0, 0x41, 0x42, 0xC3, 0x44, 0xC5, 0xC6, 0x47, 0x48, 0xC9, 0xCA, 0x4B, 0xCC, 0x4D, 0x4E, 0xCF,
0x50, 0xD1, 0xD2, 0x53, 0xD4, 0x55, 0x56, 0xD7, 0xD8, 0x59, 0x5A, 0xDB, 0x5C, 0xDD, 0xDE, 0x5F,
0x60, 0xE1, 0xE2, 0x63, 0xE4, 0x65, 0x66, 0xE7, 0xE8, 0x69, 0x6A, 0xEB, 0x6C, 0xED, 0xEE, 0x6F,
0xF0, 0x71, 0x72, 0xF3, 0x74, 0xF5, 0xF6, 0x77, 0x78, 0xF9, 0xFA, 0x7B, 0xFC, 0x7D, 0x7E, 0xFF,
};

// =====================================================================================
// [tongyi R10 2026-12-18] iq2_xs MoE gemm（R9 iq3_xxs gemm 骨架同构移植，K90 战役第三员）
// raw 块直读（74B/块 = d(2)+qs[32]u16(64)+scales[8](8)，块内 qs 10bit 码 8 值 + 7bit
// 符号索引；scales nibble → db0/db1 各 16 值）——零权重副本（平面版判死纪律继承）。
// 74B 奇数 stride = 一切多字节读取必须字节组装（vload_half/ushort 对齐 UB，Adreno 雷）。
// 设备表 = ggml-webgpu common_decls.tmpl 权威 dump（iq2xs_grid 512×8 int8 + ksigns 128）。
// dotx8/REGC/TILE M64×N32tok×K16 / emap scatter / ragged skip / WR 尾写与 iq3_xxs 版
// 逐行同构 —— 差异仅在 sub 内环块解码。
// =====================================================================================

inline half8 iq2x_deq8(const uint code, const float db) {
    const uint c10 = code & 511u;
    const uint sg  = IQ2X_KSIGNS[code >> 9];
    const uint g0  = IQ2X_GRID2[c10 * 2];
    const uint g1  = IQ2X_GRID2[c10 * 2 + 1];
    half8 r;
    r.s0 = (half)((db * (float)( g0        & 0xFFu)) * (((sg) & 0x01u) ? -1.f : 1.f)); \
    r.s1 = (half)((db * (float)((g0 >>   8) & 0xFFu)) * (((sg) & 0x02u) ? -1.f : 1.f));
    r.s2 = (half)((db * (float)((g0 >>  16) & 0xFFu)) * (((sg) & 0x04u) ? -1.f : 1.f));
    r.s3 = (half)((db * (float)((g0 >>  24) & 0xFFu)) * (((sg) & 0x08u) ? -1.f : 1.f));
    r.s4 = (half)((db * (float)( g1        & 0xFFu)) * (((sg) & 0x10u) ? -1.f : 1.f));
    r.s5 = (half)((db * (float)((g1 >>   8) & 0xFFu)) * (((sg) & 0x20u) ? -1.f : 1.f));
    r.s6 = (half)((db * (float)((g1 >>  16) & 0xFFu)) * (((sg) & 0x40u) ? -1.f : 1.f));
    r.s7 = (half)((db * (float)((g1 >>  24) & 0xFFu)) * (((sg) & 0x80u) ? -1.f : 1.f));
    return r;
}

kernel void kernel_gemm_moe_iq2_xs_f32(
        __global     const uchar *    src0,        // raw [E][M][ne00/256*74B]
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
    const ulong  row_bytes = (ne00 / 256) * 74;
    const __global const uchar * wrow =
        src0 + ((ulong)eid * ne01 + row_clamped) * row_bytes;

    for (uint sub = 0; sub < ne00 / 32; ++sub) {
        const uint sb = sub >> 3;
        const __global const uchar * blk = wrow + (ulong)sb * 74;
        // 74B 奇数 stride：d/qs 全部字节组装（对齐 UB 雷，禁 vload_half/ushort）
        const float d = convert_float(as_half((ushort)(
            (uint)blk[0] | ((uint)blk[1] << 8))));
        const uint ib = sub & 7;
        const __global const uchar * qb = blk + 2 + 8 * ib;
        const uint c0 = (uint)qb[0] | ((uint)qb[1] << 8);
        const uint c1 = (uint)qb[2] | ((uint)qb[3] << 8);
        const uint c2 = (uint)qb[4] | ((uint)qb[5] << 8);
        const uint c3 = (uint)qb[6] | ((uint)qb[7] << 8);
        const uchar sc = blk[66 + ib];
        const float db0 = d * (0.5f + (float)(sc & 0xF)) * 0.25f;
        const float db1 = d * (0.5f + (float)(sc >>  4)) * 0.25f;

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
            ra.lo = iq2x_deq8(c0, db0);
            ra.hi = iq2x_deq8(c1, db0);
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
            rb.lo = iq2x_deq8(c2, db1);
            rb.hi = iq2x_deq8(c3, db1);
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


// =====================================================================================
// [tongyi R10b 2026-12-18] iq2_xs batched MoE gather（decode/prefill 小图臂）——
// 与上方 gemm 核同文件共享内嵌设备表（IQ2X_GRID2/IQ2X_KSIGNS，同 program 双 kernel
// 注册，省 13KB 重复表）。骨架 = gemv_moe_iq3_xxs_batched.cl（S1③ raw 直读哲学：
// [E][M][K/256×74B] 直读原始 GGUF 块，无平面无 repack；3D 专家 generic extra
// data_device，set_tensor 3D 守卫已铺）。74B 奇数 stride：d/qs 字节组装（对齐 UB 雷）。
// 语义与 ggml-quants.c:2703 dequantize_row_iq2_xs 位同：
//   block 74B = d(half 2B) + qs[32]u16（每 u16 = 10bit 码查 iq2xs_grid 512 表出 8
//   值幅度，>>9 = 7bit ksigns 索引）+ scales[8]（每字节两 nib：低=db0 前 16 值，
//   高=db1 后 16 值，db = d*(0.5+nib)*0.25）。
//   值 = (db*grid)*(±1) 再 *y 折叠（与 CPU 参考舍入序一致，ixxs 核同法）。
// =====================================================================================

#define IQ2XS_ROW_BYTES 74   // sizeof(block_iq2_xs) = 2 + 2*QK_K/8 + QK_K/32 = 2.3125 bpw

__kernel void kernel_mul_mat_id_iq2_xs_f32_batched(
        __global const uchar * src0,           // raw [E][M][K/256 * 74B] 专家权重
        ulong          src0_off,               // 张量起点在 src0 内的字节偏移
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
        global const int * restrict perm)      // [R6] never NULL: identity(decode)/expert-sorted(prefill)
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
        dstc[m] = 0.0f;                        // ids 无效 → 零填（族契约）
        return;
    }

    __global const uchar * row = src0 + src0_off
            + ((ulong)e * ne01 + m) * IQ2XS_ROW_BYTES * (ne00 / 256);

    uint ybase = ((j % (uint)ne11) + t * (uint)ne11) * (uint)(ne00 / 4);

    float sum = 0.0f;

    for (int sb = 0; sb < ne00 / 256; ++sb) {
        __global const uchar * blk = row + (ulong)sb * IQ2XS_ROW_BYTES;
        // 74B 奇数 stride：d/qs/scales 全字节组装（禁 vload_half/ushort 对齐 UB）
        const float d = convert_float(as_half((ushort)(
            (uint)blk[0] | ((uint)blk[1] << 8))));
        __global const uchar * qb = blk + 2;                                  // qs[32]u16
        const uchar sc8 = blk[66 + sb];
        const float db0 = d * (0.5f + (float)(sc8 & 0xF)) * 0.25f;
        const float db1 = d * (0.5f + (float)(sc8 >>  4)) * 0.25f;
        for (int ib = 0; ib < 8; ++ib) {
            // CPU 参考真身（dequantize_row_iq2_xs）：ib32=0..7 每 32 值对应 scales[ib32]
            // 一字节，低 nib → 前 16 值（l=0,1），高 nib → 后 16 值（l=2,3）。
            const __global uchar * q4 = qb + 8 * ib;
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint code = (uint)q4[2 * l] | ((uint)q4[2 * l + 1] << 8);
                const float dbl = (l < 2) ? db0 : db1;
                const uint c10 = code & 511u;
                const uint sg  = IQ2X_KSIGNS[code >> 9];
                const uint g0  = IQ2X_GRID2[c10 * 2];
                const uint g1  = IQ2X_GRID2[c10 * 2 + 1];
                const int ypix = (int)(ybase + (uint)(sb * 8 + ib) * 8 + 2 * l);
                const float4 yA = read_imagef(src1, ypix);
                const float4 yB = read_imagef(src1, ypix + 1);
                sum += (dbl * (float)( g0         & 0xFFu)) * (sg & 0x01u ? -1.f : 1.f) * yA.s0;
                sum += (dbl * (float)((g0 >>   8) & 0xFFu)) * (sg & 0x02u ? -1.f : 1.f) * yA.s1;
                sum += (dbl * (float)((g0 >>  16) & 0xFFu)) * (sg & 0x04u ? -1.f : 1.f) * yA.s2;
                sum += (dbl * (float)((g0 >>  24) & 0xFFu)) * (sg & 0x08u ? -1.f : 1.f) * yA.s3;
                sum += (dbl * (float)( g1         & 0xFFu)) * (sg & 0x10u ? -1.f : 1.f) * yB.s0;
                sum += (dbl * (float)((g1 >>   8) & 0xFFu)) * (sg & 0x20u ? -1.f : 1.f) * yB.s1;
                sum += (dbl * (float)((g1 >>  16) & 0xFFu)) * (sg & 0x40u ? -1.f : 1.f) * yB.s2;
                sum += (dbl * (float)((g1 >>  24) & 0xFFu)) * (sg & 0x80u ? -1.f : 1.f) * yB.s3;
            }
        }
    }

    dstc[m] = sum;
}
