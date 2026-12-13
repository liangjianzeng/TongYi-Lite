// q4_s8f_scalar.cl — WP2.4 第一梯队：k_s8f_split（file-form S8_K GEMV）的可移植标量变体。
// ============================================================================
// 转写来源（CUDA 原核）：
//   kernel 体   = src/q4lite/q4_gemv.cu:281-347（k_s8f_split<WPR,UNR,NT>，warp/shfl 版）
//   发射点      = src/q4lite/q4_gemv.cu:360-362（launch_f<NT≤4>：<<<rows|（rows+1)/2|（rows+3)/4, 128>>>）
//   host 入口   = src/q4lite/q4_gemv.cu:475（gemv_s8f，N=1..16 → launch_f<NT>；本核仅 NT≤4，nv==N≤4）
//   同构 helper = src/q4lite/q4_hc.cu:382-392（ld_s8f：同一 file-form 解码，双源印证格式）
// 数据格式（file-form S8_K，262 字节 superblock，q4_gemv.cu:277-279 注）：
//   每行 = nsb(=K>>8) 个 superblock；每 superblock 262B =
//     [0..1]   fp16 D（小端 ushort，__half2float 解码）
//     [2..5]   4 个组字节 u[g]（g=0..3，每组 64 码）
//     [6..261] 256 个 int8 码（组 g 的码在 [6+g*64 .. 6+g*64+63]）
//   组尺度 eff = Dh * (u[g] / 255.0f)（ling32 repack_s8 表达式，q4_gemv.cu:279）
// 语义（与 warp 原核数学等价；原核 32-lane 蝶形 + 跨 warp part_sum 归约 ≈ 本核串行全量 dot）：
//   out[t*out_stride + row] = Σ_sb Σ_g eff(sb,g) * Σ_{j=0..63} (float)int8(code) * x[t*K + sb*256 + g*64 + j]
//   本变体 1 work-item 1 输出行、串行 dot、免 warp 语义；求和序 = 每 (sb,g) 先 64 码点积再乘 eff、
//   再累加（与原核「每 lane 8 码点积 × eff、蝶形跨 lane」数学同值、FP 序异 ~1e-6 内）。
// 可移植性：OpenCL C 1.2 核心（无扩展依赖）——fp16 D 解码用 as_float/位操作 + ldexp（皆核心），
//   与 host NVIDIA（GB10 ICD）/ Adreno 740（小米13）/ K90 同编同跑。int8 符号扩展用显式 v<128 判定
//   （规避 ARM char 默认无符号的有义性歧义）。
// 纪律：CL 类型单源 = OpenCL-Headers <CL/cl.h>；本文件是纯 kernel 源，不含 host 面。
// 几何：shim 1D 折叠 global[0]=gx*lbx（gx=rows 系、lbx=128 → global≥rows）；本核 get_global_id(0) 当行号、
//   row≥rows 即 return no-op，每行恰一 work-item 全量标量 dot（同 k_fwht128_scalar 模板）。
// ============================================================================

// fp16（ushort 位型）→ fp32，位操作 + ldexp，OpenCL 核心函数（无 cl_khr_fp16 依赖）。
// 镜像 CUDA __half2float(__ushort_as_half(u))：零/次正规/正规/inf/nan 全分支。
static inline float q4_f16_to_f32(ushort h) {
    const uint s = ((uint)h >> 15) & 1u;
    const uint e = ((uint)h >> 10) & 0x1Fu;
    const uint m = (uint)h & 0x3FFu;
    if (e == 0u) {
        if (m == 0u) return as_float(s << 31);            // ±0
        const float f = ldexp((float)m, -24);             // 次正规：m * 2^-24（float 内精确）
        return s ? -f : f;
    }
    if (e == 0x1Fu) return as_float((s << 31) | (0xFFu << 23) | (m << 13));   // inf / nan
    return as_float((s << 31) | ((e + 112u) << 23) | (m << 13));              // 正规：指数域 +112（-15+127）
}

// uchar 字节 → int8 值（float），显式符号扩展（规避 char 有义性歧义）。
static inline float q4_u8_s8_f(uchar b) {
    const int v = (int)b;
    return (float)(v < 128 ? v : v - 256);
}

kernel void k_s8f_split_scalar(global const uchar* W, int rows, int K,
                               global const float* x, global float* out,
                               int out_stride, int nv) {
    const int row = get_global_id(0);
    if (row >= rows) return;
    const int nsb = K >> 8;
    const global uchar* wr = W + (size_t)row * (size_t)nsb * 262u;
    float acc[8];                                   // nv ≤ 4（k_s8f_split 仅 NT≤4 实例化），8 为裕量
    for (int t = 0; t < nv; ++t) acc[t] = 0.0f;
    for (int sb = 0; sb < nsb; ++sb) {
        const global uchar* sbp = wr + (size_t)sb * 262u;
        const ushort du = (ushort)((ushort)sbp[0] | ((ushort)sbp[1] << 8));   // 小端 fp16 D
        const float Dh = q4_f16_to_f32(du);
        const int xbase = sb * 256;
        for (int t = 0; t < nv; ++t) {
            const global float* xt = x + (size_t)t * (size_t)K + xbase;
            for (int g = 0; g < 4; ++g) {
                const float eff = Dh * ((float)sbp[2 + g] / 255.0f);
                float gd = 0.0f;
                const int cbase = 6 + g * 64;
                for (int j = 0; j < 64; ++j) gd += q4_u8_s8_f(sbp[cbase + j]) * xt[g * 64 + j];
                acc[t] += eff * gd;
            }
        }
    }
    for (int t = 0; t < nv; ++t) out[(size_t)t * (size_t)out_stride + row] = acc[t];
}