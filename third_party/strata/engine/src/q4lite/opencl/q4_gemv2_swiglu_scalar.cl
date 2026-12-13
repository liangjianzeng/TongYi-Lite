// q4_gemv2_swiglu_scalar.cl — WP2.4 第一梯队：gemv2_swiglu_kernel（ling32 gate+up 双矩阵 SwiGLU GEMV）的标量变体。
// ============================================================================
// 转写来源（CUDA 原核）：
//   kernel 体   = src/ling32/ling32_layers.cu:1506-1525（gemv2_swiglu_kernel<NT>）
//   发射点      = src/ling32/ling32_layers.cu:1847-1849（gemv2_swiglu_s8：<<<dim3((rows+3)/4, N|（N+3)/4|（N+7)/8), 128>>>）
//   row_dot     = src/ling32/ling32_dev.cuh:110-146（row_dot<8,NT,false>：CODE=8 硬编码、float act 路径）
//   swiglu1     = src/ling32/ling32_layers.cu:1320-1326；siluf = :28（x/(1+expf(-x))）
//   调用点      = ling32_engine.cu:890（G.p/U.p, lim, clamp_after_silu）；q4_engine.cu:1491（共享专家 sh_gate/sh_up, lim=0, post_silu=false）
// 格式（与 q4_s8f_scalar.cl 同构——row_dot<8> 的 262B superblock）：
//   Wg/Wu 各 = rows × nsb(=K>>8) 个 262B superblock：[0..1] fp16 D（小端）、[2..5] 4 组字节 u[g]、[6..261] 256 int8 码。
//   eff = Dh * (u[g]/255.0f)；CODE=8 → q = (float)(int8_t)byte；float act 路径（Q8=false）：s = Σ_j q_j * act[t][sb*256 + g*64 + j]，acc += eff*s。
//   [gap4 修] act 列索引必须含 superblock 偏移 sb*256（源真相 row_dot ling32_dev.cuh:131 = sb*256 + idx0，idx0=g*64+in_g）。
//   旧版漏 sb*256（xbase=sb*256 算而不用，xt=act+t*K 未含偏移）→ nsb>1 时 sb≥1 读错列（共享专家 K=2048/nsb=8）：
//   实测相对偏差 96%(K=2048)/98%(K=4096)、nsb=1 无差（build/verify_gemv2_swiglu_bug.cpp 坐实）。oracle 测试旧版三方共用 bug 索引故漏检，已同步修。
// 语义（与 warp 原核数学等价）：
//   ag = Σ_sb eff_g(sb) * Σ_j int8(Wg码) * act[t]   （gate row_dot）
//   au = Σ_sb eff_u(sb) * Σ_j int8(Wu码) * act[t]   （up row_dot）
//   out[t*out_stride+row] = swiglu1(ag, au, lim, post_silu)
//   本变体 1 work-item 1 输出行、串行 dot、免 warp/syncthreads；原核 2D grid 的 blockIdx.y（token 维）由本核
//   运行参 N 循环取代（global_id 当行号、row≥rows return no-op，每行恰一 work-item 全量算 N token）。
// 可移植性：OpenCL C 1.2 核心（fp16 D 位操作+ldexp、int8 显式符号扩展、exp 皆核心，无 cl_khr_fp16/扩展依赖）。
// 纪律：CL 类型单源 = OpenCL-Headers <CL/cl.h>；本文件是纯 kernel 源，不含 host 面。helper 与 q4_s8f_scalar.cl 同（CL 单文件构建，故复制）。
// ============================================================================

static inline float q4_f16_to_f32(ushort h) {
    const uint s = ((uint)h >> 15) & 1u;
    const uint e = ((uint)h >> 10) & 0x1Fu;
    const uint m = (uint)h & 0x3FFu;
    if (e == 0u) {
        if (m == 0u) return as_float(s << 31);
        const float f = ldexp((float)m, -24);
        return s ? -f : f;
    }
    if (e == 0x1Fu) return as_float((s << 31) | (0xFFu << 23) | (m << 13));
    return as_float((s << 31) | ((e + 112u) << 23) | (m << 13));
}
static inline float q4_u8_s8_f(uchar b) { const int v = (int)b; return (float)(v < 128 ? v : v - 256); }
static inline float q4_siluf(float x) { return x / (1.0f + exp(-x)); }            // ling32_layers.cu:28
static inline float q4_swiglu1(float g, float u, float lim, int post_silu) {      // ling32_layers.cu:1320-1326
    if (lim > 0.0f) {
        const float gg = post_silu ? fmin(q4_siluf(g), lim) : q4_siluf(fmin(g, lim));
        return gg * fmax(-lim, fmin(u, lim));
    }
    return q4_siluf(g) * u;
}

kernel void k_gemv2_swiglu_scalar(global const uchar* Wg, global const uchar* Wu, int rows, int K,
                                  global const float* act, int N, float lim, int post_silu,
                                  global float* out, int out_stride) {
    const int row = get_global_id(0);
    if (row >= rows) return;
    const int nsb = K >> 8;
    const global uchar* wg = Wg + (size_t)row * (size_t)nsb * 262u;
    const global uchar* wu = Wu + (size_t)row * (size_t)nsb * 262u;
    for (int t = 0; t < N; ++t) {
        const global float* xt = act + (size_t)t * (size_t)K;
        float ag = 0.0f, au = 0.0f;
        for (int sb = 0; sb < nsb; ++sb) {
            const int xbase = sb * 256;
            for (int g = 0; g < 4; ++g) {
                const int cbase = 6 + g * 64;
                // gate（Wg）
                const float Dhg = q4_f16_to_f32((ushort)((ushort)wg[sb * 262u] | ((ushort)wg[sb * 262u + 1] << 8)));
                const float effg = Dhg * ((float)wg[sb * 262u + 2 + g] / 255.0f);
                float gdg = 0.0f;
                for (int j = 0; j < 64; ++j) gdg += q4_u8_s8_f(wg[(size_t)sb * 262u + cbase + j]) * xt[xbase + g * 64 + j];
                ag += effg * gdg;
                // up（Wu）
                const float Dhu = q4_f16_to_f32((ushort)((ushort)wu[sb * 262u] | ((ushort)wu[sb * 262u + 1] << 8)));
                const float effu = Dhu * ((float)wu[sb * 262u + 2 + g] / 255.0f);
                float gdu = 0.0f;
                for (int j = 0; j < 64; ++j) gdu += q4_u8_s8_f(wu[(size_t)sb * 262u + cbase + j]) * xt[xbase + g * 64 + j];
                au += effu * gdu;
            }
        }
        out[(size_t)t * (size_t)out_stride + row] = q4_swiglu1(ag, au, lim, post_silu);
    }
}