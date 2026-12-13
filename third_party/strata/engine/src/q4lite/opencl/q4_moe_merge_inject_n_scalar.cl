// q4_moe_merge_inject_n_scalar.cl — agent-51（2026-12-13，lead 派单 ← agent-52 审计 Item2）：decode 融合
// moe_merge + hc_inject（N≥2 verify 窗）的标量 .cl 转写。与 q4_moe_merge_inject_scalar.cl 同族；
// N≤1 走标量版（q4_glue.cu:317 moe_merge_inject_n 转发），本核仅 N≥2 发射。
// ============================================================================
// 转写来源（CUDA 原核，逐字镜像）：
//   kernel 体 = src/q4lite/q4_glue.cu:294-306（moe_merge_inject_n_kernel：
//     grid ((D+255)/256, N) × block 256；t = blockIdx.y、d = blockIdx.x*256+threadIdx.x；
//     wt = w+t*top_k、yet = ye+t*top_k*D、rawt = raw+t*hc、ht = h+t*hc*D；
//     s = Σ_k wt[k]·yet[k*D+d]；yv = s + sigmoidf_(sg[t])·sh[t*D+d]；
//     ht[c*D+d] += yv · 2·sigmoidf_(rawt[c]/hc)（c=0..hc-1，RMW）。
//   sigmoidf_ = q4_glue.cu:18（1/(1+expf(-x))）→ OpenCL exp（float 入 float 出）。
//   host 包装 = q4_glue.cu:316-319（moe_merge_inject_n）；调用面 = q4_engine.cu f_inject（N≥2）。
//   核体纯标量元素级：无 shfl/shared/syncthreads/atomic。
// 几何映射 + ABI（q4_moe_merge_scalar.cl / k_argmax_par 先例）：launch <<<dim3((D+255)/256, N), 256>>>
//   → shim cl_gx 三槽全 .x → gx=(D+255)/256；dispatch 1D 折叠 global = gx*256 ≥ D、local = 256。
//   **token 维 N = gridDim.y 在 launch 实参面不可导出** → ABI 尾加 int N（q4_glue.cu 2 行改动，核体
//   blockIdx.y 零回归面），本核 t = 0..N-1 串行循环消费尾参 N。
//   列维 d = get_global_id(0)、d ≥ D 即 no-op；每列恰 1 活跃 work-item、token 维串行（同 k_moe_merge_scalar）。
// 实参序：ABI 改后 launch 实参序 = (ye, w, sh, sg, raw, top_k, D, hc, h, N)，与本 .cl 签名天然同序；
//   shim NAME 提取 = "moe_merge_inject_n_kernel"，以该原名注册。
// RMW（h +=）注记：同 q4_moe_merge_inject_scalar.cl 头注（rb_mask 置 h 位的前提 = 层内读 h 的 CL 注册核
//   先行经 F1 写同步面汇流 host→cl_mem；与 moe_merge_kernel 先例同一假设类）。
// 数值注记：
//   1. float 单精度；expf → exp（OpenCL 核心）。
//   2. 64 位偏移一律 size_t（Adreno tier-3 拒 long long/uint64_t 类型名）：wt (size_t)t*top_k、
//      yet (size_t)t*top_k*D、rawt/sg (size_t)t*hc / t、sh/ht (size_t)t*D / t*hc*D、列 (size_t)k*D+d / (size_t)c*D+d。
//   3. 求和序 = t 升序外层、k 升序内层、c 升序（与原核同序，确定性面不变）。
// 注册：launch 名 "moe_merge_inject_n_kernel" → 本文件 :: k_moe_merge_inject_n_scalar，r.bx = 0
//   （用 launch block=256）；rb_mask = 1u << 8（h = 实参序 index 8，RMW 输出；其余只读参跳回读）。
// 可移植性：OpenCL C 1.2 核心面（exp）。
// ============================================================================

kernel void k_moe_merge_inject_n_scalar(global const float* ye, global const float* w, global const float* sh,
                                        global const float* sg, global const float* raw, int top_k, int D, int hc,
                                        global float* h, int N) {
    const size_t d = get_global_id(0);             // 每输出列恰 1 活跃 work-item（d >= D 即 no-op）
    if ((int)d >= D) return;
    for (int t = 0; t < N; ++t) {                  // token 维串行（gridDim.y 经 ABI 尾参 N 还原）
        const float* wt = w + (size_t)t * (size_t)top_k;
        const float* yet = ye + (size_t)t * (size_t)top_k * (size_t)D;
        float s = 0.0f;
        for (int k = 0; k < top_k; ++k)
            s += wt[k] * yet[(size_t)k * (size_t)D + d];
        const float yv = s + (1.0f / (1.0f + exp(-sg[t]))) * sh[(size_t)t * (size_t)D + d];
        const float* rawt = raw + (size_t)t * (size_t)hc;
        float* ht = h + (size_t)t * (size_t)hc * (size_t)D;
        for (int c = 0; c < hc; ++c) {
            const float wgt = 2.0f * (1.0f / (1.0f + exp(-(rawt[c] / (float)hc))));
            ht[(size_t)c * (size_t)D + d] += yv * wgt;   // RMW：h 旧值不变量见头注
        }
    }
}