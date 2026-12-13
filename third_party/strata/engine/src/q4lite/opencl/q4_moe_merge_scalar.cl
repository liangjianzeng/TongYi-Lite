// q4_moe_merge_scalar.cl — MoE 四件套（gu/dn/act/merge）最后一件：moe_merge 的标量转写（1 work-item 1 输出列 d，串行 token 维）。
// ============================================================================
// 转写来源（CUDA 原核，逐字镜像）：
//   kernel 体 = src/q4lite/q4_glue.cu:162-169（moe_merge_kernel：
//     grid ((D+255)/256, N) × block 256；t = blockIdx.y、d = blockIdx.x*256+threadIdx.x；
//     y[t*D+d] = Σ_k w[t*top_k+k]·ye[(t*top_k+k)*D+d] + sigmoidf_(sg[t])·sh[t*D+d]）。
//   sigmoidf_ = q4_glue.cu:18（1/(1+expf(-x))）→ OpenCL expf → exp（float 入 → float 出）。
//   host 包装 = q4_glue.cu:233-235（moe_merge）。核体纯标量元素级：无 shfl/shared/syncthreads/atomic。
// 几何映射（k_argmax_par 先例，q4_glue.cu:289-291/:292/:345）：launch <<<dim3((D+255)/256, N), 256>>>
//   → shim cl_gx 对 dim3 三槽全取 .x → gx=(D+255)/256；dispatch 1D 折叠 global = gx*256 ≥ D、local = 256。
//   **token 维 N = gridDim.y 在 launch 实参面不可导出** → ABI 尾加 int N（q4_glue.cu 2 行改动，
//   照 k_argmax_par 先例；核体 blockIdx.y 零回归面），本核 t = 0..N-1 串行循环消费尾参 N。
//   列维 d = get_global_id(0)、d >= D 即 no-op（多余 work-item 无害）；每列恰 1 活跃 work-item。
// 实参序：ABI 改后 launch 实参序 = (ye, w, sh, sg, top_k, D, y, N)，与本 .cl 签名天然同序
//   → 不需要 cu_to_cpu_shim.py 的 triad 式重映射（那重映射块只在 src_base=="q4_moe.cu" 触发）。
//   shim NAME 提取 = callee 首标识符 = "moe_merge_kernel"，直接以该原名注册，shim 零改动。
// 数值注记：
//   1. float 面单精度；expf → exp（OpenCL 核心，float 入 float 出）。
//   2. 64 位偏移一律 size_t（Adreno tier-3 拒 long long/uint64_t 类型名）：ye 偏移
//      ((size_t)t*top_k + k)*D + d、sh/y 偏移 (size_t)t*D + d、w 偏移 (size_t)t*top_k + k。
//   3. 求和序 = k 升序串行（与原核同序，确定性面不变）。
// 注册建议：launch 名 "moe_merge_kernel" → q4_moe_merge_scalar.cl :: k_moe_merge_scalar，r.bx = 0
//   （用 launch block=256）；rb_mask = 1u << 6（只写 y = 实参序 index 6，跳 ye 64KB 等只读参回读，
//   沿用 triad P1 掩码纪律）。前置 = q4_glue.cu ABI +int N（kernel 签名尾、launch 实参尾，2 行）。
// 可移植性：OpenCL C 1.2 核心面（exp）。
// ============================================================================

kernel void k_moe_merge_scalar(global const float* ye, global const float* w, global const float* sh,
                               global const float* sg, int top_k, int D, global float* y, int N) {
    const size_t d = get_global_id(0);             // 每输出列恰 1 活跃 work-item（d >= D 即 no-op）
    if ((int)d >= D) return;
    for (int t = 0; t < N; ++t) {                  // token 维串行（gridDim.y 经 ABI 尾参 N 还原）
        float s = 0.0f;
        for (int k = 0; k < top_k; ++k)
            s += w[(size_t)t * top_k + k] * ye[((size_t)t * top_k + (size_t)k) * (size_t)D + d];
        const size_t at = (size_t)t * (size_t)D + d;
        y[at] = s + (1.0f / (1.0f + exp(-sg[t]))) * sh[at];
    }
}