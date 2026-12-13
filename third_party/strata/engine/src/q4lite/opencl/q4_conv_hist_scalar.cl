// q4_conv_hist_scalar.cl — conv_hist_kernel 的可移植标量变体（1 work-item 1 通道）。
// ============================================================================
// 转写来源：src/q4lite/q4_gdn.cu:79-90（conv_hist_kernel；发射 q4_gdn.cu:670/:765
//   <<< (C+127)/128, 128 >>>，发射名 "conv_hist_kernel"）。
// 源码审计注记：本核**无 shfl/shared/syncthreads**（每通道独立、原地读写）——replay 坏面在
//   几何：blockDim 缺省 32（cpu_compat/cuda_runtime.h:336）vs 发射 block=128，C 远大于
//   32*grid+96（C = S*(2*h_k+h_v) = 10240，flash_next 几何）时尾段通道 stale → conv 历史坏
//   → 下游 conv 输出坏。注册后 dispatch 折叠 global = gx*128 ≥ C、c = get_global_id(0)
//   全覆盖 + 界检；每 work-item 独占一通道（先读全 3 槽再写，原地安全）。
// 语义镜像（:80-89 逐式）：nh[j] = (N+j)<3 ? hist[c*3+(N+j)] : qkv[(N+j-3)*C + c]，j=0..2；
//   再 hist[c*3+j] = nh[j]（hist <- [hist|qkv] 的最后 3 项）。
// 可移植性：OpenCL C 1.2 核心。
// ============================================================================

kernel void k_conv_hist_scalar(global float* hist, global const float* qkv, int N, int C) {
    const int c = get_global_id(0);
    if (c >= C) return;
    float nh[3];
    for (int j = 0; j < 3; ++j) {
        const int i = N + j;                        // [hist(3) | inputs] 索引
        nh[j] = i < 3 ? hist[(size_t)c * 3 + i] : qkv[(size_t)(i - 3) * C + c];
    }
    for (int j = 0; j < 3; ++j) hist[(size_t)c * 3 + j] = nh[j];
}