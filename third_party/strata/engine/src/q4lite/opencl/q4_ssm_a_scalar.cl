// q4_ssm_a_scalar.cl — ssm_a_kernel 的可移植标量变体（1 work-item 1 元素）。
// ============================================================================
// 转写来源：src/q4lite/q4_gdn.cu:32-35（ssm_a_kernel；发射 q4_gdn.cu:595
//   gdn_ssm_a_from_alog：<<<(hv+127)/128, 128>>>，发射名 "ssm_a_kernel"）。
// 源码审计注记：本核**无 shfl/shared/syncthreads**（纯元素级）——replay 坏面不在 warp 依赖，
//   而在 replay 几何：blockDim 缺省 {32,1,1}（cpu_compat/cuda_runtime.h:336）而发射 block=128，
//   核内 i = blockIdx.x*blockDim.x + threadIdx.x 在 grid≥2 时错位留洞（hv>128 时坏；hv≤128
//   grid=1 幸免）。注册标量 .cl 后 dispatch 1D 折叠 global = gx*128 ≥ hv、i = get_global_id(0)
//   元素级全覆盖 + 界检，几何错位面消除。
// 语义：out[i] = -exp(A_log[i])（原核 -expf；replay/oracle 面均精确 libm，本核 exp() 同面）。
// 可移植性：OpenCL C 1.2 核心。
// ============================================================================

kernel void k_ssm_a_scalar(global const float* A_log, global float* out, int n) {
    const int i = get_global_id(0);
    if (i >= n) return;
    out[i] = -exp(A_log[i]);
}