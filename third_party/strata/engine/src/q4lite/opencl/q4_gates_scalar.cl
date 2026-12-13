// q4_gates_scalar.cl — gates_kernel 的可移植标量变体（1 work-item 1 元素）。
// ============================================================================
// 转写来源：src/q4lite/q4_gdn.cu:38-47（gates_kernel；发射 q4_gdn.cu:131
//   gates()：<<<(total+127)/128, 128>>>，total = N*hv，发射名 "gates_kernel"）。
// 源码审计注记：本核**无 shfl/shared/syncthreads**（纯元素级）——replay 坏面在几何：
//   blockDim 缺省 32（cpu_compat/cuda_runtime.h:336）vs 发射 block=128，total>~160 时
//   i = blockIdx.x*blockDim.x + threadIdx.x 留洞（gate/beta 尾段 stale）。注册后 dispatch
//   折叠 global = gx*128 ≥ total、i = get_global_id(0) 全覆盖 + 界检。
// 语义镜像（:40-46 逐式）：h = i % hv；v = a[i] + dt[h]；sp = v>20 ? v : log1p(exp(v))
//   （F.softplus）；gate[i] = sp*ssm_a[h]；beta[i] = 1/(1+exp(-b[i]))。
//   q4_gdn.cu 不在 Q4_MIXER_FASTMATH 名单 → 原核 expf/log1pf 为精确 libm 面；本核 exp/log1p
//   与 oracle（expf/log1pf）同精确面。
// 可移植性：OpenCL C 1.2 核心。
// ============================================================================

kernel void k_gates_scalar(global const float* a, global const float* b,
                           global const float* dt, global const float* ssm_a,
                           global float* gate, global float* beta, int hv, int total) {
    const int i = get_global_id(0);
    if (i >= total) return;
    const int h = i % hv;
    const float v = a[i] + dt[h];
    const float sp = v > 20.0f ? v : log1p(exp(v));
    gate[i] = sp * ssm_a[h];
    beta[i] = 1.0f / (1.0f + exp(-b[i]));
}