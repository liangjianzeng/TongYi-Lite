// q4_steps_scalar.cl — steps_kernel（attention step 记录表）的标量转写。a3-route-gemv 批 2026-12-13。
// ============================================================================
// 转写来源（CUDA 原核）：
//   kernel 体 = src/q4lite/q4_attn.cu:165-174（steps_kernel：t = blockIdx.x*blockDim.x + threadIdx.x；
//              n_kv = pos0+t+1；r = steps + t*K::kStepCount；r[kStepPos]=pos0+t、r[kStepNKv]=n_kv、
//              r[kStepNBid]=n_kv/ixb、r[kStepWidth]=min(n_kv, budget + n_kv%ixb)）
//   发射点   = src/q4lite/q4_attn.cu:176（upload_steps：<<<(N+127)/128, 128>>>，1D grid）
//   常量面   = K::kStepCount=4 / kStepPos=0 / kStepNKv=1 / kStepNBid=2 / kStepWidth=3
//              （q4_sealkv_bw.cu:17-20 constexpr + q4_qsa_two_pass.cuh:376-378 消费面同构）
// 几何映射：launch <<< (N+127)/128, 128 >>>（1D）→ dispatch 折叠 global[0] = ((N+127)/128)*128 ≥ N、
//   local[0] = 128 → t = get_global_id(0)，t >= N 即 return no-op（多余 work-item 无副作用，
//   与 q4_split_idx_scalar / q4_gamma_scalar 同模板）。
// 语义：逐字镜像（整数核，位精确）；min 用 OpenCL 核心整型 min(int,int)。
// rb_mask 建议：1<<0（steps = 输出参：回读；pos0/budget/ixb/N 标量不敏感）。
// 可移植性：OpenCL C 1.2 核心。
// ============================================================================

kernel void k_steps_scalar(global int* steps, int N, int pos0, int budget, int ixb) {
    const int t = get_global_id(0);
    if (t >= N) return;
    const int n_kv = pos0 + t + 1;
    global int* r = steps + (size_t)t * 4u;   // K::kStepCount = 4
    r[0] = pos0 + t;                          // kStepPos
    r[1] = n_kv;                              // kStepNKv
    r[2] = n_kv / ixb;                        // kStepNBid
    r[3] = min(n_kv, budget + n_kv % ixb);    // kStepWidth
}