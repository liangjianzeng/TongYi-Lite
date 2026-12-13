// q4_gate_scalar.cl — gate（native QSA 输出门控：attn * sigmoid(q gate)）的标量转写。a3-route-gemv 批 2026-12-13。
// ============================================================================
// 转写来源（CUDA 原核）：
//   kernel 体 = src/kernels/cuda/native_qsa.cu:94-102（gate：i = blockIdx.x*blockDim.x + threadIdx.x；
//              i >= n_head*head_dim 即 return；head = i/head_dim、channel = i%head_dim；
//              raw = q_full[head*2*head_dim + head_dim + channel]；sigmoid = 1/(1+expf(-raw))；
//              output[i] = attn[i] * sigmoid）
//   发射点   = src/kernels/cuda/native_qsa.cu:160-165（native_qsa_gate_apply：count = head_dim*n_head，
//              gate<<<(count+255)/256, 256>>>，1D grid；shim 发射名 "gate" 实锤
//              build/android-opencl/cpu_shim/native_qsa.cu.cpp:162）
// 几何映射：launch <<< (count+255)/256, 256 >>>（1D）→ dispatch 折叠 global[0] = ((count+255)/256)*256 ≥ count、
//   local[0] = 256 → i = get_global_id(0)（元素级核，与 q4_split_idx_scalar 同模板；越界 no-op）。
// 语义：逐字镜像。expf → exp（OpenCL float 重载核心函数）；sigmoid 表达式同序（1/(1+exp(-raw))）。
//   NaN raw 面：exp(NaN)=NaN → sigmoid=NaN → output=NaN（两侧同；parity 用 NaN-aware 比较）。
//   索引面：head/channel 用 size_t（镜像 std::size_t）；head*2*head_dim 在 int32 域可能溢出
//   （n_head*head_dim ≤ INT_MAX 契约见 elements()），size_t 域 64 位无溢出风险（与 CUDA size_t 同）。
// rb_mask 建议：1<<2（output = 输出参：回读 + 写同步跳；attn/q_full 只读灌入）。
// 可移植性：OpenCL C 1.2 核心。
// ============================================================================

kernel void k_gate_scalar(global const float* attn, global const float* q_full, global float* output,
                         int n_head, int head_dim) {
    const size_t i = get_global_id(0);
    const size_t total = (size_t)n_head * (size_t)head_dim;
    if (i >= total) return;
    const size_t head = i / (size_t)head_dim;
    const size_t channel = i % (size_t)head_dim;
    const float raw = q_full[head * 2u * (size_t)head_dim + (size_t)head_dim + channel];
    const float sigmoid = 1.0f / (1.0f + exp(-raw));
    output[i] = attn[i] * sigmoid;
}