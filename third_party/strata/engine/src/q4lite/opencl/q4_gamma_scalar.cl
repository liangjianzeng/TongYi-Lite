// ============================================================================
// q4_gamma_scalar.cl — WP2.3 F1 批次五（lead 自做 2026-12-12 15:2x）。
// 源核镜像：src/q4lite/q4_attn.cu:148 gamma_kernel（attn_gamma_1pw 发射 :658，
//   grid=(n+127)/128 block=128）。语义 = RMSNorm gamma scale：out[i] = 1.0f + w[i]
//   （1+γ 参数化，γ 为残差/偏移参量）。
// 判据面注记（用户裁决 2026-12-12 15:0x）：移植判据不走 CUDA 面 = CPU/host 软件参考位 Exact
//   + 设备复验。本件单加（1+w）= IEEE 确定性、位 Exact 无歧义面。
// 几何忠实原核：element-wise 1 线程/元素 + 界检（批次同构 scalar-redundant 面）。
// 可移植性：OpenCL C 1.2 核心（无扩展依赖）。参数面与 CUDA launch 面逐件同构
//   （2026-12-12 参数宽度修复）：n 镜像源签名 int（q4_attn.cu:148；launch 实参 n 为 int，
//   attn_gamma_1pw :658），非 ulong——4B→8B 槽写入行为实现相关、非位 Exact，故禁。
//   计算体不变：out[i] = 1.0f + w[i]，位 Exact。
// ============================================================================

kernel void k_gamma_scalar(global const float* w, global float* out, int n) {
    const size_t i = (size_t)get_global_id(0);
    if (i >= (size_t)n) return;
    out[i] = 1.0f + w[i];
}