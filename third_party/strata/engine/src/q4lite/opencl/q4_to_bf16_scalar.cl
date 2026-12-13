// ============================================================================
// q4_to_bf16_scalar.cl — WP2.3 批次四（lead 自做 2026-12-12 15:0x，agent-28 死面接手）。
// 源核镜像：src/prefill/kernels.cu:3099 to_bf16_kernel（act16(x) + bf_lo(x, h)）。
//   act16 面注记：kernels.cu:98 非 HIP 路 = bf(f)（g_act_f16 旗标 = HIP 专属面，端侧 OpenCL 档
//   不涉 HIP → 转写 bf 面）；bf = kernels.cu:47-53 逐字（NaN quiet 化 + RN-even 截断）；
//   bf_lo = kernels.cu:56 逐字（bf(f - as_float(hi<<16))）。
// 判据面注记（用户裁决 2026-12-12 15:0x）：移植判据不走 CUDA 面 = CPU/host 软件参考位 Exact
//   + K40 设备复验。本件全位运算（as_uint/加减/移位）= 位 Exact 无歧义面。
// 几何忠实原核：element-wise 1 线程/元素 + 界检（swiglu 同构）；n 映射 ulong（批次二注记）。
// 可移植性：OpenCL C 1.2 核心（as_uint/as_float/位运算——无扩展依赖）。
// ============================================================================

static inline ushort q4_bf_ocl(float f) {
    uint u = as_uint(f);
    // NaN quiet 化（kernels.cu:49-50 逐字：rounding add 会把 NaN 带进 -0/inf）
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (ushort)((u >> 16) | 64u);
    u += 0x7FFFu + ((u >> 16) & 1u);   // RN-even 截断（kernels.cu:51）
    return (ushort)(u >> 16);
}
static inline ushort q4_bf_lo_ocl(float f, ushort hi) {
    return q4_bf_ocl(f - as_float((uint)hi << 16));   // kernels.cu:56 逐字
}

kernel void k_to_bf16_scalar(global const float* x, global ushort* y, global ushort* ylo, ulong n) {
    const size_t i = (size_t)get_global_id(0);
    if (i >= (size_t)n) return;
    const ushort h = q4_bf_ocl(x[i]);
    y[i] = h;
    if (ylo) ylo[i] = q4_bf_lo_ocl(x[i], h);
}