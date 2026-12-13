// ============================================================================
// q4_to_f16_scalar.cl — WP2.3 批次四（lead 自做 2026-12-12 14:5x，agent-26 死面接手）。
// 源核镜像：src/prefill/kernels.cu:3087 to_f16_kernel（CUDA 面 = hf(x) =
// __half_as_ushort(__float2half_rn(x))，kernels.cu:58）。
//
// 除法语义映射同族注记（q4_swiglu_mul_scalar.cl 文件头注模式）：host NVIDIA OpenCL 面
// 设备内建转换/除法非一致 IEEE 实证面（批次二取证）→ 本件用**软件 RN-even fp32→fp16**
// （fp16.h fp16_ieee_from_fp32_value 算法族移植）：
//   - 有限正规/次正规/溢出 = IEEE 754-2008 RN-even（tie-to-even，sticky 位全保留）；
//   - fp32 次正规（e==0）→ ±0（值域 < 2^-126 << fp16 半程 2^-25，证毕面）；
//   - inf = inf；nan = sign | 0x7C00 | 0x200 | payload 高 9 位（quiet 化；nan payload 位型
//     = 文档化边界面无 CUDA 依赖——端侧判据 = CPU 软件参考位 Exact + K40 设备复验，
//     用户裁决注记 2026-12-12 14:5x：移植判据不走 CUDA 面）。
// 几何忠实原核：element-wise（<<<grid, block>>> 任意 → 1 线程/元素 + 界检，
//   swiglu 同构面；kernel 参数 size_t 不容 → ulong 映射同批次二注记）。
// 可移植性：OpenCL C 1.2 核心（as_uint/位运算/(int)/(ushort) 转换——无扩展依赖）。
// ============================================================================

static inline ushort q4_f32_to_f16_rn(float f) {
    const uint u = as_uint(f);
    const uint s = (u >> 16) & 0x8000u;
    const int e = (int)((u >> 23) & 0xFFu);
    const uint m = u & 0x7FFFFFu;
    if (e == 0xFF) {                                   // inf / nan
        if (m == 0u) return (ushort)(s | 0x7C00u);     // inf
        return (ushort)(s | 0x7C00u | 0x200u | ((m >> 13) & 0x1FFu));  // quiet nan + payload 高 9 位
    }
    if (e == 0) return (ushort)s;                      // fp32 次正规 → ±0（值域证毕面，文件头注）
    const uint frac = m | 0x800000u;                   // 24 位有效数（bit23 = 隐含 1）
    int e16 = e - 112;                                 // fp16 指数域候选（e - 127 + 15）
    if (e16 >= 0x1F) return (ushort)(s | 0x7C00u);     // e ≥ 143 → 值 ≥ 65536 > 65520 半程 → inf
    if (e16 > 0) {                                     // 正规 fp16：13 位舍入（RN-even + sticky 全保留）
        const uint rem = frac & 0x1FFFu;
        uint h = frac >> 13;
        if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) h++;
        if (h == 0x800u) { h = 0u; e16++; }            // 尾数进位 → 指数 +1
        if (e16 >= 0x1F) return (ushort)(s | 0x7C00u); // 进位溢出 → inf（65520 半程 tie-to-even 面）
        return (ushort)(s | ((uint)e16 << 10) | (h & 0x3FFu));   // 尾数域仅 10 位：掩掉隐含 1（h bit10）
    }
    // 次正规/零域（e16 ≤ 0，即 e ≤ 112）：fp16 次正规量化子 = 2^-24。
    // value = frac × 2^(e-150)；k = value / 2^-24 = frac × 2^(e-126) = frac >> shift，shift = 126-e ∈ [14,125]。
    // RN-even：k0 = floor，rem = frac mod 2^shift，rem > 半程 或 (==半程 且 k0 奇) 则进一。
    const int shift = 126 - e;
    uint k;
    if (shift >= 25) {
        // t = frac/2^shift ≤ (2^24-1)/2^25 < ½ → 必舍 0（并避开 shift≥32 的 1u<<shift UB——批次四首败根因）
        k = 0;
    } else {
        const uint k0 = frac >> shift;                    // shift ∈ [14,24]，移位安全
        const uint rem = frac & ((1u << shift) - 1u);
        const uint hbit = 1u << (shift - 1);              // 半程位（`half` 是 OpenCL C 内建类型名，避用）
        k = k0;
        if (rem > hbit || (rem == hbit && (k & 1u))) k++;
    }
    if (k >= 0x400u) return (ushort)(s | 0x0400u);        // 进位到最小正规数
    return (ushort)(s | k);
}

kernel void k_to_f16_scalar(global const float* x, global ushort* y, ulong n) {
    const size_t i = (size_t)get_global_id(0);
    if (i >= (size_t)n) return;
    y[i] = q4_f32_to_f16_rn(x[i]);
}