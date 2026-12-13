// ============================================================================
// q4_dequant_q8_0_scalar.cl — WP2.3 批次四（lead 自做 2026-12-12 15:0x）。
// 源核镜像：src/kernels/cuda/quantize_act.cu:116 dequant_q8_0_kernel（QK8_0=32，:39）。
//   块布局 34B = fp16 scale LE 2B + 32×int8；解码 = f32_from_f16（include/strata/kernels/
//   f16_bits.hpp:73-102 逐字镜像，含次正规正确解码面——:80-81 注记「私有副本 flush-to-zero
//   = 100% 相对误差」教训面，本件用规范版不 flush）；值 = (float)(int8_t)q * d 单乘。
// 判据面注记（用户裁决 2026-12-12 15:0x）：移植判据不走 CUDA 面 = CPU/host 软件参考位 Exact
//   + K40 设备复验。解码 = 位运算 + 单乘（IEEE 确定性）= 位 Exact 无歧义面。
// 几何忠实原核：1 线程/块（b = global id + 界检）+ 内层 32 循环逐字。
// 可移植性：OpenCL C 1.2 核心（as_float/位运算/while——无扩展依赖）。
// ============================================================================

static inline float q4_f32_from_f16_ocl(ushort h) {
    const uint sign = (uint)(h & 0x8000u) << 16;
    const uint ex = (h >> 10) & 0x1Fu, man = h & 0x3FFu;
    uint out;
    if (ex == 0u) {
        if (man == 0u) {
            out = sign;
        } else {
            uint m = man;
            int s = 0;
            while ((m & 0x400u) == 0u) { m <<= 1; ++s; }
            out = sign | ((uint)(113 - s) << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (ex == 31u) {
        out = sign | 0x7F800000u | (man << 13);
    } else {
        out = sign | ((ex - 15u + 127u) << 23) | (man << 13);
    }
    return as_float(out);
}

kernel void k_dequant_q8_0_scalar(global const uchar* blocks, global float* x, ulong n_blocks) {
    const size_t b = (size_t)get_global_id(0);
    if (b >= (size_t)n_blocks) return;
    global const uchar* blk = blocks + b * 34;
    const ushort dbits = (ushort)(blk[0] | ((uint)blk[1] << 8));
    const float d = q4_f32_from_f16_ocl(dbits);
    global float* out = x + b * 32;
    for (int i = 0; i < 32; ++i) {
        const int qraw = (int)blk[2 + i];
        const int q = qraw > 127 ? qraw - 256 : qraw;   // (int8_t) 显式符号扩展（ple 同构面）
        out[i] = (float)q * d;
    }
}