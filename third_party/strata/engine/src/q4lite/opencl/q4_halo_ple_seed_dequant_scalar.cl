// q4_halo_ple_seed_dequant_scalar.cl — WP2.3 F1 批次三：PLE 热种子 Q8_0 反量化 k_halo_ple_seed_dequant 的标量变体。
// ============================================================================
// 转写来源（CUDA 原核，逐字镜像）：
//   kernel 体   = src/q4lite/q4_engine.cu:229-240（k_halo_ple_seed_dequant）
//   发射点      = src/q4lite/q4_engine.cu:1770 / :1779（<<<total_h, ple_seed_head_dim>>>；PLE 热种子
//                 命中时 device 侧直接反量化 Q8_0 种子行 → ple_emb，免 host gather；STRATA_HALO_Q4）
//   数据布局    = Q8_0 行：每 32 元素一组 = 34 字节块 [fp16 scale (LE uint16) | 32 × int8]；
//                 row_bytes = 组数 × 34；seed_idx[slot] = 种子行号（< 0 = 跳过，host 侧补路 :1773-1780）
//   语义        = ple_emb[slot][d] = fp16_to_float(scale_bits) × (float)(int8)q[d]（d 所在组的 scale）
// CPU oracle（位一致参照）：host 侧 fp16→fp32（精确，ldexp 双精度构造，独立于 .cl 位操作实现）+
//   int8 符号扩展 + 单乘（IEEE）——harness 内联（无既有 cpu:: 体；PLE 种子反量化是 halo 快路专用）。
// 语义保真（逐条）：
//   1. fp16→fp32 解码（__half2float(__ushort_as_half(dh))，:237-238）= IEEE-754 binary16 → binary32
//      **精确**转换（fp16 值域 ⊂ fp32，无舍入）。OpenCL 侧 = 手写位操作逐位重建（pure OpenCL C 1.2
//      核心，**不依赖 cl_khr_fp16 扩展**——批次一/二 scalar 腿「无扩展依赖」先例延续）：
//        · exp==0x1F：inf（mant==0）/ nan（mant!=0）→ sign | 0x7F800000 | (mant << 13)（nan payload
//          保留；判据 NaN==NaN payload-agnostic、inf 同号同位）。
//        · 0 < exp < 0x1F（正规数）：fp32 指数域 = exp + (127-15) = exp + 112，尾数 = mant << 13。
//        · exp==0 && mant==0：±0 → sign。
//        · exp==0 && mant!=0（次正规）：值 = mant × 2^-24；规范化（msb 位 p = mant 最高 1 位）→
//          fp32 指数域 = p + 103、尾数 = (mant - 2^p) << (23 - p)。（推导：mant×2^-24 =
//          (1 + rest/2^p)×2^(p-24)，rest = mant - 2^p。）
//      host oracle 用独立方法（ldexp 双精度精确构造）交叉验证位一致 → 两实现互证。
//   2. int8 符号扩展：CUDA (int8_t)bp[2+l]（uint8 字节按二补数重解释为有符号）；OpenCL 侧 = 显式算术
//      符号扩展（q = (int)byte; q > 127 ? q - 256 : q），等价且避开 unsigned→signed 转换的
//      implementation-defined 面（登记映射）。
//   3. 单乘 sc × q：IEEE fp32 乘（确定性）。逐字镜像 :239。
//   4. seed_idx[slot] < 0 早退（:234-235）逐字镜像（host 侧已补路，device 跳过该行）。
// 可移植性：OpenCL C 1.2 核心（as_float/位运算/uchar 内建；无 cl_khr_fp16 依赖——手写 fp16 解码）。
//   几何忠实原核：<<<total_h, head_dim>>> → OpenCL 1D ndrange global=(nslots × head_dim) / local=(head_dim)：
//   每 workgroup = head_dim 线程 = 1 槽，get_group_id(0) = blockIdx.x = slot，get_local_id(0) = threadIdx.x =
//   d ∈ [0, head_dim)。CUDA 原核 d >= head_dim 早退（:235-236）逐字保留（ndrange local = head_dim 精确时
//   不触发，防御性同构）。
// 纪律：不改数学（fp16 精确解码 + int8 扩展 + 单乘）；不改布局（34B 块 / LE scale / 32×int8）；
//   fp16 解码 = 纯位操作（无扩展、无运行时除法、无超越函数 → 位精确可论证 + 双设备实证）。
// ============================================================================

// IEEE-754 binary16 → binary32 精确解码（pure OpenCL C 1.2 核心位操作；host oracle 以 ldexp 双精度互证）。
static inline float half_bits_to_float_ocl(uint h) {
    const uint sign = (h & 0x8000u) << 16;          // bit15 → fp32 bit31
    const uint exp = (h >> 10) & 0x1Fu;             // 5 位指数域（bias 15）
    const uint mant = h & 0x3FFu;                   // 10 位尾数
    uint bits;
    if (exp == 0x1Fu) {
        bits = sign | 0x7F800000u | (mant << 13);   // inf（mant==0）/ nan（mant!=0，payload 保留）
    } else if (exp != 0u) {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);   // 正规数：bias 15 → 127（+112）
    } else if (mant == 0u) {
        bits = sign;                                // ±0
    } else {
        // 次正规：值 = mant × 2^-24；规范化 msb 位 p → fp32 正规数
        uint m = mant;
        uint p = 0;
        uint t = m >> 1;
        while (t != 0u) { t >>= 1; ++p; }           // p = mant 最高 1 位位置（0..9）
        const uint rest = m - (1u << p);
        bits = sign | ((p + 103u) << 23) | (rest << (23 - p));
    }
    return as_float(bits);
}

kernel void k_halo_ple_seed_dequant_scalar(global const uchar* q8_rows, int row_bytes, int head_dim,
                                           global const int* seed_idx, global float* ple_emb) {
    const int slot = get_group_id(0);               // = blockIdx.x（PLE 头槽；1 workgroup = 1 槽）
    const int d = get_local_id(0);                  // = threadIdx.x ∈ [0, head_dim)
    const int idx = seed_idx[slot];
    if (idx < 0) return;                            // 镜像 :234-235（host 侧补路，device 跳过）
    if (d >= head_dim) return;                      // 镜像 :235-236（ndrange 精确时不触发）
    const int b = d >> 5;                           // d 所在 32 元素组
    const int l = d & 31;
    global const uchar* bp = q8_rows + (size_t)idx * (size_t)row_bytes + (size_t)b * 34;   // 34B 块基址
    const uint dh = (uint)bp[0] | ((uint)bp[1] << 8);          // fp16 scale 位（LE uint16），镜像 :237
    const float sc = half_bits_to_float_ocl(dh);               // fp16 → fp32 精确解码，镜像 :238
    const int qraw = (int)bp[2 + l];                            // int8 量化值字节
    const int q = qraw > 127 ? qraw - 256 : qraw;               // 显式符号扩展 = CUDA (int8_t)byte
    ple_emb[(size_t)slot * (size_t)head_dim + d] = sc * (float)q;   // 镜像 :239 单乘
}