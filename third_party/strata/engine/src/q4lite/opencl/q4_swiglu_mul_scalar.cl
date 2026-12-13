// q4_swiglu_mul_scalar.cl — WP2.3 F1 批次二：逐元素 SwiGLU（silu(g) * u）标量变体。
// ============================================================================
// 转写来源（CUDA 原核）：
//   kernel 体   = src/q4lite/q4_moe.cu:1663-1666（k_swiglu_mul：out[i] = q4_swiglu(g[i], u[i], 0.0f, 0)）
//   发射点      = src/q4lite/q4_moe.cu:1668（<<< (n+255)/256, 256 >>>），launcher swiglu_mul；
//                 调用面 = src/q4lite/q4_engine.cu:1368「verify & prefill batches: tensor-core GEMMs
//                 + SwiGLU」——**非逐 token decode 步**（路径归属如实登记，批次二文档 §1）。
//   数学源      = src/q4lite/q4_codec.hpp:44-64（q4_expf）、:66（q4_silu）、:68-74（q4_swiglu）——
//                 Q4_HD 共享头：CPU 专家路（q4_moe_cpu.cpp:245 expert_act / :956 SpecMoeCpuPool）与
//                 GPU kernel（q4_moe.cu:363 k_act / :455 fused / :1665 本核）调用**同一函数** →
//                 本变体逐字镜像该函数 → 与 oracle 同操作序列按构造（oracle = q4_swiglu 本体直调）。
// 位精确论证（对试点否决理由的回应，docs/WP2.3_F1试点_20261212.md §1 被否候选）：
//   试点否决理由 = 「q4_expf 跨设备位风险（自定义 expf 实现，非标准库语义）」——该风险指向的是
//   **用 OpenCL 内置 expf() 替代 q4_expf**（两者实现不同，末位可异）。本变体不使用内置 expf：
//   q4_expf 逐字转写，且 q4_codec.hpp:42-43 注释明示该函数的设计动机 =「the same instruction
//   sequence on the host and in the kernels (CUDA's expf and the C library's differ in the last
//   bit now and then), so the CPU expert and the GPU experts agree bit for bit through the SwiGLU」
//   ——即上游已按 host/device 位一致设计。操作面全为 IEEE 确定运算：+、-、*、fma（OpenCL fma =
//   correctly rounded，与 CUDA fmaf 同语义）、floor（精确）、比较、位级 scale（as_float 位重解释
//   = union 位转写）。无超越函数调用面、无重排、无 fast-math。对拍 = 实证验证面（host + K40）。
// 除法语义映射（设备实证，2026-12-12 host 入册；同 q4_quant_q8_scalar.cl「除法语义映射」注）：
//   q4_codec.hpp:66 q4_silu 含**运行时分母除** x/(1+q4_expf(-x))；host NVIDIA OpenCL 面实测设备 `/`
//   非一致 IEEE（冒烟 2141/16384 元素 1-2 ULP 失配、max_ulp=2；probe-semantics：除数形态非判据，
//   1/7、1/3 恰中属巧合）→ silu 分母除经 q4_div_ocl（设备近似除 seed + fma NR + 精确残差 +
//   Markstein 修正 = IEEE 正确舍入商）。域条件三层（K40 冒烟驱动增补）：分母 = inf（g < -88.7228 →
//   exp = inf → IEEE x/inf = ±0）与 a = ±0（Markstein 残差失零号，host 冒烟行类 7 实证 147 失配）走
//   守卫/域外回退设备除直出；**分母 > 2^126**（g ∈ ~[-88.7, -88.0) 饱和尾面：exp(-g) ∈ (8.5e37, 3.4e38]）
//   时递归 1/b 次正规 → 设备递归 seed 塌缩 0（K40 冒烟实证：oracle ~1e-34..1e-37、got ±0、9 腿 FAIL）
//   → q4_div_ocl 第 (3) 层 2 的幂同步缩放 a、b（精确、商不变）入 Markstein 域。除 exp/silu 外无其余
//   除面（q4_expf 纯 +-*/fma/floor）。修复后对拍 = 验证面（host + K40 全矩阵复跑）。
// OpenCL 映射（逐行对应）：fmaf→fma、floorf→floor、union{uint32_t u; float f;}→as_float/as_uint、
//   fminf/fmaxf→fmin/fmax（lim>0 分支——k_swiglu_mul 实例化恒 lim=0.0f → 该分支死码，为保真转写；
//   后续批次 k_act/k_fused 用变量 lim/post_silu（q4_moe.cu:363/:455）时才活）。
// 语义：out[i] = q4_silu(g[i]) * u[i] = (g[i] / (1 + q4_expf(-g[i]))) * u[i]（lim=0 路，q4_codec.hpp:73）。
//   q4_expf 边界（:45-47）：NaN → 返 NaN（x==x 假）；x > 88.7228 → +inf；x < -87.3365 → 0。
//   行类 4/5（±1e37）→ silu 饱和面（±inf / ∓0.0 生成）与溢出 inf*u 皆 IEEE 确定 → 双侧同值；
//   行类 6（NaN/±inf 注入）→ NaN==NaN payload-agnostic 判据面（无 float→int 转换 = 无 quant_q8 的 UB 边）。
// 可移植性：OpenCL C 1.2 核心（fma/floor/as_float/fmin/fmax/isfinite/fabs/比较——无扩展依赖）；
//   声明面实证 = wp23_pilot2 --probe-math（host + K40 回带入册）。
// 纪律：CL 类型单源 = OpenCL-Headers <CL/cl.h>（审计 §4.1）；本文件是纯 kernel 源，不含 host 面。
// ============================================================================

inline float q4_expf_ocl(float x) {
    if (!(x == x)) return x;                                        // q4_codec.hpp:45（NaN → 返 NaN）
    if (x > 88.7228f) return as_float(0x7F800000u);                 // :46（union 位转写 → as_float）
    if (x < -87.3365f) return 0.0f;                                 // :47
    const float z = fma(x, 1.44269504088896341f, 0.5f);             // :48（fmaf → fma）
    float n = floor(z);                                             // :49（floorf → floor）
    float r = fma(-n, 0.693359375f, x);                             // :50
    r = fma(-n, -2.12194440e-4f, r);                                // :51
    float y = 1.9875691500E-4f;                                     // :52（Cephes 系数逐字）
    y = fma(y, r, 1.3981999507E-3f);                                // :53
    y = fma(y, r, 8.3334519073E-3f);                                // :54
    y = fma(y, r, 4.1665795894E-2f);                                // :55
    y = fma(y, r, 1.6666665459E-1f);                                // :56
    y = fma(y, r, 5.0000001201E-1f);                                // :57
    const float rr = r * r;                                         // :58
    y = fma(y, rr, r);                                              // :59
    y = y + 1.0f;                                                   // :60
    const int ni = (int)n;                                          // :61（static_cast<int> → (int)）
    return y * as_float((uint)(ni + 127) << 23);                    // :62-64（sc.u = (uint32)(ni+127)<<23 → as_float）
}

// q4_div_ocl — IEEE 正确舍入除（三层域，实证驱动；文件头注「除法语义映射」）：
//   (1) a = ±0 → 设备除直出（Markstein 残差失零号，host 冒烟行类 7 实证 147 失配）；
//   (2) a、b 有限正规、|b| ≤ 2^126（= 1/FLT_MIN，递归 1/b 正规）→ 设备近似除 seed + fma NR +
//       精确残差 + Markstein 修正 = IEEE 正确舍入商；
//   (3) |b| > 2^126：递归 1/b 次正规 → 设备递归 seed 塌缩 0（K40 冒烟 silu 饱和尾面实证：
//       oracle ~1e-34..1e-37、got ±0、9 腿 FAIL）→ a、b 同步 2 的幂缩放（缩放精确、商不变）
//       入域 (2)；缩放中 a 保持正规（守卫），否则回退设备除（域外面，报告）。
//   域外（inf/nan/0/次正规操作数）一律回退设备除直出 = UB/语义边面（报告不入 gating）。
static inline float q4_div_ocl(float a, float b) {
    const float FLT_MIN_NORMAL = 1.17549435e-38f;
    const float RCP_LIM = 8.50705917e37f;   // 2^126 = 1/FLT_MIN_NORMAL
    if (a == 0.0f) return a / b;
    if (!isfinite(a) || !isfinite(b)) return a / b;
    if (fabs(b) < FLT_MIN_NORMAL) return a / b;
    if (fabs(a) < FLT_MIN_NORMAL) return a / b;
    if (fabs(b) > RCP_LIM) {
        float aa = a, bb = b;
        while (fabs(bb) > RCP_LIM && fabs(aa) >= 4.0f * FLT_MIN_NORMAL) {
            aa *= 0.5f;   // 2 的幂缩放：精确（aa、bb 均正规域）
            bb *= 0.5f;
        }
        if (fabs(bb) > RCP_LIM) return a / b;   // a 不可再缩（域外）
        a = aa;
        b = bb;
    }
    float r = 1.0f / b;                            // 设备近似递归（seed）
    r = fma(r, fma(-b, r, 1.0f), r);               // NR 精化（r 相对误差 ≤1 ULP）
    const float q0 = a * r;                        // 近似商
    const float e = fma(-b, q0, a);                // 精确残差 a - b*q0
    return fma(e, r, q0);                          // Markstein 修正商 = IEEE 正确舍入
}

inline float q4_silu_ocl(float x) { return q4_div_ocl(x, 1.0f + q4_expf_ocl(-x)); }   // q4_codec.hpp:66 逐字（除 → IEEE 正确舍入映射，文件头注）

inline float q4_swiglu_ocl(float g, float u, float lim, int post_silu) {     // q4_codec.hpp:68-74 逐字
    if (lim > 0.0f) {
        const float gg = post_silu ? fmin(q4_silu_ocl(g), lim) : q4_silu_ocl(fmin(g, lim));
        return gg * fmax(-lim, fmin(u, lim));
    }
    return q4_silu_ocl(g) * u;
}

// CUDA 原核参数 = size_t n（q4_moe.cu:1663）；OpenCL C kernel 参数面**不容 size_t**（host 实测
// 「cannot have argument whose type is, or contains, type size_t」——2026-12-12 冒烟入册）→
// 映射 ulong（同宽 8 B，arm64 宿主 sizeof 同；kernel 体内仍按 size_t 算术）。
kernel void k_swiglu_mul_scalar(global const float* g, global const float* u, global float* out, ulong n) {
    const size_t i = (size_t)get_global_id(0);
    if (i < (size_t)n) out[i] = q4_swiglu_ocl(g[i], u[i], 0.0f, 0);   // q4_moe.cu:1664-1665 逐字（lim=0/post_silu=0 实例化）
}