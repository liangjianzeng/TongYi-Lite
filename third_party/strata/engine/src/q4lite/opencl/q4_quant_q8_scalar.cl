// q4_quant_q8_scalar.cl — WP2.3 F1 批次二：Q8_1 量化的可移植标量变体（一个 work-item 一个 128 块）。
// ============================================================================
// 转写来源（CUDA 原核）：
//   kernel 体   = src/q4lite/q4_moe.cu:1221-1229（k_quant_q8，template<bool FWHT> 两实例化）
//   发射点      = src/q4lite/q4_moe.cu:1364（fwht=true）/ :1368（fwht=false）；launcher quant_q8 :1361-1370；
//                 几何 <<< (n128+3)/4, 128 >>>（每 block 4 warp × 32 lane，lane 持 4 元素 = 128 元素/块）
//   decode 流水线位置 = src/q4lite/q4_moe.hpp:12「fwht128 ... or quant_q8(x -> q [N, D/64], fwht = true)
//                 (Q8_1 + dp4a)」——k_fwht128（试点，批次一）之后的第二级。
//   device 助手 = src/ling32/ling32_dev.cuh:38-55（dk::fwht128_warp，FWHT 腿）+ :151-176（dk::q8_store_warp）
//   Q8Blk 布局  = src/ling32/ling32_kernels.hpp:115-120（int8 qs[64] + float d + float s = 72 B，
//                 static_assert :119）；CPU 侧 Q8Block 同布局（src/q4lite/q4_moe_cpu.hpp:25-29，
//                 static_assert :29「the layout of the GPU's Q8Blk (72 B)」）——两侧逐字节同构。
// CPU oracle（位一致参照）：
//   src/q4lite/q4_moe_cpu.cpp:195-211（strata::q4lite::cpu::quant_q8，64-wide Q8_1 块，契约 K%64==0）；
//   FWHT 腿 = 先 :213-226（cpu::fwht128，含 kNorm128 归一）再 quant_q8——契约 = q4_moe_cpu.hpp:41-42。
//   GPU/CPU 公式一致性 = ling32_dev.cuh:150 注释「the CPU quantize_q8_1_g64, step for step」：
//   amax = fmax 链（max 精确、与序无关——GPU warp 蝶形 off=8..1 over 16 lane 与 CPU 顺序链同值）、
//   d = amax/127.0f、inv = (d>0)?1/d:0、q = rint(v*inv) 钳位 [-127,127]（__float2int_rn = 就近取偶
//   = std::nearbyint 默认模式）、qsum = 整数和（精确）、s = d * (float)qsum——两侧同公式。
// rint/nearbyint 映射（设备实证面，wp23_pilot2 --probe-math）：CPU oracle 用 std::nearbyint
//   （q4_moe_cpu.cpp:203，默认 FE_TONEAREST = 就近取偶）；OpenCL 面 nearbyint **不可用**——
//   host NVIDIA 实测「ptxas fatal: Unresolved extern function 'nearbyint'」（2026-12-12 probe-math
//   入册）→ 本变体用 rint（OpenCL 核心，同设备实测 OK）：rint = 按当前舍入模式取整，设备缺省
//   模式 = 就近取偶（NVIDIA/Adreno 同；与 std::nearbyint 默认模式、CUDA __float2int_rn 同值）；
//   rint 与 nearbyint 唯一差异 = inexact 异常旗标（非数值）。对拍 = 实证验证面（精确 .5 命中即
//   舍入模式分歧，FAIL 分布会暴露——判据位 Exact 不掩盖）。
// 语义（本变体 = 标量腿，逐字镜像 CPU 循环）：
//   fwht=1：v[128] = FWHT128(x[blk*128..+128]) * kNorm128（蝶形 h=1..64 逐字镜像 q4_moe_cpu.cpp:217-223，
//   归一 :224，常数 kNorm128 = q4_codec.hpp:40），随后量化；fwht=0：直接量化。
//   量化（每 64 块 b ∈ {0,1}）：amax = 0.0f 起 fmax 链（:197-198 逐字）→ d（:199）→ inv（:200）→
//   q = 钳位((int)nearbyint(v*inv))（:203-204）→ qs/qsum（:205-206）→ out.d = d（:208）、
//   out.s = d * (float)qsum（:209）。runtime int fwht 旗标 = template<bool FWHT> 两实例化的标量等价
//   （旗标只切换蝶算段是否执行，量化段两侧同码——位语义无分支风险）。
// 已知 UB 边（如实登记，不隐藏）：NaN/inf 派生值的 float→int 转换在 C++（static_cast<int>）与
//   OpenCL C 双侧皆未定义——行类 6（显式 NaN/±inf 注入，idx 0,1,64,65,127）命中此边：
//   CPU 实测形态 = x86-64/aarch64 cvttsd2si 型 INT_MIN → 钳位 -127；设备实测形态由对拍回带。
//   对拍判据把该边面从 gating 排除、分布如实报告（= docs/WP2.3_F1批次二_20261212.md §3）；
//   有限输入（含 ±1e37 / ±0 / 小尺度 / 大尺度 / 混合尺度）不命中此边，全部门控。
// 除法语义映射（设备实证，2026-12-12 host 取证 + probe-semantics 入册）：CUDA/CPU 原式 = IEEE 除
//   （ling32_dev.cuh:156 amax/127.0f、:159 inv=1/d；q4_moe_cpu.cpp:199-200 同）。host NVIDIA OpenCL 面
//   实测设备 `/` **非一致 IEEE**：amax/127 在常数除与 kernel 参数除两种形态下皆 = 递归乘双舍入结果
//   （0x376bf044 ≠ IEEE 0x376bf045；取证 = /tmp/wp23b_forensics.cpp 位型逐位吻合 d_recip32；
//   probe-semantics：1/7、1/3 恰中 IEEE 属巧合，除数形态不是判据）→ 本变体用 q4_div_ocl：
//   设备近似除 seed + fma NR 精化 + 精确残差 + Markstein 修正 = IEEE 正确舍入商（门控面参数域
//   全正规：d ∈ [0,1.7e35]、inv ∈ [6e-36,1.25e7]，无溢出/次正规边）。域外（inf/nan/0/次正规 b）
//   回退设备除直出 = UB/语义边面（行类 6，报告不入 gating）。对拍 = 验证面；K40 面 = 同判据实测。
// rint/nearbyint 映射（同实证）：probe-semantics host 实测 rint(±63.5/±0.5/±1.5/±2.5/邻值) 全 =
//   RN-even = std::nearbyint 默认模式 ✓（设备 rint 平局面与宿主一致——blk166 型 q 翻转归因 inv 除法
//   非 rint，修正后对拍复验）。
// 可移植性：OpenCL C 1.2 核心（fmax/fabs/rint/fma/isfinite/min/max/(int) 转换/struct——无扩展依赖）；
//   声明面实证 = wp23_pilot2 --probe-math（host + K40 回带入册）。
// 纪律：CL 类型单源 = OpenCL-Headers <CL/cl.h>（审计 §4.1）；本文件是纯 kernel 源，不含 host 面。
// ============================================================================

typedef struct {
    signed char qs[64];
    float d;
    float s;
} Q8BlkOCL;   // 与 CPU Q8Block / GPU Q8Blk 同布局（72 B：qs[64] @0 + d @64 + s @68，自然对齐 4，无填充）

// q4_div_ocl — IEEE 正确舍入除（三层域，实证驱动；文件头注「除法语义映射」；与 q4_swiglu_mul_scalar.cl
// 同码同注——两文件除法语义面同型）：
//   (1) a = ±0 → 设备除直出（Markstein 残差失零号，host 冒烟行类 7 实证；quant 面 amax 恒 +0 不命中，
//       守卫为同型防御）；
//   (2) a、b 有限正规、|b| ≤ 2^126（= 1/FLT_MIN，递归 1/b 正规）→ 设备近似除 seed + fma NR +
//       精确残差 + Markstein 修正 = IEEE 正确舍入商；
//   (3) |b| > 2^126：递归 1/b 次正规 → 设备递归 seed 塌缩 0（K40 冒烟 silu 饱和尾面实证）→
//       a、b 同步 2 的幂缩放（缩放精确、商不变）入域 (2)；a 保持正规守卫，否则回退设备除。
//   quant 面参数域：d = amax/127（b = 127）、inv = 1/d（b = d ≤ 1.7e35 < 2^126）——域 (2) 直达；
//   域外（inf/nan/0/次正规）回退设备除直出 = UB/语义边面（报告不入 gating）。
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
    const float e = fma(-b, q0, a);                // 精确残差 a - b*q0（fma 单次舍入内精确）
    return fma(e, r, q0);                          // Markstein 修正商 = IEEE 正确舍入
}

// d127 = 除数 127.0f 经 kernel 参数传入（值 = 原式常数，语义不变；q4_div_ocl 内 b 为运行值，
// 编译器无从强度归约——文件头注「除法语义映射」）
kernel void k_quant_q8_scalar(global const float* x, global Q8BlkOCL* out, int n128, int fwht, float d127) {
    const int blk = get_global_id(0);
    if (blk >= n128) return;
    const size_t base = (size_t)blk * 128;
    float v[128];
    for (int i = 0; i < 128; ++i) v[i] = x[base + i];
    if (fwht) {
        // 蝶形 stage h = 1..64，序与 CPU oracle（q4_moe_cpu.cpp:217-223）逐字同 + 归一（:224）
        for (int h = 1; h < 128; h <<= 1) {
            for (int i = 0; i < 128; i += 2 * h) {
                for (int j = i; j < i + h; ++j) {
                    const float a = v[j];
                    const float c = v[j + h];
                    v[j] = a + c;
                    v[j + h] = a - c;
                }
            }
        }
        const float kNorm = 0.08838834764831845f;   // kNorm128, q4_codec.hpp:40
        for (int i = 0; i < 128; ++i) v[i] = v[i] * kNorm;
    }
    // 量化：两个 64 块，逐字镜像 CPU quant_q8 循环（q4_moe_cpu.cpp:196-209）
    for (int b = 0; b < 2; ++b) {
        const size_t vb = (size_t)b * 64;
        float amax = 0.0f;
        for (int i = 0; i < 64; ++i) amax = fmax(amax, fabs(v[vb + i]));
        const float d = q4_div_ocl(amax, d127);                          // CPU :199 amax/127.0f（IEEE 除映射）
        const float inv = (d > 0.0f) ? q4_div_ocl(1.0f, d) : 0.0f;       // CPU :200 (d>0)?1/d:0
        Q8BlkOCL* ob = out + (size_t)blk * 2 + b;
        int qsum = 0;
        for (int i = 0; i < 64; ++i) {
            int q = (int)rint(v[vb + i] * inv);   // CPU = std::nearbyint（:203）；nearbyint OpenCL 面不可用 → rint 映射（文件头注）
            q = max(-127, min(127, q));
            ob->qs[i] = (signed char)q;
            qsum += q;
        }
        ob->d = d;
        ob->s = d * (float)qsum;
    }
}