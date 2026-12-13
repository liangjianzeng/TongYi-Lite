// q4_hc_up_mix_f_scalar.cl — agent-51 次级缺陷 ③（2026-12-13，§4.2-3）：decode 融合 hc 读第三核（t → silu →
// FWHT-128 → up GEMV → sigmoid → 分支均值 → x）的可移植标量变体。
// ============================================================================
// 转写来源（CUDA 原核）：
//   kernel 体   = src/q4lite/q4_hc.cu:426-459（k_hc_up_mix_f，grid D/2 × block 256，8 warp：warp<2 做
//                 silu+FWHT-128 进 trot[256]，warp 2..7 按 dloc/c 做 file-form S8_K 单 superblock GEMV）
//   发射点      = src/q4lite/q4_hc.cu:945（hc_read_fused_f：<<<D/2, 256>>>，N=1 decode 路；无 ABI 改动——
//                 K=rank=256 经 trot[256]/wu 行距 262B 隐含，hc/D/inv_hc/x 全在 launch 实参内）
//   同构参照    = q4_hc_s8_split2f_scalar.cl（同一 262B superblock 解码 + 串行 dot；fp16 解码 helper 同源）
//   FWHT 参照   = q4_fwht128_scalar.cl（蝶形序逐字镜像 CPU oracle q4_moe_cpu.cpp:213-226；≡ dk::fwht128_warp
//                 ling32_dev.cuh:38-55 末乘 kNorm128 的完整 FWHT-128）
// 语义（hc=4 分支、D=2048、rank=256；hc_fused_ok 闸保证，同 q4_hc.cu:851）：
//   1) trot[sl*128+i] = FWHT128(silu(t[sl*128..+128] * inv_hc))[i] * kNorm128（sl=0..1，原核 warp 0/1 路）
//   2) 每位置 d（本变体 1 work-item 1 d；原核 1 block 2 d）：对 c=0..3，row = c*D+d 的 wu 行（单 superblock，
//      K=256）与 trot 点积 → acc_c；x[d] = Σ_c sigmoid(acc_c)·hn[c*D+d] / hc（c 升序定序，原核 part[] 路同序）
//   siluf(x)=x/(1+exp(-x))、sigmoidf(x)=1/(1+exp(-x))（q4_hc.cu:26-27 逐字）。
//   原核归约 = 每 lane 8 码点积 × eff、32-lane 蝶形；本变体 = 每 (sb,g) 64 码串行点积再乘 eff、串行累加
//   （FP 序异 ~1e-6 内，同 k_s8f_scalar.cl 先例）。trot 每 work-item 重算（原核 block 内共享）——标量面
//   2048 work-item × 256 元素，代价可忽略，换无跨 work-item 同步。
// 几何（shim 1D 折叠）：launch grid=D/2、block=256 → global[0]=(D/2)*256 ≥ D；get_global_id(0) 当位置号 d、
//   d ≥ D 即 no-op，每位置恰一 work-item（同 k_s8f_split / k_hc_norm_rot_scalar 模板）。
// 可移植性：OpenCL C 1.2 核心——fp16 D 解码用 as_float/位操作 + ldexp；exp 为核心内建。host NVIDIA（GB10 ICD）
//   与 K90/K40 Adreno 同编同跑。
// 纪律：CL 类型单源 = OpenCL-Headers <CL/cl.h>；本文件是纯 kernel 源，不含 host 面。
// ============================================================================

// fp16（ushort 位型）→ fp32，位操作 + ldexp，OpenCL 核心函数（无 cl_khr_fp16 依赖）。
static inline float q4_f16_to_f32(ushort h) {
    const uint s = ((uint)h >> 15) & 1u;
    const uint e = ((uint)h >> 10) & 0x1Fu;
    const uint m = (uint)h & 0x3FFu;
    if (e == 0u) {
        if (m == 0u) return as_float(s << 31);            // ±0
        const float f = ldexp((float)m, -24);             // 次正规：m * 2^-24（float 内精确）
        return s ? -f : f;
    }
    if (e == 0x1Fu) return as_float((s << 31) | (0xFFu << 23) | (m << 13));   // inf / nan
    return as_float((s << 31) | ((e + 112u) << 23) | (m << 13));              // 正规：指数域 +112（-15+127）
}

// uchar 字节 → int8 值（float），显式符号扩展（规避 char 有义性歧义）。
static inline float q4_u8_s8_f(uchar b) {
    const int v = (int)b;
    return (float)(v < 128 ? v : v - 256);
}

kernel void k_hc_up_mix_f_scalar(global const float* t, global const uchar* wu, global const float* hn,
                                 int hc, int D, float inv_hc, global float* x) {
    const int d = (int)get_global_id(0);
    if (d >= D) return;
    // 1) trot = FWHT-128(silu(t * inv_hc))，两个 128 切片（原核 warp 0/1 路；蝶形序逐字同 q4_fwht128_scalar.cl）
    const float kNorm = 0.08838834764831845f;   // kNorm128, q4_codec.hpp:40
    float trot[256];
    for (int sl = 0; sl < 2; ++sl) {
        for (int i = 0; i < 128; ++i) { const float v = t[sl * 128 + i] * inv_hc; trot[sl * 128 + i] = v / (1.0f + exp(-v)); }
        for (int hh = 1; hh < 128; hh <<= 1) {
            for (int i = 0; i < 128; i += 2 * hh) {
                for (int j = i; j < i + hh; ++j) {
                    const float a = trot[sl * 128 + j];
                    const float c = trot[sl * 128 + j + hh];
                    trot[sl * 128 + j] = a + c;
                    trot[sl * 128 + j + hh] = a - c;
                }
            }
        }
        for (int i = 0; i < 128; ++i) trot[sl * 128 + i] *= kNorm;
    }
    // 2) 每分支 c：wu 行 (c*D+d) 单 superblock（K=rank=256 → nsb=1、行距 262B）GEMV → sigmoid → ×hn → 升序累加
    float sum = 0.0f;
    for (int c = 0; c < 4; ++c) {   // hc == 4（hc_fused_ok 闸）；原核 c = warp&3 四分支同构
        const size_t row = (size_t)c * (size_t)D + (size_t)d;
        const global uchar* sbp = wu + row * 262u;
        const ushort du = (ushort)((ushort)sbp[0] | ((ushort)sbp[1] << 8));   // 小端 fp16 D
        const float Dh = q4_f16_to_f32(du);
        float acc = 0.0f;
        for (int g = 0; g < 4; ++g) {
            const float eff = Dh * ((float)sbp[2 + g] / 255.0f);
            const global uchar* cp = sbp + 6 + g * 64;
            float s = 0.0f;
            for (int j = 0; j < 64; ++j) s += q4_u8_s8_f(cp[j]) * trot[g * 64 + j];
            acc += eff * s;
        }
        sum += (1.0f / (1.0f + exp(-acc))) * hn[(size_t)c * (size_t)D + (size_t)d];
    }
    x[d] = sum / (float)hc;
}