// q4_sum_z_scalar.cl — WP2.3 F1 批次二：z-split 固定序归约标量变体（q4_moe.cu 内最小归约面）。
// ============================================================================
// 转写来源（CUDA 原核）：
//   kernel 体   = src/q4lite/q4_moe.cu:1913-1920（k_sum_z；同体第二定义 :2076，逐字同）
//   发射点      = src/q4lite/q4_moe.cu:2027（dense 路）/ :2205 / :2211 / :2243 / :2287
//                 （halo / rdna23-direct 面），几何 <<< (N*rows+255)/256, 256 >>>
//   路径归属    = dense GEMM z-split 归约（q4_moe.cu:1660 节注「dense GEMM on the tensor cores
//                 (q4_prefill.hpp)」）；是否 decode 稠密投影路径 = **未确认**（批次二文档 §1 登记；
//                 本批切面 = 最小归约转写先例，非 decode 门控面）。
// CPU oracle：q4_moe_cpu.cpp **无对应 CPU 体**（z-split 是 GPU GEMM 的 K 向拆分技术，CPU 参考
//   实现无此层——SpecMoeCpuPool 逐 pair 整算）→ 对拍参照 = harness 内联固定序和（3 行，可审计；
//   .cl 逐字镜像 CUDA 原核循环序 → 位精确按构造：纯 fp32 add、无 fma/重排/超越函数面）。
//   该参照的弱于 cpu:: 系 oracle 之处如实登记（批次二文档 §3 判据表注）。
// 语义：out[t*out_stride + r] = part[i] + Σ_{z=1..nz-1} part[z*zstride + i]，其中 i = t*rows + r
//   （part 布局 [nz][N*rows]，zstride = N*rows；out 布局 [N][out_stride]；固定序 = z 升序逐个加）。
//   NaN/inf 行类：add 传播确定性（NaN+x=NaN、inf+(-inf)=NaN、有限+inf=inf 皆 IEEE 确定、同序同值）
//   → 无 quant_q8 那类 float→int UB 边 → 全行类门控。
// 可移植性：OpenCL C 1.2 核心（size_t/加法——无扩展依赖、无数学函数面）。
// 纪律：CL 类型单源 = OpenCL-Headers <CL/cl.h>（审计 §4.1）；本文件是纯 kernel 源，不含 host 面。
// ============================================================================

// CUDA 原核 zstride = size_t（q4_moe.cu:1913）；OpenCL C kernel 参数面不容 size_t（host 实测同
// swiglu 注）→ 映射 ulong（同宽 8 B；kernel 体内仍按 size_t 算术）。
kernel void k_sum_z_scalar(global const float* part, int nz, ulong zstride, int N, int rows, global float* out, int out_stride) {
    const size_t i = (size_t)get_global_id(0);
    if (i >= (size_t)N * (size_t)rows) return;
    const size_t t = i / (size_t)rows;
    const size_t r = i - t * (size_t)rows;
    float a = part[i];
    for (int z = 1; z < nz; ++z) a += part[(size_t)z * (size_t)zstride + i];
    out[t * (size_t)out_stride + r] = a;
}