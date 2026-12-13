// q4_fwht128_scalar.cl — WP2.3 F1 试点：FWHT-128 的可移植标量变体（一个 work-item 一个 128 块）。
// ============================================================================
// 转写来源（CUDA 原核）：
//   kernel 体   = src/q4lite/q4_moe.cu:1230-1238（k_fwht128）
//   发射点      = src/q4lite/q4_moe.cu:1358（k_fwht128<<<(n128+3)/4, 128, 0, s>>>）
//   device 助手 = src/ling32/ling32_dev.cuh:38-55（dk::fwht128_warp，warp 结构版见 q4_fwht128_shfl.cl）
//   归一常数    = kNorm128 = 0.08838834764831845f（src/q4lite/q4_codec.hpp:40）
// CPU oracle（位一致参照）：
//   src/q4lite/q4_moe_cpu.cpp:213-226（strata::q4lite::cpu::fwht128）；
//   契约 = src/q4lite/q4_moe_cpu.hpp:42「per 128-block, K % 128 == 0」。
// 语义：
//   y[blk*128+i] = FWHT128(x[blk*128..+128])[i] * kNorm128。蝶形 h = 1,2,4,...,64：
//   每 stage 对 (j, j+h) 对：v[j] = a+c、v[j+h] = a-c（a = 旧 v[j]、c = 旧 v[j+h]，先读后写）。
//   本变体逐字镜像 CPU 循环（q4_moe_cpu.cpp:217-223）→ 按构造与 oracle 同操作序列
//   （每元素每 stage 恰一次 fp32 add 或 sub，末乘 kNorm128；无 fma、无重排、无超越函数）。
// 可移植性：OpenCL C 1.2 核心（无扩展依赖）——host NVIDIA（无 subgroup 扩展，实测
//   probes/gpu cl_probe 2026-12-12：host 设备扩展表无任何 subgroup 项）与 K90/K40 同编同跑。
// 纪律：CL 类型单源 = OpenCL-Headers <CL/cl.h>（审计 §4.1）；本文件是纯 kernel 源，不含 host 面。
// ============================================================================

kernel void k_fwht128_scalar(global const float* x, global float* y, int n128) {
    const int blk = get_global_id(0);
    if (blk >= n128) return;
    const size_t base = (size_t)blk * 128;
    float v[128];
    for (int i = 0; i < 128; ++i) v[i] = x[base + i];
    // 蝶形 stage h = 1..64，序与 CPU oracle（q4_moe_cpu.cpp:217-223）逐字同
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
    for (int i = 0; i < 128; ++i) y[base + i] = v[i] * kNorm;
}