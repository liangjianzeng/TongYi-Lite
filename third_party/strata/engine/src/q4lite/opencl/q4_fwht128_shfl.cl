// q4_fwht128_shfl.cl — WP2.3 F1 试点：FWHT-128 的 warp 结构忠实转写变体（subgroup shuffle）。
// ============================================================================
// 转写来源（CUDA 原核，逐行对应）：
//   kernel 体   = src/q4lite/q4_moe.cu:1230-1238（k_fwht128：blk = blockIdx.x*4 + warp；lane = threadIdx.x & 31）
//   发射几何    = src/q4lite/q4_moe.cu:1358（grid (n128+3)/4 × block 128 = 4 warp × 32 lane）
//   蝶算 helper = src/ling32/ling32_dev.cuh:38-55（dk::fwht128_warp：h=1,2 lane 内；h=4..64 跨 lane xor 1..16）
//   归一常数    = kNorm128 = 0.08838834764831845f（src/q4lite/q4_codec.hpp:40）
// 与 CUDA 原核的两处有意差异（语义等价性论证见 docs/WP2.3_F1试点_20261212.md §2）：
//   1) 无早退：CUDA 版 `if (blk >= n128) return;`（q4_moe.cu:1233）在 OpenCL 里改为钳位块号 +
//      条件写回——sub_group_shuffle_* 要求 subgroup 全体 item 一致执行（OpenCL C  spec），
//      早退使尾部 item 缺席 shuffle = 未定义行为。钳位读合法块、尾部 item 不写回，数学不变。
//   2) lane→元素映射用 get_local_id 算术（lane = lid & 31，blk = gid*4 + lid>>5），不依赖硬件
//      subgroup 宽度：xor mask ≤ 16 只动 bit0-4，永不跨 32-lane 块边界 → subgroup 宽 32/64/128
//      下逐元素操作序列相同（K90 原生宽 64，台账 §4 G1 实测；host NVIDIA 无 subgroup 扩展，
//      本变体在 host 档编译失败即如实跳过，见 wp23_pilot.cpp 的 build 阶梯）。
// 可移植性：sub_group_shuffle_xor 需驱动 subgroup shuffle 支持（K90：cl_khr_subgroup_shuffle +
//   cl_qcom_subgroup_shuffle 皆 YES、subgroup canary PASS，probes/gpu/README.md:87-99 实测；
//   K40：qcom-shuffle PASS，台账 §4 G1；host NVIDIA GB10：无 → build FAIL 如实报）。
// 纪律：CL 类型单源 = OpenCL-Headers <CL/cl.h>（审计 §4.1）；本文件是纯 kernel 源，不含 host 面。
// ============================================================================

kernel void k_fwht128_shfl(global const float* x, global float* y, int n128) {
    // workgroup = 128 = 4 块 × 32 lane（忠实 CUDA 发射几何 q4_moe.cu:1358；ndrange 由 host glue 给）
    const int lid = get_local_id(0);
    const int blk = get_group_id(0) * 4 + (lid >> 5);
    const int lane = lid & 31;
    const int cblk = blk < n128 ? blk : n128 - 1;   // 钳位（差异 1）：shuffle 参与安全，尾部不写回
    const size_t base = (size_t)cblk * 128 + lane * 4;
    float v0 = x[base];
    float v1 = x[base + 1];
    float v2 = x[base + 2];
    float v3 = x[base + 3];
    // h=1, h=2：lane 内（ling32_dev.cuh:39-43 逐字）
    const float a0 = v0 + v1;
    const float a1 = v0 - v1;
    const float a2 = v2 + v3;
    const float a3 = v2 - v3;
    v0 = a0 + a2;
    v1 = a1 + a3;
    v2 = a0 - a2;
    v3 = a1 - a3;
    // h=4..64：跨 lane，xor mask 1..16（元素距 = 4*mask；ling32_dev.cuh:44-52 逐字）
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const int upper = (lane & mask) != 0 ? 1 : 0;
        const float p0 = sub_group_shuffle_xor(v0, (uint)mask);
        const float p1 = sub_group_shuffle_xor(v1, (uint)mask);
        const float p2 = sub_group_shuffle_xor(v2, (uint)mask);
        const float p3 = sub_group_shuffle_xor(v3, (uint)mask);
        v0 = upper ? (p0 - v0) : (v0 + p0);
        v1 = upper ? (p1 - v1) : (v1 + p1);
        v2 = upper ? (p2 - v2) : (v2 + p2);
        v3 = upper ? (p3 - v3) : (v3 + p3);
    }
    const float kNorm = 0.08838834764831845f;   // kNorm128, q4_codec.hpp:40
    if (blk < n128) {
        y[base] = v0 * kNorm;
        y[base + 1] = v1 * kNorm;
        y[base + 2] = v2 * kNorm;
        y[base + 3] = v3 * kNorm;
    }
}