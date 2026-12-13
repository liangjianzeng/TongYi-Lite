// q4_fwht128_bcast.cl — WP2.3 F1 试点：FWHT-128 的 warp 结构转写变体（subgroup broadcast）。
// ============================================================================
// 与 q4_fwht128_shfl.cl 同源（转写来源/差异论证见该文件头注与 docs/WP2.3_F1试点_20261212.md §2），
// 唯一区别：跨 lane 蝶算用 sub_group_broadcast 替代 sub_group_shuffle_xor。
// 动因（K40 实测证据，2026-12-12，wp23_pilot --probe-shuffle）：
//   Adreno 650 编译器 E031.37.12.07 上 sub_group_shuffle_xor/shuffle/up/down/ballot/inverse
//   在任何扩展 pragma 下均未声明（cl_qcom_subgroup_shuffle 在设备扩展表内但不提供这些内建函数；
//   cl_khr_subgroup_shuffle 不在扩展表 → pragma 被拒 Program not built）；
//   而 sub_group_broadcast / sub_group_all / sub_group_any 无需 pragma 即可声明调用。
//   故 broadcast 版 = Adreno 650 上唯一可编译的 subgroup 跨 lane 转写。
// 语义：sub_group_broadcast(v, src) 读 subgroup 内成员 src 的 v。伙伴成员号 =
//   (my_member_index) ^ mask，my_member_index = lid & (get_sub_group_size()-1)。
//   mask ≤ 16 只翻 bit0-4；subgroup 宽 ∈ {32,64,128} 皆为 32 的倍数 → 32-lane 块不跨
//   subgroup 边界 → 伙伴恒在同一 subgroup 内，且 XOR 不出块（宽度无关性同 shfl 版差异 2）。
//   broadcast 只搬运 fp32 原值不做算术 → 逐元素加/减序列与 scalar/shfl 版完全相同 → 位精确。
// 纪律：CL 类型单源 = OpenCL-Headers <CL/cl.h>（审计 §4.1）；本文件是纯 kernel 源，不含 host 面。
// ============================================================================

kernel void k_fwht128_bcast(global const float* x, global float* y, int n128) {
    // workgroup = 128 = 4 块 × 32 lane（忠实 CUDA 发射几何 q4_moe.cu:1358；ndrange 由 host glue 给）
    const int lid = get_local_id(0);
    const int sg = get_sub_group_size();          // 原生 subgroup 宽（K90=64 台账 §4 G1；K40 实测回带）
    const int blk = get_group_id(0) * 4 + (lid >> 5);
    const int lane = lid & 31;
    const int cblk = blk < n128 ? blk : n128 - 1;   // 钳位（同 shfl 版差异 1）：broadcast 参与安全，尾部不写回
    const size_t base = (size_t)cblk * 128 + lane * 4;
    float v0 = x[base];
    float v1 = x[base + 1];
    float v2 = x[base + 2];
    float v3 = x[base + 3];
    // h=1, h=2：lane 内（ling32_dev.cuh:39-43 逐字，与 shfl/scalar 版同序列）
    const float a0 = v0 + v1;
    const float a1 = v0 - v1;
    const float a2 = v2 + v3;
    const float a3 = v2 - v3;
    v0 = a0 + a2;
    v1 = a1 + a3;
    v2 = a0 - a2;
    v3 = a1 - a3;
    // h=4..64：跨 lane，xor mask 1..16（元素距 = 4*mask；ling32_dev.cuh:44-52 逐字）
    // 伙伴成员号 = 本成员号 ^ mask（宽度无关性论证见文件头注）
    const int m = lid & (sg - 1);
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const int upper = (lane & mask) != 0 ? 1 : 0;
        const uint src = (uint)(m ^ mask);
        const float p0 = sub_group_broadcast(v0, src);
        const float p1 = sub_group_broadcast(v1, src);
        const float p2 = sub_group_broadcast(v2, src);
        const float p3 = sub_group_broadcast(v3, src);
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