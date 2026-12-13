// q4_argmax_par_scalar.cl — k_argmax_par（q4_glue.cu:289）的可移植标量变体（1 work-item 1 输出行）。
// ============================================================================
// 转写来源（CUDA 原核）：
//   kernel 体 = src/q4lite/q4_glue.cu:289-336（k_argmax_par，multi-block argmax：
//     grid (nb,N) × block 256，thread-strided 扫描 + warp shfl 归约 + shared sv/si 跨 warp 合并
//     + device-global g_arg_v/g_arg_i/g_arg_ctr 部分和槽 + atomicAdd 末块合并）。
//   语义 = 每行 logits 的 argmax；并列取**最小下标**（核内 :284-286 arg_better：
//     ov > bv || (ov == bv && oi < bi)；thread-strided 首遇最大者胜 + 跨线程/跨块小下标胜
//     → 全局等价 = 串行扫描严格 > 的首个最大值）。
// 坏核根因（replay）：2 处 __shfl_xor_sync 树（:300-301 warp 归约、:327-328 合并归约）在
//   cpu_compat identity shfl 下退化为 per-lane 自身值 → 每 warp 部分和只剩 lane0 的 strided
//   子集（≈128/4096 元素）、末块合并只剩 lane0 的 2 个部分和 → out[row] = 子集 argmax（错）。
//   gen=1 首 token 直接受涉。
// 几何映射：launch <<<dim3(nb, N), 256>>>（:342）→ shim cl_gx 对 dim3 三槽全取 .x →
//   gx=gy=gz=nb；dispatch 1D 折叠 global = nb*256、local = 256。**行维 N = gridDim.y 在
//   launch 实参面不存在**（5 参 logits/V/per_block/out/slot 均不可导出 N）→ 本核需要
//   +int N 尾参（q4_glue.cu ABI 2 行改动，报 lead 裁；见回报）。本核 row = get_global_id(0)、
//   row >= N 即 no-op（多余 work-item 无害）；行内串行全 V（免 warp/shared/atomic）。
//   覆盖约束：N ≤ nb*256（nb = min(64, ceil(V/4096)) ≥ 1 → 至少 256 行；V=152064 → nb=38
//   → 9728 行，decode/spec 的 N ≪ 此；若未来 N > nb*256 须改回多块结构）。
//   per_block/slot 原核用于分块与部分和槽，标量面全行扫描不需要 → (void) 保留参数位对齐。
// 数值注记：初始 bv = -3.402823466e+38f（= -FLT_MAX，逐字镜像 :294）；V=0 时循环不执行、
//   out[row] = 0（与原核末块合并的空部分和语义同值）。并列下标序与原核全局一致（最小下标）。
// 注册建议：launch 名 "k_argmax_par" → q4_argmax_par_scalar.cl :: k_argmax_par_scalar，
//   r.bx = 0（用 launch block=256；row=gid 映射依赖 global=nb*256 ≥ N，bx 改值不破但无必要）。
//   **前置 = q4_glue.cu ABI +int N**（kernel 签名尾加 int N、launch 实参尾加 N，2 行）。
// 可移植性：OpenCL C 1.2 核心面。
// ============================================================================

kernel void k_argmax_par_scalar(global const float* logits, int V, int per_block,
                                global int* out, int slot, int N) {
    const size_t gid = get_global_id(0);
    const size_t row = gid;                       // 每行恰 1 活跃 work-item（gid ≥ N 即 no-op）
    if ((int)row >= N) return;
    (void)per_block;                              // 原核分块宽（标量面全行扫描不需要）
    (void)slot;                                   // 原核部分和槽基（标量面无部分和）

    const float* r = logits + row * (size_t)V;
    float bv = -3.402823466e+38f;                 // :294（-FLT_MAX）
    int bi = 0;
    for (int i = 0; i < V; ++i)
        if (r[i] > bv) { bv = r[i]; bi = i; }     // 严格 > = 首个最大值（并列小下标胜，:284-286 全局等价）
    out[row] = bi;
}