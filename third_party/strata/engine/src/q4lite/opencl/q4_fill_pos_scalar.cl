// ============================================================================
// q4_fill_pos_scalar.cl — WP2.3 F1 批次五（lead 自做 2026-12-12 15:2x）。
// 源核镜像：src/q4lite/q4_attn.cu:99 fill_pos_kernel（grid/block element-wise）。
// 语义 = 位置填充：pos[i] = pos0 + i / per（整除，rows 个位置按 per 分组递增 pos0）。
// 判据面注记：纯整数运算，位 Exact 无歧义。几何忠实原核 element-wise 1 线程/元素 + 界检。
// 可移植性：OpenCL C 1.2 核心。参数面与 CUDA launch 面逐件同构（2026-12-12 参数序修复）：
//   (pos, rows, per, pos0) 镜像 q4_attn.cu:99 签名与 :732/:734/:737 launch 实参序；
//   rows/per/pos0 皆 int（launch 实参为 int：N*s.nh / N*s.nkv / N*s.ixh 与 pos0）。
//   计算体不变：i/per 整除 = size_t 除（非负值域与源 int 除同 semantics），位 Exact。
// ============================================================================

kernel void k_fill_pos_scalar(global int* pos, int rows, int per, int pos0) {
    const size_t i = (size_t)get_global_id(0);
    if (i >= (size_t)rows) return;
    pos[i] = pos0 + (int)(i / (size_t)per);
}