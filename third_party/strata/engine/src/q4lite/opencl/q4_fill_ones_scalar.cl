// ============================================================================
// q4_fill_ones_scalar.cl — WP2.3 F1 批次五（lead 自做 2026-12-12 15:2x）。
// 源核镜像：src/q4lite/q4_attn.cu:153 fill_ones_kernel（grid/block element-wise）。
// 语义 = 区间填常数：p[i] = v（int32）。索引/填充辅助核。
// 判据面注记：整数拷贝，位 Exact 无歧义。几何忠实原核 element-wise 1 线程/元素 + 界检。
// 可移植性：OpenCL C 1.2 核心。n/v 映射（n→ulong 界检；v 保 int 镜像源签名）。
// ============================================================================

kernel void k_fill_ones_scalar(global int* p, int v, ulong n) {
    const size_t i = (size_t)get_global_id(0);
    if (i >= (size_t)n) return;
    p[i] = v;
}