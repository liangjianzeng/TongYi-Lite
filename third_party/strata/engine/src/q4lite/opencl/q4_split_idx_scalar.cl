// ============================================================================
// q4_split_idx_scalar.cl — WP2.3 批次六（agent-30 转录 2026-12-12 15:3x）。
// 源核镜像：src/q4lite/q4_attn.cu:105 split_idx_kernel（grid/block element-wise）。
// 语义 = 拆列：index_qk_proj [N][(qw+kw)] → qi [N][qw] + raw [N][kw]
//   （行主序逐元素分流：c < qw 入 qi，否则 c - qw 入 raw）。
// 判据面注记：纯拷贝/分流（无算术），位 Exact 无歧义。几何忠实原核 element-wise
//   1 线程/元素 + 界检；N/qw/kw 保 int 镜像源签名（源核 size_t 索引数学 = size_t
//   除/模原样保留，非负值域同 semantics）；total = (size_t)N * (qw + kw) 逐字镜像
//   （qw+kw 为 int 加，源核同面）。qw+kw == 0 时 total == 0，全体线程界检返回，
//   不触除零（源核同构，注记面）。
// 可移植性：OpenCL C 1.2 核心（无扩展依赖）。
// ============================================================================

kernel void k_split_idx_scalar(global const float* idx, global float* qi, global float* raw, int N, int qw, int kw) {
    const size_t i = (size_t)get_global_id(0);
    const size_t total = (size_t)N * (qw + kw);
    if (i >= total) return;
    const size_t t = i / (qw + kw);
    const int c = (int)(i % (qw + kw));
    const float v = idx[i];
    if (c < qw) qi[t * qw + c] = v; else raw[t * kw + (c - qw)] = v;
}