// q4_set_keep_scalar.cl — set_keep_kernel（GDN n_keep 单写核）的标量转写。a3-route-gemv 批 2026-12-13。
// ============================================================================
// 转写来源（CUDA 原核）：
//   kernel 体 = src/q4lite/q4_gdn.cu:139（__global__ void set_keep_kernel(int32_t* keep, int n) { keep[0] = n; }）
//   发射点   = src/q4lite/q4_gdn.cu:140（set_keep：<<<1, 1, 0, st>>>，1 线程 1 块；注释「no host copy:
//              nothing synchronises the stream」——纯 device 写，无回读消费面）
//   消费面   = GDN decode 融合核的 n_keep 参数（keep[0] 经 dispatch 传指针，核内读 keep[0]）。
// 几何映射：launch <<<1,1>>>（1D）→ dispatch 折叠 global[0] = gx*lbx = 1*1 = 1、local[0] = 1 →
//   恰 1 work-item；核体无索引（get_global_id(0) 不用）。r.bx = 0（用 launch block=1）。
// 语义：keep[0] = n（逐字镜像；int32 = OpenCL int，32 位同宽）。
// rb_mask 建议：1<<0（keep = 输出参：回读 + F1 写同步跳；n 标量不敏感）。
// 可移植性：OpenCL C 1.2 核心（无内建函数依赖）。
// ============================================================================

kernel void k_set_keep_scalar(global int* keep, int n) {
    keep[0] = n;
}