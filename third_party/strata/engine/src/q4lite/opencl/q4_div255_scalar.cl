// q4_div255_scalar.cl — WP2.3 F1 批次三：u/255 正确舍入除替代 div255 的标量变体。
// ============================================================================
// 转写来源（CUDA 原核，逐字镜像）：
//   device 助手 = src/q4lite/q4_moe.cu:82-88（div255：reciprocal + 单步 fma 残差 = 无慢除法的正确
//                 舍入 u/255.0f；注释「checked against the true division for all 256 values by
//                 q4_moe_test」= q4_moe_test.cpp:104-115 实证 oracle = (float)u / 255.0f）
//   kernel 体   = src/q4lite/q4_moe.cu:1257（k_div255：out[threadIdx.x] = div255(threadIdx.x)）
//   发射点      = src/q4lite/q4_moe.cu:2425（div255_all：k_div255<<<1, 256, 0, s>>>；构造 256 项
//                 div255 LUT，供 codec decode 核读 scale 字节用——k_rdna2_dense_f32:699-700 /
//                 k_grouped_rdna2_t32:787-788 / k_debug_decode:1249）
//   用途        = div255 是 F1 decode 路径 codec 核的「除法替代」原语（scale 字节 → 正确舍入因子）；
//                 批次二以「debug 核 + 无导出 oracle」否决（docs/WP2.3_F1批次二 §1 被否候选），本批
//                 重评收编：div255 = 核心除法替代原语（非仅 debug），oracle = 真除 (float)u/255.0f
//                 可零新造构造（spec_div255_exact q4_moe_cpu.cpp:286-292 同式；匿名 namespace 不影
//                 响 oracle 构造）。重评理由登记文档 §1。
// CPU oracle（位一致参照）：oracle[u] = (float)u / 255.0f（host IEEE 真除；q4_moe_test.cpp:113 同判）。
//   div255(u) 在 rcp = fl(1/255) 时对全部 256 个 u 给正确舍入结果 = 真除（q4_moe_test 实证）。
// 语义保真（逐条）：
//   1. uf = as_float(u | 0x4B000000u) - 8388608.0f：int→float 位技巧（0x4B000000 = 8388608.0f 位型；
//      u ∈ [0,255] 或入尾数 → 减 2^23 得精确 (float)u）。逐字镜像 :83。__uint_as_float → as_float，
//      uint32_t → uint。
//   2. rcp = 1.0f / 255.0f：编译期常数除（双字面量）。逐字镜像 :84。**设备常数折叠面 = 批次二除法
//      纪律的实证对象**：批次二 --probe-semantics 实测「运行数 / 常数除」非一致 IEEE（文档 §5.3）；
//      本核唯一除法 = 常数/常数（编译期折叠，非运行时除法指令）。--probe-math/--probe-semantics 实跑
//      「1.0f/255.0f 常数/常数 vs host IEEE golden」于 host + K40；若某面折叠非 IEEE → rcp 改走
//      q4_div_ocl(1.0f, 255.0f)（IEEE 正确舍入 = fl(1/255)，位同）并登记文档 §2 映射。先探针后裁决。
//   3. q = uf * rcp / r = fma(-q, 255, uf) / return fma(r, rcp, q)：单步 fma 残差 = 正确舍入校正。
//      逐字镜像 :85-87。fmaf → fma（OpenCL C 内建，--probe-math 已证批次二 fma 位一致）。
//   4. 无运行时除法（唯一除法 = 常数/常数 rcp）→ 批次二「含除走 q4_div_ocl」纪律的触发面 = rcp 常数
//      折叠，探针实证；fma 残差本身 = IEEE 确定性（无重排、无超越函数）。
// 可移植性：OpenCL C 1.2 核心（as_float/fma 内建；无扩展依赖）。几何忠实原核：<<<1,256>>> → 单
//   workgroup 256 线程，u = get_local_id(0) ∈ [0,256)（= threadIdx.x；无界检需求，256 线程精确）。
// 纪律：不改数学（位技巧 + 单步 fma 残差）；不改常数（0x4B000000 / 8388608.0 / 255.0）；rcp 常数
//   折叠面探针先行，非 IEEE 则 q4_div_ocl 兜底（文档 §2）。
// ============================================================================

kernel void k_div255_scalar(global float* out) {
    const int u = (int)get_local_id(0);              // = threadIdx.x ∈ [0, 256)
    // div255(u)：src/q4lite/q4_moe.cu:82-88 逐字镜像
    const float uf = as_float((uint)u | 0x4B000000u) - 8388608.0f;   // :83 int→float 位技巧
    const float rcp = 1.0f / 255.0f;                                  // :84 常数/常数（探针实证折叠面）
    const float q = uf * rcp;                                         // :85 近似商
    const float r = fma(-q, 255.0f, uf);                              // :86 单步 fma 残差（精确）
    out[u] = fma(r, rcp, q);                                          // :87 校正商 = 正确舍入 u/255
}