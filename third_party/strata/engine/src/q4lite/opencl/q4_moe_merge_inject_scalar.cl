// q4_moe_merge_inject_scalar.cl — agent-51（2026-12-13，lead 派单 ← agent-52 审计 Item2）：decode 融合
// moe_merge + hc_inject（N=1）的标量 .cl 转写。STRATA_Q4_D_MI=true（默认）下 decode 走 q4_engine.cu
// f_inject 路径 → gpu::moe_merge_inject_n（N≤1 → moe_merge_inject）→ 本核未注册时全 replay。
// ============================================================================
// 转写来源（CUDA 原核，逐字镜像）：
//   kernel 体 = src/q4lite/q4_glue.cu:278-289（moe_merge_inject_kernel：
//     grid ((D+255)/256) × block 256（1D，N=1 无 grid.y）；d = blockIdx.x*256+threadIdx.x；
//     s = Σ_k w[k]·ye[k*D+d]；yv = s + sigmoidf_(sg[0])·sh[d]；
//     h[c*D+d] += yv · 2·sigmoidf_(raw[c]/hc)（c=0..hc-1，RMW）。
//   sigmoidf_ = q4_glue.cu:18（1/(1+expf(-x))）→ OpenCL exp（float 入 float 出）。
//   host 包装 = q4_glue.cu:313-315（moe_merge_inject）；调用面 = q4_engine.cu f_inject
//     （moe_merge_inject_n N≤1 转发）+ q4_glue.cu:317 直调。核体纯标量元素级：无 shfl/shared/syncthreads/atomic。
// 几何映射（q4_moe_merge_scalar.cl 先例）：launch <<<((D+255)/256, 256>>> → shim cl_gx 三槽全 .x →
//   gx=(D+255)/256；dispatch 1D 折叠 global = gx*256 ≥ D、local = 256。列维 d = get_global_id(0)、
//   d ≥ D 即 no-op（多余 work-item 无害）；每列恰 1 活跃 work-item。N=1 固定 → 无 ABI 改动、无 token 维。
// 实参序：launch 实参序 = (ye, w, sh, sg, raw, top_k, D, hc, h)，与本 .cl 签名天然同序；
//   shim NAME 提取 = callee 首标识符 = "moe_merge_inject_kernel"，以该原名注册。
// RMW（h +=）注记：h 既读又写 → rb_mask 置 h 位（回读 h、写同步跳 h）成立的前提 = launch 前
//   cl_mem h == host h。decode 层内时序保此不变量：本核之前必有读 h 的 CL 注册核（k_hc_norm_rot
//   h 参位未置 → F1 写同步把 host h 灌入 cl_mem），且 host 侧 h 写者（embed/replay hc_inject）之后
//   亦经该写同步面汇流——与 moe_merge_kernel（rb_mask=1<<6，同缓冲族）先例同一假设类。
// 数值注记：
//   1. float 单精度；expf → exp（OpenCL 核心）。
//   2. 64 位偏移一律 size_t（Adreno tier-3 拒 long long/uint64_t 类型名）：ye 偏移 (size_t)k*D + d、
//      h 偏移 (size_t)c*D + d。
//   3. 求和序 = k 升序串行、c 升序串行（与原核同序，确定性面不变）。
// 注册：launch 名 "moe_merge_inject_kernel" → 本文件 :: k_moe_merge_inject_scalar，r.bx = 0
//   （用 launch block=256）；rb_mask = 1u << 8（h = 实参序 index 8，RMW 输出；ye/w/sh/sg/raw 只读跳回读）。
// 可移植性：OpenCL C 1.2 核心面（exp）。
// ============================================================================

kernel void k_moe_merge_inject_scalar(global const float* ye, global const float* w, global const float* sh,
                                      global const float* sg, global const float* raw, int top_k, int D, int hc,
                                      global float* h) {
    const size_t d = get_global_id(0);             // 每输出列恰 1 活跃 work-item（d >= D 即 no-op）
    if ((int)d >= D) return;
    float s = 0.0f;
    for (int k = 0; k < top_k; ++k)
        s += w[k] * ye[(size_t)k * (size_t)D + d];
    const float yv = s + (1.0f / (1.0f + exp(-sg[0]))) * sh[d];
    for (int c = 0; c < hc; ++c) {
        const float wgt = 2.0f * (1.0f / (1.0f + exp(-(raw[c] / (float)hc))));
        h[(size_t)c * (size_t)D + d] += yv * wgt;   // RMW：h 旧值经 F1 写同步面/回读面不变量保新（头注）
    }
}