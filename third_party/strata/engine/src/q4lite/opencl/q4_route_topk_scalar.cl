// q4_route_topk_scalar.cl — a1-hc 批（2026-12-13，lead 派单）：route_topk_kernel 的标量 .cl 转写。
// 未注册 → no_reg 全 replay；warp shfl 核 replay 坏（identity shfl 退化，lesson 同 fwht128/k_s8f 先例）。
// miss 160（发射点 q4_engine.cu:1674/:1763，非融合路由路）。
// ============================================================================
// 转写来源（CUDA 原核，src/q4lite/q4_glue.cu:122-199）：
//   发射 :268-271 route_topk：<<<N, thr, (E+64)*sizeof(float)>>>，thr = ((E+31)/32)*32；
//     1 block/token、1 线程/expert（e < E）；动态 shared：p[E] 概率 + 2×32 归约 scratch。
//   语义 = softmax over E + top_k 轮选最大（tie 最低索引胜）+ 选中置 p=-1 + norm_topk 归一 w。
//   NaN 容忍（:173-177，lead 2026-12-13 F1 崩溃二分）：p[e] NaN → 按 -1.0 参与比较；全 NaN 行 →
//     mi=0（最低索引）兜底，INT_MAX 哨兵不泄漏进 idx（k_route exp_start[INT_MAX] OOB 防线）。
//   :147-169 rtp_nan 探针块（STRATA_BACKEND_OPENCL 闸，文件 I/O 诊断）= 无数值面 → 本核**有意省略**
//     （诊断用途，replay 面仍带；.cl 腿不产探针日志）。
//   发射名 = shim 提取的核标识符 "route_topk_kernel"（build/android-opencl/cpu_shim/q4_glue.cu.cpp:270 实锤）。
// 几何映射（shim 1D 折叠）：launch <<<N, thr>>> → gx=N 送达、bx=thr。推荐注册 **r.bx=1**：
//   折叠 global[0]=N*1=N、local[0]=1 → 每 token 恰 1 work-item（t = get_group_id(0)），串行全量算
//   E 专家 softmax + top_k——免 warp/shfl/syncthreads/动态 shared/atomicAdd（lesson-1/4 面全消）。
//   核内 lane-0 闸（get_local_id(0) != 0 → return）使 r.bx=0 备选几何（global=N*thr、local=thr、
//   组=token）同样正确（多余 item no-op）；两种几何 host oracle 双验在案（a1_hc_glue_parity_test）。
// 契约（CUDA 原核硬界，越界 = 原核自身 UB，非本核退化面）：
//   E ≤ 1024（thr = ceil(E/32)*32 ≤ blockDim 上限 1024）→ 私有 p[1024] 有界；
//   top_k ≤ 16（原核 outv[16]）→ 私有 chosen[16] 有界。
// 语义等价说明（FP 序异 ~1e-7 内，lesson-5 容差面；同 q4_k_router_scalar.cl 先例）：
//   1. softmax max：原核 = fmaxf warp shfl 蝶形 + 跨 warp；本核 = 串行严格 > 扫描（NaN 永不胜，
//      -FLT_MAX 哨兵，同 q4_k_router_scalar.cl 先例）。混合 NaN 行：原核 fmaxf 取有限最大 → 本核同；
//      全 NaN 行：原核 m=NaN → ex/ssum/p 全 NaN → topk 闸 bv=-1.0 → mi=0；本核 m=-FLT_MAX →
//      exp(NaN+FLT_MAX)=NaN → 同链全 NaN → 同兜底。两路终态一致（idx=0、w 有限守卫值）。
//   2. ssum/ex：原核 = e≥E 线程贡献 0 的全线程归约 ≡ 本核 e<E 串行和；序异 ~1e-7 → p 差 ~1e-7 相对。
//      **近 tie 翻转风险**：两 expert p 差 < ~1e-7 相对时 argmax 可能翻（归约序变面，不可消除、
//      容差面接受）；精确 tie（等值 logits）两面同判最低索引胜（严格 > 扫描 = 首达最大）。
//   3. top_k 轮：bv = (p==p) ? p : -1.0 逐字镜像 :177；mv/mi 初值 -2.0f/0x7fffffff 镜像 :188；
//      tie 判据 (bv==mv && e<mi) 镜像 :184/:190（串行升序扫描下等值首达 = 最低索引）；
//      选中置 p[mi]=-1.0 镜像 :193（钳 mi<E 防御，同 q4_k_router_scalar.cl guard 纪律）；
//      top_k > E 轮次：全 p=-1.0 → bv=-1.0 tie → mi=0 重选（原核同行为，:188 初值面镜像）。
//   4. 输出：idx[t*top_k+k] = mi、w = norm_topk ? chosen[k]/csum : chosen[k]，csum = 全轮 mv 和
//      （原核 e==0 线程写面 ≡ 本核单 item；w 用**终态** csum，:197-198 序镜像）。
// 实参序（= launch 实参序，无 ABI 改动）：(logits, E, top_k, norm_topk, idx, w)
//   norm_topk 实参 = launch 面 `norm_topk ? 1 : 0`（int，q4_glue.cu:270）→ 本核 int 声明对齐。
// RMW/输出参注记：idx（index 4）/ w（index 5）= 纯输出 → rb_mask 置位（回读 + 写同步跳）；
//   logits 只读（写同步灌）。前提 = launch 前 cl_mem == host（ridx/rw 经 dalloc 自动注册，
//   q4_engine.cu:651，基址直传无 arena 子指针 → 无 GDN k/v 类补注册面）。
// 数值注记：float 单精度；expf → exp（OpenCL 核心）；64 位偏移一律 size_t。
// 可移植性：OpenCL C 1.2 核心面（exp；无 fp16/subgroup 扩展依赖；-FLT_MAX 常量替代 -INFINITY，
//   全 NaN 行经守卫兜底语义等价，同 q4_k_router_scalar.cl 先例）。
// ============================================================================

kernel void k_route_topk_scalar(global const float* logits, int E, int top_k, int norm_topk,
                                global int* idx, global float* w) {
    const int t = (int)get_group_id(0);          // 每 token 一组（r.bx=1 → 组=item；r.bx=0 → 组内 lane0 干活）
    if ((int)get_local_id(0) != 0) return;       // lane-0 闸：备选 r.bx=0 几何（组内 thr item）下多余 item no-op
    if (E <= 0 || top_k <= 0) return;
    const global float* lrow = logits + (size_t)t * (size_t)E;
    global int* oidx = idx + (size_t)t * (size_t)top_k;
    global float* ow = w + (size_t)t * (size_t)top_k;

    // softmax：m = 串行严格 > 扫描（NaN 永不胜；-FLT_MAX 哨兵，全 NaN 行经 topk 闸兜底，头注等价说明 1）
    float m = -3.40282346e+38f;
    for (int e = 0; e < E; ++e) if (lrow[e] > m) m = lrow[e];
    float p[1024];                                // E ≤ 1024 契约（头注）；私有数组 = 原核 shared p[E] 等价
    float ssum = 0.0f;
    for (int e = 0; e < E; ++e) { const float ex = exp(lrow[e] - m); p[e] = ex; ssum += ex; }
    for (int e = 0; e < E; ++e) p[e] = p[e] / ssum;

    // top_k 轮选最大（tie 最低索引胜 = 严格 > 扫描首达最大；NaN → -1.0 闸，:177 镜像）
    float chosen[16];                             // top_k ≤ 16 契约（头注；原核 outv[16] 同界）
    float csum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        float mv = -2.0f;                         // :188 初值镜像
        int mi = 0x7fffffff;
        for (int e = 0; e < E; ++e) {
            const float bv = (p[e] == p[e]) ? p[e] : -1.0f;   // NaN 容忍闸（:177 逐字）
            if (bv > mv || (bv == mv && e < mi)) { mv = bv; mi = e; }
        }
        chosen[k] = mv;
        csum += mv;
        if (mi >= 0 && mi < E) p[mi] = -1.0f;     // 选中消除（:193；钳 E 防御）
        oidx[k] = mi;
    }
    // 输出（:197-198：w 用终态 csum；norm 归一）
    for (int k = 0; k < top_k; ++k) ow[k] = norm_topk ? chosen[k] / csum : chosen[k];
}