// q4_block_topk_reg_scalar.cl — block_topk_reg_kernel<PER>（QSA decode 块级 weighted radix top-k，1024 线程寄存器变体）的标量转写。a3-route-gemv 批 2026-12-13。
// ============================================================================
// 转写来源（CUDA 原核）：
//   kernel 体 = src/kernels/cuda/qsa_select.cu:1206-1312（block_topk_reg_kernel：TK_T=1024 线程/query；
//              __shared__ hist[32][256] 每 warp 私有 8-bit MSB radix 直方图 + s_warp[33] 前缀扫 +
//              atomicAdd 直方图 + 线程 0-255 降序 bin 并行 digit 搜索 + block_excl_scan(eq/sel) 定位 +
//              逐线程 j 升序发射 out[b*R+c]；n_kv <= width 恒等快路径 :1216-1219）
//   发射点   = src/kernels/cuda/qsa_select.cu:4322（reach <= TK_T*TK_PER → <TK_PER=33>）/
//              :4324（否则 <TK_PER_MAX=66>）；均 <<<nq, TK_T=1024>>> 1D grid；shim 剥模板参 →
//              发射名 "block_topk_reg_kernel"、实参 (scores, steps, max_blocks:int64, cap:int64, ids)
//   常量面   = R = 4（qsa_select.cu:28）；order_key = qsa_select.cu:34-38（与 q4_qsa_bw.cu:32-37
//              bw_order_key 逐字同：NaN→0、-0.0+0.0 归一、符号位翻转序）；
//              kStepCount=4/kStepNKv=1/kStepNBid=2/kStepWidth=3
//   先例     = q4_qsa_topk_scalar.cl::k_bw_block_topk_256k_scalar（同族 radix top-k、同 <<<nq,1024>>>
//              几何、同参数面；小米13/Adreno 740 + host GB10 21/21 PASS——本核逐条沿用其等价论证与
//              类型面裁决）。
// 等价论证（1024 线程 → 1 work-item 串行，结果逐位一致；256k 先例 §等价论证 ①-④ 同构）：
//   ① 线程 t 拥有连续 chunk [t*per, min((t+1)*per, nb))（:1226-1227）→ 跨线程前缀扫 = 按 b 升序串行消费；
//   ② my_eq_t = clamp(eq_budget - eq_before_t, 0, eq_t) 逐线程贪心 = 全行单遍 eq_left 串行消费（b 升序）；
//   ③ 输出循环按 (线程, j) 升序 = b 升序、块内 c 升序（:1298-1310）→ 全局输出序 = 选中 id 升序，
//      与串行单 work-item 同序；wpos = excl_scan(sel) 起点 = 串行 wpos 同值；
//   ④ digit 搜索并行版（线程 0-255 降序 bin 前缀扫，:1240-1258）与串行版同值：
//      并行首触发 t*：before_t* = cum_{t*-1}（= above + Σ 高于 bin 255-t* 的权重）< width 且 cum_t* >= width
//      → digit = 255-t*、above' = cum_{t*-1}；全程不越 width → t==255 兜底 digit=0、above' = above + Σ hist[255..1]。
//      串行循环 `for d=255..1: cum+hist[d] >= width ? break : cum += hist[d]` 落点逐一同构
//      （256k 先例 :150-158 串行式已在双 ICD 实证同值）。
//   ⑤ gt 重数（:1291-1295）仅为 scan 服务，串行输出循环不读 gt → 省（256k 先例 ④ 同裁决）。
//   PER 模板无关性：<33>/<66> 两实例运行面 per = (nb+1023)/1024 <= PER（caller 检查 :1226 注）；
//   串行面无寄存器容量概念（b 循环直读 scores）→ 两实例同转写覆盖。
// 几何映射：launch <<<nq, 1024>>>（1D）→ dispatch 折叠 global = nq*1024、local = 1024 →
//   get_num_groups(0) = nq 精确还原 gridDim.x；row = get_global_id(0)、row >= nq 即 no-op。
//   r.bx = 0（用 launch block=1024；local=1024 设备 maxWG 面：小米13/Adreno 740 实测 1024 ✓、
//   GB10 ICD maxWG=1024 ✓——256k 先例同注记）。
// 类型面：max_blocks/cap = int64_t → .cl `long`（**不用 long long**——NVIDIA GB10 clSetKernelArg -51 /
//   Adreno 源码级拒收，agent-36 双 ICD 探针实证 + 256k .cl 真机 21/21 PASS 先例）；steps int32 → int。
// 数值注记：hist[256] private（1KB/work-item，无 __local 面）；权重和 <= nb*4 <= 67584*4 ≪ INT_MAX
//   （256k 先例同界）；NaN score → key=0（最低序）两侧同。
// 设备注记：本核 Adreno local memory 零需求（hist 为 private 栈数组）——优于 1024 线程 __shared__ 原核
//   （hist[32][256] = 32KB/块）面；replay 坏面根因（__shared__ + __shfl_up_sync + atomicAdd 串行重放退化）
//   由标量化消解。
// 可移植性：OpenCL C 1.2 核心。
// ============================================================================

static inline uint q4_order_key_ocl(float s) {    // qsa_select.cu:34-38 逐字镜像（bw_order_key 同款）
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint b = as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

kernel void k_block_topk_reg_scalar(
    global const float* scores,
    global const int* steps,
    long max_blocks,
    long cap,
    global int* ids) {
    const size_t gid = get_global_id(0);
    const long nq = (long)get_num_groups(0);   // = 原核 gridDim.x（折叠面 global=gx*lbx）
    const long qi = (long)gid;
    if (qi >= nq) return;                                // 多余 work-item no-op

    const int* st = steps + qi * 4;                      // K::kStepCount = 4
    const long n_kv = (long)st[1];                       // kStepNKv
    const long n_bid = (long)st[2];                      // kStepNBid
    const long width = (long)st[3];                      // kStepWidth
    int* out = ids + qi * cap;

    if (n_kv <= width) {                                 // :1216-1219 恒等快路径
        for (long j = 0; j < n_kv; ++j) out[j] = (int)j;
        return;
    }

    const float* sc = scores + qi * max_blocks;          // :1221
    const long nb = n_bid + 1;                           // :1222
    const long tail_w = n_kv - n_bid * 4;                // weight(b) = b<n_bid ? R=4 : tail_w（:1225）

    // 4-pass 8-bit MSB radix select（:1233-1276 并行版 → 串行等价；256k 先例同构）
    uint prefix = 0u;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        int hist[256];
        for (int d = 0; d < 256; ++d) hist[d] = 0;
        const uint hi_mask = (shift == 24) ? 0u : (0xFFFFFFFFu << (shift + 8));   // :1236
        for (long b = 0; b < nb; ++b) {
            const long w = (b < n_bid) ? 4 : tail_w;
            if (w == 0) continue;
            const uint k = q4_order_key_ocl(sc[b]);
            if ((k & hi_mask) == (prefix & hi_mask))     // :1241
                hist[(k >> shift) & 255u] += (int)w;
        }
        // digit 搜索串行式（:1240-1258 并行版同值；256k 先例 :150-158 双 ICD 实证）
        int cum = above;
        int d = 255;
        for (; d > 0; --d) {
            if (cum + hist[d] >= (int)width) break;
            cum += hist[d];
        }
        prefix |= ((uint)d) << shift;                    // :1273
        above = cum;                                     // :1274
    }

    const uint thr = prefix;                             // :1278
    const long eq_budget = width - (long)above;          // :1279（eq_left 串行消费面）

    // 单遍发射（b 升序、块内 c 升序；:1298-1310 并行版等价——等价论证 ②③）
    long wpos = 0;
    long eq_left = eq_budget;
    for (long b = 0; b < nb; ++b) {
        const long w = (b < n_bid) ? 4 : tail_w;
        if (w == 0) continue;
        const uint k = q4_order_key_ocl(sc[b]);
        if (k > thr) {
            for (long c = 0; c < w; ++c) out[wpos++] = (int)(b * 4 + c);
        } else if (k == thr) {
            for (long c = 0; c < w && eq_left > 0; ++c, --eq_left) out[wpos++] = (int)(b * 4 + c);
        }
    }
}