// q4_qsa_topk_scalar.cl — k_bw_block_topk_256k（q4_qsa_bw.cu:72）的可移植标量变体
// （1 work-item 1 输出行 = 1 query；QSA 稀疏注意力 block top-K）。
// ============================================================================
// 转写来源（CUDA 原核）：
//   kernel 体 = src/q4lite/q4_qsa_bw.cu:72-223（单 CTA 1024 线程 4-pass 8-bit MSB radix
//     weighted top-k：8-bank 私有化 __shared__ 直方图 :79 + bw_block_excl_scan warp 前缀扫
//     :39-67 + atomicAdd 直方图 :130/:137 + t==0 digit 搜索 :150-159）。发射面
//     bw_qsa_block_topk_256k :464 <<<nq, kTkThreads=1024>>>（1D grid = nq）。
//   语义 = 每 query 行：对 nb = n_bid+1 个压缩块（权重：b<n_bid → kR=4，尾块 → tail_w =
//     n_kv - n_bid*4 ∈ [0..3]，weight==0 跳过）按 bw_order_key 分数做 weighted radix select，
//     取前 width 个 token cell（id = b*4+c，c<weight），输出升序 id 数组 ids[qi*cap ..]。
//     n_kv ≤ width 快路径 = 恒等 out[j]=j（:94-97）。
// 坏核根因（replay）：__shared__ s_hist/s_tot/s_warp/s_digit/s_above + 多处 __syncthreads +
//   atomicAdd + bw_block_excl_scan 的 2 处 __shfl_up_sync（:46/:56）；串行 replay 下
//   ① 直方图清零只清本线程 slice（:120 thread-strided），跨行重放留陈旧 bin 值；
//   ② warp 前缀扫在 identity shfl + 串行重放下 lane/warp 结构丢失 → eq/sel 分布错。
//   → 长上下文（nb > 33K blocks，:463 engage 条件）选择集错。
// 等价论证（1024 线程 → 1 work-item 串行，结果逐位一致）：
//   ① 线程 t 拥有连续 chunk [t*per, min((t+1)*per, nb))（:101-103）→ 跨线程前缀扫 =
//      按 b 升序的串行消费；② my_eq_t = clamp(eq_budget - eq_before_t, 0, eq_t) 逐线程
//      贪心 = 全行单遍 eq_left 串行消费（b 升序）；③ 输出循环按 b 升序、块内 c 升序
//      （:199-222）→ 全局输出序 = 选中 id 升序，与串行单 work-item 同序；
//   ④ gt 重数（:169-186）仅为 scan 服务，输出循环不读 sel → 串行面 gt 计数可省（保留仅
//      为与 :169-186 对读）。
// 几何映射：launch <<<nq, 1024>>>（1D）→ dispatch 折叠 global = nq*1024、local = 1024 →
//   **get_num_groups(0) = nq 精确还原 gridDim.x**（global/local = gx*lbx/lbx）→ 行界无需
//   ABI 改动。row = get_global_id(0)、row ≥ nq 即 no-op（多余 work-item 不读 steps 不写 ids）。
//   注册 r.bx = 0（用 launch block=1024；local=1024 要求设备 max work-group ≥ 1024，
//   Adreno 面注记见回报；GB10 ICD 实测 maxWG=1024）。
// 类型面：max_blocks/cap = int64_t(8B) → .cl `long`（arm64 LP64 long = 8B，cl_set_arg 按
//   sizeof(int64_t)=8 字节拷贝面同构）。**不用 `long long`**——两 ICD 各有一面拒收（agent-36
//   探针 2026-12-13 实证）：NVIDIA GB10 = 源码收、clSetKernelArg 恒 -51（size 4..8 全拒；
//   long/ulong/int 同 size 通过）；QUALCOMM Adreno 740（小米13，OpenCL 3.0 build 0676.76.1）
//   = 源码级拒 "'long long' is unavailable in OpenCL"（build e=-11）。`long` 两面全收
//   （Adreno 真机 set s8=0 + launch 值回环 21=7+7+7 实证；topk .cl 全量 21/21 PASS 于
//   小米13/Adreno 740 + host GB10）。K90 特定复核待回线补验（lead 记档 2026-12-13：
//   work-group 上限或因 GPU 型号差异；小米13/Adreno 740 实测 max_wg=1024 ✓）。
//   steps = int32 → `int`；kStepCount=4/kStepNKv=1/kStepNBid=2/kStepWidth=3
//   （include/strata/kernels/qsa.hpp:162-165）。hist[256] = private 1KB/work-item。
// 数值注记：bw_order_key（:32-37）逐字镜像（NaN→0、-0.0+0.0 归一、符号位翻转序）；
//   digit 搜索 cum+hist[d] ≥ width 的 int 域 = 原核 :150-158（总权重 ≤ 270,336 ≪ INT_MAX）。
// 注册建议：launch 名 "k_bw_block_topk_256k" → q4_qsa_topk_scalar.cl ::
//   k_bw_block_topk_256k_scalar，r.bx = 0，参数序 (scores, steps, max_blocks, cap, ids)
//   与 launch 实参逐件同构（:464）。**无需 .cu ABI 改动**。
// 可移植性：OpenCL C 1.2 核心面。
// ============================================================================

static inline uint bw_order_key_ocl(float s) {    // q4_qsa_bw.cu:32-37 逐字镜像
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint b = as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

kernel void k_bw_block_topk_256k_scalar(
    global const float* scores,
    global const int* steps,
    long max_blocks,
    long cap,
    global int* ids) {
    const size_t gid = get_global_id(0);
    const long nq = (long)get_num_groups(0);   // = 原核 gridDim.x（折叠面 global=gx*lbx）
    const long qi = (long)gid;
    if (qi >= nq) return;                                // 多余 work-item no-op（不读 steps/ids）

    const int* st = steps + qi * 4;                      // K::kStepCount = 4
    const long n_kv = (long)st[1];             // K::kStepNKv
    const long n_bid = (long)st[2];            // K::kStepNBid
    const long width = (long)st[3];            // K::kStepWidth
    int* out = ids + qi * cap;

    if (n_kv <= width) {                                 // :94-97 恒等快路径
        for (long j = 0; j < n_kv; ++j) out[j] = (int)j;
        return;
    }

    const float* sc = scores + qi * max_blocks;          // :99
    const long nb = n_bid + 1;                      // :100
    const long tail_w = n_kv - n_bid * 4;           // :105（kR = 4）

    // 4-pass 8-bit MSB radix select（:116-164）。原核 = 8-bank 私有化 __shared__ 直方图 +
    // atomicAdd + t==0 digit 搜索；1 work-item 串行面 = 单 hist + 全行直方图 + 同式 digit 搜索。
    uint prefix = 0u;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        int hist[256];
        for (int d = 0; d < 256; ++d) hist[d] = 0;
        const uint hi_mask = (shift == 24) ? 0u : (0xFFFFFFFFu << (shift + 8));   // :123
        for (long b = 0; b < nb; ++b) {
            const long w = (b < n_bid) ? 4 : tail_w;    // :106 weight
            if (w == 0) continue;
            const uint k = bw_order_key_ocl(sc[b]);
            if ((k & hi_mask) == (prefix & hi_mask))         // :130/:137
                hist[(k >> shift) & 255u] += (int)w;
        }
        int cum = above;                                     // :151
        int d = 255;
        for (; d > 0; --d) {                                 // :152-156
            if (cum + hist[d] >= (int)width) break;
            cum += hist[d];
        }
        prefix |= ((uint)d) << shift;                        // :161
        above = cum;                                         // :162
    }

    const uint thr = prefix;                                 // :166
    const long eq_budget = width - (long)above;    // :167

    // gt/eq 重数（:169-186 单遍）。串行面输出循环不读 gt（见文件头等价论证④），保留对读。
    long gt = 0, eq = 0;
    for (long b = 0; b < nb; ++b) {
        const long w = (b < n_bid) ? 4 : tail_w;
        if (w == 0) continue;
        const uint k = bw_order_key_ocl(sc[b]);
        if (k > thr) gt += w;
        else if (k == thr) eq += w;
    }
    (void)gt;
    // 原核 my_eq = clamp(eq_budget - eq_before, 0, eq)（:188-192）：1 work-item 全行 →
    // eq_before = 0 → clamp(eq_budget, 0, eq)。
    long my_eq = eq_budget;
    if (my_eq < 0) my_eq = 0;
    if (my_eq > eq) my_eq = eq;

    // 输出（:195-222）：原核 wpos = sel 的跨线程 exclusive scan；串行面 wpos 从 0 起按 b 升序。
    long wpos = 0;
    long eq_left = my_eq;
    for (long b = 0; b < nb; ++b) {
        const long w = (b < n_bid) ? 4 : tail_w;
        if (w == 0) continue;
        const uint k = bw_order_key_ocl(sc[b]);
        if (k > thr) {
            for (long c = 0; c < w; ++c) out[wpos++] = (int)(b * 4 + c);
        } else if (k == thr) {
            for (long c = 0; c < w && eq_left > 0; ++c, --eq_left)
                out[wpos++] = (int)(b * 4 + c);
        }
    }
}