// ============================================================================
// q4_block_scores_scalar.cl — a2-attn-kv 批（2026-12-13）：QSA indexer 块评分两核的标量转写。
// ============================================================================
// 转写来源（CUDA 原核，src/kernels/cuda/qsa_select.cu）：
//   [1] block_scores_kernel      = :41-72（warp-per-block 单发射名核；launch :3356
//       <<<dim3(ceil(reach/8), nq), SCORE_WARPS*32=256>>>。实参序（shim 广播序，
//       build/android-opencl/cpu_shim/qsa_select.cu.cpp 实锤）= (pooled, dead, q_idx, steps,
//       max_blocks, scores) 6 件。qi = blockIdx.y；b = blockIdx.x*8 + (threadIdx.x>>5)；
//       lane 持 4 维（lane*4..+3），4 indexer head 各 128 维点积（warp xor 树 16,8,4,2,1）
//       → relu 逐 head 累加；lane==0 写 out[qi*max_blocks+b]（尾块 b==n_bid 且 n_kv%4 != 0
//       → +1e9）。几何常量 IDX_DIM=128 / IDX_HEADS=4 / R=4 / SCORE_WARPS=8（:26-28 编译期
//       static_assert 于 core/geometry.hpp）。
//       **nq=1 约束（关键，注册前必读）**：qi = blockIdx.y——shim --cl 广播面 1D 折叠
//       （strata_cl_dispatch.hpp:483-487：gy/gz 丢弃）丢 y 维 → 本 .cl 只算 query 0。
//       实发射面取证：本核只在 active_blocks > 0 路到达（qsa_select.cu:3308 起 multi 路要求
//       active_blocks <= 0）；decode 唯一发射点 attn_decode_dev（q4_attn.cu:1000）nq=1
//       → y=1 恰覆盖。窗口路（attn_window_dev，nq=n>1，active_blocks 默认 ≤0）走 multi/
//       multi_tiled，**不经本核** → nq=1 语义与实发射面一致。若未来出现 nq>1 的本核发射，
//       注册即坏（只算 query 0）——dispatch 2D 支持前勿改判。
//   [2] block_scores_multi_kernel = :2074-2080（body = block_scores_multi_body :2014-2072；
//       launch :3296 <<<256, 256>>> **1D**（grid=256 常量）→ 折叠无损，nq 为运行实参 →
//       本核全 nq（1..8）正确。实参序 = (pooled, dead, q_idx, steps, nq(int), max_blocks(int64),
//       out, early_exit(bool→char 1B，k_router 先例)) 8 件；第 9 参 QsaScoreRows srow 缺省 {}
//       （own=false 共享 keys 路）。**9 实参形态**（:3296 之外另一发射点：nullptr/nullptr +
//       rows 结构体，per-slot keys 路）→ .cl 8 参不符 → cl_set_arg 越界 → arg_fail → replay
//       （零回归，GDN groups 先例 strata_cl_dispatch.hpp:497-502）。
// 坏核根因（replay）：两核均 __shfl_xor_sync warp 归约（:57/:2062）——cpu_compat identity shfl
//   下 lane 只持自身 4 维部分和 → score = Σ relu(4 维点积) ≠ Σ relu(128 维点积) → 选择坏 →
//   前向坏。replay 数值**不正确**，注册是本两核上 GPU 的唯一正路（与 merge 族不同）。
// 几何映射（注册后 shim 1D 折叠）：
//   [1] gx = ceil(reach/8)、lbx = 256 → global = gx*256、local = 256；CTA = get_group_id(0)、
//       warp/lane = local>>5 / local&31（b = CTA*8+warp，y 维丢失 → qi=0，见上约束）。
//       warp 归约重构：__local red[256]（每 warp 独占 32 槽）+ barrier ×2/head + 串行 32 加
//       （step_norm 先例：串行 vs xor 树 ~1e-7 相对差，oracle 容差面）。**barrier 一致性**：
//       原核 `b > n_bid || b >= max_blocks → return` 为 warp 级早退（warp 内 b 一致）——
//       OpenCL barrier 面 workgroup 全 items 必须同数到达 → 重构为 valid 旗标 + 全 items
//       同走 4 head × 2 barrier，无效 items 写 0 不写 out（语义等价，无早退分叉）。
//   [2] gx = 256、lbx = 256 → global = 65536、local = 256。**重构**：原核 CTA×warp 跨步
//       （b 起点 cta*8+warp ∈ [0,2048)、跨步 gridDim.x*8 = 2048）仅分派面——每 (b,qi) 分数
//       独立、写位独立 → 任意覆盖分派同值。本核取**每 work-item 一 b**（b = get_global_id(0)，
//       跨步 get_global_size(0) = 65536 保 max_blocks > 65536 亦全覆盖）；点积取 lane 分区
//       （partial_j = 4 维点积，j = 0..31，与原核 lane 分区同）再串行 32 加（归约序差 ~1e-7）。
//       每 item 私有累加、无 shared、无 barrier → 早退/跨步分叉无涉。qs  staging（16KB shared）
//       省版：q_idx 直读 global（值同；性能注记在案——multi 路 miss=4 低频）。
//       early_exit 实参收而不用（无 staging 面；b > top items 本就 no-op，语义等价）。
// 数值语义镜像注记：
//   - 点积 4 维式 = k0*q0 + k1*q1 + k2*q2 + k3*q3（左结合，同原核文本；fma 收缩面两侧各自
//     编译器决定，~1e-7 相对差容差内）；
//   - relu 逐 head：score += d > 0 ? d : 0（h = 0..3 序同原核）；
//   - 尾块 +1e9f（b == n_bid && n_kv % 4 != 0）同原核；
//   - 1e9f = float 字面（原核 1e9f）。
// 可移植性：OpenCL C 1.2 核心（barrier/__local/long——无扩展、无 subgroup）。
// ============================================================================

#define A2_IDX_DIM 128
#define A2_IDX_HEADS 4
#define A2_R 4
#define A2_SCORE_WARPS 8

// [1] block_scores_kernel（qsa_select.cu:41）。nq=1 约束见文件头注（blockIdx.y 丢失面）。
kernel void k_block_scores_scalar(global const float* pooled, global const float* dead,
                                  global const float* q_idx, global const int* steps, long max_blocks,
                                  global float* out) {
    const int cta = (int) get_group_id(0);          // = blockIdx.x（1D 折叠组号）
    const int lid = (int) get_local_id(0);          // ∈ [0, 256)
    const int warp = lid >> 5, lane = lid & 31;
    const long b = (long) cta * A2_SCORE_WARPS + warp;
    const int qi = 0;                               // blockIdx.y 丢失 → nq=1 约束（头注）
    const int* st = steps + (size_t) qi * 4;
    const long n_kv = st[1];                        // kStepNKv
    const long n_bid = st[2];                       // kStepNBid
    const int valid = (b <= n_bid && b < max_blocks);

    __local float red[A2_SCORE_WARPS * 32];         // 每 warp 独占 32 槽（warp 间无重叠）

    float score = 0.0f;
    for (int h = 0; h < A2_IDX_HEADS; ++h) {
        float d = 0.0f;
        if (valid) {
            const float* key = (b == n_bid) ? dead : pooled + b * A2_IDX_DIM;
            const float k0 = key[lane * 4], k1 = key[lane * 4 + 1], k2 = key[lane * 4 + 2],
                        k3 = key[lane * 4 + 3];
            const float* q = q_idx + (size_t) qi * A2_IDX_HEADS * A2_IDX_DIM + lane * 4;
            const float* qh = q + h * A2_IDX_DIM;
            d = k0 * qh[0] + k1 * qh[1] + k2 * qh[2] + k3 * qh[3];      // :56 左结合式
        }
        red[warp * 32 + lane] = d;
        barrier(CLK_LOCAL_MEM_FENCE);              // 全 items 同数到达（valid 旗标面，头注）
        float ssum = 0.0f;
        for (int j = 0; j < 32; ++j) ssum += red[warp * 32 + j];   // 串行 vs xor 树 ~1e-7（头注）
        barrier(CLK_LOCAL_MEM_FENCE);              // 读毕方可重写（次 head）
        score += ssum > 0.0f ? ssum : 0.0f;        // relu 逐 head（:57）
    }
    if (valid && lane == 0) {
        if (b == n_bid && n_kv % A2_R != 0) score += 1e9f;            // :66-67 尾块
        out[(size_t) qi * max_blocks + b] = score;                    // :68
    }
}

// [2] block_scores_multi_kernel（qsa_select.cu:2074，body :2014）。8 实参形态（own=false）；
// 9 实参 rows 形态 → arg_fail → replay（头注）。early_exit 收而不用（头注）。
kernel void k_block_scores_multi_scalar(global const float* pooled, global const float* dead,
                                        global const float* q_idx, global const int* steps, int nq,
                                        long max_blocks, global float* out, char early_exit) {
    const long gid = (long) get_global_id(0);       // ∈ [0, 65536)
    const long stride = (long) get_global_size(0);  // = gx*lbx = 65536（覆盖跨步面）
    // top = max n_bid（原核 staging 面同值；每 item 直读 steps，无 barrier）
    long top = 0;
    for (int qi = 0; qi < nq; ++qi) {
        const long v = steps[(size_t) qi * 4 + 2];
        if (v > top) top = v;
    }
    for (long b = gid; b <= top && b < max_blocks; b += stride) {
        for (int qi = 0; qi < nq; ++qi) {
            const long n_bid = steps[(size_t) qi * 4 + 2];
            if (b > n_bid) continue;                            // :2035
            const long n_kv = steps[(size_t) qi * 4 + 1];
            const float* key = (b == n_bid) ? dead : pooled + b * A2_IDX_DIM;
            const float* qs = q_idx + (size_t) qi * A2_IDX_HEADS * A2_IDX_DIM;
            float score = 0.0f;
            for (int h = 0; h < A2_IDX_HEADS; ++h) {
                // lane 分区 partial_j（j = 0..31，4 维式同原核 :2060）再串行 32 加（归约序差面）
                float ssum = 0.0f;
                for (int j = 0; j < 32; ++j) {
                    const float k0 = key[j * 4], k1 = key[j * 4 + 1], k2 = key[j * 4 + 2],
                                k3 = key[j * 4 + 3];
                    const float* qh = qs + h * A2_IDX_DIM + j * 4;
                    ssum += k0 * qh[0] + k1 * qh[1] + k2 * qh[2] + k3 * qh[3];
                }
                score += ssum > 0.0f ? ssum : 0.0f;             // relu 逐 head（:2063）
            }
            if (b == n_bid && n_kv % A2_R != 0) score += 1e9f;  // :2065-2066 尾块
            out[(size_t) qi * max_blocks + b] = score;          // :2068
        }
    }
}