// ============================================================================
// q4_block_scores_prefill_scalar.cl — block_scores_kernel prefill 路标量转写草案（2026-12-14，agent-3）。
// 状态：草案（/tmp 件，未注册、未入共享树）；注册前置与施工单见
//       docs/并行施工_block_scores_prefill转写草案_20261214.md。
// ============================================================================
// 转写来源（CUDA 原核，src/kernels/cuda/qsa_select.cu）：
//   核体 = block_scores_kernel :41-68（warp-per-block，单发射名核）；
//   launch = :3355-3357 <<<dim3(ceil(reach/8), nq), SCORE_WARPS*32=256>>>；
//   实参序（shim 广播序，build/android-opencl/cpu_shim/qsa_select.cu.cpp:3350 实锤）
//     = (pooled, dead, q_idx, steps, max_blocks, scores) 6 件。
//   几何常量 IDX_DIM=128 / IDX_HEADS=4 / R=4 / SCORE_WARPS=8（:26-31，
//     编译期 static_assert 于 core/geometry.hpp）。
//   语义：qi = blockIdx.y；b = blockIdx.x*8 + (threadIdx.x>>5)；b > n_bid || b >= max_blocks
//     → 早退不写（:50）；尾块 b == n_bid 读 dead 行（不完整尾块的 key，:52）；每 lane 持
//     4 维（lane*4..+3，float4 :53），4 个 indexer head 各 128 维点积（warp xor 蝶形
//     16,8,4,2,1 :61）→ relu 逐 head 累加（:62）；lane==0 写 out[qi*max_blocks+b]（:66），
//     尾块且 n_kv % 4 != 0 → +1e9f（:65）。
// 到达面（发射点清单，详见报告 §1）：
//   生产 prefill 主路 prefill.cpp:5966-5970（active = 批末 query n_bid+1 ≥ 1，
//   nq = nb ≤ sel_batch=256 默认 :1666）；q4_attn.cu:868/:916-917/:1023（nq=1
//   decode-LSA/verify-share 或 nb 窗口 fallback，active>0 面）；STRATA_IDX_FP16_CHECK
//   调试路 prefill.cpp:6061（nb > 64 落本核，reach = max_blocks）。
//   decode nq ≤ 8 默认面走 multi（idx51 已注册，安全）——本核只达 active>0 / nq>64 面。
// 坏核根因（replay）：:61 xor 蝶形 shfl 经 cpu_compat identity → 每 lane 只持自身 4 维
//   部分和 → score = Σ relu(4 维点积) ≠ Σ relu(128 维点积) → 选择坏 → 前向坏。
//   本件零 shuffle/零 warp 原语：每 work-item 串行算一个 (qi, b) 的整 128 维点积。
// nq（y 维）恢复——关键约束与对策：
//   shim --cl 广播面 1D 折叠丢 gy/gz（strata_cl_dispatch.hpp:322 (void)gy/(void)gz）→
//   blockIdx.y = nq 丢失。既有 q4_block_scores_scalar.cl [1] 件的 nq=1 约束（只算 query 0）
//   对 prefill 面不成立（nq 至多 256，且 q4_attn.cu:916 窗口路 nb>1）→ 本件加第 7 尾参
//   int nq（核内环恢复 y 维）。nq 供给（注册前置，两路，详见报告 §4）：
//     A. shim remap（cu_to_cpu_shim.py qsa_select.cu 支给 launch 实参尾 append "(int) nq"——
//        nq 系 launch 点作用域内变量；先例：attn_chunk n_head/n_q 尾加（生成 shim
//        qsa_decode_attn.cu.cpp:1192-1196 实锤）、q4_moe 三核实参 remap）；
//     B. CUDA ABI 尾加（qsa_select.cu:41 签名 + :3356 launch 加 int nq，核体不消费——
//        先例：k_argmax_par ABI 尾 int N（q4_glue.cu:292/:345）、k_hc_norm_rot/k_s8_split2f
//        尾 int ntok/rows_b、moe_merge_inject_n_kernel 尾 int N）。
//   中间态安全：7 参 .cl × 6 实参 launch（nq 供给未落）→ cl_set_arg 越界 → arg_fail →
//   整发射落 replay（零回归；GDN 16-vs-15 参、multi 9-vs-8 参先例面，strata_cl_dispatch.hpp）。
// 几何映射（注册后 shim 1D 折叠，strata_cl_dispatch.hpp:313-327）：
//   launch grid=(ceil(reach/8), nq)、block=256 → 折叠 global[0]=ceil(reach/8)*256、
//   local[0]=256、workgroups = ceil(reach/8)（get_num_groups(0) = gx）。reach =
//   (active>0 && active<max_blocks) ? active : max_blocks（:3310）；active = 批末 query
//   n_bid + 1（prefill.cpp:5953-5955，C-1：n_bid 随位置升）。gy(nq)/gz 丢弃 → 尾参面。
//   **映射（稠密，无空转计算）**：workgroup w 拥有 query qi ∈ {w, w+gx, w+2gx, ...}
//   （跨步 gx 恰覆盖 [0,nq) 一次——每 query 唯一 owner，gx < nq 亦不重叠）；owner 内
//   items 跨步 b = lid + k*ls 覆盖 [0, min(n_bid, max_blocks-1)]。
//   vs multi 先例 [2] 的 b=gid 跨步映射：本映射零空转计算（w ≥ nq 的 workgroup 空环
//   零成本退出；lid > n_bid 的 item b 环零迭代但照达 barrier——计数一致），query 流量
//   = nq×2KB（每行 global 只读一次，tile 内广播）。
// 工作分解（一 work-item 一输出元素，无 RMW 竞争）：
//   每输出元素 out[qi*max_blocks+b] 恰由一个 work-item 计算并写；qi 环 loop bound
//   （w/gx/nq）workgroup 全体一致 → barrier 无分歧；b 环内无 barrier（per-item 跨步，
//   迭代数分歧合法）。__local qtile[4*128] = 2KB query 行 tile：每 (workgroup, qi)
//   协作装载（ls items 跨步，ls=256 时每件 2 float），barrier ×2（装载后 / 次 qi 覆写前）；
//   原核 q_idx 直读面（每 lane 读自身 4 维）值等价。
// 数值语义镜像注记：
//   - 4 维点积 = k0*q0 + k1*q1 + k2*q2 + k3*q3（左结合，同原核 :59 文本；lane ↔ j 分区
//     同原核 lane 分区）；
//   - 归约 = bs_reduce32_lane0：31 加平衡树（a[16]→b[8]→c[4]→(c0+c2)+(c1+c3)）——
//     **逐位镜像**原核 __shfl_xor_sync(0xffffffff, d, o)（o=16,8,4,2,1）蝶形的 lane-0 值
//     （host float32 模拟验证：32 随机值位相等，/tmp/verify_tree_agent3.py，2026-12-14；
//     串行 32 加则位不同——先例 [1]/[2] 取串行 ~1e-7 面，本件取同 31 加成本的逐位树）。
//     原核只 lane 0 写（:64-66）→ 树面即足；
//   - fma 收缩面：两侧编译器 fma 选择可不同 → ~1e-7 相对差（先例共同注记）；选择边界
//     翻转风险 → oracle 应对 topk ids 比对，不只 score 容差；
//   - relu 逐 head：score += d > 0 ? d : 0（h = 0..3 序同原核）；尾块 +1e9f
//     （b == n_bid && n_kv % 4 != 0）同原核；1e9f = float 字面（原核 :65）；
//     写位 out[qi*max_blocks+b] 同原核（行距 max_blocks）。
//   - 不书面（b > n_bid 或 b ≥ max_blocks）：原核 return 不写 → 本件跳过（两版面缓冲
//     均保原值，语义等价）。
// f16 解码面（lead 指令项，实测状态如实报告）：
//   本核输入路全 fp32——pooled/dead/q_idx = float*（layer.hpp:253-255 idx_pooled/idx_dead、
//   :376 q_idx；q4lite 面 q4_attn.hpp:58 ix_pooled float*、q4_attn.cu:420/:530 分配
//   4B/float 实锤）→ 当前路无 f16 解码消费。按指令收 f16_bits.hpp:73 f32_from_f16 的
//   逐位镜像（bs_f32_from_f16；ac_f32_from_f16 同款先例，q4_attn_chunk_scalar.cl），
//   以 #ifdef BS_F16_POOLED 守护（默认关——避未用函数告警面），预留未来 fp16 pooled
//   indexer 扩展点（STRATA_IDX_FP16_CHECK / KV-streaming 设计问题面，prefill.cpp:6040-6043）。
//   启用时：pooled/dead/q_idx 读面改 ushort + bs_f32_from_f16 解码（逐点替换）。
// local 预算：
//   qtile[512] float = 2048 B（静态）；私有 v[32]/a[16]/b[8]/c[4] 不占 local（private 面）。
//   vs 先例静态上限 20.5KB（q4_attn_chunk_scalar.cl 头注 sq16KB+sp4KB+srow0.5KB）——1/10。
//   K90（Adreno 830）CL_DEVICE_LOCAL_MEM_SIZE / 每 workgroup 上限 unconfirmed → 若 < 2KB
//   launch_fail → 自动落 replay（零退化；先例注记机制）。
// 未转写面（如实报告）：
//   - scores_multi_on / rows / halve / multi_tiled / thread / simt 面：各系独立核
//     （multi idx51 已注册；thread/simt no_reg → replay），非本核范围；
//   - early_exit / QsaScoreRows 参数面：本核 ABI 无此参（multi 核面）。
// 可移植性：OpenCL C 1.2 核心（barrier/__local/long/as_float——无扩展、无 subgroup、
//   无 half 内建）。int64 一律 long（LP64/Android arm64）。
// ============================================================================

#define BS_IDX_DIM 128        // IDX_DIM（qsa_select.cu:28）
#define BS_IDX_HEADS 4        // IDX_HEADS（:28）
#define BS_R 4                // R（:28）
#define BS_SCORE_WARPS 8      // SCORE_WARPS（:31；折叠几何注记用，核内不消费）
#define BS_STEP_COUNT 4       // qsa.hpp:165 kStepCount
#define BS_STEP_NKV 1         // qsa.hpp:162 kStepNKv
#define BS_STEP_NBID 2        // qsa.hpp:163 kStepNBid

// f16_bits.hpp:73 f32_from_f16 的逐位镜像（精确解码，无舍入；subnormal 正规化不 flush——
// flush-to-zero 会造 2^-24 → 0 的 100% 相对错，f16_bits.hpp 头注明训；ac_f32_from_f16
// 同款先例）。守护扩展点：当前 fp32 路不消费（文件头注「f16 解码面」）；定义
// BS_F16_POOLED 启用。
#ifdef BS_F16_POOLED
static inline float bs_f32_from_f16(ushort h) {
    const uint sign = (uint) (h & 0x8000u) << 16;
    const uint ex = (uint) ((h >> 10) & 0x1Fu);
    const uint man = (uint) (h & 0x3FFu);
    uint out;
    if (ex == 0) {
        if (man == 0) {
            out = sign;
        } else {
            uint m = man;
            int s = 0;
            while ((m & 0x400u) == 0) { m <<= 1; ++s; }
            out = sign | ((uint) (113 - s) << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (ex == 31) {
        out = sign | 0x7F800000u | (man << 13);
    } else {
        out = sign | ((uint) (ex - 15 + 127) << 23) | (man << 13);
    }
    return as_float(out);
}
#endif

// lane-0 xor 蝶形逐位镜像：v[0..31] = 各 lane 的 4 维部分和（lane ↔ j 分区），返回值 =
// 原核 __shfl_xor_sync(0xffffffff, d, o)（o = 16,8,4,2,1）蝶形的 lane-0 值。
// 推导：offset o 后 lane i 持 d_i + d_{i^o}（全 lanes 同读前步值）→ lane-0 链 =
// a[i]=v[i]+v[i+16]（i<16）→ b[i]=a[i]+a[i+8]（i<8）→ c[i]=b[i]+b[i+4]（i<4）→
// (c[0]+c[2])+(c[1]+c[3])。共 31 加，与串行 32 加同成本、位相等（host float32 模拟
// 验证：/tmp/verify_tree_agent3.py，2026-12-14 agent-3；串行面位不同，对照在案）。
static inline float bs_reduce32_lane0(const float* v) {
    float a[16], b[8], c[4];
    for (int i = 0; i < 16; ++i) a[i] = v[i] + v[i + 16];
    for (int i = 0; i < 8; ++i) b[i] = a[i] + a[i + 8];
    for (int i = 0; i < 4; ++i) c[i] = b[i] + b[i + 4];
    return (c[0] + c[2]) + (c[1] + c[3]);
}

// block_scores_kernel（qsa_select.cu:41）标量转写，prefill 路。实参序 = launch 序
// （shim 广播序，qsa_select.cu.cpp:3350 实锤）+ 尾加 nq（y 维恢复，文件头注）：
// (pooled, dead, q_idx, steps, max_blocks, scores, nq)。
kernel void k_block_scores_prefill_scalar(global const float* pooled, global const float* dead,
                                          global const float* q_idx, global const int* steps,
                                          long max_blocks, global float* scores, int nq) {
    __local float qtile[BS_IDX_HEADS * BS_IDX_DIM];        // 2KB query 行 tile（文件头注「local 预算」）

    const int w = (int) get_group_id(0);                   // = blockIdx.x 折叠组号 ∈ [0, gx)
    const int gx = (int) get_num_groups(0);                // = ceil(reach/8)（折叠面，文件头注）
    const int lid = (int) get_local_id(0);
    const int ls = (int) get_local_size(0);                // = 256（launch block 面；任意合法值）

    // y 维（nq）恢复：workgroup w 拥有 qi ∈ {w, w+gx, ...}——每 query 唯一 owner，
    // gx < nq 亦不重叠（文件头注「几何映射」）。w ≥ nq → 空环零成本退出。
    for (int qi = w; qi < nq; qi += gx) {
        // query 行协作装载（512 float；ls items 跨步）。loop bound workgroup 一致 →
        // barrier 无分歧。
        global const float* qsrc = q_idx + (size_t) qi * (BS_IDX_HEADS * BS_IDX_DIM);
        for (int i = lid; i < BS_IDX_HEADS * BS_IDX_DIM; i += ls) qtile[i] = qsrc[i];
        barrier(CLK_LOCAL_MEM_FENCE);

        const int* st = steps + (size_t) qi * BS_STEP_COUNT;
        const long n_kv = st[BS_STEP_NKV];                 // :48
        const long n_bid = st[BS_STEP_NBID];               // :48

        // b 环：per-item 跨步（环内无 barrier，迭代数分歧合法）；双 guard 同原核 :50
        // 早退（b > n_bid || b >= max_blocks → 不写）。
        for (long b = lid; b <= n_bid && b < max_blocks; b += ls) {
            // 尾块读 dead 行（:52）；否则 pooled 行（行距 IDX_DIM）。
            global const float* key = (b == n_bid) ? dead : pooled + b * BS_IDX_DIM;
            float score = 0.0f;
            for (int h = 0; h < BS_IDX_HEADS; ++h) {
                // lane ↔ j 分区 4 维部分和（:53/:59 左结合式），再 lane-0 xor 树逐位镜像。
                float v[32];
                for (int j = 0; j < 32; ++j) {
                    const float k0 = key[j * 4], k1 = key[j * 4 + 1], k2 = key[j * 4 + 2],
                                k3 = key[j * 4 + 3];
                    const float* qh = qtile + h * BS_IDX_DIM + j * 4;
                    v[j] = k0 * qh[0] + k1 * qh[1] + k2 * qh[2] + k3 * qh[3];
                }
                const float d = bs_reduce32_lane0(v);      // == 原核 :61 蝶形 lane-0 值（逐位）
                score += d > 0.0f ? d : 0.0f;              // relu 逐 head（:62）
            }
            if (b == n_bid && n_kv % BS_R != 0) score += 1e9f;   // 尾块（:65）
            scores[(size_t) qi * max_blocks + b] = score;        // （:66；行距 max_blocks）
        }
        barrier(CLK_LOCAL_MEM_FENCE);                      // 次 qi 覆写 qtile 前（全 items 同数到达）
    }
}