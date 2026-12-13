// ============================================================================
// q4_attn_merge_v2_scalar.cl — a2-attn-kv 批（2026-12-13）：attn_merge_v2_kernel 的标量转写。
// ============================================================================
// 转写来源（CUDA 原核）：
//   kernel 体 = src/kernels/cuda/qsa_decode_attn.cu:925-961（template <int U=kMergeU=16>
//     attn_merge_v2_kernel；__launch_bounds__(HD)；launch :1113 dim3(n_head, n_q) × dim3(HD=256)，
//     经 launch_merge/launch_merge_batch/launch_pdl 四消费点 :1235/:1346/:1424/:1478）。
//   实参序（shim 广播序，build/android-opencl/cpu_shim/qsa_decode_attn.cu.cpp:1112 实锤）=
//     (part_acc, part_m, part_l, n_chunks(int), steps, attn, scratch_stride(long long)) 7 件。
//   几何：HD=256（:32）、G = n_head/n_head_kv = 24/2 = 12（:33，core/geometry.hpp:39-40）、
//     CHUNK=64（:36）。h = blockIdx.x；kvh = h/G、hl = h%G；d = threadIdx.x ∈ [0,256)；
//     query = blockIdx.y（scratch_stride 与 attn 偏移按 y）。
//   v2 ≡ v1  bitwise：:875-888 注记 + qsa_merge_daily_parity 实证——v2 的 U=16 批量载/select
//     与 v1 的 branch-continue 逐位同值（skipped chunk：w=exp(-FLT_MAX-M)=0 → fma(0,·,L)=L
//     精确；m==-FLT_MAX chunk：l=0 → 同）。本 .cl 取 v1 简单环形态（同值、更短）。
//   数值语义：M = max(pm[c*G])；w = __expf(m - M)；L = fma(l, w, L)；acc = fma(pa[c*G*HD+d],
//     w, acc)（:950-955 序同）；out = L > 0 ? acc/L : 0（:958）。part_m 布局 [chunk][head]
//     （base = kvh*n_chunks*G + hl，跨步 G）；part_l 同；part_acc [chunk][head][HD]。
// 坏核根因（replay）：本核**无** shared/shfl/syncthreads/atomic——replay 数值正确（纯元素级）；
//   注册收益 = GPU 腿性能（734 miss 的 CPU 发射税）。与 block_scores 族不同：注册是优化不是
//   正确性必需。
// **nq=1 约束（关键，注册前必读）**：query = blockIdx.y——shim --cl 广播面 1D 折叠
//   （strata_cl_dispatch.hpp:483-487：gy/gz 丢弃）丢 y 维，且 n_q 不在实参面（7 件无 n_q）→
//   本 .cl 只算 query 0（blockIdx.y=0：scratch_stride/attn 零偏移、steps[0*4+3] 取宽）。
//   发射面取证：decode 路 qsa_decode_attn_batch n_q=1（q4_attn.cu:1002 attn_decode_dev）✓；
//   **窗口/ prefill 路 n_q = nb > 1**（q4_attn.cu:869-871 attn_run、:1077 attn_window_dev，
//   nb = min(attn_batch, N-t0)，attn_batch = 32/256）→ 注册后这些发射只算 query 0 = 坏。
//   裁决面：dispatch 2D 支持（gy 透传或 shim 展平）前，本核注册与否由 lead 按设备发射面裁决
//   （decode-only 剖面可注；含窗口/verify 剖面勿注）。replay 对本核恒正确（无坏核根因）。
// 几何映射（注册后 shim 1D 折叠）：gx = n_head、lbx = HD = 256 → global = n_head*256、
//   local = 256；h = get_group_id(0)、d = get_local_id(0)（y 维丢失，见上约束）。
// __expf vs exp：原核 __expf 快近似；本核 exp() 精确面（replay/oracle 双侧精确 libm 同面，
//   GDN .cl 先例注记）；设备 CUDA 腿 __expf 差 ~ULP 级，w ∈ (0,1] 权重面容差面。
// 可移植性：OpenCL C 1.2 核心（fma/fmax/exp/min——无扩展、无 subgroup）。
// ============================================================================

#define A2_HD 256
#define A2_G 12        // n_head/n_head_kv = 24/2（core/geometry.hpp:39-40 编译期几何；变几何需同步）
#define A2_CHUNK 64    // qsa_decode_attn.cu:36
#define A2_FLT_MAX 3.402823466e+38f

kernel void k_attn_merge_v2_scalar(global const float* part_acc, global const float* part_m,
                                   global const float* part_l, int n_chunks, global const int* steps,
                                   global float* attn, long scratch_stride) {
    const int h = (int) get_group_id(0);            // = blockIdx.x（1D 折叠组号）
    const int d = (int) get_local_id(0);            // = threadIdx.x ∈ [0, 256)
    // blockIdx.y == 0（nq=1 约束，头注）：scratch_stride / attn 的 y 偏移恒 0。
    (void) scratch_stride;
    const int width = steps[3];                     // steps[blockIdx.y*kStepCount + kStepWidth=3]，y=0 → 3
    const int n_act = width > 0 ? min(n_chunks, (width - 1) / A2_CHUNK + 1) : 0;   // :940-941
    const int kvh = h / A2_G, hl = h % A2_G;        // :943
    const size_t base = (size_t) kvh * n_chunks * A2_G + hl;
    const float* pm = part_m + base;                // [chunk] 跨步 G（:944-946）
    const float* pl = part_l + base;
    const float* pa = part_acc + base * A2_HD + d;

    float M = -A2_FLT_MAX;                          // :947-948 merge_max_block 面（fmax 不改值面）
    for (int c = 0; c < n_act; ++c) M = fmax(M, pm[(size_t) c * A2_G]);
    float L = 0.0f, acc = 0.0f;
    for (int c = 0; c < n_act; ++c) {               // v1 branch-continue 形态（v2 ≡ v1 bitwise，头注）
        const float m = pm[(size_t) c * A2_G];
        if (m == -A2_FLT_MAX) continue;             // :951
        const float w = exp(m - M);                 // :952（原核 __expf）
        L = fma(pl[(size_t) c * A2_G], w, L);       // :953
        acc = fma(pa[(size_t) c * A2_G * A2_HD], w, acc);   // :954
    }
    attn[(size_t) h * A2_HD + d] = L > 0.0f ? acc / L : 0.0f;   // :958-959
}