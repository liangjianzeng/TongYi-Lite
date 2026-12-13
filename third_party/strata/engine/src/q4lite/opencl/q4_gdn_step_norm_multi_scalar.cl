// q4_gdn_step_norm_multi_scalar.cl — GDN 状态归一化递进（gdn_step_norm_multi_kernel）的可移植标量变体。
// ============================================================================
// 转写来源（CUDA 原核）：
//   kernel 体   = src/kernels/cuda/verify_kernels.cu:380-478（template <bool ALL_OUT, bool Q>
//     gdn_step_norm_multi_kernel；S=128, RG=4, RPG=32，launch dim3(h_v) × dim3(S,RG)=512 线程）。
//   host 面     = verify_kernels.cu:1913 gdn_step_norm_multi()；发射名（shim --cl 提取）=
//     "gdn_step_norm_multi_kernel"（build/android-opencl/cpu_shim/verify_kernels.cu.cpp 7 处）。
//   配对宏      = include/strata/kernels/gdn_pairing.hpp:9 STRATA_GDN_QH = head/(h_v/h_k)
//     （Q4_MIXER_DEFS 定义 STRATA_GDN_PAIR_GROUPED=1，q4_mixer_sources.cmake）。
//   q8_1 存储   = verify_kernels.cu:363-378 gdn_q8_1_store + include/strata/kernels/q8_1_finite.hpp
//     （q8_1_finite / q81_div=replay 面 a/b / q8_1_quant / q8_1_ds）；GdnQ81 块 = 36 B
//     {half2 ds(d,sum) | int8 qs[32]}（verify.cpp:1448 分配 *36/块 实证）。
// 坏核根因（replay）：核内 2 处 warp shfl 归约（sq_part 的 32-lane xor 树 :462、q8_1 amax/sum
//   :371-373）+ 跨 rg 的 shared 归约（red_kv/red_o/wsum）；cpu_compat identity shfl + 线程串行
//   replay 下全坏（×66 no_reg，有限垃圾）。
// 几何映射（注册后 shim 1D 折叠）：launch grid=dim3(h_v)→gx=h_v、block=dim3(S,RG)→cl_gx=b1.x=128
//   → global = h_v*128、local = 128。本核取 **workgroup = 一个 head**（head = get_group_id(0)、
//   col = get_local_id(0) ∈ [0,128) = 状态列）：每 work-item 私有 float srow[128]（该 head 的
//   一列状态，128 行），串行递进全 token；跨列耦合只有 RMS 的 ss（经 local red[128] + barrier，
//   无 warp/shfl）。免 warp、免 64KB 私有（每 item 512B 私有 + ~1KB local/workgroup）。
// 模板面运行时推断（4 个实例化 <ALL_OUT,Q> 共用一个发射名，launch 参数面同构 15 件）：
//   ALL_OUT = (n_keep == 0 && t_out_begin <= 0)   // 与 host all_out 判据逐字同（verify_kernels.cu:1880）
//   Q       = (xq != 0)
//   n       = ALL_OUT ? T : (n_keep ? *n_keep : T)
//   commit（末写回 state）= !ALL_OUT && n_keep != 0 && n > 0   // 镜像 :474；!commit 时 state 只读不写
// 注意：gdn_step_norm_groups/q8 的发射（16 参，末参 GdnGroups 结构体、grid 2D）与本 15 参核
//   参数数不符 → clSetKernelArg 越界 → dispatch false → 落 replay（零回归，见回报）。
// 数值语义镜像注记：
//   - kv/o 的点积按原核 4 段（rg=0..3，各 32 行 fma 链）再 ((p0+p1)+p2)+p3 求和（:437-440, :449-452）；
//   - s 更新 = fma(g, s, k*delta)（k*delta 先单独舍入，:444/:450 同构）；
//   - oc = o_total * rsqrt(128)（:457）；ss 原核 = warp xor 树（32 列）+ wsum[0..3] 顺序加（:462-466），
//     本核 = 128 列串行加（差 ~1e-7 相对，oracle 容差面）；
//   - y = oc*scale*gamma[col]*sigmoid(z)（:469 左结合序）；exp 用 OpenCL exp()（原核 __expf 为
//     fast-math 近似；replay/oracle 面均为精确 libm，本核与 oracle 同精确面）。
//   - q8_1：d = finite(amax/127)（q81_div replay 面 = a/b）；q = round(yv/d) 夹 ±127；ds = (d,sum)
//     各 fp32→fp16 RN-even（q4_to_f16_scalar.cl 软件转换面移植，__float2half 同 RN-even）。
// 可移植性：OpenCL C 1.2 核心（barrier/local/mad/rsqrt/exp/log/pow/round/fmax/copysign——无扩展、
//   无 subgroup）。char 符号性实现定义面：xq 声明为 global uchar*，负 q 以 (uchar)(q & 0xFF) 落
//   二进制补字节（host int8_t 读回同值）。
// ============================================================================

// fp32 → fp16 RN-even（tie-to-even，sticky 全保留）——逐字移植 q4_to_f16_scalar.cl:19-57
// （q4_f32_to_f16_rn；CUDA __float2half 同 RN-even，q8_1_ds 用）。
static inline ushort k_gdn_f32_to_f16_rn(float f) {
    const uint u = as_uint(f);
    const uint s = (u >> 16) & 0x8000u;
    const int e = (int)((u >> 23) & 0xFFu);
    const uint m = u & 0x7FFFFFu;
    if (e == 0xFF) {                                   // inf / nan
        if (m == 0u) return (ushort)(s | 0x7C00u);     // inf
        return (ushort)(s | 0x7C00u | 0x200u | ((m >> 13) & 0x1FFu));
    }
    if (e == 0) return (ushort)s;                      // fp32 次正规 → ±0
    const uint frac = m | 0x800000u;
    int e16 = e - 112;
    if (e16 >= 0x1F) return (ushort)(s | 0x7C00u);
    if (e16 > 0) {
        const uint rem = frac & 0x1FFFu;
        uint h = frac >> 13;
        if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) h++;
        if (h == 0x800u) { h = 0u; e16++; }
        if (e16 >= 0x1F) return (ushort)(s | 0x7C00u);
        return (ushort)(s | ((uint)e16 << 10) | (h & 0x3FFu));
    }
    const int shift = 126 - e;
    uint k;
    if (shift >= 25) {
        k = 0;
    } else {
        const uint k0 = frac >> shift;
        const uint rem = frac & ((1u << shift) - 1u);
        const uint hbit = 1u << (shift - 1);
        k = k0;
        if (rem > hbit || (rem == hbit && (k & 1u))) k++;
    }
    if (k >= 0x400u) return (ushort)(s | 0x0400u);
    return (ushort)(s | k);
}

// q8_1_finite.hpp:16（kHalfMax = 65504）
static inline float k_gdn_q8_1_finite(float v) {
    return fabs(v) > 65504.0f ? copysign(65504.0f, v) : v;
}

kernel void k_gdn_step_norm_multi_scalar(global float* state,
                                         global const float* hbuf, int C,
                                         global const float* gate,
                                         global const float* beta,
                                         global const float* z,
                                         global const float* gamma, float eps,
                                         global float* y, int h_k, int h_v, int T,
                                         global const int* n_keep, int t_out_begin,
                                         global uchar* xq) {
    const int head = get_group_id(0);
    const int col = get_local_id(0);          // 状态列 ∈ [0, 128)
    if (head >= h_v) return;                  // workgroup 一致守卫（global = h_v*128 恰覆盖）

    const int S = 128;                        // verify_kernels.cu:35（static_assert S == ssm_state_size）
    const int qh = head / (h_v / h_k);        // STRATA_GDN_PAIR_GROUPED（gdn_pairing.hpp:9）
    const int qk = S * h_k;                   // q [0,qk) | k [qk,2qk) | v [2qk, ...)
    const int value_dim = S * h_v;
    const size_t row_stride = (size_t)h_v * S;    // state[row][head][col]：row 跨步 h_v*S

    // 模板面运行时推断（文件头注）
    const int ALL_OUT = (n_keep == 0 && t_out_begin <= 0) ? 1 : 0;
    const int Q = (xq != 0) ? 1 : 0;
    const int n = ALL_OUT ? T : (n_keep ? *n_keep : T);
    const int commit = (!ALL_OUT && n_keep != 0 && n > 0) ? 1 : 0;

    __local float red[128];       // oc^2 跨列归约（RMS）
    __local float yv_blk[128];    // q8_1 的 32 列块归约暂存

    // 初始状态列（镜像 :421-422；__ldg 与普读同值）
    float srow[128];
    for (int r = 0; r < S; ++r) srow[r] = state[(size_t)r * row_stride + (size_t)head * S + col];

    for (int t = 0; t < n; ++t) {
        const float* ht = hbuf + (size_t)t * C;
        const int need_out = (ALL_OUT || t >= t_out_begin) ? 1 : 0;

        const float g = exp(gate[(size_t)t * h_v + head]);            // :434（原核 __expf）
        const float beta_t = beta[(size_t)t * h_v + head];            // :441

        // kv_col = Σ_row srow[row] * K[row]，K[row] = ht[qk + qh*S + row]（sk 面 :414/:431）。
        // 原核 4 段 fma 链（rg=0..3 各 RPG=32 行）再 ((p0+p1)+p2)+p3（:437-440）。
        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
        for (int r = 0; r < 32; ++r) {
            const float kv_ = ht[qk + qh * S + r];
            p0 = mad(srow[r], kv_, p0);
            p1 = mad(srow[32 + r], ht[qk + qh * S + 32 + r], p1);
            p2 = mad(srow[64 + r], ht[qk + qh * S + 64 + r], p2);
            p3 = mad(srow[96 + r], ht[qk + qh * S + 96 + r], p3);
        }
        const float kv_col = ((p0 + p1) + p2) + p3;
        // delta[col] = (V[col] - g*kv_col) * beta_t（:441；V 区按 value head 索引）
        const float delta = (ht[2 * qk + head * S + col] - g * kv_col) * beta_t;
        // s[row] = fma(g, s[row], K[row]*delta)（:444/:450；K*delta 先单独舍入）
        for (int r = 0; r < S; ++r) {
            srow[r] = mad(g, srow[r], ht[qk + qh * S + r] * delta);
        }

        if (need_out) {
            // o = Σ_row s_new[row] * Q[row]，Q[row] = ht[qh*S + row]（sq 面 :415/:432）；4 段同构
            float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
            for (int r = 0; r < 32; ++r) {
                q0 = mad(srow[r], ht[qh * S + r], q0);
                q1 = mad(srow[32 + r], ht[qh * S + 32 + r], q1);
                q2 = mad(srow[64 + r], ht[qh * S + 64 + r], q2);
                q3 = mad(srow[96 + r], ht[qh * S + 96 + r], q3);
            }
            const float o_total = ((q0 + q1) + q2) + q3;
            const float oc = o_total * rsqrt((float)S);               // :457（rsqrtf）
            // ss = Σ_col oc^2：原核 warp xor 树（32 列）+ wsum[0..3]（:462-466）；本核串行 128 列
            red[col] = oc * oc;
            barrier(CLK_LOCAL_MEM_FENCE);
            float ss = 0.0f;
            for (int c = 0; c < S; ++c) ss += red[c];
            barrier(CLK_LOCAL_MEM_FENCE);   // 全 item 读完 red 才允许下一 token 重写（串行 replay 安全面）
            const float scale = rsqrt(ss / (float)S + eps);           // :467
            const float zz = z[(size_t)t * value_dim + (size_t)head * S + col];   // :468
            const float yv = oc * scale * gamma[col] * (1.0f / (1.0f + exp(-zz)));  // :469
            y[(size_t)t * value_dim + (size_t)head * S + col] = yv;                 // :470

            if (Q) {
                // gdn_q8_1_store（:363-378）：32 列块 amax/sum（原核 warp xor 树；本核块内串行）
                yv_blk[col] = yv;
                barrier(CLK_LOCAL_MEM_FENCE);
                const int b32 = col >> 5, lc = col & 31;
                float amax = fabs(yv_blk[b32 * 32]);
                float sum = yv_blk[b32 * 32];
                for (int j = 1; j < 32; ++j) {
                    const float vj = yv_blk[b32 * 32 + j];
                    amax = fmax(amax, fabs(vj));
                    sum += vj;
                }
                const float d = k_gdn_q8_1_finite(amax / 127.0f);    // :374（q81_div replay 面 = a/b）
                int q;
                if (amax == 0.0f) q = 0;                             // q8_1_quant（q8_1_finite.hpp:44）
                else {
                    const float qq = round(yv / d);
                    q = (int)(qq > 127.0f ? 127.0f : qq < -127.0f ? -127.0f : qq);
                }
                const size_t idx = (size_t)(t - t_out_begin) * value_dim + (size_t)head * S + col;  // :471
                const size_t off = (idx / 32) * 36;                  // GdnQ81 = 36 B/块（ds 4B + qs 32B）
                xq[off + 4 + lc] = (uchar)(q & 0xFF);                // qs 落补字节（char 符号性面，文件头注）
                if (lc == 0) {                                       // :377（lane0 写 ds）
                    const ushort hd = k_gdn_f32_to_f16_rn(k_gdn_q8_1_finite(d));
                    const ushort hs = k_gdn_f32_to_f16_rn(k_gdn_q8_1_finite(sum));
                    xq[off + 0] = (uchar)(hd & 0xFFu);               // half2 .x = d（LE 低字节）
                    xq[off + 1] = (uchar)(hd >> 8);
                    xq[off + 2] = (uchar)(hs & 0xFFu);               // half2 .y = sum
                    xq[off + 3] = (uchar)(hs >> 8);
                }
                barrier(CLK_LOCAL_MEM_FENCE);   // 全 item 读完 yv_blk 才允许下一 token 重写
            }
        }
    }

    // 末写回（镜像 :474-477：!ALL_OUT && n_keep && n>0 才 commit；!commit 时 state 只读不写）
    if (commit) {
        for (int r = 0; r < S; ++r)
            state[(size_t)r * row_stride + (size_t)head * S + col] = srow[r];
    }
}