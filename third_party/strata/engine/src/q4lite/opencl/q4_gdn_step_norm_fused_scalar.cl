// q4_gdn_step_norm_fused_scalar.cl — gdn_step_norm_kernel（fused decode 单 token 版）的可移植标量变体。
// ============================================================================
// 转写来源（CUDA 原核）：
//   kernel 体   = src/kernels/cuda/fused_gdn.cu:22-78（template <bool SILU> gdn_step_norm_kernel；
//     S=128, RG=4, RPG=32，launch <<<h_v, dim3(S,RG)>>>）。
//   host 面     = fused_gdn.cu:175-179 fused_gdn_step_norm = step_norm<false>（**sigmoid** 实例——
//     q4lite decode 唯一消费点 q4_gdn.cu:707；SILU=true 实例 = fused_gdn_step_norm_silu，消费点
//     src/qwen35/q36ref.cu:628，不在 q4lite target 源单（q4_mixer_sources.cmake 无 q36ref）→ 本 .cl
//     只镜像 sigmoid 支，见回报「待证点」）。
//   发射名      = shim 剥模板参 = "gdn_step_norm_kernel"（build/android-opencl/cpu_shim/fused_gdn.cu.cpp
//     实锤；全 shim 树唯一发射源 = fused_gdn.cu.cpp）。
//   实参序（launch 面 12 件，shim 广播序）= (state, q, k, v, gate, beta, z, gamma, eps, y, h_k, h_v)；
//     调用点 q4_gdn.cu:707：q=sc.h、k=sc.h+hk*S、v=sc.h+2*hk*S（独立指针，非 hbuf 合并）、
//     gate=sc.gate、beta=sc.beta（per-head 标量，N=1）、z=pj_z_ 面、gamma=w.norm、y=pj_y_ 面。
//   配对宏      = include/strata/kernels/gdn_pairing.hpp:9 STRATA_GDN_QH = head/(h_v/h_k)
//     （Q4_MIXER_DEFS 定义 STRATA_GDN_PAIR_GROUPED=1，q4_mixer_sources.cmake:12）。
// 坏核根因（replay）：核内 RMS 的 32-lane warp shfl xor 树（:68）+ 跨 rg 的 shared 归约
//   （red_kv/red_o/wsum）+ __syncthreads；cpu_compat identity shfl + 线程串行 replay 下全坏。
// 几何映射（注册后 shim 1D 折叠）：launch grid=h_v→gx=h_v、block=dim3(S,RG)→cl_gx 取 .x=128
//   → global = h_v*128、local = 128。本核取 **workgroup = 一个 head**（head = get_group_id(0)、
//   col = get_local_id(0) ∈ [0,128) = 状态列）：每 work-item 私有 float srow[128]（该 head 的
//   一列状态，128 行），单 token 递进一次；跨列耦合只有 RMS 的 ss（经 local red[128] + barrier，
//   无 warp/shfl）。范式照 q4_gdn_step_norm_multi_scalar.cl（已设备 hit 的验证过的重构）。
// 与 multi 版的差异（本核 specifics）：
//   - **单 token**：无 t 循环（multi 版循环 n token；decode N==1 一次递进）；
//   - q/k/v 是**独立指针**（非 hbuf 合并 + qk/value_dim 偏移）：k/q 按 [qh*S+col]、v/z/y 按
//     [head*S+col]；qh = head/(h_v/h_k)（STRATA_GDN_PAIR_GROUPED）；
//   - gate/beta 是 per-head 标量（gate[head]/beta[head]，非 [t*h_v+head]）；
//   - 输出门 **sigmoid**（SILU=false）：y = oc*scale*gamma[col]*(1/(1+exp(-z)))（:76）；
//   - state 写回 = 每步即时（原核 update 循环内 base[r*row_stride]=s[r]，:58），非 multi 版末写回。
// 数值语义镜像注记：
//   - kv 点积 = 原核 4 段（rg=0..3，各 32 行单累加 fma 链，:47-48）再 ((p0+p1)+p2)+p3（:51）；
//   - s 更新 = mad(g, s, k*delta)（k*delta 先单独舍入，:56 同构）；o = 4 段 fma 链（用**更新后** s，
//     :57）再 ((q0+q1)+q2)+q3（:64 左结合）；
//   - oc = o_total * rsqrt(128)（:64 rsqrtf）；ss 原核 = warp xor 树（32 列）+ wsum[0..3] 顺序加
//     （:68-72），本核 = 128 列串行加（差 ~1e-7 相对，oracle 容差面，参照 .cl 同注）；
//   - scale = rsqrt(ss/128 + eps)（:73）；y 左结合序 ((oc*scale)*gamma)*sigmoid（:76）；
//     exp 用 OpenCL exp()（原核 __expf 为 fast-math 近似；replay/oracle 面均为精确 libm，
//     本核与 oracle 同精确面——参照 .cl 同注）。
// 可移植性：OpenCL C 1.2 核心（barrier/local/mad/rsqrt/exp——无扩展、无 subgroup）。
// ============================================================================

kernel void k_gdn_step_norm_fused_scalar(global float* state,
                                         global const float* q,
                                         global const float* k,
                                         global const float* v,
                                         global const float* gate,
                                         global const float* beta,
                                         global const float* z,
                                         global const float* gamma, float eps,
                                         global float* y, int h_k, int h_v) {
    const int head = get_group_id(0);
    const int col = get_local_id(0);          // 状态列 ∈ [0, 128)
    if (head >= h_v) return;                  // workgroup 一致守卫（global = h_v*128 恰覆盖）

    const int S = 128;                        // fused_gdn.cu:14（static_assert S == ssm_state_size）
    const int qh = head / (h_v / h_k);        // STRATA_GDN_PAIR_GROUPED（gdn_pairing.hpp:9）
    const size_t row_stride = (size_t)h_v * S;    // state[row][head][col]：row 跨步 h_v*S

    __local float red[128];                   // oc^2 跨列归约（RMS）

    // 初始状态列（镜像 :40-43；__restrict__ 普读同值）
    float srow[128];
    for (int r = 0; r < S; ++r) srow[r] = state[(size_t)r * row_stride + (size_t)head * S + col];

    const float g = exp(gate[head]);          // :45（原核 __expf）

    // kv_col = Σ_row srow[row] * K[row]，K[row] = k[qh*S + row]（sk 面 :38）。
    // 原核 4 段 fma 链（rg=0..3 各 RPG=32 行，:47-48）再 ((p0+p1)+p2)+p3（:51）。
    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
    for (int r = 0; r < 32; ++r) {
        p0 = mad(srow[r], k[(size_t)qh * S + r], p0);
        p1 = mad(srow[32 + r], k[(size_t)qh * S + 32 + r], p1);
        p2 = mad(srow[64 + r], k[(size_t)qh * S + 64 + r], p2);
        p3 = mad(srow[96 + r], k[(size_t)qh * S + 96 + r], p3);
    }
    const float kv_col = ((p0 + p1) + p2) + p3;
    // delta[col] = (V[col] - g*kv_col) * beta[head]（:52；beta per-head 标量）
    const float delta = (v[(size_t)head * S + col] - g * kv_col) * beta[head];

    // 更新 + 写回 + o 点积（镜像 :54-59：s = fma(g, s, K*delta) 先行、K*delta 单独舍入；
    // o = fma(s_new, Q, o) 4 段 fma 链用更新后 s；state 即时写回 :58）。
    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    for (int r = 0; r < 32; ++r) {
        srow[r] = mad(g, srow[r], k[(size_t)qh * S + r] * delta);
        state[(size_t)r * row_stride + (size_t)head * S + col] = srow[r];
        q0 = mad(srow[r], q[(size_t)qh * S + r], q0);
    }
    for (int r = 0; r < 32; ++r) {
        srow[32 + r] = mad(g, srow[32 + r], k[(size_t)qh * S + 32 + r] * delta);
        state[(size_t)(32 + r) * row_stride + (size_t)head * S + col] = srow[32 + r];
        q1 = mad(srow[32 + r], q[(size_t)qh * S + 32 + r], q1);
    }
    for (int r = 0; r < 32; ++r) {
        srow[64 + r] = mad(g, srow[64 + r], k[(size_t)qh * S + 64 + r] * delta);
        state[(size_t)(64 + r) * row_stride + (size_t)head * S + col] = srow[64 + r];
        q2 = mad(srow[64 + r], q[(size_t)qh * S + 64 + r], q2);
    }
    for (int r = 0; r < 32; ++r) {
        srow[96 + r] = mad(g, srow[96 + r], k[(size_t)qh * S + 96 + r] * delta);
        state[(size_t)(96 + r) * row_stride + (size_t)head * S + col] = srow[96 + r];
        q3 = mad(srow[96 + r], q[(size_t)qh * S + 96 + r], q3);
    }
    const float o_total = ((q0 + q1) + q2) + q3;
    const float oc = o_total * rsqrt((float)S);                    // :64（rsqrtf）

    // RMS over the head's 128 outputs：原核 warp xor 树（32 列）+ wsum[0..3]（:68-72）；
    // 本核 = 128 列串行加（local + barrier，免 warp；差 ~1e-7 相对，文件头注）。
    red[col] = oc * oc;
    barrier(CLK_LOCAL_MEM_FENCE);
    float ss = 0.0f;
    for (int c = 0; c < S; ++c) ss += red[c];
    barrier(CLK_LOCAL_MEM_FENCE);   // 全 item 读完 red 才允许重写（串行 replay 安全面）
    const float scale = rsqrt(ss / (float)S + eps);                // :73

    // 输出门 sigmoid（SILU=false，:76；左结合序）
    const float zz = z[(size_t)head * S + col];
    y[(size_t)head * S + col] = oc * scale * gamma[col] * (1.0f / (1.0f + exp(-zz)));
}