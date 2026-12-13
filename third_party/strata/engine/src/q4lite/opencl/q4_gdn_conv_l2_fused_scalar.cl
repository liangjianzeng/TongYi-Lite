// q4_gdn_conv_l2_fused_scalar.cl — gdn_conv_l2_kernel（fused decode 单 token 版）的可移植标量变体。
// ============================================================================
// 转写来源（CUDA 原核）：
//   kernel 体   = src/kernels/cuda/fused_gdn.cu:80-100（gdn_conv_l2_kernel；S=128，
//     launch <<<channels/S, S>>>，**真 1D**（无 2D gy 丢失面，区别于 multi-token conv_l2_kernel））。
//   host 面     = fused_gdn.cu:134-143 fused_gdn_conv_l2；唯一消费点 = q4_gdn.cu:698（gdn_run
//     **N==1 decode 路**）：hist=st.hist、qkv=qkv（pj_qkv_ 面）、conv_w=w.conv、h=sc.h、
//     C=conv_dim、qk_heads=2*hk、eps=kEps。
//   发射名      = shim 提取 = "gdn_conv_l2_kernel"（build/android-opencl/cpu_shim/fused_gdn.cu.cpp
//     实锤；全 shim 树唯一发射源）。launch 实参序（6 件，**无 channels**——核内 c = blockIdx.x*S+
//     threadIdx.x 直推，h 按通道直索引）= (hist, qkv, conv_w, h, qk_heads, eps)。
// 坏核根因（replay）：核内 L2 的 32-lane warp shfl xor 树（:93）+ shared part[4] + __syncthreads
//   （:94-96）；identity shfl 下 ss 只剩 lane0 值 → q/k 块 l2 范数坏。
// 几何映射（注册后 shim 1D 折叠）：launch grid=channels/128→gx、block=128 → global = channels、
//   local = 128。**1 work-item = 1 通道**（镜像原核 c = blockIdx.x*S + threadIdx.x ≡ get_global_id(0)；
//   ch = gid、yblk = get_group_id(0) = ch/128、col = get_local_id(0) = ch%128）：hist 移位按通道
//   三元组独立（无跨 item 耦合、无竞争）；块内 L2 归约（128 通道）= local red[128] + barrier
//   （do_l2 分支在 workgroup 内一致——yblk 全组同值，barrier 安全；镜像原核 :91-97 的
//   blockIdx.x<qk_heads 一致分支内 syncthreads）。注意：**不可**取「1 workgroup = 1 块、每 item
//   串行全包 128 通道」面——hist 移位是 RMW，同组 128 item 无同步读写同一三元组 = 数据竞争
//   （host 对拍实锤非确定性，2026-12-13 gdn-cl 批）。
// **`t` 解法（本任务待证点，报告在案）**：fused 核是 decode 专用（q4_gdn.cu:697-698 N==1 路），
//   **无 t 参、t=0 隐含**——4 抽头窗 = 前 3 token 历史 + 当前 token：x0=hist[ch*3]（t-3）、
//   x1=hist[ch*3+1]（t-2）、x2=hist[ch*3+2]（t-1）、x3=qkv[ch]（t=0 当前）。与 multi-token 版
//   q4_gdn.cu:52-76 的公式 x[k] = (t-3+k)>=0 ? qkv[(t-3+k)*C+ch] : hist[ch*3+(t+k)] 在 t=0 处
//   **逐字一致**（j=-3..0 → hist[ch*3+0..2] + qkv[0*C+ch]）。hist 语义 = 滚动窗「最旧在前」，
//   fused 核**原位移位** hist（:87-89：hist[0]=v1、[1]=v2、[2]=x）——multi-token 版的 hist 更新
//   由独立 conv_hist_kernel 承担（q4_gdn.cu:711），fused 版自含。hist 写者链 = 本核（RMW）+
//   gdn_state_reset memset（cl_flush_host_buf 补灌，q4_gdn.cu:640）+ prefill conv_hist_kernel。
// 数值语义镜像注记：
//   - sum = ((x0*w0 + x1*w1) + x2*w2) + x3*w3（左结合、乘积先舍入，:86；参照 .cl 同注——原核
//     nvcc 可能契约 fma，oracle/replay 面按普通 mul+add 精确面）；
//   - y = sum/(1+exp(-sum))（silu，:90；原核 __expf → 本核 exp()，同参照 .cl 精确面注）；
//   - L2（yblk < qk_heads，:91）：ss = Σ y^2——原核 warp 树（32 列）+ part[0..3]（:93-96），
//     本核 = red[128] 串行加（差 ~1e-7 相对，oracle 容差面）；scale = rsqrt(ss+eps)（:97 rsqrtf）；
//   - h[ch] = y*scale（:99；单 token，h 无 token 跨步）；hist 移位与 l2/y 无数据依赖（x0..x3
//     先入寄存器，:85），顺序无关数值。
// 可移植性：OpenCL C 1.2 核心（barrier/local/rsqrt/exp——无扩展、无 subgroup）。
// ============================================================================

kernel void k_gdn_conv_l2_fused_scalar(global float* hist,
                                       global const float* qkv,
                                       global const float* w,
                                       global float* h,
                                       int qk_heads, float eps) {
    const int S = 128;
    const int ch = (int)get_global_id(0);       // 1 item = 1 通道（global = channels 恰覆盖）
    const int yblk = (int)get_group_id(0);      // = ch / S（local = 128）
    const int col = (int)get_local_id(0);       // = ch % S
    __local float red[128];                     // L2 块内归约（OpenCL C：__local 须最外层作用域）

    // 4 抽头窗（t=0 decode：hist = 前 3 token，qkv = 当前；文件头注「t 解法」）
    const float x0 = hist[(size_t)ch * 3];
    const float x1 = hist[(size_t)ch * 3 + 1];
    const float x2 = hist[(size_t)ch * 3 + 2];
    const float x3 = qkv[ch];
    const float sum = x0 * w[(size_t)ch * 4] + x1 * w[(size_t)ch * 4 + 1]
                   + x2 * w[(size_t)ch * 4 + 2] + x3 * w[(size_t)ch * 4 + 3];
    // hist 原位滚动移位（:87-89；最旧在前 → 丢 x0、尾 Append x3；按通道三元组独立无竞争）
    hist[(size_t)ch * 3] = x1;
    hist[(size_t)ch * 3 + 1] = x2;
    hist[(size_t)ch * 3 + 2] = x3;
    const float y = sum / (1.0f + exp(-sum));    // silu（:90）

    float scale = 1.0f;
    if (yblk < qk_heads) {                      // :91（workgroup 一致分支——yblk 全组同值）
        red[col] = y * y;
        barrier(CLK_LOCAL_MEM_FENCE);
        float ss = 0.0f;
        for (int c = 0; c < S; ++c) ss += red[c];   // 原核 warp 树 + part[0..3] 之串行替代
        scale = rsqrt(ss + eps);                 // :97（rsqrtf）
    }
    h[ch] = y * scale;                          // :99（单 token，h 按通道直索引）
}