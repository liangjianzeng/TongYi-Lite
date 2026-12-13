// q4_conv_l2_scalar.cl — conv_l2_kernel 的可移植标量变体（1 work-item 1 (token, 128-通道块)）。
// ============================================================================
// 转写来源：src/q4lite/q4_gdn.cu:52-76（conv_l2_kernel；发射 q4_gdn.cu:669/:804
//   <<<dim3(N, C/S), S>>>，S=128，发射名 "conv_l2_kernel"）。
// 坏核根因（replay）：核内 warp shfl xor 树（:67，l2 的 32 通道 sq 归约）+ shared part[4]
//   + syncthreads（:68-72）；identity shfl 下 ss 只剩 lane0 值 → q/k 块 l2 范数坏。
// 几何映射（注册后 shim 1D 折叠，2D dim3 launch 的 gy 丢失面）：shim cl_gx(dim3(N, C/S))
//   只取 .x = N → dispatch global = N*128、local = 128（workgroup 数 = N）。本核把
//   global id 当**工作单元号**：unit = get_global_id(0)，N = get_num_groups(0)，
//   nblocks = C/128（launch grid.y = C/S 的镜像，从参数 C 推回）；unit >= N*nblocks 即
//   no-op（N*128 ≥ N*nblocks 当 C/S ≤ 128——flash_next C/S = 80，成立；C/S > 128 的几何
//   会漏单元，注记见回报）。每单元 = 1 token t = unit/nblocks × 1 通道块 yblk = unit%nblocks，
//   串行算该块 128 通道（窗口 4 抽头 + silu + 块内 l2 归约——块内 128 通道私有数组，免 warp）。
// 语义镜像（:55-75 逐式）：x[k] = (t-3+k)>=0 ? qkv[(t-3+k)*C+ch] : hist[ch*3+(t+k)]，k=0..3；
//   sum = ((x0*w0 + x1*w1) + x2*w2) + x3*w3（左结合，乘积先舍入）；y = sum/(1+exp(-sum))
//   （silu）；yblk < qk_heads 时 l2：ss = Σ y^2（原核 warp 树 32+part[0..3]，本核串行 128，
//   差 ~1e-7）、y *= rsqrt(ss+eps)；h[t*C+ch] = y。hist 只读不写（conv_hist 另核）。
// 可移植性：OpenCL C 1.2 核心。
// ============================================================================

kernel void k_conv_l2_scalar(global const float* hist, global const float* qkv,
                             global const float* w, global float* h,
                             int C, int qk_heads, float eps) {
    const size_t unit = get_global_id(0);
    const int S = 128;
    const int nblocks = C / S;                       // launch grid.y = C/S（shim 丢 gy，此处推回）
    const int N = get_num_groups(0);                 // global = N*128、local = 128 → group 数 = N
    if ((int)unit >= N * nblocks) return;
    const int t = (int)(unit / nblocks);
    const int yblk = (int)(unit % nblocks);

    float yv[128];
    float ss = 0.0f;
    const int do_l2 = (yblk < qk_heads) ? 1 : 0;
    for (int c = 0; c < S; ++c) {
        const int ch = yblk * S + c;
        float x[4];
        for (int k = 0; k < 4; ++k) {
            const int j = t - 3 + k;                 // [hist(3) | qkv_0..] 索引；负 = 历史槽 j+3
            x[k] = j >= 0 ? qkv[(size_t)j * C + ch] : hist[(size_t)ch * 3 + (j + 3)];
        }
        const float sum = x[0] * w[(size_t)ch * 4] + x[1] * w[(size_t)ch * 4 + 1]
                       + x[2] * w[(size_t)ch * 4 + 2] + x[3] * w[(size_t)ch * 4 + 3];
        const float y = sum / (1.0f + exp(-sum));    // silu（:64）
        yv[c] = y;
        if (do_l2) ss += y * y;
    }
    const float scale = do_l2 ? rsqrt(ss + eps) : 1.0f;   // :73（rsqrtf）
    for (int c = 0; c < S; ++c) {
        h[(size_t)t * C + yblk * S + c] = yv[c] * scale;
    }
}