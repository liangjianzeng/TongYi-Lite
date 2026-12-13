// q4_gemv_f32_scalar.cl — gemv_f32_kernel<NT>（fp32 矩阵 GEMV：out[t][r] = W[r]·x[t]）的标量转写（lane 模拟位同归约）。a3-route-gemv 批 2026-12-13。
// ============================================================================
// 转写来源（CUDA 原核）：
//   kernel 体 = src/ling32/ling32_kernels.cu:144-168（gemv_f32_kernel<NT>：row = blockIdx.x*4 + warp；
//              t0 = blockIdx.y*NT；lane-strided float4 步（i = lane; i < K>>2; i += 32），chunk 内
//              左结合点积 w.x*xv.x + w.y*xv.y + w.z*xv.z + w.w*xv.w；shfl_xor 蝶形归约 off=16..1；
//              lane0 写 out[(t0+t)*rows + row]）
//   发射点   = src/ling32/ling32_kernels.cu:592-596（gemv_f32：N<=1 → <1> dim3((rows+3)/4, N)；
//              N<=4 → <4> dim3((rows+3)/4, (N+3)/4)；否则（N>=64 && rows%4==0 走 gemv_f32_rows_kernel
//              ——另一发射名，非本核）<8> dim3((rows+3)/4, (N+7)/8)；block 恒 128）
//   shim 面   = 模板参剥除 → 发射名 "gemv_f32_kernel"、实参 (W, rows, K, x, N, out)（NT 不入参）。
// 几何映射：launch grid.x 恒 = (rows+3)/4 → dispatch 折叠 global[0] = ((rows+3)/4)*128 ≥ rows
//   （(rows+3)/4*128 = 32*(rows+3) ≥ rows 恒真）、local[0] = 128 → row = get_global_id(0)、
//   row >= rows 即 return no-op（k_s8f_split / k_gemv_sk_scalar 同模板）。grid.y（token 维）折叠丢失
//   → 本核 1 work-item 1 行、运行参 N 循环取代 NT token 窗（同 k_gemv_sk_scalar NT 取代先例）。
// 位同归约（lane 模拟，2026-12-13 parity 实证驱动）：原核 32-lane 结构 = 每 lane 串行消费 chunk
//   lane, lane+32, ...（chunk 内左结合点积）+ shfl_xor 蝶形（同步语义：每步全 lane 用前一步值）。
//   本核单 work-item 内显式模拟：acc[32] 逐 lane 同序串行 → tmp 拷贝蝶形（off=16..1，
//   tmp[l] = acc[l] + acc[l^off] 同步语义）→ acc[0] = lane0 终值 = 原核 lane0 写面。
//   表达式树逐节点同构 → host parity（nvcc vs NVIDIA ICD）位精确预期；Adreno 面 FMA 收缩序
//   差异 ~1e-7 属容差内（池内先例同注记）。
// NT 模板无关性：原核 <1>/<4>/<8> 三实例输出集 = {out[t][row] : t<N, row<rows} 全同；本核 N 循环覆盖。
// 对齐契约：K % 4 == 0（float4 面，与原核同契约）；W/x 16B 对齐（engine 分配面）。
// 性能注记：decode N=1（miss 主路）每行 32-lane 模拟 = K MAC + 蝶形 5×32 加——与 k_s8f_split 同量级；
//   prefill 大 N 走 gemv_f32_rows_kernel（另一发射名，不在本批）。
// rb_mask 建议：1<<5（out = 输出参：回读 + 写同步跳；W/x 只读灌入）。
// 可移植性：OpenCL C 1.2 核心（float4 向量载 = 核心类型）。
// ============================================================================

kernel void k_gemv_f32_scalar(global const float* W, int rows, int K, global const float* x, int N,
                              global float* out) {
    const int row = get_global_id(0);
    if (row >= rows) return;
    const int nchunk = K >> 2;
    global const float4* wr4 = (global const float4*)(W + (size_t)row * (size_t)K);
    for (int t = 0; t < N; ++t) {
        global const float4* xt4 = (global const float4*)(x + (size_t)t * (size_t)K);
        float acc[32];
        // lane 模拟：acc[l] = Σ_{i=l, l+32, ...} chunkdot(w4[i], x4[i])（原核 lane 串行序）
        for (int l = 0; l < 32; ++l) {
            float a = 0.0f;
            for (int i = l; i < nchunk; i += 32) {
                const float4 w = wr4[i];
                const float4 xv = xt4[i];
                a += w.x * xv.x + w.y * xv.y + w.z * xv.z + w.w * xv.w;
            }
            acc[l] = a;
        }
        // shfl_xor 蝶形（off=16..1，tmp 拷贝 = 同步语义镜像）
        for (int off = 16; off >= 1; off >>= 1) {
            float tmp[32];
            for (int l = 0; l < 32; ++l) tmp[l] = acc[l] + acc[l ^ off];
            for (int l = 0; l < 32; ++l) acc[l] = tmp[l];
        }
        out[(size_t)t * (size_t)rows + row] = acc[0];
    }
}