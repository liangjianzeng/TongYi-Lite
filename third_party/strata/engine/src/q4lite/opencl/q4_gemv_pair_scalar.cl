// q4_gemv_pair_scalar.cl — k_gemv_pair（GDN a/b 双投影 fp32 GEMV）的标量转写（lane 模拟位同归约）。a3-route-gemv 批 2026-12-13。
// ============================================================================
// 转写来源（CUDA 原核）：
//   kernel 体 = src/q4lite/q4_router.cu:125-134（k_gemv_pair：r = blockIdx.x*8 + warp；r >= 2*rows_each
//              即 return；tok = blockIdx.y；isb = r >= rows_each；row = isb ? r-rows_each : r；
//              v = row_dot_f32((isb?B:A) + row*D, x + tok*D, D, lane, fast)；lane0 写
//              (isb?out_b:out_a)[tok*rows_each + row]）
//   row_dot_f32 = src/q4lite/q4_router.cu:25-40（fp32 行 dot。两路算术全同：fast&&D==2048 → 16 个
//              float4 预取 a[k]=w4[lane+32k]、b[k]=x4[lane+32k] 后同式累加；否则 i=lane 步 32 串行。
//              chunk 内左结合点积 a.x*b.x + a.y*b.y + a.z*b.z + a.w*b.w；warp_sum 蝶形 off=16..1）
//   发射点   = src/q4lite/q4_router.cu:345（gemv_f32_pair：<<<dim3((2*rows_each+7)/8, N), 256>>>）
//   消费面   = src/q4lite/q4_mixers_fn.cu:557/610/711/800/1022/1026/1127（GDN a/b 投影：
//              W.a/W.b [hv, D] 对同一 x 双矩阵 GEMV；decode N<=4 / halo 窗 n<=16）
//
// ★ ABI 前置（lead 施工项，镜像 k_router 案 B 先例——shim 1D 折叠丢 grid.y 的既有解法）：
//   现状 launch grid = dim3((2*rows_each+7)/8, N)：grid.x = 行块、grid.y = token。shim cl_gx 只广播
//   grid.x（实锤 build/android-opencl/cpu_shim/q4_router.cu.cpp:337）→ CL 腿 token 维丢失，
//   现 ABI 下 .cl 无法还原 token 号（N 不入参、指针无尺寸）。案 B 同构改法（q4_router.cu 两处）：
//     ① :345 launch 换维 + 尾加 int N：
//        k_gemv_pair<<<dim3(N, (2 * rows_each + 7) / 8), 256, 0, s>>>(A, B, rows_each, D, x, out_a, out_b, fast, N);
//     ② :125-129 核体索引对调（数学等价，replay 腿同受涉——shim replay 循环保留 2D 几何）：
//        const int tok = blockIdx.x;                    // 原 blockIdx.y
//        const int r   = blockIdx.y * 8 + warp;         // 原 blockIdx.x * 8
//   改后 shim gx = N → 折叠 global[0] = N*256、local[0] = 256；本核 tok = get_global_id(0)、
//   tok >= N 即 return（k_router_scalar 同模板；每 token 恰一 work-item 串行全量 2*rows_each 行）。
//   **未施工前注册本核 = token 维错乱，禁止先注册**（回报在案）。
// 位同归约（lane 模拟，2026-12-13 parity 实证驱动）：原核 32-lane 结构 = 每 lane 串行消费 chunk
//   lane, lane+32, ...（chunk 内左结合点积；fast/非 fast 两路 chunk 序与表达式全同）+ shfl_xor 蝶形
//   （同步语义）。本核单 work-item 内显式模拟：acc[32] 逐 lane 同序串行 → tmp 拷贝蝶形 → acc[0]。
//   表达式树逐节点同构 → host parity（nvcc vs NVIDIA ICD）位精确预期；Adreno 面 FMA 收缩序
//   差异 ~1e-7 属容差内（池内先例同注记）。
// 语义（与原核数学等价）：
//   out_a[tok*rows_each + row] = Σ_{i<D} A[row*D+i] * x[tok*D+i]      （row < rows_each）
//   out_b[tok*rows_each + row] = Σ_{i<D} B[row*D+i] * x[tok*D+i]      （row < rows_each）
//   fast = warp 预取优化（加载调度），算术无涉 → 核体不用（bool → char 1 字节对齐 cl_set_arg 面）。
// 几何注记：rows_each = gs_.hv（GDN v-head 数）、D = D_（q4_mixers_fn.cu 消费面）；
//   串行成本 = 2*rows_each 行 ×（D MAC + 蝶形）/token（hv=32、D=2048 → 131K MAC/token，decode 可忽略）。
// 对齐契约：D % 4 == 0（float4 面，与原核同契约）；A/B/x 16B 对齐（engine 分配面）。
// rb_mask 建议：(1<<5)|(1<<6)（out_a/out_b = 输出参：回读 + 写同步跳；A/B/x 只读灌入）。
// 可移植性：OpenCL C 1.2 核心（float4 向量载 = 核心类型）。
// ============================================================================

kernel void k_gemv_pair_scalar(global const float* A, global const float* B, int rows_each, int D,
                               global const float* x, global float* out_a, global float* out_b,
                               char fast, int N) {
    const int tok = get_global_id(0);
    if (tok >= N) return;
    const int nchunk = D >> 2;
    global const float4* x4 = (global const float4*)(x + (size_t)tok * (size_t)D);
    const int rows2 = 2 * rows_each;
    for (int r = 0; r < rows2; ++r) {
        const int isb = r >= rows_each;
        const int row = isb ? r - rows_each : r;
        global const float4* w4 = (global const float4*)((isb ? B : A) + (size_t)row * (size_t)D);
        float acc[32];
        // lane 模拟：acc[l] = Σ_{i=l, l+32, ...} chunkdot(w4[i], x4[i])（row_dot_f32 lane 串行序；
        // fast/非 fast 两路同构，见文件头）
        for (int l = 0; l < 32; ++l) {
            float a = 0.0f;
            for (int i = l; i < nchunk; i += 32) {
                const float4 w = w4[i];
                const float4 xv = x4[i];
                a += w.x * xv.x + w.y * xv.y + w.z * xv.z + w.w * xv.w;
            }
            acc[l] = a;
        }
        // warp_sum 蝶形（off=16..1，tmp 拷贝 = 同步语义镜像）
        for (int off = 16; off >= 1; off >>= 1) {
            float tmp[32];
            for (int l = 0; l < 32; ++l) tmp[l] = acc[l] + acc[l ^ off];
            for (int l = 0; l < 32; ++l) acc[l] = tmp[l];
        }
        (isb ? out_b : out_a)[(size_t)tok * (size_t)rows_each + row] = acc[0];
    }
}