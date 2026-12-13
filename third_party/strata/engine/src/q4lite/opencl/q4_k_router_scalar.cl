// q4_k_router_scalar.cl — gap4 第二梯队：k_router（融合 MoE 路由：专家 logits + 共享门控 dot + softmax + top-k）的标量变体。
// ============================================================================
// 转写来源（CUDA 原核，案 B grid 交换后）：
//   kernel 体   = src/q4lite/q4_router.cu:43-121（k_router：grid 交换后 tok=blockIdx.x、expert 块=blockIdx.y、
//                is_last=atomicAdd(ctr)==gridDim.y-1；专家 logits=row_dot_f32(gate[row],x)、共享门控=row_dot_f32(sgw,x)、
//                softmax over E、top-k 最低索引胜 tie、K90 crash guard :109-116）
//   发射点      = src/q4lite/q4_router.cu:316（router_fused：案 B 后 <<<dim3(N, E/8+1), 256>>>）
//   row_dot_f32 = src/q4lite/q4_router.cu:25-40（fp32 行 dot，float4 lane-strided + warp_sum 蝶形归约）
//   host 入口   = src/q4lite/q4_engine.cu:1444/1532（router_fused(e.gate, I.x, e.sh_gate_w, n_exp, D, top_k, norm_topk, N, I.rlog, I.sg, I.ridx, I.rw, I.rctr, st)）
// 案 B 几何（shim 1D 折叠）：grid=dim3(N, E/8+1) → shim cl_gx 取 grid.x=N 广播、block=256 → 折叠 global[0]=N*256、
//   local[0]=256；本核 get_global_id(0) 当 token 号、tok>=N 即 return no-op（每 token 恰一 work-item 串行全量算 E 专家 + 共享门控）。
//   原核 2D grid（expert 块 × token）+ warp 并行 + is_last 跨块协调（atomicAdd ticket）由本核「1 work-item 1 token、
//   串行 E dot、免 warp/syncthreads/atomicAdd」取代——is_last 协调在标量面天然消解（每 token 独立完成，无跨块依赖）。
// 语义（与 warp 原核数学等价；FP 序异 ~1e-6 内）：
//   1) logits[tok*E+row] = Σ_{i<D} gate[row*D+i] * x[tok*D+i]        （row=0..E-1，row_dot_f32 串行等价）
//   2) sg[tok]           = Σ_{i<D} sgw[i] * x[tok*D+i]               （共享门控 dot）
//   3) softmax over E：m=max(logits)、p[i]=exp(logits[i]-m)、ssum=Σp、p[i]/=ssum
//   4) top-k（k=0..top_k-1）：全局最大 p（最低索引胜 tie，严格 > 扫描）、eliminate p[bi]=-1
//   5) out_idx[tok*top_k+k] = (cidx 合法)?cidx:0；out_w = norm_topk?chosen/csum:chosen；ctr 复位
//   [K90 guard 镜像 :109-116] 全 NaN 行：比较永不触发 → bi 留 0x7fffffff 哨兵；eliminate 写钳到 bi<E（防 p[0x3FFFFFF]
//     越界 256MiB）；out_idx 用 (cidx>=0&&cidx<E)?cidx:0 把哨兵挡在外面。
// 参数面（14 参，镜像案 B 后 .cu 签名序，shim 按 launch 序直传）：
//   (gate, x, sgw, E, D, N, top_k, norm_topk, logits, sg, out_idx, out_w, ctr, fast)
//   [bool fast → char]：cl_set_arg 对 bool 设 sizeof(bool)=1 字节（strata_cl_dispatch.hpp:109-110 else 支），本核声明
//     char fast（1 字节）对齐、标量面不用（fast 是 warp float4 预取优化，串行核无涉）。
//   [uint* ctr]：cl_set_arg is_pointer_v 支 find_mem 查表——I.rctr 须注册（4 缓冲注册之一）；标量面无 atomicAdd，
//     ctr 复位 ctr[tok]=0 镜像原核 *ctr=0（graph-safe 自复位；标量面本不递增，复位为无害对齐）。
// 可移植性：OpenCL C 1.2 核心（exp/fmax 皆核心；-INFINITY 以 -FLT_MAX 常量替代——全 NaN 行经 guard 兜底，语义等价）。
//   E<=256、top_k<=16（router_fused_ok q4_router.cu:311 契约）→ p[256]/chosen[16]/cidx[16] 私有数组有界。
// ============================================================================

kernel void k_router_scalar(global const float* gate, global const float* x, global const float* sgw,
                            int E, int D, int N, int top_k, int norm_topk,
                            global float* logits, global float* sg, global int* out_idx, global float* out_w,
                            global uint* ctr, char fast) {
    const int tok = get_global_id(0);
    if (tok >= N) return;
    const global float* xt = x + (size_t)tok * (size_t)D;
    global float* lrow = logits + (size_t)tok * (size_t)E;

    // 1) 专家 logits：lrow[row] = dot(gate[row], xt)，row=0..E-1（row_dot_f32 串行等价：Σ w[i]*x[i]）
    for (int row = 0; row < E; ++row) {
        const global float* w = gate + (size_t)row * (size_t)D;
        float acc = 0.0f;
        for (int i = 0; i < D; ++i) acc += w[i] * xt[i];
        lrow[row] = acc;
    }
    // 2) 共享门控：sg[tok] = dot(sgw, xt)
    {
        float acc = 0.0f;
        for (int i = 0; i < D; ++i) acc += sgw[i] * xt[i];
        sg[tok] = acc;
    }
    // 3) softmax over E（m=max、exp、sum、normalize；-FLT_MAX 替 -INFINITY，全 NaN 行经 guard 兜底）
    float m = -3.40282346e+38f;
    for (int i = 0; i < E; ++i) if (lrow[i] > m) m = lrow[i];
    float p[256];                                     // E<=256（router_fused_ok 契约）
    float ssum = 0.0f;
    for (int i = 0; i < E; ++i) { p[i] = exp(lrow[i] - m); ssum += p[i]; }
    for (int i = 0; i < E; ++i) p[i] = p[i] / ssum;
    // 4) top-k（最低索引胜 tie：严格 > 扫描即首达最大=最低索引；eliminate 钳 bi<E 镜像 guard :112）
    float chosen[16];                                  // top_k<=16（router_fused_ok 契约）
    int cidx[16];
    float csum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        float bv = -1.0f;
        int bi = 0x7fffffff;                           // 哨兵（全 NaN 行留此，guard 挡出 out_idx）
        for (int i = 0; i < E; ++i) {
            if (p[i] > bv) { bv = p[i]; bi = i; }      // 严格 >：等值时首达（最低索引）胜
        }
        chosen[k] = bv;
        cidx[k] = bi;
        csum += bv;
        if (bi >= 0 && bi < E) p[bi] = -1.0f;          // guard 镜像：钳到真实候选域，哨兵不写 p
    }
    // 5) 输出 + ctr 复位（镜像原核 lane0 写 + *ctr=0）
    global int* oidx = out_idx + (size_t)tok * (size_t)top_k;
    global float* ow = out_w + (size_t)tok * (size_t)top_k;
    for (int k = 0; k < top_k; ++k) {
        oidx[k] = (cidx[k] >= 0 && cidx[k] < E) ? cidx[k] : 0;   // guard 镜像：哨兵挡成 0
        ow[k] = norm_topk ? chosen[k] / csum : chosen[k];
    }
    ctr[tok] = 0u;                                     // 镜像 *ctr=0（graph-safe 自复位；标量面本不递增，无害对齐）
}