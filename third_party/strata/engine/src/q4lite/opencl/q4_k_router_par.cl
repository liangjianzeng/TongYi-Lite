// q4_k_router_par.cl — k_router work-group 并行变体（2026-12-14 lead 施工令「主要矛盾」波：标量转写丢 warp 并行的根因修复）。
// ============================================================================
// 病根（agent 排名实证·bmask GEN8 timeline）：k_router 全 run 10.34s/280 发（mean 36.9ms·decode 段
//   1.27s/tok＝decode 墙钟 22%）。q4_k_router_scalar.cl 把 CUDA 原核（q4_router.cu:43-121·案 B
//   <<<dim3(N, E/8+1), 256>>> 2D grid＋warp 并行 row_dot_f32）转写成「1 work-item 1 token、串行 E dot」
//   （scalar 注 :11-13 自认）→ decode N=1 时整 kernel 只有 1 个线程：串行 E×D=256×2048=524K FMA＋
//   单 lane 流式读 2MB gate（单 lane 有效带宽 ~0.2GB/s → 10ms 级）＋串行 softmax/topk。GPU 99.9% 闲置。
// 本变体：1 work-group/token × 256 lane（host block=256 经 shim 1D 折叠 global[0]=N*256/local[0]=256
//   不变·零宿主改动）——lane l 领 expert 行 l 的完整点积（内层 i=0..D-1 串行序与标量版逐位一致 →
//   logits **bit 同值**）；lane 0 串行 sg dot＋softmax＋top-k（扫描序照抄标量 :55-83 → **bit 同值**）。
//   纯并行化：输出与 q4_k_router_scalar.cl 逐位相同，零 token 漂移风险（对比：改归约序的并行核会引入
//   ~1e-6 FP 序异，本核从设计上消除）。
// 几何契约（shim strata_cl_dispatch.hpp:615-629·广播面 1D 折叠）：
//   host launch（q4_router.cu:317 router_fused·agent-57 复核实锤）<<<dim3(N, E/8+1), 256>>> → cl_gx 取 grid.x=N 广播、
//   block=256 → global[0]=N*256、local[0]=256 → get_group_id(0)=token 号 ∈[0,N)、get_local_id(0)=lane ∈[0,256)。
//   y 维（E/8+1 expert 块）为 warp 原核遗产，shim 折叠掉（:624 (void)gy）——本核不需要。
// 语义镜像（逐条对照 q4_k_router_scalar.cl）：
//   1) logits[tok*E+row] = Σ_{i<D} gate[row*D+i]*x[tok*D+i]   —— lane=row 串行 i 序（bit 同值·:42-47）
//   2) sg[tok] = Σ_{i<D} sgw[i]*x[tok*D+i]                    —— lane 0 串行（bit 同值·:49-53）
//   3) softmax：m=max（`>m` 扫描序·NaN 永不入选·全 NaN 行留 -FLT_MAX）、p=exp(l-m)、ssum=Σp（i 序）、
//      p/=ssum —— lane 0 串行（bit 同值·:55-60）
//   4) top-k：严格 > 扫描（最低索引胜 tie）、eliminate p[bi]=-1（钳 bi<E 镜像 K90 guard :112）、
//      **两阶段**（先收集 chosen/cidx 全量＋完整 csum，再写 out——镜像标量 :62-82 结构，norm_topk 分母=
//      完整 csum）—— lane 0 串行（bit 同值）
//   5) out_idx/out_w/ctr 复位同标量 :77-83。
// 参数面（14 参·镜像 q4_router.cu 案 B 后签名序·shim 按 launch 序直传）：
//   (gate, x, sgw, E, D, N, top_k, norm_topk, logits, sg, out_idx, out_w, ctr, fast)
//   [char fast 对齐 scalar 注 :24-25：1 字节·本核不用]
// 可移植性：OpenCL C 1.2 核心（barrier/exp 皆核心；__local 共享 1KB/work-group；无子组/扩展依赖）。
// 契约：E<=256、top_k<=16（router_fused_ok q4_router.cu:312·同 scalar 注 :29）→ sh[256]/chosen[16] 有界。
// ============================================================================

// S6_K/S8_K 无关——router 纯 fp32 点积面（gate/sgw = float 权重·非 S_K 打包），无解码助手。

kernel void k_router_scalar(global const float* gate, global const float* x, global const float* sgw,
                            int E, int D, int N, int top_k, int norm_topk,
                            global float* logits, global float* sg, global int* out_idx, global float* out_w,
                            global uint* ctr, char fast) {
    const int tok  = get_group_id(0);            // shim 折叠面：global[0]=N*256 → 组号=token
    const int lane = get_local_id(0);            // 0..255（host block=256）
    if (tok >= N) return;                        // 整组退出（组内 lane 同 tok·无 barrier 分歧）

    __local float sh[256];                       // E<=256 契约 → 256 槽共享 logits（1KB/work-group）
    float chosen[16];                            // top_k<=16 契约（lane 0 私有·镜像标量 :62-63）
    int cidx[16];

    const global float* xt = x + (size_t)tok * (size_t)D;

    // 1) 专家 logits：lane l 领 expert 行 l（l<E），串行 i=0..D-1 点积（与标量 :42-47 逐位同序）
    if (lane < E) {
        const global float* w = gate + (size_t)lane * (size_t)D;
        float acc = 0.0f;
        for (int i = 0; i < D; ++i) acc += w[i] * xt[i];
        sh[lane] = acc;
        logits[(size_t)tok * (size_t)E + (size_t)lane] = acc;   // 镜像标量 :46 全局写（同值·下游 route_topk 消费）
    }

    // 2) 共享门控 dot（镜像标量 :49-53·串行同序·与 logits 并行重叠）
    if (lane == 0) {
        float acc = 0.0f;
        for (int i = 0; i < D; ++i) acc += sgw[i] * xt[i];
        sg[tok] = acc;
    }

    barrier(CLK_LOCAL_MEM_FENCE);                // lane 0 的 softmax/topk 需全组 sh 就绪

    if (lane == 0) {
        // 3) softmax over E（镜像标量 :55-60：m 以 `>m` 扫描·NaN 永不入选·全 NaN 行留 -FLT_MAX）
        float m = -3.40282346e+38f;
        for (int i = 0; i < E; ++i) if (sh[i] > m) m = sh[i];
        float ssum = 0.0f;
        for (int i = 0; i < E; ++i) { sh[i] = exp(sh[i] - m); ssum += sh[i]; }
        for (int i = 0; i < E; ++i) sh[i] = sh[i] / ssum;
        // 4) top-k 收集（镜像标量 :64-75：严格 > 扫描＝最低索引胜 tie；eliminate 钳 bi<E 镜像 K90 guard）
        float csum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            float bv = -1.0f;
            int bi = 0x7fffffff;                 // 哨兵（全 NaN 行留此·下方挡成 0）
            for (int i = 0; i < E; ++i) {
                if (sh[i] > bv) { bv = sh[i]; bi = i; }
            }
            chosen[k] = bv;
            cidx[k] = bi;
            csum += bv;
            if (bi >= 0 && bi < E) sh[bi] = -1.0f;
        }
        // 5) 输出（镜像标量 :77-82：哨兵挡 out_idx；norm_topk 分母=完整 csum）
        global int* oidx = out_idx + (size_t)tok * (size_t)top_k;
        global float* ow = out_w + (size_t)tok * (size_t)top_k;
        for (int k = 0; k < top_k; ++k) {
            oidx[k] = (cidx[k] >= 0 && cidx[k] < E) ? cidx[k] : 0;
            ow[k] = norm_topk ? chosen[k] / csum : chosen[k];
        }
        ctr[tok] = 0u;                           // 镜像标量 :83（graph-safe 自复位）
    }
}
