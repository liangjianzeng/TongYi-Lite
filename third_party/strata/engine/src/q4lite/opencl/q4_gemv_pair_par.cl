// q4_gemv_pair_par.cl — k_gemv_pair（GDN a/b 双投影 fp32 GEMV）work-group 并行变体（波4 P0 线·lead 施工令 2026-12-15）。
//   恢复原版 warp 并行结构（8 warp/块·每 warp 一行·32-lane 并行点积＋蝶形树），bit 同值基准＝注册标量版
//   q4_gemv_pair_scalar.cl 的每值 FP 运算序（非 CUDA 原核——scalar-vs-CUDA ~1e-6 序异为既有在案面·scalar 头注 :30-31
//   Adreno FMA 收缩容差先例）。施工式镜像 gemv_sk_par（K1 6.1×）/ k_router_par（23.5×）先例；四项审查制见
//   /tmp/ssd_tier_analysis/gemv_pair_par_design.md（对照表/几何表/barrier 论证/sh 契约/风险/估算）。
// ============================================================================
// 病根（wave4_structural_options.md §3.2 实锤）：shim 1D 折叠只广播 grid.x（build-android/cpu_shim/q4_router.cu.cpp:337
//   strata_cl_launch("k_gemv_pair", cl_gx(dim3(N, ceil(2*rows_each/8)))×3, cl_gx(256)×3, …)·案 B 已把 tok 换到 grid.x）
//   → 折叠 global[0]=N×256、local[0]=256、grid.y（行块维）丢失（strata_cl_dispatch.hpp:623-628 (void)gy）。
//   标量转写（q4_gemv_pair_scalar.cl:46-47）以 tok=get_global_id(0) 单工作项串行全行：decode N=1 时 256 工作项仅 1
//   活跃·64 行×(32-lane 模拟 acc[32]×16 chunk 串行)≈32768 chunk-dot 串行链＋蝶形 64×5×32=10240 串行加——
//   实测 210 发·mean 4.49ms·0.118 s/tok（w2par 复跑·报告附录 B）。原版 8-warp 并行结构（q4_router.cu:125-134）在移植版塌成单线程。
// 本变体（零宿主改动·折叠空间重解释）：wg=get_group_id(0)∈[0,N)=tok；warp=get_local_id(0)>>5∈[0,8)；
//   lane=get_local_id(0)&31；行维 rb 循环（r=rb*8+warp·rb<nrb=(2*rows_each+7)/8＝原 grid.y 块数）恢复原版
//   「warp=一行」映射（镜像 q4_router.cu:127 r=blockIdx.y*8+warp·:126 warp=threadIdx.x>>5/lane=&31）；
//   row_dot 恢复原版 32-lane chunk 序（lane 领 i=lane,lane+32,…·chunk 内左结合·q4_router.cu:34-38 非 fast 路
//   ＝scalar :60-63 同式）；蝶形（q4_router.cu:20-21 warp_sum shfl_xor off=16..1 同步语义）用 __local[8][32]
//   ＋barrier 模拟（OpenCL 1.2 无 shuffle·scalar :68-72 tmp 拷贝同构）。decode N=1 → 仅 1 个工作组·256 lane=8 warp 全用。
// 位同归约（bit 同值基准＝scalar 每值运算序·逐项对照表见设计文档 §3）：
//   ① lane 部分点积：scalar :58-65 对 l=0..31 逐 lane 串行 a=0.0f; i=l,l+32,…; a+=chunkdot——本核物理 lane l
//      同起点/同 i 序/同表达式（:63 逐字镜像）→ acc[lane] ≡ scalar acc[lane] 逐位。
//   ② 蝶形：scalar :68-72 每 off 步「tmp[l]=acc[l]+acc[l^off] 全量读旧值→acc[l]=tmp[l] 全量写」（同步语义）；
//      本核 sh[warp][lane]=acc → barrier(写可见) → v=sh[l]+sh[l^off](读旧值·同式) → barrier(读完成) → sh[l]=v
//      → 归纳每一步 off 后全 lane 寄存器 acc 与 sh 值 ≡ scalar acc[] 当前态 → lane0 终值 ≡ scalar acc[0] 逐位。
//   ③ 写：scalar :73 (isb?out_b:out_a)[tok*rows_each+row]=acc[0]——本核 active&&lane==0 同址同值单写者写。
//   表达式树逐节点同构；构建 options=""（q4_cl_rt.hpp:101·无 fast-math）→ 标量裸乘加/裸除逐字镜像、不自行升级
//   fma()/校正版（scalar 风格＝裸乘加·本核同）；Adreno 面 FMA 收缩序差异 ~1e-7 属容差内（scalar 头注 :30-31 同注记）。
// 几何契约（shim strata_cl_dispatch.hpp:561-567 cl_gx / :623-628 1D 折叠）：
//   host launch（q4_router.cu:345 案 B）<<<dim3(N, (2*rows_each+7)/8), 256>>> → cl_gx 取 grid.x=N 广播、block=256
//   → global[0]=N*256、local[0]=256、组数=N（r.bx=0·dispatch:1014 面 lbx=bx=256）→ get_group_id(0)=token∈[0,N)、
//   get_local_id(0)∈[0,256)。y 维（行块）折叠掉（:624 (void)gy）→ 行维 rb 循环补偿（rb=nrb 次·每 warp 领一行/轮）。
//   tok>=N 守卫（镜像 scalar :46-47·k_router_par :41 先例）：折叠几何下 global[0]=N*256 恰除尽 → 组号∈[0,N) 恒成立
//   ＝不可达防御面；即便触发亦为整组一致退出（get_group_id 组内一致·无 barrier 分歧·无死锁）。
// 语义（与原核/标量数学等价·逐值 bit 同）：
//   out_a[tok*rows_each + row] = Σ_{i<D} A[row*D+i] * x[tok*D+i]      （row < rows_each）
//   out_b[tok*rows_each + row] = Σ_{i<D} B[row*D+i] * x[tok*D+i]      （row < rows_each）
//   fast = warp 预取优化（加载调度），算术无涉 → 核体不用（bool → char 1 字节对齐 cl_set_arg 面·镜像 scalar :35）。
// 参数面（9 参·镜像 scalar :43-45 签名逐字·shim 按 launch 序直传·rb_mask=(1<<5)|(1<<6) out_a/out_b 不动·dispatch:1014）：
//   (A, B, rows_each, D, x, out_a, out_b, fast, N)
// 契约：rows_each=gs_.hv（GDN v-head 数·模型值 32→rows2=64→nrb=8）；D=D_（D%4==0·float4 面·scalar :38 同契约）；
//   A/B/x 16B 对齐（engine 分配面·scalar :38 同）；host block=256 钉死（q4_router.cu:345＋shim cl_gx(256)·几何零改动）。
// barrier 纪律：全 barrier 在 active 守卫外·无早退（tok 守卫为整组一致面·见上）·idle warp（rows2%8≠0 时 r>=rows2）
//   直达 barrier（gemv_sk_par :106/:114 模板先例）；每 rb 轮 5 off 步×2 barrier=10·nrb 轮共 10*nrb（模型值 80）·
//   全组一致（rows2/nrb 为 kernel 参·组内一致）→ 无分歧无死锁。竞争面论证见设计文档 §4。
// sh 契约：__local float sh[8][32]=1KB/组；(warp,lane)↔local_id=warp*32+lane 双射·每槽恰一工作项写后读
//   （B1 保证可见）→ 无未初始化读；越界行（r>=rows2·仅 rows2%8≠0 时出现）w4=基址 A 占位·负载在 active 守卫内
//   不解引用（gemv_sk_par :73/:77 先例）·其 sh 槽写 0.0f 占位·输出不写（active 守卫）。
// 可移植性：OpenCL C 1.2 核心（barrier/__local/float4/get_group_id/get_local_id 皆核心；无子组/扩展依赖；
//   无 long long/uint64_t 类型名·偏移合成 size_t）。local 256 ≤ Adreno 830 maxWG（dispatch:1007-1008 注记先例）。
// 复核状态：波4 施工自检四项制（bit 同值/几何契约/barrier 安全/ABI）见设计文档 §7——待 lead 送审。
// ============================================================================

kernel void k_gemv_pair_scalar(global const float* A, global const float* B, int rows_each, int D,
                               global const float* x, global float* out_a, global float* out_b,
                               char fast, int N) {
    const int tok = get_group_id(0);            // shim 折叠面：global[0]=N*256 → 组号=token ∈[0,N)（镜像 scalar :46 语义·k_router_par :39 同模板）
    const int warp = get_local_id(0) >> 5;      // 0..7（镜像原核 q4_router.cu:126 warp=threadIdx.x>>5）
    const int lane = get_local_id(0) & 31;      // 0..31（镜像原核 :126 lane=threadIdx.x&31）
    if (tok >= N) return;                       // 整组退出（组内 lane 同 tok·无 barrier 分歧）；折叠几何下不可达防御面（镜像 scalar :47）

    const int nchunk = D >> 2;                  // scalar :48 同式
    global const float4* x4 = (global const float4*)(x + (size_t)tok * (size_t)D);   // scalar :49 同式（tok<N·x 16B 对齐契约）
    const int rows2 = 2 * rows_each;            // scalar :50 同式
    const int nrb = (rows2 + 7) >> 3;           // 行块数＝原核 grid.y=(2*rows_each+7)/8（q4_router.cu:345·rb 循环恢复其语义）

    __local float sh[8][32];                    // 每 warp 一行×32 lane（蝶形交换槽）=1KB/组·(warp,lane) 双射无未初始化读

    for (int rb = 0; rb < nrb; ++rb) {          // 行维 rb 循环（grid.y 折叠补偿）·镜像原核 r=blockIdx.y*8+warp（q4_router.cu:127）
        const int r = rb * 8 + warp;
        const bool active = r < rows2;          // 越界行：空转但参与 barrier（无早退·gemv_sk_par :73 模板先例）
        const int isb = r >= rows_each;         // scalar :52 同式
        const int row = isb ? r - rows_each : r; // scalar :53 同式
        global const float4* w4 = active
            ? (global const float4*)((isb ? B : A) + (size_t)row * (size_t)D)   // scalar :54 同式
            : (global const float4*)A;           // 越界行基址占位·不解引用（负载在 active 守卫内）

        // lane 部分点积：acc ≡ scalar acc[lane]（scalar :59-65·l=lane 同起点/同 i 序/同表达式逐字镜像）
        float acc = 0.0f;                       // scalar :59 同
        if (active) {
            for (int i = lane; i < nchunk; i += 32) {          // scalar :60 同（lane 领 chunk·32-lane 并行点积·原版结构）
                const float4 w = w4[i];                        // scalar :61 同
                const float4 xv = x4[i];                       // scalar :62 同
                acc += w.x * xv.x + w.y * xv.y + w.z * xv.z + w.w * xv.w;   // scalar :63 同式同序（左结合·裸乘加·构建无 fast-math 不熔 FMA）
            }
        }
        // 蝶形（off=16..1·__local＋barrier 模拟 shfl_xor 同步语义·scalar :68-72 tmp 拷贝同构·q4_router.cu:20-21 warp_sum）
        sh[warp][lane] = acc;                   // 写旧值（inactive warp 写 0.0f 占位·输出不读）
        for (int off = 16; off >= 1; off >>= 1) {              // scalar :68 同循环
            barrier(CLK_LOCAL_MEM_FENCE);       // B1：前一次 sh 写对全组可见（读旧值相）
            const float v = sh[warp][lane] + sh[warp][lane ^ off];   // scalar :70 tmp[l]=acc[l]+acc[l^off] 同式（读旧值·同步语义）
            barrier(CLK_LOCAL_MEM_FENCE);       // B2：全组读旧值完成 → 覆写安全（scalar tmp 两段拷贝的同构同步）
            sh[warp][lane] = v;                 // scalar :71 acc[l]=tmp[l]
            acc = v;                            // 寄存器同步（lane0 终值≡scalar acc[0]·下轮写前无需再读 sh）
        }
        if (active && lane == 0) {              // scalar :73（acc[0]=全树和·镜像原核 q4_router.cu:133 lane0 写）
            (isb ? out_b : out_a)[(size_t)tok * (size_t)rows_each + row] = acc;   // scalar :73 同址同式
        }
    }
}