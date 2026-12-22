// q4_moe_gu_par.cl — MoE routed-expert gate/up GEMV（expert_gu / k_gemv<DN=false,Q8=false>）的**并行转写**。
// ============================================================================
// 与 q4_moe_gu_scalar.cl **逐位 bit 同值**（token 零漂移硬门）；kernel 函数名沿用 scalar 原名
//   k_moe_gu_scalar（新文件沿用同名·shim 映射/kKernels[16]/rb_mask 零改动·K1 router/gemv_sk 先例）。
// 病理（与 gemv_sk 同族）：scalar 1 work-item/行·串行 p×sb×g×64 点积＋逐权位解码＋跨步访存
//   → decode 排名 #1（0.703 s/tok·mean 20.09ms/发）。本核把 (sb,g) 维铺到 lane 并行、lane0 按
//   scalar 外层序串行归约，消串行点积深度。
// ----------------------------------------------------------------------------
// 转写来源（逐字镜像 scalar·序镜像证明见 /tmp/ssd_tier_analysis/moe_par_design.md）：
//   核体/助手  = q4_moe_gu_scalar.cl（q4_f16_to_f32/q4_div255/q4_sb_bytes/q4_sk_half/q4_q_decode/
//                q4_pair_slab 六助手**逐字复制** scalar :32-100；gemv_sk_par 三件先例）。
//   CUDA 原核  = q4_moe.cu:344-372 k_gemv<DN=false>（p=blockIdx.y·row0=(blockIdx.x*4+warp)*kRB·
//                row_dot warp 并行+warp_sum 归约改 FP 序——本核**不镜像 CUDA**，镜像 scalar 串行序）。
//   CPU oracle = q4_moe_cpu.cpp:228-240 expert_gu + :90-135 sb_decode_raw + :147-165 dot_row。
// ----------------------------------------------------------------------------
// 几何契约（host launch 不变·本核只读 get_group_id/get_local_id）：
//   发射面 shim q4_moe.cu.cpp:1415（float 路 else 分支）：
//     strata_cl_launch("k_moe_gu_scalar", cl_gx(grid)×3, cl_gx(128)×3, stream,
//                      sec4, g_moe_hostblk, g_moe_ring, g_moe_pair_tab, act, gu, e8p_dev(),
//                      N*top_k, 2*I, D, I, top_k)   // 12 实参·序＝.cl 签名序
//   grid=dim3((2*I+4*kRB-1)/(4*kRB), N*top_k)·block=128·kRB=Q4_RB=2（q4_moe.cu:65）
//     → grid.x=(2I+7)/8。cl_gx(dim3)=v.x（dispatch:561-567）→ gx=(2I+7)/8。
//   dispatch 1D 折叠（strata_cl_dispatch.hpp:623-628）：lbx=bx=128·gy/gz 丢弃·
//     **global[0]=gx*128·local[0]=128**。模型 I=512 → gx=(1024+7)/8=128 组·global[0]=16384。
//   并行映射（CUDA 块＝4 warp×kRB=2 行/warp＝8 行/块 → 组＝8 行）：
//     wg=get_group_id(0)∈[0,gx)·lane=get_local_id(0)∈[0,128)
//     row_local=lane>>4∈[0,8)·pair_lane=lane&15∈[0,16)·row=wg*8+row_local
//     gx*8=((2I+7)/8)*8 ≥ 2I=rows → 行全覆盖（active=row<rows 守卫收溢）。
//   pair 维（p）＝运行参串行循环（for p=0..P-1·补偿 1D 折叠丢 grid.y=N*top_k·gemv_sk t-loop 先例）；
//     a_off=p/top_k（gu 形·q4_moe_gu_scalar.cl:123）。N=1 decode（P=top_k）＋N=32 prefill（P=32*top_k）同核。
//   (sb,g) 维：npair=(K>>8)*4=nsb*4（K=D=2048 → nsb=8 → npair=32）；pr=pair_lane,pair_lane+16,…（stride 16）。
// ----------------------------------------------------------------------------
// 序镜像（bit 同值硬门论证·详见 moe_par_design.md）：
//   scalar 累加序＝sb（外·:127）→ g（内·:132）→ j（最内·:135）三级 fma 链：
//     s(sb,g)=Σ_{j=0..63} fma(q, arow[sb*256+g*64+j], s)·acc=Σ_{sb,g} fma(eff(sb,g), s(sb,g), acc)
//     （sb,g）字典序＝pr=sb*4+g 升序。
//   本核：lane 领 pr 对算 s（j=0..63 串行 fma·序＝scalar 内环）+eff（同式），存 sh_s/sh_eff[row_local][pr]；
//     barrier 后 pair_lane==0 **按 pr 升序**串行 acc=fma(sh_eff[pr],sh_s[pr],acc)（:归约）＝scalar 外层序。
//   sh 存读保真（共享 float 精确）；fma(sh_eff,sh_s,acc)＝fma(eff,s,acc) 同操作数同单舍入。构建 options=""
//     （q4_cl_rt.hpp:101·无 fast-math/无重结合）→ 无 FP 收缩前提成立。
// ----------------------------------------------------------------------------
// sh 尺寸契约：sh_s/sh_eff[8][MOE_GU_MAX_PAIR=32]。MOE_GU_MAX_PAIR=32 依模型 contract K=D=2048 →
//   npair=(2048>>8)*4=32（**模型常量**·非 gemv_sk 式 K≤16384 通用界）。若未来 K 变更致 npair>32 须同步放大
//   （风险项·设计文档在案）。8 行/组 × 32 × 4B × 2 数组 = 2KB/组（< gemv_sk sh[4][256]=4KB·Adreno 本地存安全）。
// barrier 安全：两 barrier/t（p）均在 active 守卫**外**（:B1/:B2）→ 全 128 lane（含越界行）到达无分歧；
//   slab==NULL continue 为全 lane 一致（ent 同 p 同值→slab 同值·无分歧）；B1=sh 写后→归约读前（跨 lane 读需
//   同步）·B2=归约读后→下一 p 覆写前。越界行 sh 不写不读（active 守卫）无未初始化读。wr 类越界：row 越界仅
//   active=0 占位·wbase/arow 仅在 if(active) 内解引用。accumulate：本核 out 单写者（每 (p,row) 唯一
//   pair_lane==0 lane 写·oidx=p*rows+row 全局唯一·跨组 row 不交）无 race。
// 可移植性：OpenCL C 1.2 核心（fp16 位操作+ldexp·as_float/fma 内建·无 cl_khr_fp16 依赖）。64 位纪律：
//   源码零 long long/uint64_t 类型名·off 合成 size_t（Adreno tier-3 判例）。
// ============================================================================

#define MOE_PAR_ROWS_PER_GROUP 8    // 组内行数（CUDA 块＝4 warp×kRB2＝8 行）
#define MOE_PAR_LANES_PER_ROW  16   // 每行 lane 数（128/8）
#define MOE_GU_MAX_PAIR        32   // sh 界：模型 contract K=D=2048 → npair=32（模型常量）

// fp16（ushort 位型）→ fp32，位操作 + ldexp，OpenCL 核心函数。逐字复制 q4_moe_gu_scalar.cl:32-43。
static inline float q4_f16_to_f32(ushort h) {
    const uint s = ((uint)h >> 15) & 1u;
    const uint e = ((uint)h >> 10) & 0x1Fu;
    const uint m = (uint)h & 0x3FFu;
    if (e == 0u) {
        if (m == 0u) return as_float(s << 31);            // ±0
        const float f = ldexp((float)m, -24);             // 次正规：m * 2^-24
        return s ? -f : f;
    }
    if (e == 0x1Fu) return as_float((s << 31) | (0xFFu << 23) | (m << 13));   // inf / nan
    return as_float((s << 31) | ((e + 112u) << 23) | (m << 13));              // 正规：指数域 +112
}

// div255(u)：正确舍入 u/255.0f（镜像 q4_moe.cu:82-88 / q4_div255_scalar.cl:40-44）。u ∈ [0,255]。
// 逐字复制 q4_moe_gu_scalar.cl:46-52。
static inline float q4_div255(uchar b) {
    const float uf = as_float((uint)(int)b | 0x4B000000u) - 8388608.0f;
    const float rcp = 1.0f / 255.0f;
    const float q = uf * rcp;
    const float r = fma(-q, 255.0f, uf);
    return fma(r, rcp, q);
}

// sb_bytes(code)：镜像 q4_codec.hpp:32-34。逐字复制 q4_moe_gu_scalar.cl:55-57。
static inline int q4_sb_bytes(int code) {
    return code == 1 ? 58 : code == 3 ? 102 : code == 4 ? 134 : code == 7 ? 70 : code == 8 ? 262 : 0;
}

// sk_half(code)：镜像 q4_codec.hpp:37（本核只出现 3/4）。逐字复制 q4_moe_gu_scalar.cl:60-62。
static inline float q4_sk_half(int code) {
    return code == 3 ? 3.5f : code == 4 ? 7.5f : 0.0f;
}

// q4_q_decode(code, pl, i, e8p)：逐权重解码（i = superblock 内权重序号 0..255），镜像 q4_moe_cpu.cpp:90-135。
// 逐字复制 q4_moe_gu_scalar.cl:68-87。返回整数 q（未减 sk_half——减 half 在调用侧）。
static inline int q4_q_decode(int code, global const uchar* pl, int i, global const uchar* e8p) {
    if (code == 1) {
        int b = pl[i / 5];
        for (int k = i % 5; k > 0; --k) b /= 3;
        return (b % 3) - 1;
    }
    if (code == 3) {
        return ((pl[i >> 2] >> (2 * (i & 3))) & 3) | (((pl[64 + (i >> 3)] >> (i & 7)) & 1) << 2);
    }
    if (code == 4) {
        return (i & 1) ? (pl[i >> 1] >> 4) : (pl[i >> 1] & 15);
    }
    if (code == 7) {
        const int l = i >> 3, j = i & 7;
        const int idx = pl[2 * l], sg = pl[2 * l + 1];
        const int m = e8p[idx * 8 + j];
        return ((sg >> j) & 1) ? -m : m;
    }
    return 0;
}

// q4_pair_slab：从 pair_tab 表项解析 slab 基址（scout-pairtab §4）。NULL = null/invalid → 调用侧 continue。
// 逐字复制 q4_moe_gu_scalar.cl:90-100。
static inline global const uchar* q4_pair_slab(global const uint* ent,
                                               global const uchar* pool,
                                               global const uchar* hostblk,
                                               global const uchar* ring) {
    const uint w0 = ent[0];
    const uint arena = w0 & 0xFFu;
    if (arena == 0xFFu || ((w0 >> 16) & 1u) == 0u) return NULL;   // null/invalid → 跳过（镜像 q4_moe.cu:336）
    const size_t off = (size_t)ent[1] | ((size_t)ent[2] << 32);   // size_t 合成；off_hi=0 时退化恒等
    const global uchar* base = (arena == 0u) ? pool : (arena == 1u) ? hostblk : ring;
    return base + off;
}

// MoE routed-expert gate/up GEMV（DN=false）·并行转写。组＝8 行×16 lane/行；(sb,g) 维 lane 并行、
//   pair_lane==0 按 pr 升序串行 fma 归约（＝scalar 外层序·bit 同值）。pair 维（p）运行参串行循环。
//   pool/hostblk/ring = 三 arena；pair_tab = 32 B/pair；x = 激活 [N, D]（I.xr·a_off=p/top_k）；
//   gu = 输出 [P, 2I]；e8p = code-7 codebook（uint8_t[2048]）；top_k = 路由 top-k。
kernel void k_moe_gu_scalar(global const uchar* pool,
                            global const uchar* hostblk,
                            global const uchar* ring,
                            global const uint* pair_tab,
                            global const float* x,
                            global float* gu,
                            global const uchar* e8p,
                            int P, int rows, int K, int I, int top_k) {
    const int wg        = get_group_id(0);      // ∈ [0, gx)
    const int lane      = get_local_id(0);      // ∈ [0, 128)
    const int row_local = lane >> 4;            // lane/16 ∈ [0,8)  组内行号
    const int pair_lane = lane & 15;            // lane%16 ∈ [0,16) 行内 (sb,g) lane 号
    const int row       = wg * MOE_PAR_ROWS_PER_GROUP + row_local;
    const int active    = (row < rows) ? 1 : 0; // 越界行 idle（barrier 仍到·见头注）
    const int nsb       = K >> 8;
    const int npair     = nsb * 4;              // (sb,g) 对数（模型 K=D=2048 → 32）

    __local float sh_s  [MOE_PAR_ROWS_PER_GROUP][MOE_GU_MAX_PAIR];
    __local float sh_eff[MOE_PAR_ROWS_PER_GROUP][MOE_GU_MAX_PAIR];

    for (int p = 0; p < P; ++p) {                       // pair 维串行（gemv_sk t-loop 先例）
        const global uint* ent = pair_tab + (size_t)p * 8u;
        const global uchar* slab = q4_pair_slab(ent, pool, hostblk, ring);
        if (slab == NULL) continue;                     // 全 lane 一致（ent 同 p 同值）→ 无 barrier 分歧
        const int code = (int)(ent[3] & 0xFFu);         // gu_code
        const global uchar* wbase = slab + 2 * I;       // 跳过 slab 头 fp16 S_xd[I]（= 2I 字节）
        const global float* arow  = x + (size_t)(p / top_k) * K;   // a_off = p/top_k（gu 形）
        const int sbb   = q4_sb_bytes(code);
        const float qhalf = q4_sk_half(code);           // OpenCL `half` 保留类型名，变量改名 qhalf

        if (active) {                                   // 越界行不写 sh（亦不读·归约 active 守卫）
            for (int pr = pair_lane; pr < npair; pr += MOE_PAR_LANES_PER_ROW) {   // stride 16 领 (sb,g) 对
                const int sb = pr >> 2;                 // pr=sb*4+g 主
                const int g  = pr & 3;                  // 次
                const global uchar* blk = wbase + ((size_t)row * nsb + (size_t)sb) * (size_t)sbb;
                const float D = q4_f16_to_f32((ushort)(blk[0] | ((ushort)blk[1] << 8)));
                const global uchar* pl  = blk + 6;
                const int xbase = sb * 256;
                const float eff = D * q4_div255(blk[2 + g]);          // ＝scalar :133 同式
                float s = 0.0f;
                for (int j = 0; j < 64; ++j) {                         // j 串行（＝scalar 内环序）
                    const int i = g * 64 + j;
                    const float q = (float)q4_q_decode(code, pl, i, e8p) - qhalf;
                    s = fma(q, arow[xbase + i], s);                    // ＝scalar :138 同式
                }
                sh_s  [row_local][pr] = s;                             // 存（共享 float 精确·round-trip 保真）
                sh_eff[row_local][pr] = eff;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);                                   // B1：sh 写后→归约读前（全 lane 到）
        if (pair_lane == 0 && active) {                                 // 行内 lane0 归约
            float acc = 0.0f;
            for (int pr = 0; pr < npair; ++pr) {                        // pr 升序＝scalar sb→g 外层序
                acc = fma(sh_eff[row_local][pr], sh_s[row_local][pr], acc);   // ＝scalar :140 同式
            }
            gu[(size_t)p * (size_t)rows + (size_t)row] = acc;           // out[p*rows+row]（单写者·scalar :143）
        }
        barrier(CLK_LOCAL_MEM_FENCE);                                   // B2：归约读后→下一 p 覆写前（全 lane 到）
    }
}