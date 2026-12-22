// q4_s8f_split_par.cl — k_s8f_split work-group 并行变体（2026-12-15 lead 施工令：核并行化波 Part 1）。
// ============================================================================
// 病根（agent 排名实证·GEN8 NO_BATCH 基线·decode 墙 25755.2ms/8tok=3.22s/tok·GPU 91% 核内占用）：
//   k_s8f_split 精确实测 0.436 s/tok（847 发·mean 4.12ms）＝decode 核内占用第二（仅次 k_moe_gu_scalar）。
//   q4_s8f_scalar.cl 把 CUDA 原核（q4_gemv.cu:281-347 k_s8f_split<WPR,UNR,NT>：32-lane 蝶形 shfl_xor 归约
//   + WPR>1 跨 warp part_sum）转写成「1 work-item 1 输出行、串行 dot、免 warp」（scalar 注 :14-17 自认
//   「FP 序异 ~1e-6 内」——本波目标不是回到 CUDA 序，而是与**注册在案的 scalar 版**逐位 bit 同值）
//   → 每行 K=2048 列全串行点积（32 个 (sb,g) 对 × 64 码 = 2048 次串行 FMA + 逐权位解码）＋线程间行距
//   262B×nsb 非合并跨步。GPU 行内并行度被转写丢弃（每行仅 1 lane 干活）。
// 本变体（复用 gemv_sk_par 已验模板·零宿主改动）：host launch 几何不变（shim 1D 折叠契约
//   strata_cl_dispatch.hpp:615-629·cl_gx grid×3 广播/block×3）。发射面（lead 修正核实锤）：host 入口
//   gemv_s8f（源 q4_gemv.cu:475-485·shim q4_gemv.cu.cpp:461-466）switch(N)→launch_f<N>（nv=N·N=1..4
//   注册路；N>4→launch_f NT>4 分支走 k_s8_nt 另一发射名·不注册）；launch_f<NT≤4>（源 q4_gemv.cu:359-362·
//   shim q4_gemv.cu.cpp:358 实锤）三分支发射形貌——**分支键 = nsb=K>>8·与 NT 无关**（lead 首条「decode
//   NT=1→grid.x=rows」仅 K≥4096 时成立·已修正）：grid.x = rows / (rows+1)/2 / (rows+3)/4、block=128 →
//   global[0]=grid.x*128、local[0]=128 → get_group_id(0)=组号、get_local_id(0)=lane 0..127。
//   **par 核三分支形貌自适应**（host 按运行时 K 选分支·kernel 收同一 ABI 不假设单一形貌）：行映射镜像
//   host 分支（核内同用运行参 K 推 nsb·分支条件与 host 逐字同——K 是同一运行实参，推断恒精确）：
//     nsb>=16    → rpb=1 行/组（grid.x=rows·WPR=4）    · P=128 lane/行
//     4<=nsb<16  → rpb=2 行/组（grid.x=(rows+1)/2·WPR=2）· P=64  lane/行
//     nsb<4      → rpb=4 行/组（grid.x=(rows+3)/4·WPR=1）· P=32  lane/行
//   行内 32+ lane 领 (sb,g) 对：pr=pair_lane, pair_lane+P, …（pr 升序=标量外层 (sb 主 g 次) 访问序）；
//   lane 内 j=0..63 串行＝标量内层次序（scalar :67 逐位同序）；sh[row_local][pr]=eff*gd（标量 :68
//   acc[t]+=eff*gd 之同乘积·分解为存＋归约）；行 lane0（pair_lane==0）按 pr 升序串行 acc+=sh[pr]
//   ＝标量外层累加序 → **输出与 scalar 版逐位 bit 同值**（每值 FP 运算序逐项一致·仅线程映射不同）。
//   t 循环提到 pr 外层（gemv_sk_par :81 先例）：acc[t] 每 t 独立·gd(sb,t,g) 不依赖 t 位置·固定 t 的
//   累加序仍为 pr 升序 → 提循环保 bit 同值（scalar :56-71 sb→t→g 嵌套对固定 t 的 += 序 = pr 升序）。
//   访存改善：同组 rpb 行 × 全 superblock 局部块（K=2048·rpb=2 → 2 行 × 8sb × 262B ≈ 4.2KB 局部·
//   x 行 t 循环权重复用）vs 标量版 1 条跨步行流；同 warp 邻 lane 读同行相邻 (sb,g) 对 → 合并度大增。
// 契约：K <= 16384（nsb*4 <= 256 → sh[4][256]=4KB 有界；实际模型 K ∈ {256,512,2048,4096,8192} →
//   pairs ∈ {4,8,32,64,128}）；nv = N <= 4（k_s8f_split 仅 NT<=4 实例化·launch_f q4_gemv.cu:359-363·
//   N>4 走 k_s8_nt 另一发射名不注册）——本核 t 为标量 acc 无 acc[8] 定长数组，nv>8 亦不越界（较 scalar
//   更稳·值域 [0,8] 内与 scalar 逐位同）；row>=rows 组空转但**必须参与 barrier**（无早退·scalar :51
//   早退在 barrier 面不成立·active 守卫取代）。
// bit 同值前提：构建**不得**开启重结合类 fast-math（-cl-unsafe-math-optimizations/-cl-fast-relaxed-math
//   会允许编译器重排 FP 加序 → 破坏逐位一致；构建选项面已核 q4_cl_rt.hpp:101 clBuildProgram options=""）。
// 裸运算逐字（lead 硬约束②·防「改进」漂移）：scalar 全程裸乘加——gd += q4_u8_s8_f(...)×xt[...]（:67·
//   **非 fma**）·acc += eff*gd（:68·**非 fma**）·eff = Dh × ((float)sbp[2+g] / 255.0f)（:64·**裸除法**·
//   非 q4_div255 fma 校正版）。本核逐字保留裸运算·**绝不可升级 fma/div255**（scalar 是裸运算·改了＝
//   不 bit 同值·token 闸风险）。归约面＝sh 写＋barrier＋lane0 裸加串行读（gemv_sk_par :103/:110 模板）·
//   **禁跨 warp atomicAdd/part_sum**（那是原核 WPR>1 病根·dispatch :686 竞争先例·par 不得继承）。
// 参数面（7 参·镜像 scalar q4_s8f_scalar.cl:47-49 签名·shim 按 launch 序直传·shim :358 实锤
//   W, rows, K, x, out, out_stride, nv）：
//   (W, rows, K, x, out, out_stride, nv)
// 输出语义（B 波 rb_mask=1<<4 面·dispatch :930/:943）：out=参 4 纯写全覆写——每 (t,row) 恰行 lane0 一写
//   （t*out_stride+row·row 全局唯一·无读改写·与 scalar :72 同覆盖域：row<rows 全行 × t<nv）。
// 可移植性：OpenCL C 1.2 核心（barrier/ldexp/位运算皆核心；__local 4KB/work-group；无子组/扩展依赖）。
// kernel 函数名沿用 scalar 原名 k_s8f_split_scalar（dispatch kKernels[8]·新文件同名导出 → kFiles[8]
//   重指本文件即零 dispatch 映射改动·gemv_sk/router K1 波先例 :805-813）。
// ============================================================================

// ---- 解码助手 = q4_s8f_scalar.cl :28-45 逐字复制（bit 同值前提：同实现同常数）----

// fp16（ushort 位型）→ fp32，位操作 + ldexp，OpenCL 核心函数（无 cl_khr_fp16 依赖）。
// 镜像 CUDA __half2float(__ushort_as_half(u))：零/次正规/正规/inf/nan 全分支。
static inline float q4_f16_to_f32(ushort h) {
    const uint s = ((uint)h >> 15) & 1u;
    const uint e = ((uint)h >> 10) & 0x1Fu;
    const uint m = (uint)h & 0x3FFu;
    if (e == 0u) {
        if (m == 0u) return as_float(s << 31);            // ±0
        const float f = ldexp((float)m, -24);             // 次正规：m * 2^-24（float 内精确）
        return s ? -f : f;
    }
    if (e == 0x1Fu) return as_float((s << 31) | (0xFFu << 23) | (m << 13));   // inf / nan
    return as_float((s << 31) | ((e + 112u) << 23) | (m << 13));              // 正规：指数域 +112（-15+127）
}

// uchar 字节 → int8 值（float），显式符号扩展（规避 char 有义性歧义）。
static inline float q4_u8_s8_f(uchar b) {
    const int v = (int)b;
    return (float)(v < 128 ? v : v - 256);
}

// ---- 并行核 ----

kernel void k_s8f_split_scalar(global const uchar* W, int rows, int K,
                               global const float* x, global float* out,
                               int out_stride, int nv) {
    const int nsb = K >> 8;                              // superblock 数（scalar :52 同）
    // rpb = 行/组——镜像 host launch 分支（q4_gemv.cu:359-362·shim q4_gemv.cu.cpp:358·分支键 nsb=K>>8·与 NT 无关·
    //   核内同用运行参 K 推断恒精确）：nsb>=16 → grid.x=rows·1 行/组·128 lane/行（原核 WPR=4 warp/行·<4,8,NT>）；
    //   4<=nsb<16 → grid.x=(rows+1)/2·2 行/组·64 lane/行（WPR=2·<2,8,NT>）；nsb<4 → grid.x=(rows+3)/4·4 行/组·
    //   32 lane/行（WPR=1·<1,4,NT>）。shim 1D 折叠后 num_groups=grid.x·rpb∈{1,2,4} 整除 128。
    int rpb;
    if (nsb >= 16)     rpb = 1;
    else if (nsb >= 4) rpb = 2;
    else               rpb = 4;
    const int P         = 128 / rpb;                     // lane/行（host block=128 经 shim 折叠 local[0]=128）
    const int wg        = get_group_id(0);               // 组号 ∈ [0, grid.x)
    const int lane      = get_local_id(0);               // 0..127
    const int row_local = lane / P;                      // 0..rpb-1（组内行槽）
    const int pair_lane = lane % P;                      // 0..P-1（行内 (sb,g) 对槽位）
    const int row       = wg * rpb + row_local;          // 镜像原核 row=blockIdx.x*RPB+row_in_block 覆盖语义
    const bool active   = row < rows;                    // 越界行：空转但参与 barrier（无早退）

    const global uchar* wr = active ? (W + (size_t)row * (size_t)nsb * 262u) : W;   // 越界行不解引用（基址占位）

    __local float sh[4][256];                            // rpb<=4 行 × nsb*4 对（K<=16384 契约 → <=256）= 4KB/组

    for (int t = 0; t < nv; ++t) {                       // token 维（scalar sb→t→g 嵌套对固定 t 的 += 序 = pr 升序·提出保 bit 同值）
        const global float* xt = x + (size_t)t * (size_t)K;   // scalar :62 同基址（xbase=sb*256 并入下标）
        if (active) {
            // lane 领 (sb,g) 对（pr stride）：pr=pair_lane, pair_lane+P, …；pr 升序=标量外层 (sb 主 g 次) 访问序
            for (int pr = pair_lane; pr < nsb * 4; pr += P) {
                const int sb = pr >> 2;                  // sb = pr/4（主序）
                const int g  = pr & 3;                   // g  = pr%4（次序）
                const global uchar* sbp = wr + (size_t)sb * 262u;
                const ushort du = (ushort)((ushort)sbp[0] | ((ushort)sbp[1] << 8));   // 小端 fp16 D（scalar :58 同）
                const float Dh = q4_f16_to_f32(du);                                // scalar :59 同
                const float eff = Dh * ((float)sbp[2 + g] / 255.0f);                // 组尺度（scalar :64 同式）
                const int cbase = 6 + g * 64;                                       // scalar :66 同
                float gd = 0.0f;
                for (int j = 0; j < 64; ++j)                                         // 内层 j 串行＝scalar :67 逐位同序
                    gd += q4_u8_s8_f(sbp[cbase + j]) * xt[sb * 256 + g * 64 + j];   // scalar :67 同址同式
                sh[row_local][pr] = eff * gd;                                       // scalar :68 之同乘积（存＋归约分解·bit 同值）
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);                    // 全组 128 lane 同步（active 守卫不跳 barrier·无分歧）
        if (pair_lane == 0 && active) {
            // 行 lane0 串行归约 = 标量外层累加序（pr=sb*4+g 升序）→ bit 同值
            float acc = 0.0f;
            for (int pr = 0; pr < nsb * 4; ++pr) acc += sh[row_local][pr];
            out[(size_t)t * (size_t)out_stride + (size_t)row] = acc;                 // scalar :72 同式（纯写全覆写）
        }
        barrier(CLK_LOCAL_MEM_FENCE);                    // 下一 t 覆写 sh 前同步
    }
}
