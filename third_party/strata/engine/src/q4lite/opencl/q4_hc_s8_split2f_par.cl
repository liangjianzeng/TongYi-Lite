// q4_hc_s8_split2f_par.cl — k_hc_s8_split2f work-group 并行变体（2026-12-15 lead 施工令：核并行化波 3·k_s8_split2f 标量核→并行版·bit 同值硬门）。
// ============================================================================
// 病根（w2par 时间线实证·/tmp/strata_speed_verify/w2par_analysis.py 复跑核对 2026-12-15·本单复核）：
//   decode 窗（16121.0ms/8tok=2.015s/tok·GEN8 NO_BATCH·token 闸 414 735 220 735 220 735 220 735 位同 PASS）：
//   k_s8_split2f 实测 **0.277 s/tok（567 发·mean 3.91ms·sum 2217.3ms）＝核内占用排名 1**
//   （波 2 把 k_s8f_split 4.12→1.32ms=3.12× 后本核升排名 1；hc 族三核合计 0.729 s/tok）。
//   q4_hc_s8_split2f_scalar.cl 把 CUDA 原核（q4_hc.cu:407-430 k_s8_split2f：4 warp sb 跨步 + 每 lane 8 码点积 +
//   32-lane 蝶形 shfl_xor + part[4] 跨 warp 归约）转写为「1 work-item 1 输出行、串行 dot、免 warp」
//   （scalar 头注 :14-17 自认与原核「FP 序异 ~1e-6 内」——本波目标不是回到 CUDA 序，而是与**注册在案的
//   scalar 版**逐位 bit 同值）→ 每行 K=8192 列全串行（32 sb × 4 g × 64 j = 8192 次串行 FMA + 逐权位解码）＋
//   行内 GPU 并行度为零（每行仅 1 lane 干活）。
// 本变体（复用波 2 q4_s8f_split_par.cl 已验模板·零宿主改动）：host launch 几何不变（shim 1D 折叠契约
//   strata_cl_dispatch.hpp:615-629·grid×3 广播/block×3）。发射面（本单核实锤）：q4_hc.cu:950 hc_read_fused_f
//   （N=1 decode 融合 hc 读第二核·q4_engine.cu f_hc_read 第三分支闸 **N==1 only**）→
//   k_s8_split2f<<<rank + (w_inj?hc:0), 128>>>(w_down, rank, w_inj?w_inj:w_down, K, rot, t, raw, w_inj?hc:0) →
//   grid.x = rank+(w_inj?hc:0) = rows_a+rows_b **恰等**（256 或 260·无余量无空洞）、block=128 → 折叠
//   global[0]=grid.x×128（32768/33280）、local[0]=128（r.bx=0 → lbx=bx=128·:623-628）→
//   num_groups(0)=grid.x∈{256,260}、get_local_id(0) ∈ [0,128)。
//   **par 映射（比 s8f 三分支自适应更简·本核单一发射形貌·无分支镜像面）**：rpb=1 → row=wg（每组恰一行；
//   grid.x=总行数恰等 → 实际无空转组·active 守卫纯防御面）；P=128 lane/行=pair_lane。
//   K 闸固定（q4_hc.cu:858 hc_fused_ok：hc=4·D=2048·rank=256·K=hc*D=8192）→ nsb=32 → pairs=nsb×4=128=P →
//   **1 (sb,g) 对/lane 满映射（100% lane 利用·较 s8f 主路 K=2048 的 50% 更满）**。
//   行内 lane 领 (sb,g) 对：pr=lane, lane+P, …（pr 升序=标量 sb 主 g 次外层访问序·scalar :58-69 双层展开）；
//   lane 内 j=0..63 串行＝标量内层次序（scalar :67 逐位同序）；sh[pr]=eff*s（scalar :68 acc+=eff*s 之同乘积·
//   分解为存＋归约）；行 lane0（lane==0）按 pr 升序串行 acc+=sh[pr] ＝标量外层累加序 →
//   **输出与 scalar 版逐位 bit 同值**（每值 FP 运算序逐项一致·仅线程映射不同）。
// 契约：K ≤ 16384（pairs=nsb×4 ≤ 256 → sh[256]=1KB 有界）；实际发射路 K=8192 闸固定（hc_fused_ok·唯一发射点
//   q4_hc.cu:950）→ pairs=128 恒定（次维半裕量）。K>16384 无 host 上闸（理论可达·契约外未定义·s8f_par §8.1 同风险级）。
// bit 同值前提：构建**不得**开启重结合类 fast-math（q4_cl_rt.hpp:101 clBuildProgram options=""·lead 已核勿重验）。
// 裸运算逐字（lead 硬约束·防「改进」漂移）：scalar 全程裸乘加——s += q4_u8_s8_f(cp[j])*x[...]（scalar :67·
//   **非 fma**）·acc += eff*s（scalar :68·**非 fma**）·eff = Dh × ((float)sbp[2+g] / 255.0f)（scalar :64·**裸除法**·
//   非 q4_div255 fma 校正版）。本核逐字保留裸运算·**绝不可升级 fma/div255**（scalar 是裸运算·改了＝不 bit 同值·
//   token 闸风险）。归约面＝sh 存＋barrier＋lane0 裸加串行读（s8f_par :116/:122-123 模板）·**禁跨 warp
//   atomicAdd/part_sum**（原核 WPR>1 病根·dispatch :686 竞争先例·par 不得继承）。
// 参数面（8 参·镜像 scalar q4_hc_s8_split2f_scalar.cl:48-49 签名·launch 实参序直传·q4_hc.cu:950 实锤）：
//   (wa, rows_a, wb, K, x, out_a, out_b, rows_b)
// 输出语义（dispatch rb_mask=(1<<5)|(1<<6)·:971·不动）：out_a=参 5 / out_b=参 6 纯写全覆写——每行恰 lane0 一写
//   （oidx=r 全局唯一·无读改写·覆盖域 row<total 与 scalar :52/:71 同）。行源判定：row<rows_a→矩阵 A（w_down·
//   输出 out_a=t）；否则矩阵 B（w_inj·输出 out_b=raw）；w_inj=null 时 host 送 wb=wa、rows_b=0 → 全行归 A
//   （q4_hc.cu:950 实参·scalar :53-56 同判定）。
// 可移植性：OpenCL C 1.2 核心（barrier/ldexp/位运算皆核心；__local 1KB/work-group；无子组/扩展依赖）。
// kernel 函数名沿用 scalar 原名 k_hc_s8_split2f_scalar（dispatch kKernels[27]·:877·新文件同名导出 → kFiles[27]
//   重指本文件即零 dispatch 映射改动·lead 接线·本单不碰 dispatch·波 2/K1 先例）。
// 命名注记：scalar 文件＝q4_hc_s8_split2f_scalar.cl（hc 族前缀在案）→ 按 q4_<scalar_name>_par.cl 惯例本文件＝
//   q4_hc_s8_split2f_par.cl（施工令暂定名 q4_s8_split2f_par.cl 缺 hc 族前缀·已报告 lead·如需重命名一行即改·
//   kFiles[27] 重指由 lead 接线故文件名改动零波及）。
// ============================================================================

// ---- 解码助手 = q4_hc_s8_split2f_scalar.cl :27-46 逐字复制（bit 同值前提：同实现同常数）----

// fp16（ushort 位型）→ fp32，位操作 + ldexp，OpenCL 核心函数（无 cl_khr_fp16 依赖）。
// 镜像 CUDA __half2float(__ushort_as_half(u))（q4_s8f_scalar.cl 同源）。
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

kernel void k_hc_s8_split2f_scalar(global const uchar* wa, int rows_a, global const uchar* wb, int K,
                                   global const float* x, global float* out_a, global float* out_b, int rows_b) {
    const int nsb   = K >> 8;                             // superblock 数（scalar :55 同）
    const int pairs = nsb * 4;                            // (sb,g) 对总数 = scalar sb 主 g 次双层循环展开序
    // rpb=1（本核单一发射形貌·无 s8f 类 host 分支镜像面）：host grid.x=rows_a+rows_b 恰等（q4_hc.cu:950）→
    //   每组恰一行·row=wg。P=128 lane/行（host block=128 经 shim 折叠 local[0]=128·:623-628）。
    const int wg   = get_group_id(0);                     // 组号 ∈ [0, grid.x)
    const int lane = get_local_id(0);                     // 0..127（rpb=1 → pair_lane=lane）
    const int row  = wg;                                  // rpb=1：行号=组号（scalar :50 gid 当行号的组化等价）
    const int total = rows_a + rows_b;                    // scalar :51 同
    const bool active = row < total;                      // 越界组：空转但参与 barrier（无早退·scalar :52 早退在 barrier 面不成立）
    const bool isb = row >= rows_a;                       // 行源判定（scalar :53 同）
    const int r = isb ? row - rows_a : row;               // 矩阵内行号（scalar :54 同）

    const global uchar* wr = active ? ((isb ? wb : wa) + (size_t)r * (size_t)nsb * 262u) : (isb ? wb : wa);   // 越界组不解引用（基址占位·s8f_par :97 同款）

    __local float sh[256];                                // 1 行（rpb=1）× pairs（K≤16384 契约 → ≤256）= 1KB/组（实际 pairs=128·半裕量）

    if (active) {
        // lane 领 (sb,g) 对（pr stride）：pr=lane, lane+128, …；pr 升序=标量外层 (sb 主 g 次) 访问序
        for (int pr = lane; pr < pairs; pr += 128) {
            const int sb = pr >> 2;                       // sb = pr/4（主序）
            const int g  = pr & 3;                        // g  = pr%4（次序）
            const global uchar* sbp = wr + (size_t)sb * 262u;
            const ushort du = (ushort)((ushort)sbp[0] | ((ushort)sbp[1] << 8));   // 小端 fp16 D（scalar :60 同）
            const float Dh = q4_f16_to_f32(du);                               // scalar :61 同
            const float eff = Dh * ((float)sbp[2 + g] / 255.0f);              // 组尺度（scalar :64 同式·裸除法非 div255）
            const global uchar* cp = sbp + 6 + g * 64;                        // scalar :65 同
            float s = 0.0f;
            for (int j = 0; j < 64; ++j)                                        // 内层 j 串行＝scalar :67 逐位同序
                s += q4_u8_s8_f(cp[j]) * x[sb * 256 + g * 64 + j];             // scalar :67 同址同式·裸乘加（xbase=sb*256 并入下标——整数址算精确）
            sh[pr] = eff * s;                                                  // scalar :68 acc+=eff*s 之同乘积（存＋归约分解·bit 同值）
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);                    // 全组 128 lane 同步（active 守卫不跳 barrier·无分歧）
    if (lane == 0 && active) {
        // 行 lane0 串行归约 = 标量外层累加序（pr=sb*4+g 升序）→ bit 同值
        float acc = 0.0f;
        for (int pr = 0; pr < pairs; ++pr) acc += sh[pr];
        (isb ? out_b : out_a)[r] = acc;              // scalar :71 同式（纯写全覆写·oidx=r 全局唯一单写者）
    }
    barrier(CLK_LOCAL_MEM_FENCE);                    // 第二 barrier：单相结构无 sh 覆写面（冗余无害·s8f_par 模板同构·防御后续相位添加）
}
