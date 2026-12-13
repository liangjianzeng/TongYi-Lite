// q4_k_route_scalar.cl — k_route（MoE grouped 路由 counting sort：idx → perm/exp_start/exp_cnt/tile 表）的标量转写。a3-route-gemv 批 2026-12-13。
// ============================================================================
// 转写来源（CUDA 原核）：
//   kernel 体 = src/q4lite/q4_moe.cu:517-560（k_route：<<<1, 1024, sizeof(int)*2*E>>>，单块 1024 线程；
//              extern __shared__ sm[] = cnt[E] + cur[E]；四相：① 线程跨步清零 2E
//              ② atomicAdd 直方图 cnt[ep]（idx 钳制 ep<0||ep>=E → 0，「纵深防御，治 INT_MAX 泄漏 OOB」
//              ——q4_glue.cu:149/:175 记录的 K90 实崩面：router top-k 全 NaN 行 mi=0x7fffffff 哨兵泄漏进 idx）
//              ③ thread0 串行 prefix：exp_start[e]/exp_cnt[e] + tile_e/tile_j（j*tn < cnt[e]）+ ntiles[0]
//              ④ 散射 perm[exp_start[e] + atomicAdd(&cur[e],1)] = p（同钳制））
//   发射点   = src/q4lite/q4_moe.cu:1482（rdna23 路 n_exp>256）/:1505（grouped_route tn=kGNT=16）/
//              :2369（tn = w.tn）；grid 恒 <<<1, 1024>>>（1D）
//   既有 .cl 面 = q4_moe_grouped.cl::k_moe_route（未注册）已存在但**陈旧**：无 idx 钳制（②/④ 相裸用
//              idx[p] → INT_MAX 哨兵 OOB 崩溃面回归）、sm[512] 硬顶 E<=256、④ 相跨 barrier 读 global
//              exp_start（CLK_LOCAL_MEM_FINGER 不保证 global 可见性）。本核 = 修正版替代（回报在案：
//              建议注册本核而非 q4_moe_grouped.cl::k_moe_route）。
// 几何映射：launch <<<1, 1024>>>（1D）→ dispatch 折叠 global[0] = 1*1024 = 1024、local[0] = 1024 →
//   恰 1 work-group；本核**串行单 work-item**（get_global_id(0)==0 全量四相，其余 1023 item no-op
//   return）——k_router_scalar「跨块协调在标量面天然消解」同构：无 __local 数组（E 无上限硬顶）、
//   无 atomic_add（Adreno local atomic 面不确定）、无 barrier（global 跨线程可见性免疫）、
//   钳制逐字镜像。成本：O(E + P + E*P) 串行（E<=256、P = N*top_k <= 128 decode → ~33K 迭代，
//   单 block 内核可忽略）。
// 语义（计数排序集合语义；perm 组内序 = p 升序确定版，CUDA = atomicAdd 到达序——两者皆合法计数排序，
//   下游 k_grouped 按 (exp_start, exp_cnt) 区间消费 perm = 集合消费，组内序不敏感）：
//   ① cnt[e] = #{p : clamp(idx[p]) == e}，e ∈ [0,E)
//   ② exp_start[e] = Σ_{e'<e} cnt[e']；exp_cnt[e] = cnt[e]（终值落盘）
//   ③ tile 表：e 升序、j 升序（j*tn < cnt[e]）；ntiles[0] = tile 总数
//   ④ perm[exp_start[e] + k] = 第 k 个 clamp(idx)==e 的 p（k 升序 = p 升序；逐 expert 重扫实现，
//      免 cur[E] 暂存——exp_cnt 是输出参不可复用为 scratch）
// int 钳制逐字镜像：ep = idx[p]; if (ep < 0 || ep >= E) ep = 0;（①④ 两相同款）。
// rb_mask 建议：(1<<3)|(1<<4)|(1<<5)|(1<<6)|(1<<7)|(1<<8)（perm/tile_e/tile_j/exp_start/exp_cnt/ntiles
//   = 输出参：回读 + 写同步跳；idx 只读灌入。实参序含标量占位，与 cl_set_arg idx 同序：
//   idx=0 P=1 E=2 perm=3 tile_e=4 tile_j=5 exp_start=6 exp_cnt=7 ntiles=8 tn=9）。
// 可移植性：OpenCL C 1.2 核心（无内建函数依赖）。
// ============================================================================

kernel void k_route_scalar(global const int* idx, int P, int E,
                          global int* perm, global int* tile_e, global int* tile_j,
                          global int* exp_start, global int* exp_cnt, global int* ntiles, int tn) {
    if (get_global_id(0) != 0) return;   // 串行单 work-item（其余 no-op；无 barrier，divergent return 安全）
    // ①② 直方图 + prefix（cnt 暂存于 exp_cnt 输出区——本相终值即 exp_cnt，③④ 消费之）
    for (int e = 0; e < E; ++e) exp_cnt[e] = 0;
    for (int p = 0; p < P; ++p) {
        int ep = idx[p];
        if (ep < 0 || ep >= E) ep = 0;   // idx 钳制（镜像 q4_moe.cu:531 纵深防御）
        exp_cnt[ep] += 1;
    }
    // ③ 串行 prefix + tile 表（exp_cnt 保持终值，不覆盖）
    {
        int run = 0, nt = 0;
        for (int e = 0; e < E; ++e) {
            const int c = exp_cnt[e];
            exp_start[e] = run;
            run += c;
            for (int j = 0; j * tn < c; ++j) {
                tile_e[nt] = e;
                tile_j[nt] = j;
                ++nt;
            }
        }
        ntiles[0] = nt;
    }
    // ④ 散射：逐 expert 重扫 idx（p 升序 = 组内确定序；免 cur[E] 暂存）
    for (int e = 0; e < E; ++e) {
        int k = 0;
        for (int p = 0; p < P; ++p) {
            int ep = idx[p];
            if (ep < 0 || ep >= E) ep = 0;   // 同钳制（镜像 q4_moe.cu:556）
            if (ep == e) {
                perm[exp_start[e] + k] = p;
                ++k;
            }
        }
    }
}