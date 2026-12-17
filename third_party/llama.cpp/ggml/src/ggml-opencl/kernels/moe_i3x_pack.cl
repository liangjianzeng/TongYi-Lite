// [tongyi R9 2026-12-17] iq3_xxs MoE GEMM packing —— moe_sort perm → gemm 打包两件核。
// 背景：q4_K 的 moe_router_reorder 核族假设 ids 为 E-major（hist 按专家扫行），
// batched 臂 ids = [tok][slot] token-major，布局相反 → 不借道，直接以 R6 perm
// （计数排序产物，col→c=t*n_used+j，按 e 升序）生成 gemm 打包。
// 契约（gemm_moe_q4_k_f32_ns 同族，见 gemm_moe_iq3_xxs_f32.cl 头注）：
//   post_router[tile_base[e]*32 + pos] = perm 值 c（gemm 写回 (c)*ne01 与 gemv
//     batched 的 j*nb1+t*nb2 逐元素等——已核对）；
//   桶起点 32 对齐、洞=0xFFFFFFFF（host 先 fill；ragged skip 契约填充恒在 tile 尾部）；
//   emap[tile] = 专家 e（scatter 冗余同值写）；total_tiles[0] = tile 总数。
// 无效 ids 列留洞 → dst 该行无人写 —— **host 必须先 zero-fill dst 区**（ZERO-FILL，
//   dispatch 侧已做），语义 = gemv 核无效列零填。
// 数学顺序无关：桶内 pos 由 atomic 分配（每列 dot 独立、写回按 out_idx，结果确定）。

kernel void kernel_moe_i3x_tilebase(
        __global const int * ids,           // token-major [t*ids_row + j] = e
        int ids_elem_off,
        int ids_row,
        int n_tok,
        int n_used,
        int n_experts,
        __global int * tile_base,           // [E+1] 每专家 tile 起点（32 对齐累计）
        __global int * total_tiles          // [1]
) {
    // 单 work-group（host 保证 lws = ceil(E..) ≤ wave 上限，E=160 档）：
    // 全员分片计数 → barrier → 线程 0 串行 align-cumsum（E 次，廉价）→ 全员写。
    __local int lh[256];
    const int E = n_experts;
    if (get_global_id(0) >= E) {
        if (get_global_id(0) == 0) { ; }
    }
    const int e = (int)get_global_id(0);
    const int T = (int)get_global_size(0);
    if (e < E) {
        int cnt = 0;
        for (int t = 0; t < n_tok; ++t) {
            for (int j = 0; j < n_used; ++j) {
                cnt += (ids[ids_elem_off + t * ids_row + j] == e);
            }
        }
        lh[e] = cnt;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (e == 0) {
        int base = 0;
        for (int q = 0; q < E; ++q) {
            int c = lh[q];
            lh[q] = base;
            base += (c + 31) / 32;
        }
        lh[E] = base;
        total_tiles[0] = base;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (e <= E) {
        tile_base[e] = lh[e];
    }
}

kernel void kernel_moe_i3x_scatter(
        __global const int * ids,
        int ids_elem_off,
        int ids_row,
        __global const int * perm,          // 长 cols（8 对齐洞由 col 守卫滤除）
        __global const int * tile_base,
        int n_used,
        int n_experts,
        int cols,                           // = n_used*n_tok（不含对齐洞）
        __global uint  * post_router,       // 已 host fill 0xFFFFFFFF
        __global ushort * emap,
        __global int   * slot_counter       // [E+1] host fill 0
) {
    const int col = (int)get_global_id(0);
    if (col >= cols) { return; }
    const int c = perm[col];                        // = t*n_used + j（gemv 列线性定义）
    const int t = c / n_used;
    const int j = c - t * n_used;
    const int e = ids[ids_elem_off + t * ids_row + j];   // 与 gemv batched 核同源 e 反查
    if (e < 0 || e >= n_experts) { return; }             // 无效列留洞（ZERO-FILL 见头注）
    const int pos = atomic_add(&slot_counter[e], 1);
    const int slot = tile_base[e] * 32 + pos;
    post_router[slot] = (uint)c;
    emap[slot >> 5] = (ushort)e;                         // 同 tile 冗余同值写，无害
}
