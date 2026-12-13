// q4_moe_hit_select.cl — WP2.3 F1-C：grouped 路径设备侧 hit 构建（首个 .cl 内核）。
// ============================================================================
// 设计来源：/tmp/agent_f1_grouped_design.md §8（lead 汇流 scout-f1-dflash2 + s2_expert_grouped.cu）。
// 契约（s2_expert_grouped.cu 双重间接，scout 设计 §5）：
//   slot_index[h] = routed_ids[h] 这个 expert 命中落在哪个驻留槽（res_row 静态表）
//   dst_index[h]  = hit h 的答案写到共享输出缓冲哪一行（token 行；hit 半 GPU 与 miss 半 CPU 写同一缓冲不同行 → moe_combine 零改动）
//   count         = 有效 hit 数（设备侧 count 门，换驻留/换 hit 数不重编不重捕）
// 转写纪律（池内 16 件先例）：OpenCL C 1.2 核心；scalar 腿权威；1 work-item = 1 routed hit；
//   无 host 步骤（device 侧构建）；invalid/越界 hit 写 -1 哨兵（照抄 donor 0xFFFFFFFF 哨兵约定 → int -1）。
// 可移植性：OpenCL C 1.2 核心（atomic_add 内建；get_global_id）。
// ============================================================================

// 设备侧 hit 构建。routed_ids = 路由命中的 expert id（host 或上一层产出）；res_row = 静态 expert→驻留槽表。
// 输出 slot_index/dst_index/count。invalid（e<0 || e>=n_slots）写 -1 哨兵 + 不计入 count。
kernel void k_moe_hit_select(global const int* routed_ids,
                             global const int* res_row,
                             global int* slot_index,
                             global int* dst_index,
                             global int* count,
                             int n_routed, int n_slots) {
    const int h = get_global_id(0);
    if (h >= n_routed) return;
    const int e = routed_ids[h];
    if (e < 0 || e >= n_slots) {
        // 无效/越界 hit：-1 哨兵（照抄 donor 0xFFFFFFFF 哨兵约定），不计入 count
        slot_index[h] = -1;
        dst_index[h] = -1;
        return;
    }
    slot_index[h] = res_row[e];   // hit h 在哪个驻留槽
    dst_index[h] = h;             // token 行映射（grouped 输出行 = hit 序号；与 s2 dst_index 语义对齐，
                                  // 实际 token 行映射由上层 routed→token 展开决定，此处为 hit 维直写）
    atomic_add(count, 1);         // 有效 hit 计数
}