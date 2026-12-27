// 批量选择的两个基础动作（2026-12-27 用户需求：一键全选，反选后删除）。
//
// 这里只管**列表项 : id 一比一**的场景（会话列表：一个会话就是一个 id）。
// 一对多的场景——对话区的展示单元（一个智能体回合 = 十几条存储行）——在
// lib/widgets/agent_workflow.dart 的 `selectAllUnits` / `invertUnitSelection`：
// 那边必须**整组翻转**，按 id 翻会把"半选的回合"翻成更半的半选，删出来就是
// 缺过程的残局。两边刻意不共用一个函数：形状不同，共用只会互相将就。
//
// 共同纪律：**范围外（scope 之外）的勾选一律不动**。"全选/反选"是对*当前可见*
// 的东西说话，顺手抹掉别处的选择（搜索过滤掉的、正在生成不可选的）等于偷改
// 用户的选择。

/// 全选：把 [scope] 内的 id 并入 [selected]（范围外保留，重复调用幂等）。
Set<String> selectIdsInScope(Set<String> selected, Iterable<String> scope) {
  selected.addAll(scope);
  return selected;
}

/// 反选：只在 [scope] 内逐项翻转，范围外的勾选原样保留。
Set<String> invertIdsInScope(Set<String> selected, Iterable<String> scope) {
  for (final id in scope) {
    if (selected.contains(id)) {
      selected.remove(id);
    } else {
      selected.add(id);
    }
  }
  return selected;
}
