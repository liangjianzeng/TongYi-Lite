// 会话列表批量选择的「全选 / 反选」口径（2026-12-27 用户需求）。
//
// 会话面板早就有「批量选择 → 删除选中」，缺的正是这两个键。要钉死的性质只有一条：
// **全选/反选只作用于当前可见范围**（搜索框过滤后的列表），范围外的勾选不许被
// 顺手改掉——用户过滤出"报销"三个字全选删除，不该把另外 30 个会话的既有勾选清了。

import 'package:flutter_test/flutter_test.dart';
import 'package:tongyi_lite/widgets/selection_ops.dart';

void main() {
  group('selectIdsInScope（全选）', () {
    test('并入范围内全部 id，重复点幂等', () {
      final s = <String>{};
      selectIdsInScope(s, ['a', 'b', 'c']);
      final once = {...s};
      expect(once, {'a', 'b', 'c'});
      selectIdsInScope(s, ['a', 'b', 'c']);
      expect(s, equals(once), reason: '全选幂等，不该越点越多');
    });

    test('范围外的勾选保留', () {
      final s = <String>{'别处的勾选'};
      selectIdsInScope(s, ['a']);
      expect(s, {'别处的勾选', 'a'});
    });

    test('空范围 = 什么都不动（搜索过滤到零结果时按钮也不会误清）', () {
      final s = <String>{'a', 'b'};
      selectIdsInScope(s, const <String>[]);
      expect(s, {'a', 'b'});
    });
  });

  group('invertIdsInScope（反选）', () {
    test('全不选 → 全选 → 再反选回全不选（范围内）', () {
      final s = <String>{};
      invertIdsInScope(s, ['a', 'b', 'c']);
      expect(s, {'a', 'b', 'c'});
      invertIdsInScope(s, ['a', 'b', 'c']);
      expect(s, isEmpty);
    });

    test('部分勾选时按可见范围翻转，范围外一项不动', () {
      final s = <String>{'a', 'hidden'}; // hidden = 被搜索过滤掉的会话
      invertIdsInScope(s, ['a', 'b', 'c']);
      expect(s, {'hidden', 'b', 'c'},
          reason: 'a 被取消、b/c 被选中；hidden 不在可见范围，原样保留');
    });

    test('两次反选 = 恒等', () {
      final s = <String>{'x'};
      final before = {...s};
      invertIdsInScope(s, ['a', 'b']);
      invertIdsInScope(s, ['a', 'b']);
      expect(s, before);
    });
  });
}
