// 消息多选删除的口径回归（2026-12-27 用户需求：一键全选，反选后删除）。
//
// 钉死的是**口径**而不是外观：选择粒度必须是展示单元，勾的、全选的、反选的、
// 删掉的是同一批存储行。历史上最容易出的错是按行勾——一个智能体回合在库里
// 是十几行（🔧 工具 / 💭 思考 / 步答 / 🔔 通知 / ☑ 清单 / 📋 计划 / 媒体卡 /
// 回答），只勾掉回答会留下孤儿行，下次 groupMessages 把它们挂到邻居回合上，
// 用户看到的就是"删了一半，还删错了"。

import 'package:flutter_test/flutter_test.dart';
import 'package:tongyi_lite/models/chat_message.dart';
import 'package:tongyi_lite/widgets/agent_workflow.dart';

const _conv = 'c1';

ChatMessage _m(String id,
    {MessageRole role = MessageRole.assistant,
    String? content,
    MessageKind? kind,
    String? noticeCode}) =>
    ChatMessage(
      id: id,
      conversationId: _conv,
      role: role,
      content: content ?? '内容 $id',
      timestamp: DateTime(2026, 12, 27, 10),
      kind: kind,
      noticeCode: noticeCode,
    );

ChatMessage _user(String id) =>
    _m(id, role: MessageRole.user, content: '提问 $id');

/// 一整个智能体回合的全部行（顺序即存储顺序：用户行 → 过程行 → 回答行）。
///
/// [cards]：☑ 清单 / 📋 计划是**每会话固定 id 的活卡**（`todo_$convId`，
/// upsert 只有一行），库里不可能每回合一行——多轮用例里只让最后一轮带上，
/// 否则就是造一个 id 主键冲突的假数据库。
List<ChatMessage> _turn(String user, String prefix, {bool cards = true}) => [
      _user(user),
      _m('${prefix}_tool',
          kind: MessageKind.toolActivity, content: '🔧 shell_exec ✓ ok'),
      _m('${prefix}_think', kind: MessageKind.thinking, content: '💭 想想'),
      _m('${prefix}_step', kind: MessageKind.stepText, content: '中间步'),
      _m('${prefix}_notice', kind: MessageKind.notice, content: '🔔 子代理完成'),
      if (cards) _m('todo_$_conv', content: '☑ 任务清单'),
      if (cards) _m('plan_$_conv', content: '📋 计划'),
      _m('imggen_${prefix}_1', content: '🎨 生图卡'),
      _m('${prefix}_ans', content: '最终回答'),
    ];

void main() {
  group('unitMessageIds（选择/删除的取数口径）', () {
    test('用户单元 = 它自己一行', () {
      final units = groupMessages([_user('u1')]);
      expect(units, hasLength(1));
      expect(unitMessageIds(units.single), ['u1']);
    });

    test('回合单元 = 整回合的行，一行不漏、不含用户行', () {
      final units = groupMessages(_turn('u1', 't'));
      expect(units, hasLength(2), reason: 'UserUnit(u1) + TurnUnit(整回合)');
      final ids = unitMessageIds(units[1]).toSet();
      expect(
        ids,
        containsAll(<String>{
          't_tool', 't_think', 't_step', 't_notice', 't_ans',
          'todo_$_conv', 'plan_$_conv', 'imggen_t_1',
        }),
        reason: '工具/思考/步答/通知/回答/清单/计划/媒体卡必须同生共死',
      );
      expect(ids, hasLength(8), reason: 'notice 在收集时被加两次，去重后 8 行');
      expect(ids.intersection({'u1'}), isEmpty, reason: '用户行属于上一个单元');
    });

    test('多轮：每回合各管各的行，互不串', () {
      final units = groupMessages([
        ..._turn('u1', 'a', cards: false),
        ..._turn('u2', 'b'),
      ]);
      expect(units, hasLength(4)); // u1, turnA, u2, turnB
      final a = unitMessageIds(units[1]).toSet();
      final b = unitMessageIds(units[3]).toSet();
      expect(a.contains('a_ans'), isTrue);
      expect(b.contains('b_ans'), isTrue);
      expect(a.intersection(b), isEmpty,
          reason: '☑/📋 活卡是固定 id，落在最后一个回合里，不能被两个回合都认领'
              '（否则删一个会带走另一个的卡）');
    });
  });

  group('选择态（勾的 = 删的，整组进出）', () {
    late List<RenderUnit> units;
    late Set<String> turnIds;
    setUp(() {
      units = groupMessages(_turn('u1', 't'));
      turnIds = unitMessageIds(units[1]).toSet();
    });

    test('回合半选不算选中（防"删半截"）', () {
      expect(isUnitSelected({'t_tool'}, units[1]), isFalse);
      expect(isUnitSelected({...turnIds, '外来id'}, units[1]), isTrue);
    });

    test('toggle 整组进 / 整组出', () {
      final s = <String>{};
      toggleUnitSelection(s, units[1]);
      expect(s, equals(turnIds));
      toggleUnitSelection(s, units[1]);
      expect(s, isEmpty);
    });

    test('空行单元永远勾不上（勾了删不掉比不给勾更糟）', () {
      const empty = TurnUnit([], null);
      expect(isUnitSelected({'x'}, empty), isFalse);
      expect(toggleUnitSelection(<String>{'x'}, empty), {'x'});
    });
  });

  group('全选 / 反选', () {
    // 第一轮不带 ☑/📋 活卡：那是每会话固定 id 的 upsert 行，库里只有一份。
    List<RenderUnit> fourUnits() => groupMessages(
        [..._turn('u1', 'a', cards: false), ..._turn('u2', 'b')]);

    test('全选并入选入单元的全部行，重复点幂等', () {
      final units = fourUnits();
      final s = <String>{};
      selectAllUnits(s, units);
      final once = {...s};
      expect(once.length, units.map(unitMessageIds).fold(0, (a, u) => a + u.length));
      selectAllUnits(s, units);
      expect(s, equals(once), reason: '全选幂等，不该越点越多');
    });

    test('反选 = 范围内逐块翻转', () {
      final units = fourUnits();
      final s = <String>{};
      invertUnitSelection(s, units); // 全不选 → 全选
      expect(s.length, units.map(unitMessageIds).fold(0, (a, u) => a + u.length));
      invertUnitSelection(s, units); // 全选 → 全不选
      expect(s, isEmpty);
    });

    test('反选不动范围外的勾选（不可选项如 live 回合归调用方剔除）', () {
      final units = fourUnits();
      const outside = '正在生成的回合id';
      final s = <String>{outside};
      invertUnitSelection(s, [units.first]); // 只翻第一个单元
      expect(s, contains(outside), reason: '范围外的勾选不能被"反选"顺手抹掉');
      expect(s.containsAll(unitMessageIds(units.first)), isTrue);
      invertUnitSelection(s, [units.first]);
      expect(s, {outside});
    });
  });
}
