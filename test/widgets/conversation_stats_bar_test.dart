// ConversationStatsBar 组态回归（2026-10-25）：钉死 DSH StatsLine 语义。
// 对照源 StatsLine.tsx：steps=assistant 消息数、组掉线、无估算噪音组、
// 上下文不进这条（归占用环）。

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:tongyi_lite/models/chat_message.dart';
import 'package:tongyi_lite/providers/context_usage_provider.dart';
import 'package:tongyi_lite/widgets/conversation_stats_bar.dart';

ChatMessage _user(String c) => ChatMessage(
      id: 'u${c.hashCode}',
      conversationId: 'c1',
      role: MessageRole.user,
      content: c,
      timestamp: DateTime(2026, 10, 25, 12),
    );

ChatMessage _answer(String c, {InferenceStats? stats}) => ChatMessage(
      id: 'a${c.hashCode}',
      conversationId: 'c1',
      role: MessageRole.assistant,
      content: c,
      timestamp: DateTime(2026, 10, 25, 12, 1),
      inferenceStats: stats,
    );

ChatMessage _tool(String name, {int? ms}) => ChatMessage(
      id: 't$name$ms',
      conversationId: 'c1',
      role: MessageRole.assistant,
      content: '🔧 $name ✓',
      timestamp: DateTime(2026, 10, 25, 12, 0, 30),
      kind: MessageKind.toolActivity,
      toolData: ToolActivityData(
        name: name,
        phase: 'done',
        durationMs: ms,
      ),
    );

Widget _host(List<ChatMessage> messages,
        {Map<String, ContextUsage>? usage}) =>
    ProviderScope(
      overrides: [
        if (usage != null)
          contextUsageProvider.overrideWith((ref) {
            final n = ContextUsageNotifier();
            n.state = usage;
            return n;
          }),
      ],
      child: MaterialApp(
        home: Scaffold(
          body: Column(children: [
            Expanded(child: SizedBox()),
            ConversationStatsBar(conversationId: 'c1', messages: messages),
          ]),
        ),
      ),
    );

void main() {
  testWidgets('纯问答：turns/steps 计 assistant 消息，组态 = 轮步|速度|token',
      (tester) async {
    await tester.pumpWidget(_host([
      _user('hi'),
      _answer('你好！', stats: const InferenceStats(
          firstTokenMs: 300, totalMs: 2000, tokPerSec: 10)),
    ]));
    final rendered = _spanText(tester);
    expect(rendered, contains('1 轮 · 1 步'));
    expect(rendered, contains('LLM 2.0s'));
    expect(rendered, contains('首 token 平均 0.3s'));
    expect(rendered, contains('tok/s'));
    expect(rendered, contains('输入'));
    expect(rendered, contains('输出'));
  });

  testWidgets('无工具步不出现「0 步」；工具耗时进「工具调用」组', (tester) async {
    await tester.pumpWidget(_host([
      _user('q'),
      _tool('web_search', ms: 1500),
      _tool('read_file', ms: 500),
      _answer('done', stats: const InferenceStats(
          firstTokenMs: 0, totalMs: 1000, tokPerSec: 5)),
    ]));
    final rendered = _spanText(tester);
    // DSH 语义：steps 只数 assistant 节点，工具结果只进「工具调用」耗时组。
    expect(rendered, contains('1 轮 · 1 步'));
    expect(rendered, isNot(contains('0 步')));
    expect(rendered, contains('工具调用 2.0s'));
  });

  testWidgets('上下文% 不进统计条（归占用环，一事实一处）', (tester) async {
    await tester.pumpWidget(_host([
      _user('hi'),
      _answer('yo'),
    ], usage: {
      'c1': const ContextUsage(usedTokens: 1200, windowTokens: 4096),
    }));
    final rendered = _spanText(tester);
    expect(rendered, isNot(contains('上下文')));
  });

  testWidgets('空会话整条不渲染', (tester) async {
    await tester.pumpWidget(_host(const []));
    expect(_spanText(tester), isEmpty);
  });
  // ---- 分路线账本（2026-12-01）----
  // 病灶：状态栏把端侧与云端加进同一个「LLM」数，而 API 智能体路线过去根本不写
  // stats —— 于是切到几秒出字的自建 API 之后，那行仍是切云之前本地小模型的累计
  // （真机显示 `LLM 24m51s · 首 token 平均 2m12s`），把人带去查一个没发生的卡顿。
  testWidgets('本地与 API 各算各的，绝不混算', (tester) async {
    await tester.pumpWidget(_host([
      _user('q'),
      _answer('本地答', stats: const InferenceStats(
          firstTokenMs: 60000, totalMs: 120000, tokPerSec: 0.5, route: 'local')),
      _answer('云答', stats: const InferenceStats(
          firstTokenMs: 0, totalMs: 3000, tokPerSec: 40, route: 'api')),
    ]));
    final rendered = _spanText(tester);
    expect(rendered, contains('LLM 本地 2m0s'), reason: '本地账要单独看得见');
    expect(rendered, contains('LLM API 3.0s'), reason: '云端账要单独看得见');
    // 混算出来的两个数都不成立：0.5 tok/s 的小模型会把云端速度平均成鬼话。
    expect(rendered, isNot(contains('LLM 2m3s')), reason: '不许出现跨路线合计');
    expect(rendered, contains('LLM 本地 0.5 tok/s'));
    expect(rendered, contains('LLM API 40 tok/s'));
    // 首 token 只有本地测得到：云端留 0 → 该省略，而不是拿 0 冒充"秒出"。
    expect(rendered, contains('LLM 本地 首 token 平均 1m0s'));
    expect(rendered, isNot(contains('LLM API 首 token')),
        reason: 'API 路线没有首 token 观测，不许编一个');
  });

  testWidgets('只有一条路线时不加路线前缀（别为单路线制造噪音）', (tester) async {
    await tester.pumpWidget(_host([
      _user('q'),
      _answer('只有本地', stats: const InferenceStats(
          firstTokenMs: 300, totalMs: 2000, tokPerSec: 10, route: 'local')),
    ]));
    final rendered = _spanText(tester);
    expect(rendered, contains('LLM 2.0s'));
    expect(rendered, isNot(contains('LLM 本地')));
  });

  testWidgets('旧数据没有 route 字段：照旧进「LLM」，不冒充某条路线', (tester) async {
    await tester.pumpWidget(_host([
      _user('q'),
      _answer('老消息', stats: const InferenceStats(
          firstTokenMs: 300, totalMs: 2000, tokPerSec: 10)),
      _answer('云端', stats: const InferenceStats(
          firstTokenMs: 0, totalMs: 1000, tokPerSec: 30, route: 'api')),
    ]));
    final rendered = _spanText(tester);
    expect(rendered, contains('LLM API 1.0s'));
    // 未知路线自成一桶「其它」：既不并进本地，也不冒充云端（旧数据没有
    // route 字段，拿它冒充任何一条路线都会让那一条的数说谎）。
    expect(rendered, contains('LLM 其它 2.0s'));
    expect(rendered, isNot(contains('LLM 本地')));
  });

  testWidgets('纯工具回合（一步 LLM 都没成）工具耗时不能整组丢失', (tester) async {
    await tester.pumpWidget(_host([
      _user('q'),
      _tool('generate_image', ms: 70000),
      _answer('没 stats 的收尾'),
    ]));
    final rendered = _spanText(tester);
    expect(rendered, contains('工具调用 1m10s'),
        reason: '没有 LLM 组时工具耗时必须单独成组，别被挂到不存在的组上');
  });
}


/// 拼接 StatsBar 内全部 TextSpan 文本。
String _spanText(WidgetTester tester) {
  final rich = tester.widgetList<Text>(find.byType(Text));
  final buf = StringBuffer();
  for (final t in rich) {
    final span = t.textSpan;
    if (span != null) {
      span.visitChildren((v) {
        if (v is TextSpan) buf.write(v.text);
        return true;
      });
    }
    buf.write(t.data ?? '');
  }
  return buf.toString();
}
