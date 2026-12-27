// 气泡页脚推理读数口径回归（2026-12-27 用户定案）。
//
// 钉死三件事（都是"这个数到底说明什么"的口径问题，不是排版问题）：
//   ① 首Tok 换成 Prefill tok/s——首 token 延迟混了加载/排队/prefill，只说"慢"
//      不说"慢在哪"；prefill 吞吐与 decode 吞吐并排才读得出带宽 vs 算力瓶颈。
//   ② 删掉「耗时」——它 = prefill + decode + 媒体编码之和，与同排两项同源，
//      既不指认瓶颈又随输出长度漂移。
//   ③ 裸 tok/s 加 Decode 前缀、两个速率都带一位小数（个位差异就是 n_ubatch
//      调参的依据，收成整数等于把分辨率抹掉）。
// 另附 Prefill 的算式口径：分子必须扣掉 B5 增量 prefill 保住的 LCP 前缀，
// 否则复用红利会被当成速度（真机上会读出「Prefill 300 tok/s」而原生只灌了 1K）。

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:tongyi_lite/models/chat_message.dart';
import 'package:tongyi_lite/services/inference_service.dart';
import 'package:tongyi_lite/widgets/chat_bubble.dart';

Widget _host(InferenceStats? s) => MaterialApp(
      home: Scaffold(
        body: MessageActionsRow(
          content: '回答正文',
          timestamp: DateTime(2026, 12, 27, 10, 30),
          stats: s,
          isUser: false,
        ),
      ),
    );

/// 页脚整行文本（时间 + 读数；按钮是图标不出字）。
String _rowText(WidgetTester tester) => tester
    .widgetList<Text>(find.descendant(
        of: find.byType(MessageActionsRow), matching: find.byType(Text)))
    .map((t) => t.data ?? '')
    .join(' | ');

void main() {
  testWidgets('本地回复：Prefill/Decode 双速率一位小数，无「耗时」「首Tok」',
      (tester) async {
    await tester.pumpWidget(_host(const InferenceStats(
      firstTokenMs: 2400,
      totalMs: 9000,
      tokPerSec: 12.345,
      prefillTokPerSec: 312.345,
      visionMs: 1200,
      audioMs: 830,
      route: 'local',
    )));
    final rendered = _rowText(tester);
    expect(rendered, contains('Prefill 312.3 tok/s'),
        reason: 'Prefill 取代首Tok 的位置，单位 tok/s');
    expect(rendered, contains('Decode 12.3 tok/s'),
        reason: '原裸 tok/s 带上 Decode 标签，一行两个速率不能靠猜');
    expect(rendered, contains('视觉 1.2s'));
    expect(rendered, contains('听音 830ms'));
    expect(rendered, isNot(contains('耗时')), reason: '总耗时=各项之和，无信息量');
    expect(rendered, isNot(contains('首Tok')));
    expect(rendered, isNot(contains('2.4s')), reason: '首 token 延迟不再上屏');
    expect(rendered, isNot(contains('9.0s')), reason: '总耗时不再上屏');
  });

  testWidgets('无 Prefill（API 路线/旧数据）：整段省略，不留空占位',
      (tester) async {
    await tester.pumpWidget(_host(const InferenceStats(
      firstTokenMs: 0,
      totalMs: 3000,
      tokPerSec: 40,
      route: 'api',
    )));
    expect(_rowText(tester), contains('Decode 40.0 tok/s'));
    expect(_rowText(tester), isNot(contains('Prefill')));
    expect(_rowText(tester), isNot(contains('·  ·')),
        reason: '缺项不能留下光秃秃的分隔符');
  });

  group('InferenceService.prefillTokPerSec（Prefill 算式口径）', () {
    test('分子扣掉 LCP 保住的增量前缀', () {
      // prompt 3000 tok，上一轮前缀 2000 直接复用 → 真正灌进 KV 的是 1000 tok，
      // 花 2000ms ⇒ 500 tok/s（不是拿全量算出来的 1500 tok/s）。
      expect(
        InferenceService.prefillTokPerSec(
            {'n_prompt': 3000, 'lcp_prefix': 2000, 't_prompt_ms': 2000.0}),
        500.0,
      );
    });

    test('无复用（lcp=0）按全量；未测量（-1）退回全量', () {
      expect(
        InferenceService.prefillTokPerSec(
            {'n_prompt': 1000, 'lcp_prefix': 0, 't_prompt_ms': 1000.0}),
        1000.0,
      );
      expect(
        InferenceService.prefillTokPerSec(
            {'n_prompt': 1000, 'lcp_prefix': -1, 't_prompt_ms': 1000.0}),
        1000.0,
      );
    });

    test('缺 t_prompt_ms / n_prompt → 0，界面省略（不编数字）', () {
      expect(InferenceService.prefillTokPerSec({}), 0);
      expect(InferenceService.prefillTokPerSec({'n_prompt': 1000}), 0);
      expect(InferenceService.prefillTokPerSec({'t_prompt_ms': 500.0}), 0);
      expect(
        InferenceService.prefillTokPerSec(
            {'n_prompt': 1000, 'lcp_prefix': 1000, 't_prompt_ms': 500.0}),
        0,
        reason: '全量命中（无 token 真灌）不构成速率，报 0 而不是除零',
      );
    });
  });
}
