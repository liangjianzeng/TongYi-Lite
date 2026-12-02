// API 智能体回合的计时口径（2026-12-01）。
//
// 病灶不是"少一个数"而是**误导**：API 路线过去不写 InferenceStats，于是切到
// 自建 API、几秒出字之后，状态栏 `LLM 24m51s · 首 token 平均 2m12s` 全是切云
// 之前本地小模型的累计 —— 真机上把人带去查一个根本没发生的卡顿。
// 这里钉的是补上的那段推导：从事件链里取出**纯 LLM 往返**时间。

import 'package:flutter_test/flutter_test.dart';
import 'package:tongyi_lite/agent/session/event.dart';
import 'package:tongyi_lite/providers/chat_provider.dart';

SessionEvent _ev(String type, int timeMs, {Map<String, dynamic>? data}) =>
    SessionEvent(
        type: type, seq: 1, timeMs: timeMs, data: data ?? const {});

void main() {
  group('apiLlmMsFromEvents', () {
    test('只算 LLM 往返：工具执行（在 attempt 之后）不计入', () {
      // step/start(0) → attempt(3000 模型出完字) → tool/call(3001)
      // → tool/result(60000 生图跑了 57 秒) → step/end(60001)
      expect(
        apiLlmMsFromEvents([
          _ev(kEventStepStart, 0),
          _ev(kEventAssistantAttempt, 3000),
          _ev(kEventToolCall, 3001),
          _ev(kEventToolResult, 60000),
          _ev(kEventStepEnd, 60001),
        ]),
        3000,
        reason: '把 57 秒生图算进"LLM 耗时"就是当初那行读数说谎的方式',
      );
    });

    test('多步累加（工具调完再问模型的下一步也计入）', () {
      expect(
        apiLlmMsFromEvents([
          _ev(kEventStepStart, 0),
          _ev(kEventAssistantAttempt, 2000), // 第一步：决定调工具
          _ev(kEventToolCall, 2001),
          _ev(kEventToolResult, 70000),
          _ev(kEventStepEnd, 70001),
          _ev(kEventStepStart, 70002),
          _ev(kEventAssistantAttempt, 75000), // 第二步：拿结果写答复
          _ev(kEventAssistantMessage, 75001),
          _ev(kEventStepEnd, 75002),
        ]),
        2000 + 4998,
      );
    });

    test('同一步重试只记一次，不重复计入', () {
      expect(
        apiLlmMsFromEvents([
          _ev(kEventStepStart, 0),
          _ev(kEventAssistantAttempt, 1000), // 第一次尝试
          _ev(kEventLlmRetry, 1001),
          _ev(kEventAssistantAttempt, 4000), // 重试成功
          _ev(kEventAssistantMessage, 4001),
          _ev(kEventStepEnd, 4002),
        ]),
        4000,
        reason: '记成 1000+4000 会把一步的耗时虚报成 5 秒',
      );
    });

    test('未闭合的 step（崩在中途）不计', () {
      expect(
        apiLlmMsFromEvents([
          _ev(kEventStepStart, 0),
          _ev(kEventStepStart, 100), // 进程崩了，attempt 永不到来
        ]),
        0,
      );
    });

    test('时钟倒挂（timeMs 异常）不产生负数', () {
      expect(
        apiLlmMsFromEvents([
          _ev(kEventStepStart, 5000),
          _ev(kEventAssistantAttempt, 1000),
        ]),
        0,
      );
    });

    test('空事件链 = 0', () {
      expect(apiLlmMsFromEvents([]), 0);
    });
  });

  group('apiCompletionTokensFromEvents', () {
    test('取最后一条 assistant 事件的 usage', () {
      expect(
        apiCompletionTokensFromEvents([
          _ev(kEventAssistantMessage, 1, data: {
            'usage': {'completion_tokens': 10}
          }),
          _ev(kEventAssistantMessage, 2, data: {
            'usage': {'completion_tokens': 250}
          }),
        ]),
        250,
        reason: '回合真实产出的 token 是最后那次，不是第一步的工具调用',
      );
    });

    test('服务端没回 usage → 0（界面据此省略 tok/s，不拿 0 冒充"很慢"）', () {
      expect(
        apiCompletionTokensFromEvents([
          _ev(kEventAssistantMessage, 1),
          _ev(kEventAssistantMessage, 2, data: {
            'usage': {'prompt_tokens': 900} // 只有 prompt，没有 completion
          }),
        ]),
        0,
      );
    });
  });
}
