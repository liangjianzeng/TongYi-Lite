// API 模型名「跟随端点」回归（全离线：假 HttpClientAdapter，零真握手）。
//
// 钉的是 2026-12-06 K90 实锤案的防线：8090 端点从 qwen38-fp4 容器切到原生
// vLLM（served-model-name=qwen4-35b-nvfp4）后，App 里写死的旧模型名整轮 404。
// 现在两条自愈路径都必须工作：
//  1. 模型名留空 = 跟随端点（发请求前 GET /models 取当前提供的模型）；
//  2. 旧名 404 且端点自报 "Valid aliases: …" → 按端点宣告的别名重试一次。
import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:dio/dio.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:tongyi_lite/models/api_model.dart';
import 'package:tongyi_lite/services/openai_service.dart';

// ---------------------------------------------------------------------------
// 假适配器（与 acestep_gen_service_test.dart 同一套路线脚本模式）
// ---------------------------------------------------------------------------

class _Reply {
  const _Reply(this.status, this.body, {this.rawBytes});
  factory _Reply.ok(Object? body) => _Reply(200, body);
  factory _Reply.code(int c, Object? b) => _Reply(c, b);
  factory _Reply.sse(String payload) => _Reply(200, payload,
      rawBytes: utf8.encode(payload));

  final int status;
  final Object? body;
  final List<int>? rawBytes;
}

class _Call {
  _Call(this.method, this.path, this.data);
  final String method;
  final String path;
  final Object? data;
  Map<String, dynamic> get body => data is Map
      ? Map<String, dynamic>.from(data as Map)
      : <String, dynamic>{};
}

class _FakeAdapter implements HttpClientAdapter {
  _FakeAdapter(this._routes);

  final Map<String, List<_Reply>> _routes;
  final List<_Call> calls = [];
  final Map<String, int> _hits = {};

  @override
  Future<ResponseBody> fetch(RequestOptions o, Stream<Uint8List>? s,
      Future<dynamic>? cancelFuture) async {
    final key = '${o.method} ${o.uri.path}';
    final n = (_hits[key] ?? 0) + 1;
    _hits[key] = n;
    calls.add(_Call(o.method, o.uri.path, o.data));
    final script = _routes[key] ?? const <_Reply>[];
    if (script.isEmpty) {
      return ResponseBody.fromString('{}', 404);
    }
    final r = script[(n - 1).clamp(0, script.length - 1)];
    if (r.rawBytes != null) {
      return ResponseBody.fromBytes(r.rawBytes!, r.status, headers: {
        HttpHeaders.contentTypeHeader: ['text/event-stream']
      });
    }
    return ResponseBody.fromString(jsonEncode(r.body ?? const {}), r.status,
        headers: {
      HttpHeaders.contentTypeHeader: ['application/json']
    });
  }

  @override
  void close({bool force = false}) {}
}

OpenAiService _svc(_FakeAdapter fake) =>
    OpenAiService(dio: Dio()..httpClientAdapter = fake);

ApiModelConfig _cfg({required String model, String baseUrl = 'http://fake:8090/v1'}) =>
    ApiModelConfig(
      id: 'm1',
      name: '测试端点',
      baseUrl: baseUrl,
      apiKey: '',
      model: model,
    );

const _sseHello =
    'data: {"choices":[{"delta":{"content":"你好"}}]}\n\ndata: [DONE]\n\n';

// vLLM 真实 404 文案（K90 现场逐字）。
const _vllm404 =
    '服务端返回异常（HTTP 404）：Not Found | 响应体: The model `qwen38-fp4` does not exist. Valid aliases: qwen4-35b-nvfp4.';

void main() {
  group('别名解析与 /models URL 归一化', () {
    test('vLLM 现场文案 → 剥出干净别名（句号/反引号不进名字）', () {
      expect(OpenAiService.servedAliasesFromError(_vllm404),
          ['qwen4-35b-nvfp4']);
    });

    test('多别名按分隔符拆开', () {
      expect(
          OpenAiService.servedAliasesFromError(
              'The model `x` does not exist. Valid aliases: a, b; c.'),
          ['a', 'b', 'c']);
    });

    test('没有 Valid aliases 文案（鉴权/参数错）→ 空列表，不瞎重试', () {
      expect(OpenAiService.servedAliasesFromError('401 Unauthorized'), isEmpty);
      expect(
          OpenAiService.servedAliasesFromError(
              'This model\'s maximum context length is 8192 tokens'),
          isEmpty);
    });

    test('normalizeModelsUrl：/v1、尾斜杠、已带 chat/completions 都归一', () {
      expect(OpenAiService.normalizeModelsUrl('http://h:8090/v1'),
          'http://h:8090/v1/models');
      expect(OpenAiService.normalizeModelsUrl('http://h:8090/v1/'),
          'http://h:8090/v1/models');
      expect(
          OpenAiService.normalizeModelsUrl('http://h:8090/v1/chat/completions'),
          'http://h:8090/v1/models');
    });
  });

  group('旧模型名 404 → 按端点宣告的别名自动重试一次', () {
    test('chatCompletion：第一次 404(带 aliases)，第二次按新名发出并拿到流', () async {
      final fake = _FakeAdapter({
        'POST /v1/chat/completions': [
          _Reply.code(404, {
            'error': {
              'message':
                  'The model `qwen38-fp4` does not exist. Valid aliases: qwen4-35b-nvfp4.'
            }
          }),
          _Reply.sse(_sseHello),
        ],
      });
      final out = <String>[];
      await for (final t
          in _svc(fake).chatCompletion(config: _cfg(model: 'qwen38-fp4'), messages: const [])) {
        out.add(t);
      }
      expect(out.join(), '你好');
      final posts =
          fake.calls.where((c) => c.method == 'POST').toList();
      expect(posts.length, 2);
      expect(posts.first.body['model'], 'qwen38-fp4');
      expect(posts.last.body['model'], 'qwen4-35b-nvfp4',
          reason: '重试必须改用端点宣告的激活模型，而不是再撞一次旧名');
    });

    test('testConnection 同语义：404(带 aliases) → 别名重试后返回成功', () async {
      final fake = _FakeAdapter({
        'POST /v1/chat/completions': [
          _Reply.code(404, {
            'error': {
              'message':
                  'The model `qwen38-fp4` does not exist. Valid aliases: qwen4-35b-nvfp4.'
            }
          }),
          _Reply.ok({
            'choices': [
              {'message': {'role': 'assistant', 'content': ''}}
            ]
          }),
        ],
      });
      final err = await _svc(fake)
          .testConnection(_cfg(model: 'qwen38-fp4'));
      expect(err, isNull);
      final posts = fake.calls.where((c) => c.method == 'POST').toList();
      expect(posts.last.body['model'], 'qwen4-35b-nvfp4');
    });
  });

  group('模型名留空 = 跟随端点', () {
    test('发请求前 GET /models，用端点提供的模型发聊天请求', () async {
      final fake = _FakeAdapter({
        'GET /v1/models': [
          _Reply.ok({
            'data': [
              {'id': 'qwen4-35b-nvfp4'}
            ]
          })
        ],
        'POST /v1/chat/completions': [_Reply.sse(_sseHello)],
      });
      final out = <String>[];
      await for (final t
          in _svc(fake).chatCompletion(config: _cfg(model: ''), messages: const [])) {
        out.add(t);
      }
      expect(out.join(), '你好');
      expect(fake.calls.any((c) => c.method == 'GET' && c.path == '/v1/models'),
          isTrue,
          reason: '留空必须真的去问端点，而不是把空名字发出去');
      final post = fake.calls.lastWhere((c) => c.method == 'POST');
      expect(post.body['model'], 'qwen4-35b-nvfp4');
    });

    test('端点没报任何模型 → 可读报错，不发空名字请求', () async {
      final fake = _FakeAdapter({
        'GET /v1/models': [_Reply.ok({'data': <Map<String, dynamic>>[]})],
      });
      Object? caught;
      try {
        await _svc(fake)
            .chatCompletion(config: _cfg(model: '  '), messages: const [])
            .toList();
      } catch (e) {
        caught = e;
      }
      expect(caught, isA<OpenAiHttpException>());
      expect((caught as OpenAiHttpException).message, contains('跟随端点'));
      expect(fake.calls.where((c) => c.method == 'POST'), isEmpty,
          reason: '解析失败就不该把空模型名打给端点');
    });

    test('testConnection 留空也走 /models 解析', () async {
      final fake = _FakeAdapter({
        'GET /v1/models': [
          _Reply.ok({
            'data': [
              {'id': 'qwen4-35b-nvfp4'}
            ]
          })
        ],
        'POST /v1/chat/completions': [
          _Reply.ok({
            'choices': [
              {'message': {'role': 'assistant', 'content': ''}}
            ]
          })
        ],
      });
      expect(await _svc(fake).testConnection(_cfg(model: '')), isNull);
      expect(
          fake.calls
              .lastWhere((c) => c.method == 'POST')
              .body['model'],
          'qwen4-35b-nvfp4');
    });
  });

  group('显式模型名不受影响（回归）', () {
    test('名字在端点上有效 → 一次发出，不查 /models', () async {
      final fake = _FakeAdapter({
        'POST /v1/chat/completions': [_Reply.sse(_sseHello)],
      });
      final out = <String>[];
      await for (final t
          in _svc(fake).chatCompletion(
              config: _cfg(model: 'gpt-4o'), messages: const [])) {
        out.add(t);
      }
      expect(out.join(), '你好');
      expect(fake.calls.where((c) => c.method == 'GET'), isEmpty);
      expect(fake.calls.single.body['model'], 'gpt-4o');
    });
  });
}