// ACE-Step 音乐后端适配器单测（**全离线**：假 HttpClientAdapter，零真握手）。
//
// 为什么值得单独钉：图/视频走 ComfyUI、音乐走 X-Theater 的 ACE-Step 常驻服务，
// 是用户定的架构（2026-12-01）。这个文件钉的就是"架构没走偏"：
//  - 语义参数→`POST /music` 的字段折算（mood/caption/seconds/instrumental/lyrics/bpm/seed）；
//  - **seconds 必须夹进 15..600**：越界服务端回 422，而 422 对用户是天书；
//  - 歌词空 = instrumental，非空 = 带 lyrics（这是它跟 ComfyUI 最大的语义差）；
//  - 只有 ACE-Step 物种能吃音乐，反向（拿它出图/出视频）必须**明确报错而不是硬试**；
//  - 取消要真取消（同步长请求，掐不掉就等于让用户白等一分钟）；
//  - **客户端只有消费权**：对 ACE-Step 的写操作只许 `POST /music` 一发，/unload、
//    自造暖机请求都不许出现 —— 显存与预热是服务端策略（面板上的预热/释放显存按钮
//    已于 2026-12-01 撤除，契约测试钉在"契约：客户端对服务端的写操作只有 POST /music"）；
//  - 分派层：acestep 后端永远不该被选中去出图片/视频。
import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:dio/dio.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:tongyi_lite/models/media_backend.dart'
    show stripImpossibleCapabilities;
import 'package:tongyi_lite/services/acestep_gen_service.dart';
import 'package:tongyi_lite/services/media_dispatcher.dart';

// ---------------------------------------------------------------------------
// 假适配器
// ---------------------------------------------------------------------------

class _Reply {
  const _Reply(this.status, this.body, {this.rawBytes, this.hang = false, this.connError = false});
  factory _Reply.ok(Object? body) => _Reply(200, body);
  factory _Reply.code(int c, Object? b) => _Reply(c, b);
  factory _Reply.conn() => const _Reply(0, null, connError: true);
  factory _Reply.hangReply() => const _Reply(200, null, hang: true);
  factory _Reply.bytes(List<int> b) => _Reply(200, null, rawBytes: b);

  final int status;
  final Object? body;
  final List<int>? rawBytes;
  final bool hang;
  final bool connError;
}

class _Call {
  _Call(this.method, this.path, this.data, this.headers);
  final String method;
  final String path;
  final Object? data;
  final Map<String, dynamic> headers;
  Map<String, dynamic> get body => data is Map
      ? Map<String, dynamic>.from(data as Map)
      : (data is String
          ? Map<String, dynamic>.from(jsonDecode(data as String) as Map)
          : <String, dynamic>{});
}

class _FakeAdapter implements HttpClientAdapter {
  _FakeAdapter(Map<String, List<_Reply>> routes, {_Reply? fallback})
      : _routes = {for (final e in routes.entries) e.key: List<_Reply>.from(e.value)},
        _fallback = fallback ?? _Reply.ok(const <String, dynamic>{});

  final Map<String, List<_Reply>> _routes;
  final _Reply _fallback;
  final List<_Call> calls = [];
  final Map<String, int> _hits = {};

  _Call last(String method, String path) => calls.lastWhere(
        (c) => c.method == method && c.path == path,
        orElse: () => throw StateError('没有发出 $method $path；已发：'
            '${calls.map((c) => '${c.method} ${c.path}').join(' | ')}'),
      );
  bool saw(String method, String path) =>
      calls.any((c) => c.method == method && c.path == path);

  @override
  Future<ResponseBody> fetch(RequestOptions o, Stream<Uint8List>? s,
      Future<dynamic>? cancelFuture) async {
    final key = '${o.method} ${o.uri.path}';
    final n = (_hits[key] ?? 0) + 1;
    _hits[key] = n;
    calls.add(_Call(o.method, o.uri.path, o.data, Map<String, dynamic>.of(o.headers)));
    final script = _routes[key] ?? const <_Reply>[];
    final r = script.isEmpty ? _fallback : script[(n - 1).clamp(0, script.length - 1)];
    if (r.connError) {
      throw DioException(type: DioExceptionType.connectionError, requestOptions: o);
    }
    if (r.hang) {
      final c = Completer<ResponseBody>();
      cancelFuture?.then((_) {
        if (!c.isCompleted) {
          c.completeError(DioException(type: DioExceptionType.cancel, requestOptions: o));
        }
      });
      return c.future;
    }
    if (r.rawBytes != null) {
      return ResponseBody.fromBytes(r.rawBytes!, r.status,
          headers: {HttpHeaders.contentTypeHeader: ['application/octet-stream']});
    }
    return ResponseBody.fromString(jsonEncode(r.body ?? const {}), r.status,
        headers: {HttpHeaders.contentTypeHeader: ['application/json']});
  }

  @override
  void close({bool force = false}) {}
}

// ---------------------------------------------------------------------------
// 夹具
// ---------------------------------------------------------------------------

MediaBackend aceBackend({
  String baseUrl = 'http://10.0.0.9:8190',
  bool enabled = true,
  MediaBackendKind kind = MediaBackendKind.acestep,
  Map<String, dynamic> defaults = const {},
  List<MediaCapability> capabilities = const [MediaCapability.music],
}) =>
    MediaBackend(
      id: 'ace1',
      name: 'ACE-Step',
      kind: kind,
      baseUrl: baseUrl,
      enabled: enabled,
      capabilities: capabilities,
      defaults: defaults,
    );

MediaWorkflow aceWorkflow({String backendId = 'ace1', Map<String, dynamic> presets = const {}}) =>
    MediaWorkflow(
      id: 'wf_ace_music',
      name: 'ACE-Step 配乐',
      backendId: backendId,
      kind: MediaKind.music,
      isDefault: true,
      presets: presets,
    );

/// 服务端 /music 的真实应答形状（字段抄自 geekpro 实测响应，一个没编）。
Map<String, dynamic> musicResp({int seconds = 30, int? seed = 7}) => {
      'id': '1a22f8e8489-a28ede8c',
      'seconds': seconds,
      'file': r'E:\Work\X-Theater\runtime\acestep\out\1a22f8e8489-a28ede8c.wav',
      'url': '/music/1a22f8e8489-a28ede8c/file',
      'bytes': 7680088,
      'gen_seconds': 24.69,
      'model_seconds': 24.69,
      'warmup_seconds': 0.0,
      'seed': seed,
      'vram_peak_mb': 6857.1,
      'mood': 'x',
      'task_type': 'text2music',
      'cover_strength': 0.2,
    };

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  late Directory tmp;

  setUp(() async {
    tmp = await Directory.systemTemp.createTemp('acestep_test');
    AceStepGenService.docsDirOverride = () async => tmp;
  });
  tearDown(() async {
    AceStepGenService.docsDirOverride = null;
    if (await tmp.exists()) await tmp.delete(recursive: true);
  });

  AceStepGenService svc(Map<String, List<_Reply>> routes, {_Reply? fallback}) =>
      AceStepGenService(
        dio: Dio()..httpClientAdapter = _FakeAdapter(routes, fallback: fallback),
      );

  group('参数折算', () {
    test('语义参数 → /music 字段（mood 与 caption 同句、无 lyrics = instrumental）', () async {
      final a = _FakeAdapter({
        'POST /music': [_Reply.ok(musicResp(seconds: 30))],
        'GET /music/1a22f8e8489-a28ede8c/file': [_Reply.bytes(List.filled(64, 9))],
      });
      final s = AceStepGenService(dio: Dio()..httpClientAdapter = a);
      final r = await s.generate(
        backend: aceBackend(),
        workflow: aceWorkflow(),
        kind: MediaKind.music,
        args: const MediaGenArgs(prompt: '温暖治愈的深夜学习', seed: 7, durationSec: 30),
      );
      final body = a.last('POST', '/music').body;
      expect(body['mood'], '温暖治愈的深夜学习');
      expect(body['caption'], '温暖治愈的深夜学习',
          reason: '服务端 caption 缺省会回落 mood，但显式给更稳（跨版本不赌默认值）');
      expect(body['seconds'], 30);
      expect(body['instrumental'], true);
      expect(body.containsKey('lyrics'), isFalse);
      expect(body['seed'], 7);
      expect(r.paths.single, contains('acestep_'));
      expect(r.paths.single, endsWith('.wav'));
      expect(r.durationSec, 30);
      expect(r.seed, 7);
      expect(r.model, 'ACE-Step 1.5');
      // 服务端的三段计时必须进 meta —— "慢在哪一步"全靠它，别只报一个总时长。
      expect((r.meta['serverTiming'] as Map)['warmup_seconds'], 0.0);
      expect(r.meta['vramPeakMb'], 6857.1);
    });

    test('歌词非空 → 带 lyrics 且不再 instrumental', () async {
      final a = _FakeAdapter({
        'POST /music': [_Reply.ok(musicResp())],
        'GET /music/1a22f8e8489-a28ede8c/file': [_Reply.bytes(List.filled(16, 1))],
      });
      final s = AceStepGenService(dio: Dio()..httpClientAdapter = a);
      await s.generate(
        backend: aceBackend(),
        workflow: aceWorkflow(),
        kind: MediaKind.music,
        args: const MediaGenArgs(
            prompt: '离别情歌', lyrics: '[Verse]\n窗外下雨了', durationSec: 45),
      );
      final body = a.last('POST', '/music').body;
      expect(body['lyrics'], contains('[Verse]'));
      expect(body['instrumental'], false);
      expect(body['seconds'], 45);
    });

    test('seconds 越界必须**夹取**而不是甩给用户（服务端只认 15..600）', () async {
      final a = _FakeAdapter({
        'POST /music': [_Reply.ok(musicResp()), _Reply.ok(musicResp())],
        'GET /music/1a22f8e8489-a28ede8c/file': [_Reply.bytes([1, 2, 3]), _Reply.bytes([4, 5, 6])],
      });
      final s = AceStepGenService(dio: Dio()..httpClientAdapter = a);
      await s.generate(
        backend: aceBackend(),
        workflow: aceWorkflow(),
        kind: MediaKind.music,
        args: const MediaGenArgs(prompt: 'x', durationSec: 900),
      );
      await s.generate(
        backend: aceBackend(),
        workflow: aceWorkflow(),
        kind: MediaKind.music,
        args: const MediaGenArgs(prompt: 'x', durationSec: 5),
      );
      expect(a.calls.where((c) => c.path == '/music').length, 2);
      expect(a.last('POST', '/music').body['seconds'], 15, reason: '5 → 夹到下限');
      expect(a.calls.first.body['seconds'], 600, reason: '900 → 夹到上限');
    });

    test('tags/bpm 来自后端 defaults；bpm 越界只忽略不炸', () async {
      final a = _FakeAdapter({
        'POST /music': [_Reply.ok(musicResp()), _Reply.ok(musicResp())],
        'GET /music/1a22f8e8489-a28ede8c/file': [_Reply.bytes([1]), _Reply.bytes([2])],
      });
      final s = AceStepGenService(dio: Dio()..httpClientAdapter = a);
      await s.generate(
        backend: aceBackend(defaults: const {'tags': 'lo-fi, rhodes', 'bpm': 80}),
        workflow: aceWorkflow(),
        kind: MediaKind.music,
        args: const MediaGenArgs(prompt: 'x'),
      );
      final ok = a.calls.where((c) => c.path == '/music').first.body;
      expect(ok['tags'], 'lo-fi, rhodes');
      expect(ok['bpm'], 80);

      await s.generate(
        backend: aceBackend(defaults: const {'bpm': 9999}),
        workflow: aceWorkflow(),
        kind: MediaKind.music,
        args: const MediaGenArgs(prompt: 'x'),
      );
      expect(a.last('POST', '/music').body.containsKey('bpm'), isFalse,
          reason: 'bpm 越界应当丢掉并留痕，而不是把 422 甩回来');
    });

    test('该后端没有的通道必须**显式告警**，不许静默假装生效', () async {
      final s = svc({
        'POST /music': [_Reply.ok(musicResp())],
        'GET /music/1a22f8e8489-a28ede8c/file': [_Reply.bytes([1, 2])],
      });
      final r = await s.generate(
        backend: aceBackend(),
        workflow: aceWorkflow(),
        kind: MediaKind.music,
        args: const MediaGenArgs(
            prompt: 'x', negative: '刺耳', width: 512, height: 512, fps: 8, count: 3),
      );
      expect(r.warnings.any((w) => w.contains('negative')), isTrue);
      expect(r.warnings.any((w) => w.contains('count')), isTrue);
      expect(r.warnings.any((w) => w.contains('尺寸')), isTrue);
    });
  });

  group('配置闸与物种闸（一条请求都不发）', () {
    Future<MediaGenException> expectThrows(AceStepGenService s,
        {required MediaBackend backend, required MediaKind kind, String prompt = 'x'}) async {
      try {
        await s.generate(
          backend: backend,
          workflow: aceWorkflow(backendId: backend.id),
          kind: kind,
          args: MediaGenArgs(prompt: prompt),
        );
        fail('应当抛 MediaGenException');
      } on MediaGenException catch (e) {
        return e;
      }
    }

    test('未填地址 → notConfigured 且带下一步动作', () async {
      final a = _FakeAdapter({});
      final e = await expectThrows(AceStepGenService(dio: Dio()..httpClientAdapter = a),
          backend: aceBackend(baseUrl: ''), kind: MediaKind.music);
      expect(e.kind, MediaGenErrorKind.notConfigured);
      expect(e.message, contains('8190'));
      expect(a.calls, isEmpty, reason: '配置闸必须零请求');
    });

    test('未启用 → notConfigured', () async {
      final e = await expectThrows(svc({}),
          backend: aceBackend(enabled: false), kind: MediaKind.music);
      expect(e.kind, MediaGenErrorKind.notConfigured);
    });

    test('拿 ACE-Step 出图片 → workflow 错并指路 ComfyUI', () async {
      final e = await expectThrows(svc({}),
          backend: aceBackend(), kind: MediaKind.image);
      expect(e.kind, MediaGenErrorKind.workflow);
      expect(e.message, contains('ComfyUI'));
    });

    test('物种不对（把 comfyui 后端丢给 ACE-Step 适配器）→ 明确报错', () async {
      final e = await expectThrows(svc({}),
          backend: aceBackend(kind: MediaBackendKind.comfyui), kind: MediaKind.music);
      expect(e.kind, MediaGenErrorKind.notConfigured);
      expect(e.message, contains('类型'));
    });

    test('配方挂在别的后端下 → workflow 错', () async {
      final s = svc({});
      try {
        await s.generate(
          backend: aceBackend(),
          workflow: aceWorkflow(backendId: '别的后端'),
          kind: MediaKind.music,
          args: const MediaGenArgs(prompt: 'x'),
        );
        fail('应抛');
      } on MediaGenException catch (e) {
        expect(e.kind, MediaGenErrorKind.workflow);
      }
    });

    test('mood 空 → workflow 错并给出 /乐 示例', () async {
      final e = await expectThrows(svc({}),
          backend: aceBackend(), kind: MediaKind.music, prompt: '   ');
      expect(e.kind, MediaGenErrorKind.workflow);
      expect(e.message, contains('/乐'));
    });
  });

  group('服务应答', () {
    test('422 → 把服务端原话带回并教怎么改', () async {
      final s = svc({
        'POST /music': [_Reply.code(422, {
          'detail': [
            {
              'type': 'greater_than_equal',
              'loc': ['body', 'seconds'],
              'msg': 'Input should be greater than or equal to 15',
              'input': 10,
              'ctx': {'ge': 15}
            }
          ]
        })]
      });
      try {
        await s.generate(
          backend: aceBackend(),
          workflow: aceWorkflow(),
          kind: MediaKind.music,
          args: const MediaGenArgs(prompt: 'x'),
        );
        fail('应抛');
      } on MediaGenException catch (e) {
        expect(e.kind, MediaGenErrorKind.workflow);
        expect(e.message, contains('greater_than_equal'),
            reason: 'FastAPI 的校验原话必须原样带回，用户才知道改哪儿');
        expect(e.message, contains('15~600'));
      }
    });

    test('401 → unauthorized 并指路 API Key', () async {
      final s = svc({'POST /music': [_Reply.code(401, 'need key')]});
      try {
        await s.generate(
          backend: aceBackend(),
          workflow: aceWorkflow(),
          kind: MediaKind.music,
          args: const MediaGenArgs(prompt: 'x'),
        );
        fail('应抛');
      } on MediaGenException catch (e) {
        expect(e.kind, MediaGenErrorKind.unauthorized);
        expect(e.message, contains('API Key'));
      }
    });

    test('500 → server 且提示可能是显存', () async {
      final s = svc({'POST /music': [_Reply.code(500, 'CUDA out of memory')]});
      try {
        await s.generate(
          backend: aceBackend(),
          workflow: aceWorkflow(),
          kind: MediaKind.music,
          args: const MediaGenArgs(prompt: 'x'),
        );
        fail('应抛');
      } on MediaGenException catch (e) {
        expect(e.kind, MediaGenErrorKind.server);
        expect(e.message, contains('显存'));
        expect(e.message, isNot(contains('点「释放显存」')),
            reason: '客户端没有这个按钮，提示不许教用户点不存在的东西');
      }
    });

    test('响应缺 id/url → decode 并列出顶层键', () async {
      final s = svc({
        'POST /music': [_Reply.ok({'seconds': 30, 'gen_seconds': 1})],
      });
      try {
        await s.generate(
          backend: aceBackend(),
          workflow: aceWorkflow(),
          kind: MediaKind.music,
          args: const MediaGenArgs(prompt: 'x'),
        );
        fail('应抛');
      } on MediaGenException catch (e) {
        expect(e.kind, MediaGenErrorKind.decode);
        expect(e.message, contains('seconds'));
      }
    });

    test('产物 0 字节 → decode（空文件会让卡片显示"已生成"却放不出声）', () async {
      final s = svc({
        'POST /music': [_Reply.ok(musicResp())],
        'GET /music/1a22f8e8489-a28ede8c/file': [_Reply.bytes(const [])],
      });
      try {
        await s.generate(
          backend: aceBackend(),
          workflow: aceWorkflow(),
          kind: MediaKind.music,
          args: const MediaGenArgs(prompt: 'x'),
        );
        fail('应抛');
      } on MediaGenException catch (e) {
        expect(e.kind, MediaGenErrorKind.decode);
      }
    });

    test('不可达 → unreachable 且文案含服务位置', () async {
      final s = svc({'POST /music': [_Reply.conn()]});
      try {
        await s.generate(
          backend: aceBackend(),
          workflow: aceWorkflow(),
          kind: MediaKind.music,
          args: const MediaGenArgs(prompt: 'x'),
        );
        fail('应抛');
      } on MediaGenException catch (e) {
        expect(e.kind, MediaGenErrorKind.unreachable);
        expect(e.isTransient, isTrue);
        expect(e.message, contains('8190'));
      }
    });
  });

  group('取消与显存', () {
    test('取消在飞请求 → cancelled，且不误报成"失败"', () async {
      final a = _FakeAdapter({
        'POST /music': [_Reply.hangReply()],
      });
      final s = AceStepGenService(dio: Dio()..httpClientAdapter = a);
      final f = s.generate(
        backend: aceBackend(),
        workflow: aceWorkflow(),
        kind: MediaKind.music,
        args: const MediaGenArgs(prompt: 'x', durationSec: 60),
      );
      await Future<void>.delayed(const Duration(milliseconds: 60));
      expect(s.hasActive, isTrue);
      s.cancelActive();
      try {
        await f;
        fail('应抛 cancelled');
      } on MediaGenException catch (e) {
        expect(e.kind, MediaGenErrorKind.cancelled);
      }
      expect(s.hasActive, isFalse);
    });

    test('生成后**绝不**自动调 /unload（会自毁预热成果）', () async {
      final a = _FakeAdapter({
        'POST /music': [_Reply.ok(musicResp())],
        'GET /music/1a22f8e8489-a28ede8c/file': [_Reply.bytes([1, 2, 3])],
      });
      final s = AceStepGenService(dio: Dio()..httpClientAdapter = a);
      await s.generate(
        backend: aceBackend(),
        workflow: aceWorkflow(),
        kind: MediaKind.music,
        args: const MediaGenArgs(prompt: 'x'),
      );
      expect(a.saw('POST', '/unload'), isFalse);
    });

    test('契约：客户端对服务端的写操作只有 POST /music', () async {
      // 2026-12-01 定：app 对媒体服务只有**消费权**。面板上曾有「预热」「释放显存」两个
      // 按钮，现已整条撤除 —— 释放显存是**跨用户**的破坏性动作（这台 16G 单卡可能正被
      // 别人出片），预热本来就是服务端自己的事（它自己回 warmup_seconds）。
      // 所以这里不是测"某个按钮没按"，而是钉死**任何入口**都写不出第二个端点。
      final a = _FakeAdapter({
        'POST /music': [_Reply.ok(musicResp())],
        'GET /music/1a22f8e8489-a28ede8c/file': [_Reply.bytes([1, 2, 3])],
        'GET /health': [_Reply.ok({
              'service': 'w-m-acestep',
              'version': '1.0.0',
              'handler_ready': true,
              'vram': {
                'gpu': 'RTX 5060 Ti',
                'vram_total_mb': 16310.0,
                'vram_allocated_mb': 4432.0
              }
            })],
      });
      // baseUrl 必须给：否则任何"相对路径的偷偷一发"会在 Dio 里同步抛异常、根本到不了
      // 适配器，于是本测试永远绿 —— 这是我自己踩过的假绿（变异注入 /unload 都没变红）。
      final s = AceStepGenService(
          dio: Dio(BaseOptions(baseUrl: 'http://127.0.0.1:8190'))
            ..httpClientAdapter = a);
      final b = aceBackend();
      await s.generate(
          backend: b,
          workflow: aceWorkflow(),
          kind: MediaKind.music,
          args: const MediaGenArgs(prompt: 'x'));
      await s.checkHealth(b);
      await s.probe(b);
      s.cancelActive(); // 取消也不许写服务端：半成品留在服务侧，用户重试更快
      final writes = a.calls
          .where((c) => c.method != 'GET' && c.method != 'HEAD')
          .map((c) => c.path)
          .toSet();
      expect(writes, <String>{'/music'},
          reason: '除了出片这一发，客户端一个字都不该写给 ACE-Step；已发：'
              '${a.calls.map((c) => c.method + ' ' + c.path).join(' | ')}');
    });

    test('契约（源码级）：acestep 适配器对服务端的写操作只允许 POST /music', () {
      // 光有运行时白名单不够：偷偷一发可以在真正发出去之前就炸（相对路径 + 无 baseUrl
      // 时 Dio 直接抛），适配器什么都记不到 —— 我拿变异注入 /unload 试过一次，测试照样
      // 绿。所以再钉一层源码级禁令：本文件对服务端的写操作**只能**是 POST /music。
      // 将来若真要引入 job 级取消，必须连同这条测试一起改写，逼人来讨论一次。
      final src = File('lib/services/acestep_gen_service.dart').readAsStringSync();
      final code = src
          .split('\n')
          .where((l) => !l.trimLeft().startsWith('//'))
          .join('\n');
      // 必须 dotAll：本仓的写法是 `.post<dynamic>(\n  '$base/music', …)`，目标参数在
      // **下一行** —— 用单行正则会得到空集合，然后"没有违规"被误当成通过。
      final posts = RegExp(r"\.post\s*(?:<[^>]*>)?\s*\(\s*([^,)\n]+)", dotAll: true)
          .allMatches(code)
          .map((m) => m.group(1)!.trim())
          .toList();
      expect(posts, isNotEmpty, reason: '适配器早晚会写服务端，一条都没有说明正则失效了');
      for (final target in posts) {
        expect(target, contains('/music'),
            reason: '客户端对媒体服务只有消费权：出现 $target 就是有人在客户端里加了资源控制。'
                '预热/释放显存属服务端策略，2026-12-01 已从面板撤除，不要再加回来。');
      }
    });
  });

  group('能力按物种裁剪', () {
    test('ACE-Step 勾了图片/视频 → 载入即被裁掉（不可能成立，留着就是给模型挖坑）', () {
      final b = MediaBackend.fromJson({
        'id': 'ace1',
        'name': 'ACE-Step',
        'kind': 'acestep',
        'baseUrl': 'http://10.0.0.9:8190',
        'capabilities': ['image', 'music', 'video'],
      });
      expect(b.capabilities, [MediaCapability.music]);
      expect(stripImpossibleCapabilities(MediaBackendKind.acestep,
              const [MediaCapability.image, MediaCapability.music, MediaCapability.video]),
          [MediaCapability.image, MediaCapability.video]);
    });

    test('ComfyUI 三种都允许（白名单不许误伤主接入）', () {
      final b = MediaBackend.fromJson({
        'id': 'c1',
        'name': 'Comfy',
        'kind': 'comfyui',
        'baseUrl': 'http://10.0.0.9:8188',
        'capabilities': ['image', 'music', 'video'],
      });
      expect(b.capabilities.length, 3);
    });
  });

  group('健康与能力', () {
    test('/health 未上卡 → 说清首条会慢，但不指挥用户去管显存', () async {
      final s = svc({
        'GET /health': [_Reply.ok({
          'service': 'w-m-acestep',
          'version': '1.0.0',
          'handler_ready': false,
          'gen_count': 0,
          'init_error': null,
          'vram': {'gpu': 'NVIDIA GeForce RTX 5060 Ti', 'vram_total_mb': 16310.6, 'vram_allocated_mb': 0.0}
        })]
      });
      final h = await s.checkHealth(aceBackend());
      expect(h.healthy, isTrue);
      expect(h.deviceName, contains('5060 Ti'));
      expect(h.message, contains('预热'));
      // 提示只许"讲清代价"，不许指挥用户去动服务端资源 —— 客户端已无预热/释放显存控件。
      expect(h.message, isNot(contains('点「预热」')));
      expect(h.message, isNot(contains('释放显存')));
    });

    test('/health 连不上 → 不抛，给服务器侧下一步', () async {
      final s = svc({'GET /health': [_Reply.conn()]});
      final h = await s.checkHealth(aceBackend());
      expect(h.reachable, isFalse);
      expect(h.message, contains('8190'));
    });

    test('probe 只报音乐能力（不许"看起来是 AI 服务"就扩成图/视频）', () async {
      final s = svc({
        'GET /health': [_Reply.ok({'version': '1.0.0', 'handler_ready': true, 'vram': {}})]
      });
      final p = await s.probe(aceBackend());
      expect(p.ok, isTrue);
      expect(p.capabilities, [MediaCapability.music]);
    });
  });

  group('分派层：架构没走偏（真机翻车现场复刻）', () {
    // 真机 logcat：backend=comfyui_default workflow=wf_fake_music —— 音乐被劫持回
    // ComfyUI。成立条件有三个，缺一不可，测试必须**同时**给足：
    //   ① 僵尸后端也勾了 music 能力（否则不进候选池，测不到东西 = 假绿）；
    //   ② 僵尸配方带节点图（比新配方"更像能提交"，压过 submittable 优先）；
    //   ③ 僵尸配方排在列表前面（否则先到先得本来就会选中新的，也测不到）。
    final zombieBackend = const MediaBackend(
      id: 'comfyui_default',
      name: 'ComfyUI（geekpro 5060Ti）',
      kind: MediaBackendKind.comfyui,
      baseUrl: 'http://127.0.0.1:8188',
      capabilities: [MediaCapability.image, MediaCapability.music, MediaCapability.video],
    );
    final aceBackendOk = const MediaBackend(
      id: 'acestep_xtheater',
      name: 'ACE-Step（X-Theater 常驻）',
      kind: MediaBackendKind.acestep,
      baseUrl: 'http://127.0.0.1:8190',
      capabilities: [MediaCapability.music],
    );
    final zombieWf = const MediaWorkflow(
      id: 'wf_fake_music',
      name: '配乐（旧·假后端留下的僵尸）',
      backendId: 'comfyui_default',
      kind: MediaKind.music,
      isDefault: true,
      workflowJson: {
        '1': {'class_type': 'EmptyLatentAudio', 'inputs': {'seconds': 30}},
      },
    );
    const aceWf = MediaWorkflow(
      id: 'wf_acestep_music',
      name: 'ACE-Step 配乐',
      backendId: 'acestep_xtheater',
      kind: MediaKind.music,
      isDefault: true,
    );

    test('僵尸 ComfyUI 音乐配方（有能力+有图+排在前）不能劫持音乐', () async {
      final snap = MediaSettingsSnapshot(
        backends: [zombieBackend, aceBackendOk],
        workflows: [zombieWf, aceWf],
      );
      final d = MediaDispatcher()..settingsLoader = () async => snap;
      final r = await d.resolve(kind: MediaKind.music);
      expect(r.ok, isTrue);
      expect(r.backend?.kind, MediaBackendKind.acestep,
          reason: '音乐归 ACE-Step 是用户定的架构，僵尸配方不得翻案');
      expect(r.workflow?.id, 'wf_acestep_music');
    });

    test('反过来：ACE-Step 的配方也劫持不走图片（物种闸双向生效）', () async {
      final snap = MediaSettingsSnapshot(
        backends: [
          aceBackendOk, // ACE-Step 排在最前，先到先得本该赢
          zombieBackend,
        ],
        workflows: [
          const MediaWorkflow(
            id: 'wf_ace_img',
            name: 'ACE-Step 出图（不可能成立）',
            backendId: 'acestep_xtheater',
            kind: MediaKind.image,
            isDefault: true,
            workflowJson: {
              '1': {'class_type': 'EmptyLatentImage', 'inputs': {'width': 512}},
            },
          ),
          const MediaWorkflow(
            id: 'wf_real_img',
            name: 'MiniMax 出图',
            backendId: 'comfyui_default',
            kind: MediaKind.image,
            isDefault: true,
            workflowJson: {
              '1': {'class_type': 'EmptyLatentImage', 'inputs': {'width': 1024}},
            },
          ),
        ],
      );
      final d = MediaDispatcher()..settingsLoader = () async => snap;
      final r = await d.resolve(kind: MediaKind.image);
      expect(r.workflow?.backendId, 'comfyui_default');
    });

    test('唯一可用的是 ACE-Step 时，图片解析报错而不是硬打 /music', () async {
      final snap = MediaSettingsSnapshot(
        backends: [
          const MediaBackend(
            id: 'ace_only',
            name: '只有 ACE-Step',
            kind: MediaBackendKind.acestep,
            baseUrl: 'http://127.0.0.1:8190',
            capabilities: [MediaCapability.music],
          ),
        ],
        workflows: const [],
      );
      final d = MediaDispatcher()..settingsLoader = () async => snap;
      final r = await d.resolve(kind: MediaKind.image);
      expect(r.ok, isFalse, reason: '没有图片物种的后端可用 → 明确报错，不悄悄发到音乐服务');
      expect(r.error, isNotEmpty);
    });

    test('放宽兜底：只有一个后端且物种不符时也给出**可用**结论而不是空手', () async {
      // 配置烂成"ACE-Step 勾了图片、且只有它"：能力已被载入裁剪掉，所以这里应该
      // 直接报"没有可用后端"，而不是把请求发给它让用户看 404。
      final snap = MediaSettingsSnapshot(
        backends: [
          MediaBackend.fromJson({
            'id': 'ace_only',
            'name': 'ACE-Step 勾满',
            'kind': 'acestep',
            'baseUrl': 'http://127.0.0.1:8190',
            'capabilities': ['image', 'music', 'video'],
          }),
        ],
        workflows: [aceWf],
      );
      final d = MediaDispatcher()..settingsLoader = () async => snap;
      expect((await d.resolve(kind: MediaKind.image)).ok, isFalse);
      expect((await d.resolve(kind: MediaKind.music)).ok, isTrue);
    });
  });

}