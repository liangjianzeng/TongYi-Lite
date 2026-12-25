// Unsloth 辅接入适配器单测（**全离线**：假 HttpClientAdapter，零真握手、零服务端）。
//
// 覆盖面（与任务书一一对应）：
// - 图：b64 成功 / 缺 b64 / 超时 / 401 / 429 / 不可达，各档报错文案；
// - 视：queued→in_progress→completed 轮询、`processing/succeeded` 同义状态、
//   failed 折成人话、轮询总预算超时、未知状态 3 次容忍后 decode、
//   url 下载成功与失败、指数退避序列、取消时尽力 DELETE 通知；
// - 乐：b64_json / data[].b64 / 裸音频字节 三种形态，全失败时报出响应顶层 key，
//   `musicEndpoint` 与 workflow 字段覆盖生效；
// - 自签证书：`*.ts.net`/私有 IP 放行、公网域不放行、http 不适用（断言放行判据
//   返回值，不做真握手）；
// - 参数优先级（模型 > workflow.presets > backend.defaults）、模型缺配文案、
//   `docsDirOverride` 落盘布局、`checkHealth`/`probe` 全失败不抛。
//
// 轮询等待经 `UnslothGenService.delayOverride` 压成零等待（顺带断言退避档位本身）。
import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:dio/dio.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:tongyi_lite/models/media_backend.dart';
import 'package:tongyi_lite/services/unsloth_gen_service.dart';

// ---------------------------------------------------------------------------
// 假适配器：按「METHOD + path」脚本应答，记录请求（含 body Map）与命中序号
// ---------------------------------------------------------------------------

class _Reply {
  const _Reply(
    this.status,
    this.body, {
    this.contentType = 'application/json',
    this.rawBytes,
    this.hang = false,
    this.connError = false,
    this.boom,
  });

  factory _Reply.ok(Object? body) => _Reply(200, body);
  factory _Reply.code(int code, Object? body) => _Reply(code, body);
  factory _Reply.conn() => const _Reply(0, null, connError: true);
  factory _Reply.boomMsg(String msg) => _Reply(0, null, boom: msg);
  factory _Reply.hangReply() => const _Reply(200, null, hang: true);
  factory _Reply.binary(List<int> bytes, String type) =>
      _Reply(200, null, contentType: type, rawBytes: bytes);

  final int status;
  final Object? body;
  final String contentType;
  final List<int>? rawBytes;

  /// 挂住不回（测超时/取消；CancelToken 触发后以 cancel 结束）。
  final bool hang;

  /// 连接层失败（Tailscale 没连 / 服务没起）。
  final bool connError;

  /// 抛非 Dio 异常（模拟插件层/解码层炸）。
  final String? boom;
}

class _Call {
  _Call(this.method, this.url, this.path, this.headers, this.data, this.hit);

  final String method;
  final String url;
  final String path;
  final Map<String, dynamic> headers;

  /// dio 保留原始 data（Transformer 只改流，不改这里），直接断言请求体。
  final Object? data;

  /// 同一 (method,path) 的第几次命中（从 1 起）。
  final int hit;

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
  final Map<String, int> _hits = <String, int>{};
  final Completer<void> gotRequest = Completer<void>();

  /// 等某个请求真的发出去（超时即失败，绝不在测试里裸 while 空转）。
  Future<void> wait(String method, String path, {int maxMs = 3000}) async {
    final deadline = DateTime.now().add(Duration(milliseconds: maxMs));
    while (!calls.any((c) => c.method == method && c.path == path)) {
      if (DateTime.now().isAfter(deadline)) {
        throw StateError('等超时：$method $path 没发生（已发 '
            '${calls.map((c) => '${c.method} ${c.path}').join(' | ')}）');
      }
      await Future<void>.delayed(const Duration(milliseconds: 5));
    }
  }

  _Call last(String method, String path) => calls.lastWhere(
        (c) => c.method == method && c.path == path,
        orElse: () => throw StateError('没有发出过 $method $path（已发：'
            '${calls.map((c) => '${c.method} ${c.path}').join(' | ')}）'),
      );

  bool saw(String method, String path) =>
      calls.any((c) => c.method == method && c.path == path);

  @override
  Future<ResponseBody> fetch(
    RequestOptions options,
    Stream<Uint8List>? requestStream,
    Future<dynamic>? cancelFuture,
  ) async {
    final key = '${options.method} ${options.uri.path}';
    final n = (_hits[key] ?? 0) + 1;
    _hits[key] = n;
    calls.add(_Call(options.method, options.uri.toString(), options.uri.path,
        Map<String, dynamic>.of(options.headers), options.data, n));
    if (!gotRequest.isCompleted) gotRequest.complete();

    final script = _routes[key] ?? const <_Reply>[];
    final r = script.isEmpty
        ? _fallback
        : script[(n - 1).clamp(0, script.length - 1)];

    if (r.connError) {
      throw DioException(
          type: DioExceptionType.connectionError, requestOptions: options);
    }
    if (r.boom != null) {
      throw StateError(r.boom!);
    }
    if (r.hang) {
      final c = Completer<ResponseBody>();
      cancelFuture?.then((_) {
        if (!c.isCompleted) {
          c.completeError(
              DioException(type: DioExceptionType.cancel, requestOptions: options));
        }
      });
      // 兜底：万一没接上取消，也用**正常应答**收尾（不用 error，免得留下无人 await
      // 的异常把测试搞红）。
      Timer(const Duration(seconds: 5), () {
        if (!c.isCompleted) {
          c.complete(ResponseBody.fromString('{}', 500,
              headers: {HttpHeaders.contentTypeHeader: ['application/json']}));
        }
      });
      return c.future;
    }
    if (r.rawBytes != null) {
      return ResponseBody.fromBytes(
        Uint8List.fromList(r.rawBytes!),
        r.status,
        headers: {HttpHeaders.contentTypeHeader: [r.contentType]},
      );
    }
    return ResponseBody.fromString(
      jsonEncode(r.body ?? const <String, dynamic>{}),
      r.status,
      headers: {HttpHeaders.contentTypeHeader: [r.contentType]},
    );
  }

  @override
  void close({bool force = false}) {}
}

// ---------------------------------------------------------------------------
// 构造 helper
// ---------------------------------------------------------------------------

const String _base = 'https://liang-geekpro.tailfe4bdd.ts.net:8888';

MediaBackend _backend({
  Map<String, dynamic>? defaults,
  Map<MediaKind, Duration>? jobTimeouts,
  Duration? submitTimeout,
  String baseUrl = _base,
  String apiKey = 'sk-test',
  bool enabled = true,
  MediaBackendKind kind = MediaBackendKind.unsloth,
}) =>
    MediaBackend(
      id: 'b1',
      name: '家里 geekpro · Unsloth',
      kind: kind,
      baseUrl: baseUrl,
      apiKey: apiKey,
      enabled: enabled,
      capabilities: const [
        MediaCapability.image,
        MediaCapability.music,
        MediaCapability.video,
      ],
      defaults: defaults ??
          const {
            'image.model': 'qwen-image-2.1-turbo-Q5_K_M',
            'music.model': 'ace-step-xl',
            'video.model': 'wan2.1-14b',
          },
      submitTimeout: submitTimeout ?? const Duration(seconds: 15),
      jobTimeouts: jobTimeouts ?? const {},
    );

MediaWorkflow _workflow(
  MediaKind kind, {
  Map<String, dynamic>? presets,
  String name = '默认档',
  Map<String, List<List<String>>> argBindings = const {},
}) =>
    MediaWorkflow(
      id: 'w_${mediaKindName(kind)}',
      name: name,
      backendId: 'b1',
      kind: kind,
      isDefault: true,
      presets: presets ?? const {},
      argBindings: argBindings,
    );

/// 12+ 字节的假产物（够魔数嗅探）。
List<int> _pngBytes() =>
    [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 1, 2, 3, 4, 5, 6];
List<int> _wavBytes() => [...'RIFF'.codeUnits, 0, 0, 0, 0, ...'WAVE'.codeUnits, 9, 9];
List<int> _mp3Bytes() => [...'ID3'.codeUnits, 3, 0, 0, 0, 0, 0, 1, 2];
List<int> _mp4Bytes() => [0, 0, 0, 24, ...'ftyp'.codeUnits, ...'isom'.codeUnits, 1, 2];

String _b64(List<int> b) => base64Encode(b);

UnslothGenService _svc(_FakeAdapter adapter) {
  final dio = Dio(BaseOptions(connectTimeout: const Duration(seconds: 1)));
  dio.httpClientAdapter = adapter;
  return UnslothGenService(dio: dio);
}

Future<MediaGenResult> _gen(
  UnslothGenService svc, {
  required MediaKind kind,
  required MediaBackend backend,
  required MediaWorkflow workflow,
  required String prompt,
  String? negative,
  String? lyrics,
  int? seed,
  int? width,
  int? height,
  int? steps,
  double? cfg,
  double? durationSec,
  int? fps,
  int? count,
  void Function(double, double)? onProgress,
}) =>
    svc.generate(
      backend: backend,
      workflow: workflow,
      kind: kind,
      args: MediaGenArgs(
        prompt: prompt,
        negative: negative,
        lyrics: lyrics,
        seed: seed,
        width: width,
        height: height,
        steps: steps,
        cfg: cfg,
        durationSec: durationSec,
        fps: fps,
        count: count,
        onProgress: onProgress,
      ),
    );

Matcher _isMediaErr(MediaGenErrorKind kind, [String? containsText]) =>
    isA<MediaGenException>()
        .having((e) => e.kind, 'kind', kind)
        .having(
          (e) => containsText == null ? true : e.message.contains(containsText),
          'message 含「$containsText」',
          isTrue,
        );

/// 取「本该抛 MediaGenException」的那一个；没抛就当失败。
Future<MediaGenException> _errOf(Future<MediaGenResult> f) async {
  try {
    await f;
  } on MediaGenException catch (e) {
    return e;
  }
  throw StateError('本该抛 MediaGenException，却正常返回了');
}

void main() {
  late Directory tmp;

  setUp(() {
    tmp = Directory.systemTemp.createTempSync('unsloth_gen');
    UnslothGenService.docsDirOverride = () async => tmp;
    // 轮询退避压成零等待（退避档位本身另有断言）。
    UnslothGenService.delayOverride = (d) async {};
  });

  tearDown(() {
    UnslothGenService.docsDirOverride = null;
    UnslothGenService.delayOverride = null;
    if (tmp.existsSync()) tmp.deleteSync(recursive: true);
  });

  // =========================================================================
  group('自签证书放行判据（tailscale serve，断言返回值不握真手）', () {
    test('默认构造：*.ts.net / Tailscale CGNAT / 局域网放行，公网域不放行', () {
      final svc = UnslothGenService(); // 不建 Dio 之外的副作用，也不发请求
      final policy = svc.certPolicy;
      expect(policy, isNotNull, reason: '自带 Dio 时必须装放行判据');
      expect(policy!('liang-geekpro.tailfe4bdd.ts.net'), isTrue);
      expect(policy('100.100.100.100'), isTrue, reason: 'Tailscale CGNAT 100.64/10');
      expect(policy('192.168.1.20'), isTrue);
      expect(policy('10.0.0.5'), isTrue);
      expect(policy('172.16.9.9'), isTrue);
      expect(policy('127.0.0.1'), isTrue);
      expect(policy('geekpro.local'), isTrue);
      expect(policy('api.openai.com'), isFalse, reason: '公网 https 必须严格校验');
      expect(policy('github.com'), isFalse);
      expect(policy('8.147.1.2'), isFalse);
      expect(policy(''), isFalse);
    });

    test('acceptInsecureCertificates:false → 一律拒绝（回到系统信任库）', () {
      final policy = UnslothGenService(acceptInsecureCertificates: false).certPolicy;
      expect(policy, isNotNull);
      expect(policy!('liang-geekpro.tailfe4bdd.ts.net'), isFalse);
      expect(policy('192.168.1.20'), isFalse);
    });

    test('注入 dio → certPolicy 为 null（TLS 归调用方，本服务不改适配器）', () {
      expect(UnslothGenService(dio: Dio()).certPolicy, isNull);
    });

    test('纯函数：只对 https 生效；acceptInsecure=false 全拒', () {
      expect(unslothShouldAcceptCert('https', 'x.ts.net'), isTrue);
      expect(unslothShouldAcceptCert('HTTP', '192.168.1.5'), isFalse,
          reason: 'http 无证书可言');
      expect(unslothShouldAcceptCert('https', '192.168.1.5', acceptInsecure: false),
          isFalse);
      expect(unslothIsPrivateHost('[fd00::1]'), isTrue);
      expect(unslothIsPrivateHost('[::1]'), isTrue);
      expect(unslothIsPrivateHost('203.0.113.9'), isFalse);
      expect(unslothIsPrivateHost('172.32.0.1'), isFalse, reason: '172.16/12 之外');
      expect(unslothIsPrivateHost('100.128.0.1'), isFalse, reason: 'CGNAT 之外');
    });
  });

  // =========================================================================
  group('纯函数口径', () {
    test('尺寸：任意宽高就近收敛进 kUnslothSizes；脏值回落默认档', () {
      expect(unslothSnapSize(1000, 1000), '1024x1024');
      expect(unslothSnapSize(2000, 1200), '2048x2048');
      expect(unslothSnapSize(600, null), '512x512');
      expect(unslothSnapSize(null, null), kUnslothDefaultSize);
      expect(unslothParseSize('1024x1024'), '1024x1024');
      expect(unslothParseSize('800*800'), '1024x1024');
      expect(unslothParseSize('999'), '1024x1024');
      expect(unslothParseSize('big'), isNull);
      expect(unslothParseSize(null), isNull);
      expect(kUnslothSizes, ['512x512', '1024x1024', '1440x1440', '2048x2048'],
          reason: '与旧通路 kImageGenSizes 同款档位');
      expect(unslothTimeoutForSize('2048x2048'), const Duration(seconds: 300));
      expect(unslothTimeoutForSize('1024x1024'), const Duration(seconds: 120));
    });

    test('状态机：OpenAI 与自建网关两套词形都认', () {
      expect(unslothTaskStateOf('queued'), UnslothTaskState.queued);
      expect(unslothTaskStateOf('pending'), UnslothTaskState.queued);
      expect(unslothTaskStateOf('in_progress'), UnslothTaskState.running);
      expect(unslothTaskStateOf('processing'), UnslothTaskState.running,
          reason: '部分网关用 processing');
      expect(unslothTaskStateOf('completed'), UnslothTaskState.completed);
      expect(unslothTaskStateOf('succeeded'), UnslothTaskState.completed,
          reason: '部分网关用 succeeded');
      expect(unslothTaskStateOf('failed'), UnslothTaskState.failed);
      expect(unslothTaskStateOf('CANCELED'), UnslothTaskState.failed);
      expect(unslothTaskStateOf('warp_speed'), UnslothTaskState.unknown);
      expect(unslothTaskStateOf(null), UnslothTaskState.unknown);
    });

    test('宽容解码：b64_json / audio / data[].b64 / url 四路都认', () {
      final a = unslothExtractArtifacts({'b64_json': _b64(_pngBytes())});
      expect(a.single.hasBytes, isTrue);
      expect(a.single.via, 'b64_json');

      final b = unslothExtractArtifacts({'audio': _b64(_wavBytes())});
      expect(b.single.hasBytes, isTrue);

      final c = unslothExtractArtifacts({
        'data': [
          {'b64': _b64(_mp3Bytes())},
        ]
      });
      expect(c.single.hasBytes, isTrue);
      expect(c.single.via, contains('data[0]'));

      final d = unslothExtractArtifacts({
        'data': [
          {'url': 'https://x/y.mp4'},
        ]
      });
      expect(d.single.hasUrl, isTrue);
      expect(d.single.bytes, isNull);

      // b64 优先于 url（同响应两者都有时不必再下载）。
      final e = unslothExtractArtifacts({
        'url': 'https://x/y.mp4',
        'b64_json': _b64(_mp4Bytes()),
      });
      expect(e.first.hasBytes, isTrue);

      // 裸字节 / 裸 base64 文本 / 包壳下钻。
      expect(unslothExtractArtifacts(_wavBytes()).single.hasBytes, isTrue);
      expect(unslothExtractArtifacts(_b64(_wavBytes())).single.hasBytes, isTrue);
      expect(
        unslothExtractArtifacts({
          'result': {
            'data': [
              {'b64_json': _b64(_pngBytes())},
            ]
          }
        }).single.hasBytes,
        isTrue,
      );
      // data: URI 前缀剥掉再解。
      expect(
        unslothExtractArtifacts({'audio': 'data:audio/wav;base64,${_b64(_wavBytes())}'})
            .single
            .hasBytes,
        isTrue,
      );
      // 不像 base64 的文案字段不被误当产物。
      expect(unslothExtractArtifacts({'audio': 'ok-done'}), isEmpty);
      expect(unslothExtractArtifacts(null), isEmpty);
    });

    test('扩展名：content-type 优先，其次魔数，最后介质默认', () {
      expect(
        unslothResolveExt(kind: MediaKind.music, contentType: 'audio/mpeg'),
        'mp3',
      );
      expect(unslothResolveExt(kind: MediaKind.video, bytes: _mp4Bytes()), 'mp4');
      expect(unslothResolveExt(kind: MediaKind.video, bytes: _wavBytes()), 'wav',
          reason: '魔数说了算：别把 wav 存成 mp4');
      expect(unslothResolveExt(kind: MediaKind.image, bytes: _pngBytes()), 'png');
      expect(unslothResolveExt(kind: MediaKind.music), 'wav');
      expect(unslothResolveExt(kind: MediaKind.video), 'mp4');
      expect(unslothExtFromContentType('video/webm'), 'webm');
      expect(unslothExtFromContentType('application/octet-stream'), isNull);
    });

    test('/v1/models 按 task 分桶出能力矩阵（脏响应不崩）', () {
      final idx = indexUnslothModels({
        'data': [
          {'id': 'qwen-image-2.1-turbo-Q5_K_M', 'task': 'text-to-image'},
          {'id': 'wan2.1-t2v', 'task': 'text-to-video'},
          {'id': 'ace-step-xl', 'task': 'music'},
          {'id': 'image-to-video-magic', 'task': 'image-to-video'},
          {'id': 'Qwen3-VL-8B', 'task': 'chat'},
          {'id': 42},
          'junk',
        ]
      });
      expect(idx.idsFor(MediaKind.image), ['qwen-image-2.1-turbo-Q5_K_M']);
      expect(idx.idsFor(MediaKind.video),
          ['wan2.1-t2v', 'image-to-video-magic'], reason: '先判视频，image-to-video 归视频');
      expect(idx.idsFor(MediaKind.music), ['ace-step-xl']);
      expect(idx.unclassified, ['Qwen3-VL-8B']);
      expect(idx.taskCounts['text-to-image'], 1);
      expect(idx.capabilities,
          [MediaCapability.image, MediaCapability.music, MediaCapability.video]);
      expect(idx.firstFor(MediaKind.image), 'qwen-image-2.1-turbo-Q5_K_M');
      expect(indexUnslothModels(null).all, isEmpty);
      expect(indexUnslothModels({'data': 'x'}).all, isEmpty);
      expect(pickUnslothImageModelIds({'data': [
        {'id': 'a'}
      ]}), ['a'], reason: '无 task 字段时回退全量（旧 pickImageModelIds 语义）');
    });

    test('参数优先级：模型 > workflow.presets > backend.defaults（三种键名都认）', () {
      const defaults = {
        'image.model': 'from-defaults',
        'model': 'bare-defaults',
        'imageModel': 'camel-defaults',
        'steps': 20,
      };
      const presets = {'model': 'from-presets', 'steps': 8};
      expect(
        unslothLookup(key: 'model', presets: presets, defaults: defaults, kind: MediaKind.image),
        'from-presets',
        reason: 'presets 压过 defaults',
      );
      expect(
        unslothLookup(
            key: 'model',
            modelArgs: const {'model': 'from-model'},
            presets: presets,
            defaults: defaults,
            kind: MediaKind.image),
        'from-model',
        reason: '模型给的压过 presets',
      );
      expect(
        unslothLookup(key: 'steps', presets: const {}, defaults: defaults, kind: MediaKind.image),
        20,
      );
      expect(
        unslothLookup(key: 'model', presets: const {}, defaults: const {'model': 'bare'}, kind: MediaKind.music),
        'bare',
      );
      expect(
        unslothLookup(key: 'model', presets: const {}, defaults: const {'musicModel': 'm'}, kind: MediaKind.music),
        'm',
        reason: '面板常用的 musicModel 驼峰也认',
      );
      // 空串算「未表态」，继续回落（面板留空 = 没配）。
      expect(
        unslothLookup(key: 'model', presets: const {'model': '  '}, defaults: const {'image.model': 'x'}, kind: MediaKind.image),
        'x',
      );
      expect(unslothLookup(key: 'nope', defaults: defaults, kind: MediaKind.image), isNull);
    });

    test('取件同源判定：相对路径与自家 host:port 才算同源', () {
      expect(unslothSameOrigin('/files/x.png', _base), isTrue);
      expect(unslothSameOrigin('$_base/files/x.png', _base), isTrue);
      expect(unslothSameOrigin('https://other.example/x.mp4', _base), isFalse);
      expect(unslothSameOrigin('http://liang-geekpro.tailfe4bdd.ts.net:8888/x', _base),
          isFalse, reason: 'scheme 不同（降级）不算同源');
      expect(unslothSameOrigin('https://liang-geekpro.tailfe4bdd.ts.net:9999/x', _base),
          isFalse, reason: '端口不同就不是那台服务了');
      expect(unslothSameOrigin('ftp://liang-geekpro.tailfe4bdd.ts.net:8888/x', _base),
          isFalse, reason: 'scheme 对不上就不是那台服务');
      expect(unslothSameOrigin('http://[', _base), isFalse, reason: '脏 URL 一律不带密钥');
    });

    test('魔数嗅探：短到 11 字节的 ID3 头也要认出 mp3（别误存成 .wav）', () {
      expect(unslothSniffExt(_mp3Bytes()), 'mp3');
      expect(unslothSniffExt(_wavBytes()), 'wav');
      expect(unslothSniffExt(_mp4Bytes()), 'mp4');
      expect(unslothSniffExt(const [0x1a, 0x45, 0xdf, 0xa3, 1, 2]), 'webm');
      expect(unslothSniffExt(const [0x00, 0x00]), isNull, reason: '认不出就交回默认档');
    });
  });

  // =========================================================================
  group('图像 /v1/images/generations', () {
    test('b64 成功：落盘 img-<ts>-<seed>_1.png + 回显 endpoint/responseKeys', () async {
      final ad = _FakeAdapter({
        'POST /v1/images/generations': [_Reply.ok({'data': [{'b64_json': _b64(_pngBytes())}]})],
      });
      final r = await _gen(
        _svc(ad),
        kind: MediaKind.image,
        backend: _backend(),
        workflow: _workflow(MediaKind.image),
        prompt: '赛博朋克柴犬',
        seed: 7,
      );
      expect(r.kind, MediaKind.image);
      expect(r.backendId, 'b1');
      expect(r.workflowId, 'w_image');
      expect(r.paths, hasLength(1));
      expect(r.seed, 7);
      expect(r.size, '1024x1024');
      expect(r.model, 'qwen-image-2.1-turbo-Q5_K_M');
      expect(r.ms, greaterThanOrEqualTo(0));
      expect(RegExp(r'[/\\]img-\d+-7_1\.png$').hasMatch(r.paths.single), isTrue,
          reason: '命名口径 img-<ts>-<seed>_<i>.png，实际是 ${r.paths.single}');
      expect(File(r.paths.single).readAsBytesSync(), _pngBytes());
      expect(r.meta['endpoint'], '$_base/v1/images/generations');
      expect((r.meta['responseKeys'] as Map).keys, contains('data'));
      final call = ad.last('POST', '/v1/images/generations');
      expect(call.url, '$_base/v1/images/generations');
      expect(call.headers['Authorization'], 'Bearer sk-test');
      expect(call.body['model'], 'qwen-image-2.1-turbo-Q5_K_M');
      expect(call.body['prompt'], '赛博朋克柴犬');
      expect(call.body['n'], 1);
      expect(call.body['size'], '1024x1024');
      expect(call.body['seed'], 7);
      expect(call.body['response_format'], 'b64_json');
      expect(call.body.containsKey('negative_prompt'), isFalse, reason: '没给就不发');
    });

    test('多张 + 负向 + steps/cfg + n 上限 4', () async {
      final ad = _FakeAdapter({
        'POST /v1/images/generations': [
          _Reply.ok({
            'data': [
              {'b64_json': _b64(_pngBytes())},
              {'b64_json': _b64(_mp4Bytes())},
            ]
          })
        ],
      });
      final r = await _gen(
        _svc(ad),
        kind: MediaKind.image,
        backend: _backend(),
        workflow: _workflow(MediaKind.image, presets: const {'steps': 4, 'cfg': 1.8}),
        prompt: '两张',
        negative: '糊',
        seed: 3,
        count: 99,
      );
      expect(r.paths, hasLength(2));
      expect(RegExp(r'_1\.png$').hasMatch(r.paths[0]), isTrue);
      expect(RegExp(r'_2\.(jpg|png|webp|mp4)$').hasMatch(r.paths[1]), isTrue,
          reason: '后缀按实际内容收敛（第二张其实是 mp4 魔数）');
      final body = ad.last('POST', '/v1/images/generations').body;
      expect(body['n'], kUnslothMaxImages, reason: 'n 夹到 4，不打爆单卡');
      expect(body['negative_prompt'], '糊');
      expect(body['steps'], 4);
      expect(body['guidance_scale'], 1.8);
    });

    test('缺 b64 → decode，且文案带响应顶层字段名', () async {
      final ad = _FakeAdapter({
        'POST /v1/images/generations': [
          _Reply.ok({
            'data': [
              {'index': 0, 'revised_prompt': 'nope'}
            ]
          })
        ],
      });
      await expectLater(
        _gen(_svc(ad),
            kind: MediaKind.image,
            backend: _backend(),
            workflow: _workflow(MediaKind.image),
            prompt: 'x'),
        throwsA(_isMediaErr(MediaGenErrorKind.decode, '响应顶层字段：[data]')),
      );
    });

    test('超时（预算 1ms + 服务端挂住）→ timeout 且文案含下一步动作', () async {
      final ad = _FakeAdapter({
        'POST /v1/images/generations': [_Reply.hangReply()],
      });
      await expectLater(
        _gen(
          _svc(ad),
          kind: MediaKind.image,
          backend: _backend(jobTimeouts: const {MediaKind.image: Duration(milliseconds: 1)}),
          workflow: _workflow(MediaKind.image),
          prompt: 'x',
        ),
        throwsA(_isMediaErr(MediaGenErrorKind.timeout, '出图超时')),
      );
    });

    test('401 → unauthorized（文案指向面板密钥）；isTransient false', () async {
      final ad = _FakeAdapter({
        'POST /v1/images/generations': [_Reply.code(401, {'error': 'bad key'})],
      });
      final ex = await _errOf(_gen(
        _svc(ad),
        kind: MediaKind.image,
        backend: _backend(),
        workflow: _workflow(MediaKind.image),
        prompt: 'x',
      ));
      expect(ex.kind, MediaGenErrorKind.unauthorized);
      expect(ex.message, contains('鉴权失败'));
      expect(ex.message, contains('密钥'));
      expect(ex.isTransient, isFalse);
    });

    test('429 → serverBusy（可重试）', () async {
      final ad = _FakeAdapter({
        'POST /v1/images/generations': [_Reply.code(429, {'error': 'busy'})],
      });
      await expectLater(
        _gen(_svc(ad),
            kind: MediaKind.image,
            backend: _backend(),
            workflow: _workflow(MediaKind.image),
            prompt: 'x'),
        throwsA(predicate((MediaGenException e) =>
            e.kind == MediaGenErrorKind.serverBusy &&
            e.message.contains('429') &&
            e.isTransient)),
      );
    });

    test('连接失败 → unreachable，文案含 Tailscale 下一步动作', () async {
      final ad = _FakeAdapter({
        'POST /v1/images/generations': [_Reply.conn()],
      });
      await expectLater(
        _gen(_svc(ad),
            kind: MediaKind.image,
            backend: _backend(),
            workflow: _workflow(MediaKind.image),
            prompt: 'x'),
        throwsA(predicate((MediaGenException e) =>
            e.kind == MediaGenErrorKind.unreachable &&
            e.message.contains('Tailscale') &&
            e.isTransient)),
      );
    });

    test('404 → decode 且提示可覆盖端点名', () async {
      final ad = _FakeAdapter({
        'POST /v1/images/generations': [_Reply.code(404, {'error': 'no route'})],
      });
      await expectLater(
        _gen(_svc(ad),
            kind: MediaKind.image,
            backend: _backend(),
            workflow: _workflow(MediaKind.image),
            prompt: 'x'),
        throwsA(_isMediaErr(MediaGenErrorKind.decode, 'imageEndpoint')),
      );
    });

    test('未配置模型 → notConfigured，文案指向面板默认模型；且绝不用 workflow.name', () async {
      final ad = _FakeAdapter({});
      // 只有 music.model 时，image 绝不能「顺手借用」别的介质的模型。
      final borrowed = await _errOf(_gen(
        _svc(ad),
        kind: MediaKind.image,
        backend: _backend(defaults: const {'music.model': 'm'}),
        workflow: _workflow(MediaKind.image, name: '海报·竖版'),
        prompt: 'x',
      ));
      expect(borrowed.kind, MediaGenErrorKind.notConfigured);
      final ex = await _errOf(_gen(
        _svc(ad),
        kind: MediaKind.image,
        backend: _backend(defaults: const {}),
        workflow: _workflow(MediaKind.image, name: '海报·竖版'),
        prompt: 'x',
      ));
      expect(ex.kind, MediaGenErrorKind.notConfigured);
      expect(ex.message, contains('媒体后端面板'));
      expect(ex.message, contains('默认模型名'));
      expect(ex.message.contains('海报·竖版'), isFalse, reason: '显示名绝不进请求/文案参数位');
      expect(ad.calls, isEmpty, reason: '未配置不发请求');
    });

    test('后端未配置 / 提示词为空 → notConfigured 且不发请求', () async {
      final ad = _FakeAdapter({});
      final svc = _svc(ad);
      await expectLater(
        svc.generate(
          backend: _backend(baseUrl: '  '),
          workflow: _workflow(MediaKind.image),
          kind: MediaKind.image,
          args: const MediaGenArgs(prompt: 'x'),
        ),
        throwsA(_isMediaErr(MediaGenErrorKind.notConfigured, '未配置服务地址')),
      );
      await expectLater(
        svc.generate(
          backend: _backend(),
          workflow: _workflow(MediaKind.image),
          kind: MediaKind.image,
          args: const MediaGenArgs(prompt: '   '),
        ),
        throwsA(_isMediaErr(MediaGenErrorKind.notConfigured, '提示词为空')),
      );
      expect(ad.calls, isEmpty);
    });

    test('无 key 不发 Authorization 头', () async {
      final ad = _FakeAdapter({
        'POST /v1/images/generations': [_Reply.ok({'data': [{'b64_json': _b64(_pngBytes())}]})],
      });
      await _gen(_svc(ad),
          kind: MediaKind.image,
          backend: _backend(apiKey: ''),
          workflow: _workflow(MediaKind.image),
          prompt: 'x');
      expect(ad.last('POST', '/v1/images/generations').headers.containsKey('Authorization'),
          isFalse);
    });

    test('单飞队列 + hasActive：并发两次也只串行发出', () async {
      final ad = _FakeAdapter({
        'POST /v1/images/generations': [_Reply.hangReply(), _Reply.ok({'data': [{'b64_json': _b64(_pngBytes())}]})],
      });
      final svc = _svc(ad);
      final f1 = _gen(svc,
          kind: MediaKind.image,
          backend: _backend(),
          workflow: _workflow(MediaKind.image),
          prompt: 'a');
      final f2 = _gen(svc,
          kind: MediaKind.image,
          backend: _backend(),
          workflow: _workflow(MediaKind.image),
          prompt: 'b');
      await ad.gotRequest.future.timeout(const Duration(seconds: 2));
      await Future<void>.delayed(const Duration(milliseconds: 20));
      expect(ad.calls.where((c) => c.path == '/v1/images/generations').length, 1,
          reason: '单卡串行：第二个还在排队');
      expect(svc.hasActive, isTrue);
      svc.cancelActive();
      await expectLater(f1, throwsA(_isMediaErr(MediaGenErrorKind.cancelled)));
      final r2 = await f2;
      expect(r2.paths, hasLength(1));
      expect(svc.hasActive, isFalse);
    });

    test('取消在飞请求 → cancelled', () async {
      final ad = _FakeAdapter({
        'POST /v1/images/generations': [_Reply.hangReply()],
      });
      final svc = _svc(ad);
      final f = _gen(svc,
          kind: MediaKind.image,
          backend: _backend(),
          workflow: _workflow(MediaKind.image),
          prompt: 'x');
      await ad.gotRequest.future.timeout(const Duration(seconds: 2));
      expect(svc.hasActive, isTrue);
      svc.cancelActive();
      await expectLater(f, throwsA(_isMediaErr(MediaGenErrorKind.cancelled, '已取消')));
      expect(svc.hasActive, isFalse);
    });
  });

  // =========================================================================
  group('视频 /v1/videos + 轮询', () {
    test('queued → in_progress → completed：三次轮询后落盘 vid-<ts>-<seed>.mp4', () async {
      final ad = _FakeAdapter({
        'POST /v1/videos': [
          _Reply.ok({'id': 'vid_1', 'status': 'queued'}),
        ],
        'GET /v1/videos/vid_1': [
          _Reply.ok({'id': 'vid_1', 'status': 'queued'}),
          _Reply.ok({'id': 'vid_1', 'status': 'in_progress', 'progress': 0.4}),
          _Reply.ok({
            'id': 'vid_1',
            'status': 'completed',
            'data': [
              {'b64_json': _b64(_mp4Bytes())},
            ]
          }),
        ],
      });
      final seen = <double>[];
      final r = await _gen(
        _svc(ad),
        kind: MediaKind.video,
        backend: _backend(),
        workflow: _workflow(MediaKind.video),
        prompt: '柴犬跑酷',
        seed: 11,
        durationSec: 5,
        fps: 24,
        onProgress: (v, max) => seen.add(v),
      );
      expect(r.kind, MediaKind.video);
      expect(r.paths.single, contains('${Platform.pathSeparator}video${Platform.pathSeparator}'));
      expect(RegExp(r'[/\\]vid-\d+-11\.mp4$').hasMatch(r.paths.single), isTrue,
          reason: '命名口径 vid-<ts>-<seed>.mp4，实际 ${r.paths.single}');
      expect(File(r.paths.single).readAsBytesSync(), _mp4Bytes());
      expect(r.fps, 24);
      expect(r.durationSec, 5);
      expect(r.size, '1024x1024');
      expect(r.promptId, 'vid_1');
      expect(r.meta['polls'], 3);
      expect(r.meta['taskId'], 'vid_1');
      expect(r.meta['status'], 'completed');
      expect((r.meta['responseKeys'] as Map).keys, contains('status'));
      expect(seen, [40, 100],
          reason: '只有服务端给了真进度才回调（0.4 → 40/100），收尾补 100');
      final post = ad.last('POST', '/v1/videos').body;
      expect(post['model'], 'wan2.1-14b');
      expect(post['fps'], 24);
      expect(post['seconds'], '5', reason: 'OpenAI Videos 词形');
      expect(post['duration'], 5, reason: '自建网关词形，两种都发');
      expect(ad.last('GET', '/v1/videos/vid_1').hit, 3);
      expect(ad.last('GET', '/v1/videos/vid_1').headers['Authorization'], 'Bearer sk-test');
    });

    test('processing / succeeded 同义状态一样能过', () async {
      final ad = _FakeAdapter({
        'POST /v1/videos': [_Reply.ok({'task_id': 't9', 'state': 'processing'})],
        'GET /v1/videos/t9': [
          _Reply.ok({'task_id': 't9', 'state': 'processing'}),
          _Reply.ok({
            'task_id': 't9',
            'state': 'succeeded',
            'output': {'b64': _b64(_mp4Bytes())},
          }),
        ],
      });
      final r = await _gen(_svc(ad),
          kind: MediaKind.video,
          backend: _backend(),
          workflow: _workflow(MediaKind.video),
          prompt: 'x',
          seed: 1);
      expect(r.paths, hasLength(1));
      expect(r.meta['polls'], 2);
      expect(r.promptId, 't9');
    });

    test('failed → 把 error 折成人话（server 分型）', () async {
      final ad = _FakeAdapter({
        'POST /v1/videos': [_Reply.ok({'id': 'v2', 'status': 'queued'})],
        'GET /v1/videos/v2': [
          _Reply.ok({
            'id': 'v2',
            'status': 'failed',
            'error': {'message': 'CUDA out of memory'},
          }),
        ],
      });
      await expectLater(
        _gen(_svc(ad),
            kind: MediaKind.video,
            backend: _backend(),
            workflow: _workflow(MediaKind.video),
            prompt: 'x'),
        throwsA(predicate((MediaGenException e) =>
            e.kind == MediaGenErrorKind.server &&
            e.message.contains('视频任务失败') &&
            e.message.contains('CUDA out of memory'))),
      );
    });

    test('轮询总预算用 backend.jobTimeoutFor(video)；超预算报 timeout', () async {
      final ad = _FakeAdapter({
        'POST /v1/videos': [_Reply.ok({'id': 'v3', 'status': 'queued'})],
        'GET /v1/videos/v3': [_Reply.ok({'id': 'v3', 'status': 'queued'})],
      });
      await expectLater(
        _gen(
          _svc(ad),
          kind: MediaKind.video,
          backend: _backend(jobTimeouts: const {MediaKind.video: Duration(milliseconds: 1)}),
          workflow: _workflow(MediaKind.video),
          prompt: 'x',
        ),
        throwsA(predicate((MediaGenException e) =>
            e.kind == MediaGenErrorKind.timeout &&
            e.message.contains('视频超时') &&
            e.message.contains('已轮询 1 次'))),
      );
    });

    test('指数退避：1.5s → 3s → 封顶 5s（用 delayOverride 记录档位，不真等）', () async {
      final delays = <Duration>[];
      UnslothGenService.delayOverride = (d) async {
        delays.add(d);
      };
      final ad = _FakeAdapter({
        'POST /v1/videos': [_Reply.ok({'id': 'v4', 'status': 'queued'})],
        'GET /v1/videos/v4': [
          _Reply.ok({'status': 'queued'}),
          _Reply.ok({'status': 'in_progress'}),
          _Reply.ok({'status': 'processing'}),
          _Reply.ok({'status': 'running'}),
          _Reply.ok({
            'status': 'completed',
            'data': [
              {'b64_json': _b64(_mp4Bytes())},
            ]
          }),
        ],
      });
      await _gen(_svc(ad),
          kind: MediaKind.video,
          backend: _backend(jobTimeouts: const {MediaKind.video: Duration(minutes: 20)}),
          workflow: _workflow(MediaKind.video),
          prompt: 'x');
      expect(delays, [
        kUnslothPollBase,
        const Duration(seconds: 3),
        kUnslothPollMax,
        kUnslothPollMax,
      ], reason: '1.5s 起、翻倍、封顶 5s');
    });

    test('未知状态按 in_progress 继续，连续 4 次才报 decode（含顶层 key）', () async {
      final ad = _FakeAdapter({
        'POST /v1/videos': [_Reply.ok({'id': 'v5', 'status': 'queued'})],
        'GET /v1/videos/v5': [
          _Reply.ok({'status': 'warp'}),
          _Reply.ok({'status': 'warp'}),
          _Reply.ok({'status': 'warp'}),
          _Reply.ok({'status': 'warp'}),
        ],
      });
      await expectLater(
        _gen(_svc(ad),
            kind: MediaKind.video,
            backend: _backend(),
            workflow: _workflow(MediaKind.video),
            prompt: 'x'),
        throwsA(predicate((MediaGenException e) =>
            e.kind == MediaGenErrorKind.decode &&
            e.message.contains('状态词形无法识别') &&
            e.message.contains('响应顶层字段：[status]'))),
      );
      expect(ad.last('GET', '/v1/videos/v5').hit, 4);
    });

    test('产物在 data[].url：下载后落盘，后缀按 content-type 收敛', () async {
      final ad = _FakeAdapter({
        'POST /v1/videos': [_Reply.ok({'id': 'v6', 'status': 'queued'})],
        'GET /v1/videos/v6': [
          _Reply.ok({
            'status': 'completed',
            'data': [
              {'url': '/files/v6.mp4'},
            ]
          }),
        ],
        'GET /files/v6.mp4': [_Reply.binary(_mp4Bytes(), 'video/mp4')],
      });
      final r = await _gen(_svc(ad),
          kind: MediaKind.video,
          backend: _backend(),
          workflow: _workflow(MediaKind.video),
          prompt: 'x',
          seed: 5);
      expect(RegExp(r'[/\\]vid-\d+-5\.mp4$').hasMatch(r.paths.single), isTrue);
      expect(File(r.paths.single).readAsBytesSync(), _mp4Bytes());
      expect(r.meta['via'], contains('(下载)'));
      expect(ad.last('GET', '/files/v6.mp4').url, '$_base/files/v6.mp4',
          reason: '相对直链按 base 解析');
    });

    test('url 下载失败 → 报「产物下载失败」并带上直链', () async {
      final ad = _FakeAdapter({
        'POST /v1/videos': [_Reply.ok({'id': 'v7', 'status': 'queued'})],
        'GET /v1/videos/v7': [
          _Reply.ok({
            'status': 'completed',
            'data': [
              {'url': 'https://cdn/x/v7.mp4'},
            ]
          }),
        ],
        'GET /x/v7.mp4': [_Reply.code(404, {'err': 'gone'})],
      });
      await expectLater(
        _gen(_svc(ad),
            kind: MediaKind.video,
            backend: _backend(),
            workflow: _workflow(MediaKind.video),
            prompt: 'x'),
        throwsA(predicate((MediaGenException e) =>
            e.message.contains('产物下载失败') &&
            e.message.contains('https://cdn/x/v7.mp4') &&
            e.kind == MediaGenErrorKind.decode)),
      );
    });

    test('completed 但四路都没有产物 → decode 且列顶层 key', () async {
      final ad = _FakeAdapter({
        'POST /v1/videos': [_Reply.ok({'id': 'v8', 'status': 'queued'})],
        'GET /v1/videos/v8': [_Reply.ok({'status': 'completed', 'note': 'ok', 'ok': true})],
      });
      await expectLater(
        _gen(_svc(ad),
            kind: MediaKind.video,
            backend: _backend(),
            workflow: _workflow(MediaKind.video),
            prompt: 'x'),
        throwsA(_isMediaErr(MediaGenErrorKind.decode, '响应顶层字段：[status, note, ok]')),
      );
    });

    test('取消：掐轮询 + 尽力 DELETE 通知服务端（失败也不影响结论）', () async {
      final ad = _FakeAdapter({
        'POST /v1/videos': [_Reply.ok({'id': 'v9', 'status': 'queued'})],
        'GET /v1/videos/v9': [_Reply.hangReply()],
        'DELETE /v1/videos/v9': [_Reply.ok({'ok': true})],
      });
      final svc = _svc(ad);
      final f = _gen(svc,
          kind: MediaKind.video,
          backend: _backend(),
          workflow: _workflow(MediaKind.video),
          prompt: 'x');
      // 等 POST 建任务 + 第一次轮询发出（超时即失败，不裸空转）。
      await ad.wait('GET', '/v1/videos/v9');
      svc.cancelActive();
      await expectLater(f, throwsA(_isMediaErr(MediaGenErrorKind.cancelled)));
      await Future<void>.delayed(const Duration(milliseconds: 20));
      expect(ad.saw('DELETE', '/v1/videos/v9'), isTrue,
          reason: '拿到 task id 后取消要尽力通知服务端');
      expect(svc.hasActive, isFalse,
          reason: '取消完必须归零，否则面板永远挂着「生成中」');
    });

    test('DELETE 不支持时退回 POST …/cancel，且失败静默', () async {
      final ad = _FakeAdapter({
        'POST /v1/videos': [_Reply.ok({'id': 'va', 'status': 'queued'})],
        'GET /v1/videos/va': [_Reply.hangReply()],
        'DELETE /v1/videos/va': [_Reply.conn()],
        'POST /v1/videos/va/cancel': [_Reply.conn()],
      });
      final svc = _svc(ad);
      final f = _gen(svc,
          kind: MediaKind.video,
          backend: _backend(),
          workflow: _workflow(MediaKind.video),
          prompt: 'x');
      await ad.wait('GET', '/v1/videos/va');
      svc.cancelActive();
      await expectLater(f, throwsA(_isMediaErr(MediaGenErrorKind.cancelled)),
          reason: '收尾请求失败绝不污染取消结论');
      await Future<void>.delayed(const Duration(milliseconds: 20));
      expect(ad.saw('POST', '/v1/videos/va/cancel'), isTrue);
    });
  });

  // =========================================================================
  group('音乐（端点与 workflow 字段可配 + 宽容解码）', () {
    test('形态一：顶层 b64_json → mus-<ts>-<seed>.wav', () async {
      final ad = _FakeAdapter({
        'POST /v1/audio/run': [_Reply.ok({'b64_json': _b64(_wavBytes())})],
      });
      final r = await _gen(
        _svc(ad),
        kind: MediaKind.music,
        backend: _backend(),
        workflow: _workflow(MediaKind.music),
        prompt: 'lo-fi 学习BGM',
        lyrics: '啦啦啦',
        seed: 21,
        durationSec: 30,
      );
      expect(RegExp(r'[/\\]mus-\d+-21\.wav$').hasMatch(r.paths.single), isTrue,
          reason: '实际 ${r.paths.single}');
      expect(File(r.paths.single).readAsBytesSync(), _wavBytes());
      final body = ad.last('POST', '/v1/audio/run').body;
      expect(body['workflow'], 'music', reason: 'Audio 页 workflow=music');
      expect(body['model'], 'ace-step-xl');
      expect(body['lyrics'], '啦啦啦');
      expect(body['duration'], 30);
      expect(r.meta['via'], 'b64_json');
      expect(r.durationSec, 30);
      expect(r.size, isNull, reason: '音乐不该带尺寸');
    });

    test('形态二：data[].b64（wav 魔数决定后缀）', () async {
      final ad = _FakeAdapter({
        'POST /v1/audio/run': [
          _Reply.ok({
            'data': [
              {'b64': _b64(_mp3Bytes())},
            ]
          })
        ],
      });
      final r = await _gen(_svc(ad),
          kind: MediaKind.music,
          backend: _backend(),
          workflow: _workflow(MediaKind.music),
          prompt: 'x',
          seed: 1);
      expect(r.paths.single, endsWith('.mp3'), reason: '魔数说了算');
      expect(File(r.paths.single).readAsBytesSync(), _mp3Bytes());
    });

    test('形态三：响应就是裸音频字节（audio/mpeg）', () async {
      final ad = _FakeAdapter({
        'POST /v1/audio/run': [_Reply.binary(_mp3Bytes(), 'audio/mpeg')],
      });
      final r = await _gen(_svc(ad),
          kind: MediaKind.music,
          backend: _backend(),
          workflow: _workflow(MediaKind.music),
          prompt: 'x',
          seed: 2);
      expect(r.paths.single, endsWith('.mp3'));
      expect(File(r.paths.single).readAsBytesSync(), _mp3Bytes());
      expect(r.meta['via'], '<body:原始字节>');
    });

    test('四路全失败 → decode 且报出响应顶层 key 列表', () async {
      final ad = _FakeAdapter({
        'POST /v1/audio/run': [
          _Reply.ok({'status': 'completed', 'ok': true, 'note': 'generated'}),
        ],
      });
      await expectLater(
        _gen(_svc(ad),
            kind: MediaKind.music,
            backend: _backend(),
            workflow: _workflow(MediaKind.music),
            prompt: 'x'),
        throwsA(predicate((MediaGenException e) =>
            e.kind == MediaGenErrorKind.decode &&
            e.message.contains('音乐产物') &&
            e.message.contains('响应顶层字段：[status, ok, note]'))),
      );
    });

    test('musicEndpoint 覆盖生效（/v1/audio/speech），workflow 字段也可改名', () async {
      final ad = _FakeAdapter({
        'POST /v1/audio/speech': [_Reply.ok({'audio': _b64(_wavBytes())})],
      });
      await _gen(
        _svc(ad),
        kind: MediaKind.music,
        backend: _backend(defaults: const {
          'music.model': 'speak-tts',
          'musicEndpoint': 'v1/audio/speech',
          'musicWorkflowField': 'mode',
          'musicWorkflowValue': 'speak',
        }),
        workflow: _workflow(MediaKind.music),
        prompt: '你好',
      );
      expect(ad.last('POST', '/v1/audio/speech').url, '$_base/v1/audio/speech',
          reason: '漏写前导 / 也要补上');
      final body = ad.last('POST', '/v1/audio/speech').body;
      expect(body['mode'], 'speak');
      expect(body.containsKey('workflow'), isFalse);
    });

    test('音乐也可能是任务型：拿 task id 后按 <musicEndpoint>/{id} 轮询', () async {
      final ad = _FakeAdapter({
        'POST /v1/audio/run': [_Reply.ok({'task_id': 'a1', 'status': 'queued'})],
        'GET /v1/audio/run/a1': [
          _Reply.ok({'task_id': 'a1', 'status': 'processing'}),
          _Reply.ok({
            'task_id': 'a1',
            'status': 'succeeded',
            'data': [
              {'audio': _b64(_wavBytes())},
            ]
          }),
        ],
      });
      final r = await _gen(_svc(ad),
          kind: MediaKind.music,
          backend: _backend(),
          workflow: _workflow(MediaKind.music),
          prompt: 'x',
          seed: 8);
      expect(r.meta['polls'], 2);
      expect(r.promptId, 'a1');
      expect(r.paths.single, endsWith('.wav'));
    });

    test('图生图输入：本地文件转 base64；文件不存在报 workflow', () async {
      final img = File('${tmp.path}/in.png')..writeAsBytesSync(_pngBytes());
      final ad = _FakeAdapter({
        'POST /v1/images/generations': [_Reply.ok({'data': [{'b64_json': _b64(_pngBytes())}]})],
      });
      final svc = _svc(ad);
      final r = await svc.generate(
        backend: _backend(),
        workflow: _workflow(MediaKind.image),
        kind: MediaKind.image,
        args: MediaGenArgs(prompt: 'x', inputImagePaths: [img.path]),
      );
      expect(r.paths, hasLength(1));
      expect(ad.last('POST', '/v1/images/generations').body['image'], _b64(_pngBytes()));
      await expectLater(
        svc.generate(
          backend: _backend(),
          workflow: _workflow(MediaKind.image),
          kind: MediaKind.image,
          args: MediaGenArgs(prompt: 'x', inputImagePaths: ['${tmp.path}/nope.png']),
        ),
        throwsA(_isMediaErr(MediaGenErrorKind.workflow, '输入图片不存在')),
      );
    });
 
    // 对称性守卫（2026-12-02）：ComfyUI 侧"工作流绑了 image 槽却没给图"是**抛错**的
    // （旧行为只塞一句 warning 就照发，用户和模型都看不出来出的是纯文生图）。
    // Unsloth 侧过去没这条 —— 绑了槽照样发 `image` 之外的字段，静默出一张新图。
    test('绑了 image 槽的工作流缺入参图 → 抛错，绝不静默退化纯文生图', () async {
      final ad = _FakeAdapter({
        'POST /v1/images/generations': [_Reply.ok({'data': [{'b64_json': _b64(_pngBytes())}]})],
      });
      final wfEdit = _workflow(
        MediaKind.image,
        name: 'Qwen 图生图改图',
        argBindings: const {
          'prompt': [
            ['0', 'prompt']
          ],
          'image': [
            ['0', 'image']
          ],
        },
      );
      await expectLater(
        _gen(_svc(ad), kind: MediaKind.image, backend: _backend(),
            workflow: wfEdit, prompt: '把她改成笑'),
        throwsA(_isMediaErr(MediaGenErrorKind.workflow, '需要入参图')),
        reason: '用户说"改图"却拿回一张无关的新图，是最难自查的一类错',
      );
      expect(ad.calls, isEmpty, reason: '既然要抛错，就必须**一个请求都不发**');
    });

    test('同样的工作流给了图就正常发（守卫不误伤正向路径）', () async {
      final img = File('${tmp.path}/in.png')..writeAsBytesSync(_pngBytes());
      final ad = _FakeAdapter({
        'POST /v1/images/generations': [_Reply.ok({'data': [{'b64_json': _b64(_pngBytes())}]})],
      });
      final wfEdit = _workflow(
        MediaKind.image,
        argBindings: const {
          'image': [
            ['0', 'image']
          ],
        },
      );
      final r = await _svc(ad).generate(
        backend: _backend(),
        workflow: wfEdit,
        kind: MediaKind.image,
        args: MediaGenArgs(prompt: 'x', inputImagePaths: [img.path]),
      );
      expect(r.paths, hasLength(1));
      expect(ad.last('POST', '/v1/images/generations').body['image'], _b64(_pngBytes()));
    });
  });

  // =========================================================================
  group('参数优先级与逃生舱（端到端打到请求体）', () {
    test('模型给的 > presets > defaults，尺寸档就近收敛并留原始宽高', () async {
      final ad = _FakeAdapter({
        'POST /v1/images/generations': [_Reply.ok({'data': [{'b64_json': _b64(_pngBytes())}]})],
      });
      final r = await _gen(
        _svc(ad),
        kind: MediaKind.image,
        backend: _backend(defaults: const {
          'image.model': 'from-defaults',
          'image.size': '512x512',
          'image.steps': 6,
          'seed': 111,
        }),
        workflow: _workflow(MediaKind.image, presets: const {
          'model': 'from-presets',
          'size': '1440x1440',
          'steps': 8,
          'seed': 222,
        }),
        prompt: 'x',
        seed: 333,
        width: 1000,
        height: 1000,
        count: 2,
      );
      final body = ad.last('POST', '/v1/images/generations').body;
      expect(body['model'], 'from-presets', reason: '模型层无 model 表态 → presets');
      expect(body['seed'], 333, reason: 'args 压过 presets/defaults');
      expect(body['size'], '1024x1024', reason: 'args 的 width/height 压过 presets.size');
      expect(body['steps'], 8, reason: 'presets 压过 defaults');
      expect(body['n'], 2);
      expect(r.meta['requestWidth'], 1000, reason: '原始宽高留痕，回显可比对');
      expect(r.meta['requestHeight'], 1000);
    });

    test('<kind>.body 逃生舱原样并进请求体（generic 后端靠它）', () async {
      final ad = _FakeAdapter({
        'POST /v1/custom/gen': [_Reply.ok({'data': [{'b64_json': _b64(_pngBytes())}]})],
      });
      await _gen(
        _svc(ad),
        kind: MediaKind.image,
        backend: _backend(defaults: const {
          'image.model': 'm',
          'imageEndpoint': '/v1/custom/gen',
          'image.body': {'adapter': 'lora-x', 'steps': 3},
        }),
        workflow: _workflow(MediaKind.image),
        prompt: 'x',
      );
      final body = ad.last('POST', '/v1/custom/gen').body;
      expect(body['adapter'], 'lora-x');
      expect(body['steps'], 3);
    });
  });

  // =========================================================================
  group('落盘布局（docsDirOverride）', () {
    test('documents/<kind>/YYYYMMDD 三介质各自目录', () async {
      final ymd = _ym(DateTime.now());
      final ad = _FakeAdapter({
        'POST /v1/images/generations': [_Reply.ok({'data': [{'b64_json': _b64(_pngBytes())}]})],
        'POST /v1/audio/run': [_Reply.ok({'b64_json': _b64(_wavBytes())})],
        'POST /v1/videos': [_Reply.ok({'status': 'completed', 'data': [{'b64_json': _b64(_mp4Bytes())}]})],
      });
      final svc = _svc(ad);
      final img = await _gen(svc,
          kind: MediaKind.image,
          backend: _backend(),
          workflow: _workflow(MediaKind.image),
          prompt: 'x',
          seed: 1);
      final mus = await _gen(svc,
          kind: MediaKind.music,
          backend: _backend(),
          workflow: _workflow(MediaKind.music),
          prompt: 'x',
          seed: 1);
      final vid = await _gen(svc,
          kind: MediaKind.video,
          backend: _backend(),
          workflow: _workflow(MediaKind.video),
          prompt: 'x',
          seed: 1);
      // 路径分隔符平台中立：Windows 落盘是反斜杠（服务侧 p.join 语义），
      // 断言不得写死 POSIX 的 '/'（2026-12-25 质量门 5 红判例）。
      final sep = Platform.pathSeparator;
      String under(String kind) => '${tmp.path}$sep$kind$sep$ymd';
      expect(img.paths.single, '${under('image')}$sep${img.paths.single.split(sep).last}');
      expect(mus.paths.single, startsWith('${under('music')}$sep' 'mus-'));
      expect(vid.paths.single, startsWith('${under('video')}$sep' 'vid-'));
      expect(Directory(under('image')).existsSync(), isTrue);
    });
  });

  // =========================================================================
  group('checkHealth：两段式，任何异常折算成结论，绝不抛', () {
    test('全连接失败 → reachable=false 且不抛', () async {
      final ad = _FakeAdapter({}, fallback: _Reply.conn());
      final h = await _svc(ad).checkHealth(_backend());
      expect(h.reachable, isFalse);
      expect(h.authorized, isFalse);
      expect(h.healthy, isFalse);
      expect(h.errorKind, MediaGenErrorKind.unreachable);
      expect(h.message, contains('不可达'));
      expect(ad.last('GET', '/api/health').headers.containsKey('Authorization'), isFalse,
          reason: '第一段免鉴权');
    });

    test('health 通 + models 401 → 可达但 authorized=false', () async {
      final ad = _FakeAdapter({
        'GET /api/health': [_Reply.ok({'ok': true})],
        'GET /v1/models': [_Reply.code(401, {'error': 'bad key'})],
      });
      final h = await _svc(ad).checkHealth(_backend());
      expect(h.reachable, isTrue);
      expect(h.authorized, isFalse);
      expect(h.systemOk, isTrue);
      expect(h.errorKind, MediaGenErrorKind.unauthorized);
      expect(h.message, contains('API key'));
      expect(ad.last('GET', '/v1/models').headers['Authorization'], 'Bearer sk-test');
    });

    test('health 404（网关没实现）不算不健康；models 200 → healthy', () async {
      final ad = _FakeAdapter({
        'GET /api/health': [_Reply.code(404, {'err': 'nope'})],
        'GET /v1/models': [
          _Reply.ok({
            'data': [
              {'id': 'qwen-image-2.1-turbo-Q5_K_M', 'task': 'text-to-image'},
            ]
          })
        ],
      });
      final h = await _svc(ad).checkHealth(_backend());
      expect(h.reachable, isTrue);
      expect(h.authorized, isTrue);
      expect(h.systemOk, isTrue, reason: '404 = 未实现该端点，不等于服务不健康');
      expect(h.healthy, isTrue);
      expect(h.message, contains('qwen-image'));
    });

    test('health 5xx → systemOk=false 并说明服务本身可能异常', () async {
      final ad = _FakeAdapter({
        'GET /api/health': [_Reply.code(503, {'err': 'loading'})],
        'GET /v1/models': [_Reply.ok({'data': []})],
      });
      final h = await _svc(ad).checkHealth(_backend());
      expect(h.reachable, isTrue);
      expect(h.systemOk, isFalse);
      expect(h.healthy, isFalse);
      expect(h.message, contains('503'));
    });

    test('适配器抛非 Dio 异常 → 仍折算结论，绝不抛', () async {
      final ad = _FakeAdapter({}, fallback: _Reply.boomMsg('插件层炸了'));
      final h = await _svc(ad).checkHealth(_backend());
      expect(h.reachable, isFalse);
      expect(h.message, isNotEmpty);
    });

    test('未启用/未配置 → notConfigured 且不发请求', () async {
      final ad = _FakeAdapter({});
      final h = await _svc(ad).checkHealth(_backend(baseUrl: '', enabled: false));
      expect(h.reachable, isFalse);
      expect(h.errorKind, MediaGenErrorKind.notConfigured);
      expect(ad.calls, isEmpty);
    });
  });

  // =========================================================================
  group('probe：/v1/models 按 task 分桶出能力矩阵', () {
    test('成功：分桶 + taskCounts + deviceName，capabilities 供面板勾选', () async {
      final ad = _FakeAdapter({
        'GET /v1/models': [
          _Reply.ok({
            'device': 'RTX 5060 Ti 16G',
            'data': [
              {'id': 'qwen-image-2.1-turbo-Q5_K_M', 'task': 'text-to-image'},
              {'id': 'ace-step-xl', 'task': 'music'},
              {'id': 'wan2.1-t2v', 'task': 'text-to-video'},
            ]
          })
        ],
      });
      final p = await _svc(ad).probe(_backend());
      expect(p.ok, isTrue);
      expect(p.deviceName, 'RTX 5060 Ti 16G');
      expect(p.modelCount, 3);
      expect(p.modelsFor(MediaKind.music), ['ace-step-xl']);
      expect(p.firstModelFor(MediaKind.video), 'wan2.1-t2v');
      expect(p.capabilities,
          [MediaCapability.image, MediaCapability.music, MediaCapability.video]);
      expect(p.taskCounts['text-to-video'], 1);
      expect(p.summary, contains('视频 1'));
      // 静态绑定一次：确认 UnslothProbe 确实**是**契约 MediaProbe（面板跨后端统一消费）。
      final MediaProbe contract = p;
      expect(contract.ok, isTrue);
      expect(contract.vramBytes, 0);
      expect(ad.last('GET', '/v1/models').headers['Authorization'], 'Bearer sk-test');
    });

    test('空列表 → ok=false + decode，不抛', () async {
      final ad = _FakeAdapter({
        'GET /v1/models': [_Reply.ok({'data': []})],
      });
      final p = await _svc(ad).probe(_backend());
      expect(p.ok, isFalse);
      expect(p.errorKind, MediaGenErrorKind.decode);
      expect(p.message, contains('手填'));
    });

    test('连接失败 → ok=false + unreachable，绝不抛', () async {
      final ad = _FakeAdapter({}, fallback: _Reply.conn());
      final p = await _svc(ad).probe(_backend());
      expect(p.ok, isFalse);
      expect(p.errorKind, MediaGenErrorKind.unreachable);
      expect(p.message, contains('Tailscale'));
    });

    test('未配置 → notConfigured 且不发请求', () async {
      final ad = _FakeAdapter({});
      final p = await _svc(ad).probe(_backend(baseUrl: ''));
      expect(p.ok, isFalse);
      expect(p.errorKind, MediaGenErrorKind.notConfigured);
      expect(ad.calls, isEmpty);
    });

    test('服务端 500 → ok=false + errorKind，绝不把异常抛给面板', () async {
      final ad = _FakeAdapter({
        'GET /v1/models': [_Reply.code(500, {'error': 'CUDA died'})],
      });
      final p = await _svc(ad).probe(_backend());
      expect(p.ok, isFalse);
      expect(p.errorKind, MediaGenErrorKind.serverBusy,
          reason: '5xx 是可重试的服务端异常，不是配置错');
      expect(p.message, isNotEmpty);
      expect(p.models, isEmpty);
    });
  });

  // =========================================================================
  // lead 追加口径：url 取件 / 溯源串 / generic 后端 / 瞬时性
  // =========================================================================

  group('补测：取件形态、溯源串、generic 后端、瞬时性', () {
    test('出图只给 url 不给 b64：跟随下载落盘，后缀按 content-type 收敛', () async {
      final ad = _FakeAdapter({
        'POST /v1/images/generations': [
          _Reply.ok({
            'data': [
              {'url': '/files/out/1.png'}
            ]
          })
        ],
        'GET /files/out/1.png': [_Reply.binary(_pngBytes(), 'image/png')],
      });
      final r = await _gen(
        _svc(ad),
        kind: MediaKind.image,
        backend: _backend(),
        workflow: _workflow(MediaKind.image),
        prompt: 'url 取件',
        seed: 11,
      );
      expect(r.paths, hasLength(1));
      expect(r.paths.first, endsWith('.png'));
      expect(await File(r.paths.first).exists(), isTrue, reason: '真落盘，不是只回个路径');
      expect(ad.saw('GET', '/files/out/1.png'), isTrue, reason: '相对 url 要拼上 baseUrl 再取');
      expect(ad.last('GET', '/files/out/1.png').url, startsWith(_base));
      expect(ad.last('GET', '/files/out/1.png').headers['Authorization'],
          'Bearer sk-test', reason: '自家 /files/ 也要鉴权，否则 401「生成了却取不回来」');
    });

    test('取件跳到第三方 CDN：绝不把 Bearer 发给别人家服务器', () async {
      final ad = _FakeAdapter({
        'POST /v1/videos': [
          _Reply.ok({'id': 'vc1', 'status': 'completed', 'url': 'https://cdn.example/y.mp4'})
        ],
        'GET https://cdn.example/y.mp4': [_Reply.binary(_mp4Bytes(), 'video/mp4')],
      });
      final r = await _gen(
        _svc(ad),
        kind: MediaKind.video,
        backend: _backend(),
        workflow: _workflow(MediaKind.video),
        prompt: 'x',
        seed: 5,
      );
      expect(r.paths, hasLength(1));
      final cdn = ad.calls.firstWhere((c) => c.url.startsWith('https://cdn.example'));
      expect(cdn.headers.containsKey('Authorization'), isFalse,
          reason: '密钥只发给同源，跨源取件带 Bearer 等于外送凭据');
      expect(ad.calls.first.headers['Authorization'], 'Bearer sk-test');
    });

    test('出图 b64 与 url 都缺 → decode（不许静默返回空 paths）', () async {
      final ad = _FakeAdapter({
        'POST /v1/images/generations': [
          _Reply.ok({
            'data': [
              {'revised_prompt': '我想了但没画'}
            ]
          })
        ],
      });
      final ex = await _errOf(_gen(
        _svc(ad),
        kind: MediaKind.image,
        backend: _backend(),
        workflow: _workflow(MediaKind.image),
        prompt: 'x',
      ));
      expect(ex.kind, MediaGenErrorKind.decode);
      expect(ex.message, contains('data'), reason: '要把响应顶层字段报出来，好定位藏在哪');
    });

    test('traceLine 溯源串含 model / size / seed（卡片照妖镜不许缺件）', () async {
      final ad = _FakeAdapter({
        'POST /v1/images/generations': [
          _Reply.ok({
            'data': [
              {'b64_json': _b64(_pngBytes())}
            ]
          })
        ],
      });
      final r = await _gen(
        _svc(ad),
        kind: MediaKind.image,
        backend: _backend(),
        workflow: _workflow(MediaKind.image),
        prompt: '一只柴犬',
        seed: 7,
        width: 1024,
        height: 1024,
      );
      final line = r.traceLine('一只柴犬');
      expect(line, contains('🎨 生图'));
      expect(line, contains('qwen-image-2.1-turbo-Q5_K_M'), reason: '没模型名就查不到是谁画的');
      expect(line, contains('1024x1024'));
      expect(line, contains('seed 7'), reason: '没 seed 就复现不了');
      expect(line, contains('一只柴犬'));
      expect(r.seed, 7);
      expect(r.size, '1024x1024');
      expect(r.model, 'qwen-image-2.1-turbo-Q5_K_M');
      expect(r.backendId, 'b1');
      expect(r.kind, MediaKind.image);
    });

    test('轮询超时 → timeout 且 isTransient==true（上层据此决定要不要重试）',
        () async {
      final ad = _FakeAdapter({
        'POST /v1/videos': [_Reply.ok({'id': 'vt1', 'status': 'queued'})],
        'GET /v1/videos/vt1': [_Reply.ok({'status': 'in_progress'})],
      });
      final ex = await _errOf(_gen(
        _svc(ad),
        kind: MediaKind.video,
        backend: _backend(
            jobTimeouts: const {MediaKind.video: Duration(milliseconds: 1)}),
        workflow: _workflow(MediaKind.video),
        prompt: 'x',
        seed: 1,
      ));
      expect(ex.kind, MediaGenErrorKind.timeout);
      expect(ex.isTransient, isTrue, reason: '超时是暂时性的，重试可能成');
      expect(ex.message, contains('已轮询'), reason: '要告诉用户轮了几次，别像没干活');
    });

    test('鉴权：任务型端点的建任务与**每次轮询**都带 Bearer（漏一次就 401）', () async {
      final ad = _FakeAdapter({
        'POST /v1/videos': [
          _Reply.ok({'id': 'vh1', 'status': 'queued'}),
          _Reply.ok({'id': 'vh1', 'status': 'in_progress'}),
          _Reply.ok({'id': 'vh1', 'status': 'completed', 'url': 'https://x/y.mp4'}),
        ],
        'GET /v1/videos/vh1': [
          _Reply.ok({'status': 'in_progress'}),
          _Reply.ok({'status': 'completed', 'url': 'https://cdn/y.mp4'}),
        ],
        'GET https://cdn/y.mp4': [_Reply.binary(_mp4Bytes(), 'video/mp4')],
      });
      final r = await _gen(
        _svc(ad),
        kind: MediaKind.video,
        backend: _backend(),
        workflow: _workflow(MediaKind.video),
        prompt: 'x',
        seed: 2,
      );
      expect(r.paths, hasLength(1));
      // 建任务与**每一次**轮询都要带密钥：轮询漏一次，任务还在跑却被判 401，
      // 用户看到的就是「跑了一半报错」。
      final api = ad.calls
          .where((c) => c.method == 'POST' || c.path.startsWith('/v1/videos/'))
          .toList();
      expect(api.length, greaterThanOrEqualTo(3), reason: '建任务 + 两次轮询');
      for (final c in api) {
        expect(c.headers['Authorization'], 'Bearer sk-test',
            reason: '${c.method} ${c.path} 漏了鉴权头');
      }
      expect(ad.calls.first.headers['Authorization'], 'Bearer sk-test');
    });

    test('generic 后端：模型名从 backend.defaults 取到就能提交', () async {
      final ad = _FakeAdapter({
        'POST /v1/images/generations': [
          _Reply.ok({
            'data': [
              {'b64_json': _b64(_pngBytes())}
            ]
          })
        ],
      });
      final r = await _gen(
        _svc(ad),
        kind: MediaKind.image,
        backend: _backend(
          kind: MediaBackendKind.generic,
          defaults: const {'image.model': 'some-router-model'},
        ),
        workflow: _workflow(MediaKind.image),
        prompt: 'generic 也能跑',
      );
      expect(r.paths, hasLength(1));
      expect(ad.last('POST', '/v1/images/generations').body['model'],
          'some-router-model');
    });

    test('generic 后端：缺模型名 → 文案点名「未配置默认模型名」并给可行动入口',
        () async {
      final ad = _FakeAdapter({});
      final ex = await _errOf(_gen(
        _svc(ad),
        kind: MediaKind.image,
        backend: _backend(kind: MediaBackendKind.generic, defaults: const {}),
        workflow: _workflow(MediaKind.image),
        prompt: 'x',
      ));
      expect(ex.kind, MediaGenErrorKind.notConfigured);
      expect(ex.message, contains('该后端未配置'));
      expect(ex.message, contains('默认模型名'));
      expect(ex.message, contains('媒体后端面板'));
      expect(ex.message, contains('家里 geekpro · Unsloth'), reason: '要说清是哪台后端');
      expect(ex.message, contains('allowEmptyModel'), reason: '给出免模型的逃生舱写法');
      expect(ad.calls, isEmpty, reason: '没模型名就别发请求浪费一轮 400');
    });

    test('generic 后端 + allowEmptyModel:true → 照样提交且请求体不带 model',
        () async {
      final ad = _FakeAdapter({
        'POST /v1/images/generations': [
          _Reply.ok({
            'data': [
              {'b64_json': _b64(_pngBytes())}
            ]
          })
        ],
      });
      final r = await _gen(
        _svc(ad),
        kind: MediaKind.image,
        backend: _backend(
          kind: MediaBackendKind.generic,
          defaults: const {'allowEmptyModel': true},
        ),
        workflow: _workflow(MediaKind.image),
        prompt: '没有模型名的壳服务',
      );
      expect(r.paths, hasLength(1));
      expect(r.model, isNull);
      expect(ad.last('POST', '/v1/images/generations').body.containsKey('model'),
          isFalse, reason: '空串模型比不发更坏：服务端会拿空串去查表');
    });

    test('unsloth 后端不许拿 allowEmptyModel 糊弄：模型名仍是必填', () async {
      final ad = _FakeAdapter({});
      final ex = await _errOf(_gen(
        _svc(ad),
        kind: MediaKind.image,
        backend: _backend(defaults: const {'allowEmptyModel': true}),
        workflow: _workflow(MediaKind.image),
        prompt: 'x',
      ));
      expect(ex.kind, MediaGenErrorKind.notConfigured);
      expect(ex.message.contains('allowEmptyModel'), isFalse,
          reason: 'unsloth 本体给这个提示只会诱导用户配错');
      expect(ad.calls, isEmpty);
    });
  });
}

String _ym(DateTime d) =>
    '${d.year}${d.month.toString().padLeft(2, '0')}${d.day.toString().padLeft(2, '0')}';
