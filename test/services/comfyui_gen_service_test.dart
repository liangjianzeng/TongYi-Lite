// ComfyUI 主接入服务单测（全离线，假 HttpClientAdapter，一条真请求都不发）。
//
// 为什么全部压在这一层：真机联调只能验「通了」，验不了「参数填对了没有」——
// ComfyUI 对绑定填错**不报错，只是参数没生效**（seed/尺寸照旧出图）。所以
// 提交体里的节点最终值、meta['applied'] 回显、产物挑选、取消通知，必须在这里
// 逐条钉死；真机那侧只做端到端确认。
//
// 覆盖：提交→轮询→取件主链路 / 400 node_errors 折算 / 轮询超时 / 挑不到产物 /
// outputNodeIds 过滤 / 参数优先级（模型 > presets > defaults）/ 类型收敛 /
// 真进度才报 / 取消（interrupt + queue + cancelled）/ 单飞队列 / checkHealth
// 与 probe 任何失败都只出结论不抛 / uploadImage multipart。
import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:dio/dio.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:tongyi_lite/models/media_backend.dart';
import 'package:tongyi_lite/services/comfyui_gen_service.dart';

// ---------------------------------------------------------------------------
// 假适配器：按 (method, path, 同路径第几次) 出脚本应答，并完整记录请求。
// ---------------------------------------------------------------------------

class _Call {
  _Call(this.method, this.path, this.query, this.body, this.headers);
  final String method;
  final String path;
  final Map<String, String> query;
  final String body;
  final Map<String, dynamic> headers;

  Map<String, dynamic> get jsonBody => body.isEmpty
      ? const {}
      : Map<String, dynamic>.from(jsonDecode(body) as Map);

  /// 请求头大小写不敏感取（dio 的 headers 是 case-insensitive map，
  /// content-type 由 dio 自己写成小写，别拿字面量键去赌）。
  String? header(String name) {
    for (final e in headers.entries) {
      if (e.key.toLowerCase() == name.toLowerCase()) return '${e.value}';
    }
    return null;
  }

  bool get hasAuth => header('authorization') != null;

  @override
  String toString() => '$method $path';
}

class _Reply {
  const _Reply(this.status, this.body, {this.rawBytes}) : _raw = null;

  /// 非 JSON 响应体（nginx 的 HTML 错误页就是这种）：给原始文本，
  /// 让 dio 按 plain 返回 String，而不是硬套 JSON 解码炸在解析里。
  const _Reply.raw(this.status, String text)
      : body = '',
        rawBytes = null,
        _raw = text;

  final int status;
  final String body;
  final List<int>? rawBytes;
  final String? _raw;

  List<int> get bytes => rawBytes ?? utf8.encode(_raw ?? body);
  bool get asJson => rawBytes == null && _raw == null;
}

_Reply jsonReply(Object? obj, [int status = 200]) => _Reply(status, jsonEncode(obj));
_Reply bytesReply(List<int> bytes) => _Reply(200, '', rawBytes: bytes);
_Reply htmlReply(String html, [int status = 200]) => _Reply.raw(status, html);
_Reply none([int status = 200]) => _Reply(status, '{}');

/// 网络层故障（连接失败/超时），在 onCall 里 `return` 它即可。
class _NetFail {
  const _NetFail(this.type);
  final DioExceptionType type;
}

/// 应答脚本：返回 _Reply / _NetFail，或返回 Future<_Reply>（卡住在飞请求用）。
typedef _Responder = Object Function(_Call call, int samePathIndex);

class _FakeAdapter implements HttpClientAdapter {
  _FakeAdapter(this.onCall);

  final _Responder onCall;
  final List<_Call> calls = [];
  List<String> get paths => calls.map((c) => '${c.method} ${c.path}').toList();

  @override
  Future<ResponseBody> fetch(RequestOptions options,
      Stream<Uint8List>? requestStream, Future<dynamic>? cancelFuture) async {
    var body = '';
    if (requestStream != null) {
      try {
        final chunks = <int>[];
        await for (final c in requestStream) {
          chunks.addAll(c);
        }
        body = utf8.decode(chunks, allowMalformed: true);
      } catch (_) {
        body = '';
      }
    }
    final call = _Call(
      options.method,
      options.uri.path,
      options.uri.queryParameters,
      body,
      Map<String, dynamic>.of(options.headers),
    );
    calls.add(call);
    final idx =
        calls.where((c) => c.method == call.method && c.path == call.path).length;
    final reply = await onCall(call, idx - 1);
    if (reply is _NetFail) {
      throw DioException(
        type: reply.type,
        requestOptions: options,
        message: 'fake ${reply.type.name}',
      );
    }
    final r = reply as _Reply;
    return ResponseBody.fromBytes(r.bytes, r.status, headers: {
      HttpHeaders.contentTypeHeader: [
        r.asJson ? 'application/json' : 'application/octet-stream'
      ],
    });
  }

  @override
  void close({bool force = false}) {}
}

// ---------------------------------------------------------------------------
// 测试夹具
// ---------------------------------------------------------------------------

/// 一张够真的 SDXL 风格 API 图：checkpoint / 正负提示词 / 空潜图 / KSampler /
/// 两个 SaveImage（用来验 outputNodeIds 过滤）。
Map<String, dynamic> _graph() => {
      '3': {
        'class_type': 'CheckpointLoaderSimple',
        'inputs': {'ckpt_name': 'old.safetensors'}
      },
      '6': {
        'class_type': 'CLIPTextEncode',
        'inputs': {'text': '占位正提示', 'clip': ['3', 1]}
      },
      '7': {
        'class_type': 'CLIPNegativeEncode',
        'inputs': {'text': '旧负提示'}
      },
      '9': {
        'class_type': 'EmptyLatentImage',
        'inputs': {'width': 512, 'height': 512, 'batch_size': 1}
      },
      '10': {
        'class_type': 'KSampler',
        'inputs': {
          'seed': 0,
          'steps': 20,
          'cfg': 5.0,
          'sampler_name': 'euler', // 没绑定的参数：不许被改坏
          'denoise': 1.0
        }
      },
      '12': {
        'class_type': 'SaveImage',
        'inputs': {'filename_prefix': 'ComfyUI', 'images': ['11', 0]}
      },
      '13': {
        'class_type': 'SaveImage',
        'inputs': {'filename_prefix': 'Other', 'images': ['11', 0]}
      },
    };

Map<String, List<List<String>>> _bindings() => {
      'prompt': [
        ['6', 'text']
      ],
      'negative': [
        ['7', 'text']
      ],
      'model': [
        ['3', 'ckpt_name']
      ],
      'seed': [
        ['10', 'seed']
      ],
      'steps': [
        ['10', 'steps']
      ],
      'cfg': [
        ['10', 'cfg']
      ],
      'width': [
        ['9', 'width']
      ],
      'height': [
        ['9', 'height']
      ],
    };

MediaBackend _backend({
  Map<String, dynamic> defaults = const {},
  Map<MediaKind, Duration> jobTimeouts = const {},
  String apiKey = 'sk-test',
  String baseUrl = 'http://127.0.0.1:8188/',
  String id = 'b1',
}) =>
    MediaBackend(
      id: id,
      name: '家里 4090 · ComfyUI',
      kind: MediaBackendKind.comfyui,
      baseUrl: baseUrl,
      apiKey: apiKey,
      defaults: defaults,
      jobTimeouts: jobTimeouts,
    );

/// 「没传」与「显式传 null」必须分得开：写 `workflowJson ?? _graph()` 会把显式的
/// null（= 这条工作流没有节点图，本该被服务端的闸拦下）悄悄换成默认图，那条 case
/// 就永远测不到闸本身。故用哨兵区分两种情况。
const Object _unsetGraph = Object();

MediaWorkflow _workflow({
  MediaKind kind = MediaKind.image,
  Map<String, dynamic> presets = const {},
  List<String> outputNodeIds = const [],
  Map<String, List<List<String>>>? argBindings,
  Object? workflowJson = _unsetGraph,
  String backendId = 'b1',
}) =>
    MediaWorkflow(
      id: 'w1',
      name: '海报·竖版',
      backendId: backendId,
      kind: kind,
      workflowJson: identical(workflowJson, _unsetGraph)
          ? _graph()
          : (workflowJson is Map<String, dynamic> ? workflowJson : null),
      argBindings: argBindings ?? _bindings(),
      presets: presets,
      outputNodeIds: outputNodeIds,
    );

MediaGenArgs _args({
  String prompt = '一只柴犬',
  String? negative,
  String? lyrics,
  String? model,
  int? seed,
  int? width,
  int? height,
  int? steps,
  double? cfg,
  double? durationSec,
  int? fps,
  int? count,
  List<String> inputImagePaths = const [],
  void Function(double, double)? onProgress,
}) =>
    MediaGenArgs(
      prompt: prompt,
      negative: negative,
      lyrics: lyrics,
      model: model,
      seed: seed,
      width: width,
      height: height,
      steps: steps,
      cfg: cfg,
      durationSec: durationSec,
      fps: fps,
      count: count,
      inputImagePaths: inputImagePaths,
      onProgress: onProgress,
    );

/// 完成态的 history 应答：outputs + status + 回读用的 prompt 包
/// （`[编号, prompt_id, 图, extra_data]`，真实 seed 在 extra_data 里）。
Map<String, dynamic> _completedHistory({
  Map<String, dynamic>? outputs,
  Map<String, dynamic>? extraData,
  Map<String, dynamic>? status,
  String promptId = 'pid-1',
}) =>
    {
      promptId: {
        'outputs': outputs ??
            {
              '12': {
                'images': [
                  {
                    'filename': 'ComfyUI_00001_.png',
                    'subfolder': '',
                    'type': 'output'
                  },
                  {
                    'filename': 'ComfyUI_00002_.png',
                    'subfolder': 'out',
                    'type': 'output'
                  },
                ]
              }
            },
        'status': status ?? {'status_str': 'success', 'completed': true},
        'prompt': [
          1,
          promptId,
          {
            '10': {
              'class_type': 'KSampler',
              'inputs': {'seed': 777, 'steps': 25}
            }
          },
          extraData ?? {'seed': 777},
        ],
      }
    };

/// 标准的「提交 → 首轮未完成 → 次轮完成 → 取件」脚本。
_Responder successScript({
  int pendingPolls = 1,
  Map<String, dynamic>? outputs,
  List<int> Function(int index)? bytes,
}) {
  return (call, i) {
    if (call.method == 'POST' && call.path == '/prompt') {
      return jsonReply({'prompt_id': 'pid-1'});
    }
    if (call.method == 'GET' && call.path == '/prompt') {
      return jsonReply({
        'exec_info': {'queue_remaining': 0}
      });
    }
    if (call.path.startsWith('/history/')) {
      return i < pendingPolls
          ? jsonReply({})
          : jsonReply(_completedHistory(outputs: outputs));
    }
    if (call.path == '/view') {
      return bytesReply(bytes != null ? bytes(i) : [0x89, 0x50, 0x4e, 0x47, i]);
    }
    return none();
  };
}

Future<Object?> _failureOf(Future<MediaGenResult> f) =>
    f.then<Object?>((_) => null).catchError((Object e) => e);

Future<Object?> _failureOf2<T>(Future<T> f) =>
    f.then<Object?>((_) => null).catchError((Object e) => e);

void main() {
  late Directory docs;

  setUp(() {
    docs = Directory.systemTemp.createTempSync('comfyui_docs');
    ComfyuiGenService.docsDirOverride = () async => docs;
  });
  tearDown(() {
    ComfyuiGenService.docsDirOverride = null;
    if (docs.existsSync()) docs.deleteSync(recursive: true);
  });

  /// 被测服务：轮询压到 1ms（生产是 1.5s 起、指数退避封顶 5s，常量另测）。
  ComfyuiGenService make(
    _FakeAdapter adapter, {
    Duration pollInterval = const Duration(milliseconds: 1),
    Duration pollMaxInterval = const Duration(milliseconds: 2),
    bool clearQueueOnCancel = true,
  }) =>
      ComfyuiGenService(
        dio: Dio(BaseOptions(connectTimeout: const Duration(seconds: 1)))
          ..httpClientAdapter = adapter,
        pollInterval: pollInterval,
        pollMaxInterval: pollMaxInterval,
        clearQueueOnCancel: clearQueueOnCancel,
      );

  Map<String, dynamic> submittedGraph(_FakeAdapter adapter) {
    final c = adapter.calls.firstWhere(
      (c) => c.method == 'POST' && c.path == '/prompt',
      orElse: () => throw StateError('没有发出 POST /prompt'),
    );
    return c.jsonBody['prompt'] as Map<String, dynamic>;
  }

  // =========================================================================
  group('提交 → 轮询 → 取件 主链路', () {
    test('跑通全流程：落盘、结果字段、meta[applied] 全对', () async {
      final adapter = _FakeAdapter(successScript());
      final r = await make(adapter).generate(
        backend: _backend(),
        workflow: _workflow(presets: const {'model': 'old.safetensors'}),
        kind: MediaKind.image,
        args: _args(
            negative: '模糊',
            seed: 42,
            width: 1024,
            height: 768,
            steps: 25,
            cfg: 7.5),
      );

      // ---- 提交体：节点图里必须是最终值（绑定真生效的硬证据）----
      final submit =
          adapter.calls.firstWhere((c) => c.method == 'POST' && c.path == '/prompt');
      expect(submit.header('authorization'), 'Bearer sk-test');
      expect(submit.header('content-type'), contains('application/json'),
          reason: 'ComfyUI 的 /prompt 只认 JSON body');
      final sent = submit.jsonBody;
      expect(sent['client_id'], isA<String>());
      expect((sent['client_id'] as String).length, greaterThan(10));
      final g = sent['prompt'] as Map<String, dynamic>;
      expect(g['6']['inputs']['text'], '一只柴犬');
      expect(g['7']['inputs']['text'], '模糊');
      expect(g['9']['inputs']['width'], 1024);
      expect(g['9']['inputs']['height'], 768);
      expect(g['10']['inputs']['seed'], 42);
      expect(g['10']['inputs']['steps'], 25);
      expect(g['10']['inputs']['cfg'], 7.5);
      expect(g['3']['inputs']['ckpt_name'], 'old.safetensors');
      // 没绑定的字段原样保留、连线不许被写成字面值。
      expect(g['10']['inputs']['sampler_name'], 'euler');
      expect(g['12']['inputs']['images'], ['11', 0]);

      // ---- 轮询与取件的请求形状 ----
      expect(adapter.paths, contains('GET /history/pid-1'));
      final view = adapter.calls.where((c) => c.path == '/view').toList();
      expect(view, hasLength(2));
      expect(view[0].query['filename'], 'ComfyUI_00001_.png');
      expect(view[0].query['type'], 'output');
      expect(view[1].query['subfolder'], 'out');

      // ---- 落盘：<docs>/<kind>/YYYYMMDD/，保留服务端原名 ----
      expect(r.paths, hasLength(2));
      for (final path in r.paths) {
        expect(File(path).existsSync(), isTrue, reason: '产物必须真落盘');
        expect(path, startsWith(docs.path));
      }
      final dayDirPath = pDirname(r.paths.first);
      expect(pBasename(dayDirPath), matches(RegExp(r'^\d{8}$')),
          reason: '日期子目录 YYYYMMDD');
      expect(pBasename(pDirname(dayDirPath)), 'image',
          reason: '介质目录 image/music/video');
      expect(File(r.paths.first).parent.listSync().whereType<File>(), hasLength(2));
      expect(pBasename(r.paths[0]), contains('ComfyUI_00001_'),
          reason: '保留服务端原名，排障时能在 output 目录对上号');
      expect(pBasename(r.paths[0]), contains('pid-1'), reason: '带 prompt_id 防覆盖');

      // ---- 结果字段 ----
      expect(r.kind, MediaKind.image);
      expect(r.backendId, 'b1');
      expect(r.workflowId, 'w1');
      expect(r.promptId, 'pid-1');
      expect(r.seed, 777, reason: '以 history 回读的真实 seed 为准，不是请求值');
      expect(r.meta['seedSource'], 'history');
      expect(r.size, '1024x768');
      expect(r.ms, greaterThanOrEqualTo(0));
      expect(r.model, 'old.safetensors');
      expect(r.traceLine('一只柴犬'), contains('生图'));

      // ---- 照妖镜：实际生效值必须回显（值按节点原类型给，不是字符串）----
      final applied = r.meta['applied'] as Map<String, dynamic>;
      expect(applied['prompt'], ['6', 'text', '一只柴犬']);
      expect(applied['seed'], ['10', 'seed', 42]);
      expect(applied['width'], ['9', 'width', 1024]);
      expect(applied['cfg'], ['10', 'cfg', 7.5]);
      expect(applied['model'], ['3', 'ckpt_name', 'old.safetensors']);
      expect(r.meta['outputs'], ['ComfyUI_00001_.png', 'ComfyUI_00002_.png']);
      expect(r.meta['workflowName'], '海报·竖版');
    });

    test('填充不污染原工作流对象（fillComfyuiWorkflow 是纯函数）', () async {
      final wf = _workflow();
      final adapter = _FakeAdapter(successScript());
      await make(adapter).generate(
        backend: _backend(),
        workflow: wf,
        kind: MediaKind.image,
        args: _args(seed: 99, width: 768, height: 768, steps: 30, cfg: 8.0),
      );
      expect(wf.workflowJson!['9']['inputs']['width'], 512,
          reason: 'workflowJson 是只读快照，不能被写坏');
      expect(wf.workflowJson!['9']['inputs']['height'], 512);
      expect(wf.workflowJson!['10']['inputs']['seed'], 0);
      expect(wf.workflowJson!['10']['inputs']['steps'], 20);
      expect(wf.workflowJson!['6']['inputs']['text'], '占位正提示');
    });

    test('真实 seed 优先从 history 回读；读不到才回落请求值并标注来源', () async {
      // 回读图里 KSampler 的 seed 是 1234（覆盖请求里的 42）。
      final adapter = _FakeAdapter((call, i) {
        if (call.method == 'POST' && call.path == '/prompt') {
          return jsonReply({'prompt_id': 'pid-1'});
        }
        if (call.path.startsWith('/history/')) {
          return jsonReply({
            'pid-1': {
              'outputs': {
                '12': {
                  'images': [
                    {'filename': 'a.png', 'subfolder': '', 'type': 'output'}
                  ]
                }
              },
              'status': {'completed': true},
              'prompt': [
                1,
                'pid-1',
                {
                  '10': {
                    'class_type': 'KSampler',
                    'inputs': {'noise_seed': 1234}
                  }
                },
                {}
              ],
            }
          });
        }
        return bytesReply([1]);
      });
      final r = await make(adapter).generate(
        backend: _backend(),
        workflow: _workflow(),
        kind: MediaKind.image,
        args: _args(seed: 42),
      );
      expect(r.seed, 1234, reason: 'noise_seed 也认');
      expect(r.meta['seedSource'], 'history');

      // 没有任何回读来源时回落请求值，并在 meta 里说清来源（不冒充服务端确认）。
      final adapter2 = _FakeAdapter((call, i) {
        if (call.method == 'POST' && call.path == '/prompt') {
          return jsonReply({'prompt_id': 'pid-1'});
        }
        if (call.path.startsWith('/history/')) {
          // 只有 outputs + status，没有 prompt/extra_data 可回读。
          return jsonReply({
            'pid-1': {
              'outputs': {
                '12': {
                  'images': [
                    {'filename': 'b.png', 'subfolder': '', 'type': 'output'}
                  ]
                }
              },
              'status': {'completed': true}
            }
          });
        }
        return bytesReply([1]);
      });
      final r2 = await make(adapter2).generate(
        backend: _backend(),
        workflow: _workflow(),
        kind: MediaKind.image,
        args: _args(seed: 7),
      );
      expect(r2.seed, 7);
      expect(r2.meta['seedSource'], 'request');
    });

    test('轮询节奏常量是 1.5s 起、指数退避封顶 5s', () {
      expect(ComfyuiGenService.kPollInterval, const Duration(milliseconds: 1500));
      expect(ComfyuiGenService.kPollMaxInterval, const Duration(milliseconds: 5000));
    });

    test('POST /prompt 400 带 node_errors → workflow 错且不发后续请求', () async {
      final adapter = _FakeAdapter((call, i) => jsonReply({
            'error': 'value_not_in_list',
            'error_message': 'checkpoint 不存在',
            'type': 'invalid_prompt',
            'node_errors': {
              '3': {
                'errors': [
                  {
                    'type': 'value_not_in_list',
                    'detail': 'not in list: nope.safetensors'
                  }
                ]
              }
            }
          }, 400));
      final err = await _failureOf(make(adapter).generate(
        backend: _backend(),
        workflow: _workflow(),
        kind: MediaKind.image,
        args: _args(),
      ));
      final ex = err as MediaGenException;
      expect(ex.kind, MediaGenErrorKind.workflow);
      expect(ex.message, contains('HTTP 400'));
      expect(ex.message, contains('invalid_prompt'));
      expect(ex.message, contains('节点 3'));
      expect(ex.message, contains('not in list'));
      expect(ex.message, contains('下一步'), reason: '本仓纪律：文案必须带下一步动作');
      expect(ex.isTransient, isFalse, reason: '改图才是出路，重试无用');
      // 最高频失败面：**后续请求一个都不许发**。
      expect(adapter.calls, hasLength(1));
      expect(adapter.paths, ['POST /prompt']);
    });

    test('400 返回 HTML（反向代理）也不崩，仍报 workflow', () async {
      final adapter =
          _FakeAdapter((call, i) => htmlReply('<html>502 Bad Gateway</html>', 400));
      final err = await _failureOf(make(adapter).generate(
        backend: _backend(),
        workflow: _workflow(),
        kind: MediaKind.image,
        args: _args(),
      ));
      expect((err as MediaGenException).kind, MediaGenErrorKind.workflow);
    });

    test('提交成功但没有 prompt_id → decode', () async {
      final adapter = _FakeAdapter((call, i) => jsonReply({'ok': true}));
      final err = await _failureOf(make(adapter).generate(
        backend: _backend(),
        workflow: _workflow(),
        kind: MediaKind.image,
        args: _args(),
      ));
      expect((err as MediaGenException).kind, MediaGenErrorKind.decode);
    });

    test('401 → unauthorized 且文案指到密钥处', () async {
      final adapter = _FakeAdapter((c, i) => jsonReply({'error': 'unauthorized'}, 401));
      final err = await _failureOf(make(adapter).generate(
        backend: _backend(),
        workflow: _workflow(),
        kind: MediaKind.image,
        args: _args(),
      ));
      final ex = err as MediaGenException;
      expect(ex.kind, MediaGenErrorKind.unauthorized);
      expect(ex.message, contains('密钥'));
    });

    test('429 → serverBusy（瞬态，工具层不许自作聪明换后端）', () async {
      final adapter = _FakeAdapter((c, i) => jsonReply({'error': 'busy'}, 429));
      final err = await _failureOf(make(adapter).generate(
        backend: _backend(),
        workflow: _workflow(),
        kind: MediaKind.image,
        args: _args(),
      ));
      final ex = err as MediaGenException;
      expect(ex.kind, MediaGenErrorKind.serverBusy);
      expect(ex.isTransient, isTrue);
    });

    test('连接失败 → unreachable，文案带端口与 Tailscale 指引', () async {
      final adapter =
          _FakeAdapter((c, i) => const _NetFail(DioExceptionType.connectionError));
      final err = await _failureOf(make(adapter).generate(
        backend: _backend(),
        workflow: _workflow(),
        kind: MediaKind.image,
        args: _args(),
      ));
      final ex = err as MediaGenException;
      expect(ex.kind, MediaGenErrorKind.unreachable);
      expect(ex.message, contains('8188'));
      expect(ex.message, contains('Tailscale'));
      expect(ex.isTransient, isTrue);
    });

    test('没有 key 的后端一个 Authorization 头都不发', () async {
      final adapter = _FakeAdapter(successScript());
      await make(adapter).generate(
        backend: _backend(apiKey: ''),
        workflow: _workflow(),
        kind: MediaKind.image,
        args: _args(),
      );
      expect(adapter.calls, isNotEmpty);
      for (final c in adapter.calls) {
        expect(c.hasAuth, isFalse, reason: '$c 带了鉴权头');
      }
    });

    test('执行期 execution_error → workflow 错（不再空转轮询）', () async {
      final adapter = _FakeAdapter((call, i) => call.path.startsWith('/history/')
          ? jsonReply({
              'pid-1': {
                'outputs': {},
                'status': {
                  'status_str': 'error',
                  'completed': false,
                  'messages': [
                    [
                      'execution_error',
                      {
                        'node_id': '10',
                        'class_type': 'KSampler',
                        'exception_type': 'OutOfMemory',
                        'exception_message': 'CUDA out of memory'
                      }
                    ]
                  ]
                }
              }
            })
          : jsonReply({'prompt_id': 'pid-1'}));
      final err = await _failureOf(make(adapter).generate(
        backend: _backend(),
        workflow: _workflow(),
        kind: MediaKind.image,
        args: _args(),
      ));
      final ex = err as MediaGenException;
      expect(ex.kind, MediaGenErrorKind.workflow);
      expect(ex.message, contains('节点 10'));
      expect(ex.message, contains('CUDA out of memory'));
      expect(ex.message, contains('下一步'));
    });
  });

  // =========================================================================
  group('超时与产物挑选', () {
    test('轮询超时 → timeout，文案含介质名、排队数与可操作建议', () async {
      final adapter = _FakeAdapter((call, i) {
        if (call.method == 'POST' && call.path == '/prompt') {
          return jsonReply({'prompt_id': 'pid-1'});
        }
        if (call.method == 'GET' && call.path == '/prompt') {
          return jsonReply({
            'exec_info': {'queue_remaining': 3}
          });
        }
        return jsonReply({}); // history 永远没结果
      });
      final err = await _failureOf(make(adapter).generate(
        backend: _backend(
            jobTimeouts: const {MediaKind.image: Duration(milliseconds: 150)}),
        workflow: _workflow(),
        kind: MediaKind.image,
        args: _args(),
      ));
      final ex = err as MediaGenException;
      expect(ex.kind, MediaGenErrorKind.timeout);
      expect(ex.message, contains('图片'), reason: '介质名必须在文案里（图/音乐/视频）');
      expect(ex.message, contains('超时'));
      expect(ex.message, contains('还排着 3 个任务'));
      expect(ex.message, contains('prompt_id pid-1'));
      expect(ex.message, contains('下一步'));
      expect(ex.isTransient, isTrue);
    });

    test('后端介质默认预算：图 5 分钟 / 乐 10 分钟 / 视 20 分钟', () {
      final b = _backend();
      expect(b.jobTimeoutFor(MediaKind.image), const Duration(minutes: 5));
      expect(b.jobTimeoutFor(MediaKind.music), const Duration(minutes: 10));
      expect(b.jobTimeoutFor(MediaKind.video), const Duration(minutes: 20));
    });

    test('产物挑不到 → decode 且文案点到 SaveImage/SaveAudio/SaveVideo', () async {
      final adapter = _FakeAdapter((call, i) {
        if (call.method == 'POST' && call.path == '/prompt') {
          return jsonReply({'prompt_id': 'pid-1'});
        }
        if (call.path.startsWith('/history/')) {
          return jsonReply({
            'pid-1': {
              'outputs': {
                '12': {'text': ['x']} // 有节点，但没有本介质的键
              },
              'status': {'status_str': 'success', 'completed': true}
            }
          });
        }
        return none();
      });
      final err = await _failureOf(make(adapter).generate(
        backend: _backend(),
        workflow: _workflow(),
        kind: MediaKind.image,
        args: _args(),
      ));
      final ex = err as MediaGenException;
      expect(ex.kind, MediaGenErrorKind.decode);
      expect(ex.message, contains('SaveImage'));
      expect(ex.message, contains('SaveAudio'));
      expect(ex.message, contains('SaveVideo'));
      expect(ex.message, contains('下一步'));
      expect(adapter.paths.where((p) => p.startsWith('GET /view')), isEmpty,
          reason: '没挑到产物就不该去打 /view');
    });

    test('按介质挑键：有图片产物但介质是音乐 → 挑不到', () async {
      final adapter = _FakeAdapter((call, i) {
        if (call.method == 'POST' && call.path == '/prompt') {
          return jsonReply({'prompt_id': 'pid-1'});
        }
        if (call.path.startsWith('/history/')) {
          return jsonReply({
            'pid-1': {
              'outputs': {
                '12': {
                  'images': [
                    {'filename': 'a.png', 'subfolder': '', 'type': 'output'}
                  ]
                }
              },
              'status': {'completed': true}
            }
          });
        }
        return none();
      });
      final err = await _failureOf(make(adapter).generate(
        backend: _backend(),
        workflow: _workflow(kind: MediaKind.music),
        kind: MediaKind.music,
        args: _args(prompt: '一段副歌'),
      ));
      expect((err as MediaGenException).kind, MediaGenErrorKind.decode);
    });

    test('音乐走 audio 键、视频走 gifs 键；duration/fps 回显', () async {
      Future<MediaGenResult> run(
          MediaKind kind, Map<String, dynamic> outputs) async {
        final adapter = _FakeAdapter((call, i) {
          if (call.method == 'POST' && call.path == '/prompt') {
            return jsonReply({'prompt_id': 'pid-1'});
          }
          if (call.path.startsWith('/history/')) {
            return jsonReply({
              'pid-1': {
                'outputs': outputs,
                'status': {'completed': true}
              }
            });
          }
          return bytesReply([9, 9, 9]);
        });
        return make(adapter).generate(
          backend: _backend(),
          workflow: _workflow(kind: kind),
          kind: kind,
          args: _args(prompt: '内容', durationSec: 8.0, fps: 24),
        );
      }

      final music = await run(MediaKind.music, {
        '20': {
          'audio': [
            {'filename': 'song.flac', 'subfolder': '', 'type': 'output'}
          ]
        }
      });
      // 落盘名规则（与服务实现一致）：净化后的服务端 basename + _<序号>_<promptId
      // 前 8 位> + 原扩展名。保留服务端名字是为了能和 ComfyUI 网页 / output 目录
      // 对上；带序号与 promptId 是为了同一天重跑不互相覆盖。
      final musicName = pBasename(music.paths.single);
      expect(musicName, startsWith('song_'), reason: '服务端 basename 必须留在最前面');
      expect(musicName, endsWith('.flac'), reason: '扩展名不许丢');
      expect(musicName, contains('_1_pid-1'), reason: '序号 + promptId 前缀');
      expect(music.kind, MediaKind.music);
      // 行为变更（2026-12-01）：这里用的是默认**出图**图，本来就没有 duration 输入，
      // 旧断言 `durationSec == 8.0` 是靠"拿请求值兜底"过的 —— 那等于对用户宣称
      // "成片 8 秒"，而系统从没把它写进任何节点（真机上模型自己都提醒过用户）。
      expect(music.durationSec, isNull, reason: '没写进节点就不许报时长');
      expect(music.size, isNull, reason: '音乐没有尺寸可言');

      final video = await run(MediaKind.video, {
        '21': {
          'gifs': [
            {'filename': 'clip.mp4', 'subfolder': '', 'type': 'output'}
          ]
        }
      });
      final videoName = pBasename(video.paths.single);
      expect(videoName, startsWith('clip_'), reason: '服务端 basename 留在最前面');
      expect(videoName, endsWith('.mp4'));
      expect(videoName, contains('_1_pid-1'));
      expect(video.fps, isNull, reason: '同理：默认出图图没有 fps 输入，不许回显请求值');
    });

    test('只有真正写进节点的 duration/fps 才许出现在结果里（正例）', () async {
      // 反面对照：绑定齐了就必须报出来，不能为了"诚实"把有效值也吞掉。
      // 用 _graph() 的骨架（6=正向 CLIPTextEncode、10=KSampler、12=SaveImage），
      // 新增 20/21 两个节点承载 duration(显式)/fps。
      final adapter = _FakeAdapter(successScript());
      final wf = _workflow(
        workflowJson: {
          ..._graph(),
          '20': {
            'class_type': 'EmptyMiniMaxH3LatentAV',
            'inputs': {'width': 512, 'height': 512, 'length': 125}
          },
          '21': {
            'class_type': 'CreateVideo',
            'inputs': {'images': ['12', 0], 'fps': 24.0}
          },
        },
        argBindings: {
          ..._bindings(),
          'duration': [
            ['20', 'length']
          ], // 显式声明：本图 length 就是按秒设计的场合
          'fps': [
            ['21', 'fps']
          ],
        },
      );
      final r = await make(adapter).generate(
        backend: _backend(),
        workflow: wf,
        kind: MediaKind.image,
        args: _args(durationSec: 5.0, fps: 12),
      );
      expect(r.durationSec, 5.0, reason: '显式绑定并真写进去了，就该报');
      expect(r.fps, 12, reason: '同上');
      final g = submittedGraph(adapter);
      expect((g['20'] as Map)['inputs']['length'], 5.0);
      expect((g['21'] as Map)['inputs']['fps'], 12);
    });

    test('outputNodeIds 过滤生效：多节点只收指定节点的产物', () async {
      final adapter = _FakeAdapter((call, i) {
        if (call.method == 'POST' && call.path == '/prompt') {
          return jsonReply({'prompt_id': 'pid-1'});
        }
        if (call.path.startsWith('/history/')) {
          return jsonReply({
            'pid-1': {
              'outputs': {
                '12': {
                  'images': [
                    {
                      'filename': 'unwanted_a.png',
                      'subfolder': '',
                      'type': 'output'
                    }
                  ]
                },
                '13': {
                  'images': [
                    {'filename': 'wanted_b.png', 'subfolder': '', 'type': 'output'}
                  ]
                }
              },
              'status': {'completed': true}
            }
          });
        }
        return bytesReply([1]);
      });
      final r = await make(adapter).generate(
        backend: _backend(),
        workflow: _workflow(outputNodeIds: const ['13']),
        kind: MediaKind.image,
        args: _args(),
      );
      expect(r.paths, hasLength(1));
      expect(pBasename(r.paths.single), contains('wanted_b'));
      final view = adapter.calls.where((c) => c.path == '/view').toList();
      expect(view, hasLength(1));
      expect(view.single.query['filename'], 'wanted_b.png');
    });

    test('count 限张数，且同名产物去重', () async {
      final adapter = _FakeAdapter((call, i) {
        if (call.method == 'POST' && call.path == '/prompt') {
          return jsonReply({'prompt_id': 'pid-1'});
        }
        if (call.path.startsWith('/history/')) {
          return jsonReply({
            'pid-1': {
              'outputs': {
                '12': {
                  'images': [
                    for (var k = 0; k < 4; k++)
                      {
                        'filename': 'ComfyUI_0000${k + 1}_.png',
                        'subfolder': '',
                        'type': 'output'
                      },
                    // 重复项：必须被去重掉
                    {
                      'filename': 'ComfyUI_00001_.png',
                      'subfolder': '',
                      'type': 'output'
                    }
                  ]
                }
              },
              'status': {'completed': true}
            }
          });
        }
        return bytesReply([7]);
      });
      final r = await make(adapter).generate(
        backend: _backend(),
        workflow: _workflow(),
        kind: MediaKind.image,
        args: _args(count: 3),
      );
      expect(r.paths, hasLength(3));
      expect(adapter.paths.where((p) => p.startsWith('GET /view')), hasLength(3));
    });

    test('/view 返回空字节 → decode（不拿空文件冒充成功）', () async {
      final adapter = _FakeAdapter((call, i) {
        if (call.method == 'POST' && call.path == '/prompt') {
          return jsonReply({'prompt_id': 'pid-1'});
        }
        if (call.path.startsWith('/history/')) {
          return jsonReply(_completedHistory(outputs: {
            '12': {
              'images': [
                {'filename': 'a.png', 'subfolder': '', 'type': 'output'}
              ]
            }
          }));
        }
        return bytesReply(const []);
      });
      final err = await _failureOf(make(adapter).generate(
        backend: _backend(),
        workflow: _workflow(),
        kind: MediaKind.image,
        args: _args(),
      ));
      expect((err as MediaGenException).kind, MediaGenErrorKind.decode);
    });
  });

  // =========================================================================
  group('进度（不许伪造）', () {
    test('服务端真报步数才回调 onProgress', () async {
      final seen = <List<double>>[];
      final adapter = _FakeAdapter((call, i) {
        if (call.method == 'POST' && call.path == '/prompt') {
          return jsonReply({'prompt_id': 'pid-1'});
        }
        if (call.method == 'GET' && call.path == '/prompt') {
          return jsonReply({
            'exec_info': {'queue_remaining': 1}
          });
        }
        if (call.path.startsWith('/history/')) {
          if (i == 0) {
            return jsonReply({
              'pid-1': {
                'outputs': {},
                'status': {
                  'status_str': 'running',
                  'completed': false,
                  'messages': [
                    [
                      'progress',
                      {'value': 7, 'max': 25}
                    ]
                  ]
                }
              }
            });
          }
          return jsonReply(_completedHistory());
        }
        return bytesReply([1]);
      });
      final r = await make(adapter).generate(
        backend: _backend(),
        workflow: _workflow(),
        kind: MediaKind.image,
        args: _args(onProgress: (v, m) => seen.add([v, m])),
      );
      expect(r.paths, hasLength(2));
      expect(seen, [
        [7.0, 25.0]
      ]);
    });

    test('服务端没报步数 → 一次都不回调（绝不编假进度）', () async {
      var calls = 0;
      final adapter = _FakeAdapter((call, i) {
        if (call.method == 'POST' && call.path == '/prompt') {
          return jsonReply({'prompt_id': 'pid-1'});
        }
        if (call.method == 'GET' && call.path == '/prompt') {
          return jsonReply({
            'exec_info': {'queue_remaining': 5}
          });
        }
        if (call.path.startsWith('/history/')) {
          if (i < 2) {
            return jsonReply({
              'pid-1': {
                'outputs': {},
                'status': {'status_str': 'running', 'completed': false}
              }
            });
          }
          return jsonReply(_completedHistory());
        }
        return bytesReply([1]);
      });
      await make(adapter).generate(
        backend: _backend(),
        workflow: _workflow(),
        kind: MediaKind.image,
        args: _args(onProgress: (v, m) => calls++),
      );
      expect(calls, 0);
    });
  });

  // =========================================================================
  group('参数注入：优先级与类型收敛', () {
    test('模型 > workflow.presets > backend.defaults', () async {
      final adapter = _FakeAdapter(successScript());
      final r = await make(adapter).generate(
        backend: _backend(defaults: const {
          'steps': 10, // 被 presets 覆盖
          'width': 256, // 被 presets 覆盖，再被模型覆盖
          'height': 300, // 只有 defaults 有 → 生效
          'seed': 1, // 被模型覆盖
          'model': 'default.safetensors', // 被 presets 覆盖
        }),
        workflow: _workflow(presets: const {
          'steps': 15,
          'width': 512,
          'model': 'preset.safetensors',
        }),
        kind: MediaKind.image,
        args: _args(width: 1024, seed: 42),
      );
      final g = submittedGraph(adapter);
      expect(g['10']['inputs']['steps'], 15, reason: 'presets 盖掉 defaults');
      expect(g['9']['inputs']['width'], 1024, reason: '模型盖掉 presets');
      expect(g['9']['inputs']['height'], 300, reason: 'defaults 兜底');
      expect(g['10']['inputs']['seed'], 42);
      expect(g['3']['inputs']['ckpt_name'], 'preset.safetensors');
      final applied = r.meta['applied'] as Map<String, dynamic>;
      expect(applied['steps'], ['10', 'steps', 15]);
      expect(applied['model'], ['3', 'ckpt_name', 'preset.safetensors']);
      expect(r.model, 'preset.safetensors');
    });

    // 契约新增 MediaGenArgs.model（2026-11-30）：模型点名的模型必须盖过
    // presets/defaults 里的 ckpt_name，否则"换个模型试试"永远不生效。
    test('模型点名的 model 是最高优先级（写进 ckpt_name 并进 applied）', () async {
      final adapter = _FakeAdapter(successScript());
      final r = await make(adapter).generate(
        backend: _backend(defaults: const {'model': 'default.safetensors'}),
        workflow: _workflow(presets: const {'model': 'preset.safetensors'}),
        kind: MediaKind.image,
        args: _args(model: '  flux.safetensors  '), // 前后空白要 trim 掉
      );
      expect(submittedGraph(adapter)['3']['inputs']['ckpt_name'],
          'flux.safetensors');
      final applied = r.meta['applied'] as Map<String, dynamic>;
      expect(applied['model'], ['3', 'ckpt_name', 'flux.safetensors']);
      expect(r.model, 'flux.safetensors', reason: 'history 没回 ckpt_name 时回落请求值');
    });

    test('model 是空白 → 等同没给，不许把 ckpt_name 写成空串', () async {
      final adapter = _FakeAdapter(successScript());
      await make(adapter).generate(
        backend: _backend(defaults: const {'model': 'default.safetensors'}),
        workflow: _workflow(presets: const {'model': 'preset.safetensors'}),
        kind: MediaKind.image,
        args: _args(model: '   '),
      );
      expect(submittedGraph(adapter)['3']['inputs']['ckpt_name'],
          'preset.safetensors',
          reason: 'trim 后为空的 model 不该进 toValues，更不该覆盖成空串');
    });

    test('节点原值是 int：字符串 "1024" 收敛成 int 写入', () async {
      final adapter = _FakeAdapter(successScript());
      final r = await make(adapter).generate(
        backend: _backend(defaults: const {'width': '768'}), // 设置页存进来的字符串
        workflow: _workflow(presets: const {'height': '1024', 'seed': '8888'}),
        kind: MediaKind.image,
        args: _args(),
      );
      final g = submittedGraph(adapter);
      expect(g['9']['inputs']['width'], 768);
      expect(g['9']['inputs']['width'], isA<int>());
      expect(g['9']['inputs']['height'], 1024);
      expect(g['10']['inputs']['seed'], 8888);
      expect(r.seed, 777, reason: 'history 回读优先于请求值');
      expect(r.size, '768x1024');
    });

    test('类型收敛不了 → workflow 错，且一个请求都不发', () async {
      final adapter = _FakeAdapter((call, i) => none());
      final err = await _failureOf(make(adapter).generate(
        backend: _backend(),
        workflow: _workflow(presets: const {'width': '宽一点'}),
        kind: MediaKind.image,
        args: _args(),
      ));
      final ex = err as MediaGenException;
      expect(ex.kind, MediaGenErrorKind.workflow);
      expect(ex.message, contains('类型不匹配'));
      expect(ex.message, contains('width'));
      expect(adapter.calls, isEmpty, reason: '填图失败不许发请求');
    });

    test('绑定指向不存在的节点 → workflow 错，不发请求', () async {
      final adapter = _FakeAdapter((call, i) => none());
      final err = await _failureOf(make(adapter).generate(
        backend: _backend(),
        workflow: _workflow(
            argBindings: const {
              'prompt': [
                ['999', 'text']
              ]
            },
            presets: const {}),
        kind: MediaKind.image,
        args: _args(),
      ));
      final ex = err as MediaGenException;
      expect(ex.kind, MediaGenErrorKind.workflow);
      expect(ex.message, contains('999'));
      expect(adapter.calls, isEmpty);
    });

    test('想写连线字段 → workflow 错（会断图，绝不静默）', () async {
      final adapter = _FakeAdapter((call, i) => none());
      final err = await _failureOf(make(adapter).generate(
        backend: _backend(),
        workflow: _workflow(
            argBindings: const {
              'prompt': [
                ['12', 'images'] // SaveImage.images 是连线
              ]
            },
            presets: const {}),
        kind: MediaKind.image,
        args: _args(),
      ));
      final ex = err as MediaGenException;
      expect(ex.kind, MediaGenErrorKind.workflow);
      expect(ex.message, contains('连线'));
      expect(adapter.calls, isEmpty);
    });

    test('未绑定的参数不静默吞掉：写进 meta.warnings', () async {
      final adapter = _FakeAdapter(successScript());
      final bindings = _bindings()..remove('seed');
      final r = await make(adapter).generate(
        backend: _backend(),
        workflow: _workflow(argBindings: bindings),
        kind: MediaKind.image,
        args: _args(seed: 5),
      );
      final warnings = (r.meta['warnings'] as List).cast<String>();
      // 本测试真正要钉的是"**不许静默**"：无论结论是"被唯一落点兜住了"还是"没生效"，
      // 都必须出现在 warnings 里让用户看得见。文案随策略演进（2026-12-01 起唯一落点
      // 会自动写入并提示去面板固定），所以这里断言参数名，不断言具体措辞。
      expect(warnings.join(), contains('seed'));
      expect(
        warnings.any((w) => w.contains('seed') &&
            (w.contains('不会生效') || w.contains('自动写入'))),
        isTrue,
        reason: '要么说没生效，要么说自动写入了 —— 什么都不说才是 bug',
      );
    });

    test('真失效（多候选不敢猜）时仍然明说"不会生效"', () async {
      final adapter = _FakeAdapter(successScript());
      final g = _graph();
      // 再造一个带 seed 的节点：落点不再唯一 → 兜底必须放弃，并明确报没生效。
      g['10b'] = {
        'class_type': 'KSampler',
        'inputs': {'seed': 0, 'steps': 1},
      };
      final bindings = _bindings()..remove('seed');
      final r = await make(adapter).generate(
        backend: _backend(),
        workflow: _workflow(argBindings: bindings, workflowJson: g),
        kind: MediaKind.image,
        args: _args(seed: 5),
      );
      final warnings = (r.meta['warnings'] as List).cast<String>();
      expect(warnings.any((w) => w.contains('seed') && w.contains('不会生效')), isTrue);
      expect(warnings.any((w) => w.contains('自动写入') && w.contains('seed')), isFalse);
    });

    test('配置/校验闸：一条请求都不发', () async {
      Future<MediaGenErrorKind?> kindFor(
        String why, {
        MediaBackend? backend,
        MediaWorkflow? workflow,
        MediaKind kind = MediaKind.image,
        MediaGenArgs? args,
      }) async {
        final adapter = _FakeAdapter((c, i) => none());
        final e = await _failureOf(make(adapter).generate(
          backend: backend ?? _backend(),
          workflow: workflow ?? _workflow(),
          kind: kind,
          args: args ?? _args(),
        ));
        // 每个 case 都点名：哪个闸漏了，日志直接指到那一条，不用来回猜。
        expect(adapter.calls, isEmpty, reason: '[$why] 闸内不许发请求');
        return e == null ? null : (e as MediaGenException).kind;
      }

      expect(await kindFor('baseUrl 空白', backend: _backend(baseUrl: '   ')),
          MediaGenErrorKind.notConfigured);
      expect(await kindFor('未启用', backend: _backend().copyWith(enabled: false)),
          MediaGenErrorKind.notConfigured);
      expect(
          await kindFor('后端物种不对',
              backend: _backend().copyWith(kind: MediaBackendKind.unsloth)),
          MediaGenErrorKind.notConfigured);
      expect(await kindFor('介质与工作流不符', workflow: _workflow(kind: MediaKind.music)),
          MediaGenErrorKind.workflow);
      expect(
          await kindFor('工作流没有节点图（workflowJson: null）',
              workflow: _workflow(workflowJson: null)),
          MediaGenErrorKind.workflow);
      expect(
          await kindFor('工作流节点图是空对象（{}）',
              workflow: _workflow(workflowJson: const {})),
          MediaGenErrorKind.workflow);
      expect(await kindFor('空提示词', args: _args(prompt: '   ')),
          MediaGenErrorKind.notConfigured);
      expect(await kindFor('工作流挂的后端与提交后端不一致', backend: _backend(id: 'other')),
          MediaGenErrorKind.workflow);
    });

    // 单独一条：lyrics 是**合法输入**，不该被"空提示词"闸误杀。它必须真的走到提交，
    // 所以绝不能塞进上面那个"闸内零请求"的 helper 里（那条断言只适用于被闸拦下的
    // case）。这里反过来断言"确实发出了 POST /prompt"，两个方向都钉死。
    test('只给 lyrics 不给 prompt → 不算空输入，真的走到提交（闸不误杀）', () async {
      final adapter = _FakeAdapter((c, i) => none()); // 一律回 {}：没有 prompt_id
      final e = await _failureOf(make(adapter).generate(
        backend: _backend(),
        workflow: _workflow(kind: MediaKind.music),
        kind: MediaKind.music,
        args: _args(prompt: '', lyrics: '一首关于冬天的歌'),
      ));
      final ex = e as MediaGenException;
      expect(ex.kind, MediaGenErrorKind.decode,
          reason: '已经提交出去，是 fake 没回 prompt_id 才失败的 —— 说明闸放行了');
      expect(adapter.calls.where((c) => c.method == 'POST' && c.path == '/prompt'),
          hasLength(1),
          reason: 'lyrics 合法 → 必须真的发出提交（这条就是闸内那条 helper 的镜像）');
    });
  });

  // =========================================================================
  group('取消与排队', () {
    test('cancelActive：掐请求 + 通知 /interrupt 与 /queue，并报 cancelled', () async {
      late ComfyuiGenService svc;
      final adapter = _FakeAdapter((call, i) {
        if (call.method == 'POST' && call.path == '/prompt') {
          return jsonReply({'prompt_id': 'pid-1'});
        }
        if (call.path.startsWith('/history/')) {
          if (i == 0) {
            // 用户在这一刻按了停止。
            svc.cancelActive();
          }
          return jsonReply({});
        }
        if (call.path == '/interrupt' || call.path == '/queue') {
          return jsonReply({'node_ids': [], 'cleared': []});
        }
        return none();
      });
      svc = make(adapter);
      expect(svc.hasActive, isFalse);

      final err = await _failureOf(svc.generate(
        backend: _backend(),
        workflow: _workflow(),
        kind: MediaKind.image,
        args: _args(),
      ));
      expect(err, isA<MediaGenException>());
      final ex = err as MediaGenException;
      expect(ex.kind, MediaGenErrorKind.cancelled);
      expect(ex.message, contains('取消'));
      expect(svc.hasActive, isFalse, reason: '取消后在飞槽位必须立刻放开');

      // 通知服务端是 fire-and-forget，给一拍让它发出去。
      await Future<void>.delayed(const Duration(milliseconds: 60));
      expect(adapter.paths, contains('POST /interrupt'));
      expect(adapter.paths, contains('POST /queue'));
      final interrupt =
          adapter.calls.firstWhere((c) => c.path == '/interrupt');
      expect(interrupt.jsonBody['prompt_id'], 'pid-1');
      expect(interrupt.jsonBody['client_id'], ComfyuiGenService.clientId);
      expect(interrupt.header('authorization'), 'Bearer sk-test');
      final queue = adapter.calls.firstWhere((c) => c.path == '/queue');
      expect(queue.jsonBody['clear'], true);
    });

    test('取消通知失败也绝不抛（服务端不回话也算取消成功）', () async {
      late ComfyuiGenService svc;
      final adapter = _FakeAdapter((call, i) {
        if (call.method == 'POST' && call.path == '/prompt') {
          return jsonReply({'prompt_id': 'pid-1'});
        }
        if (call.path.startsWith('/history/')) {
          if (i == 0) svc.cancelActive();
          return jsonReply({});
        }
        return const _NetFail(DioExceptionType.connectionError);
      });
      svc = make(adapter);
      final err = await _failureOf(svc.generate(
        backend: _backend(),
        workflow: _workflow(),
        kind: MediaKind.image,
        args: _args(),
      ));
      expect((err as MediaGenException).kind, MediaGenErrorKind.cancelled);
      await Future<void>.delayed(const Duration(milliseconds: 30));
      expect(adapter.paths, contains('POST /interrupt'),
          reason: '通知成没成都得试过');
    });

    test('关掉清队列开关时不打 /queue（共享机器别清别人排队）', () async {
      late ComfyuiGenService svc;
      final adapter = _FakeAdapter((call, i) {
        if (call.method == 'POST' && call.path == '/prompt') {
          return jsonReply({'prompt_id': 'pid-1'});
        }
        if (call.path.startsWith('/history/')) {
          if (i == 0) svc.cancelActive();
          return jsonReply({});
        }
        return jsonReply({});
      });
      svc = make(adapter, clearQueueOnCancel: false);
      await _failureOf(svc.generate(
        backend: _backend(),
        workflow: _workflow(),
        kind: MediaKind.image,
        args: _args(),
      ));
      await Future<void>.delayed(const Duration(milliseconds: 30));
      expect(adapter.paths, contains('POST /interrupt'));
      expect(adapter.paths.where((p) => p.contains('/queue')), isEmpty);
    });

    test('单飞队列：并发提交也只有一条在飞（ComfyUI 单卡串行）', () async {
      final gate = Completer<void>();
      final firstStarted = Completer<void>();
      var pending = 0;
      var maxPending = 0;
      final adapter = _FakeAdapter((call, i) async {
        if (call.method == 'POST' && call.path == '/prompt') {
          pending++;
          if (pending > maxPending) maxPending = pending;
          if (!firstStarted.isCompleted) firstStarted.complete();
          await gate.future; // 第一条卡在提交里不放
          pending--;
          return jsonReply({'prompt_id': 'pid-1'});
        }
        if (call.path.startsWith('/history/')) {
          return jsonReply(_completedHistory());
        }
        if (call.path == '/view') return bytesReply([1]);
        return none();
      });
      final svc = make(adapter);
      final f1 = svc.generate(
        backend: _backend(),
        workflow: _workflow(),
        kind: MediaKind.image,
        args: _args(),
      );
      final f2 = svc.generate(
        backend: _backend(),
        workflow: _workflow(),
        kind: MediaKind.image,
        args: _args(prompt: '第二张'),
      );
      await firstStarted.future;
      await Future<void>.delayed(const Duration(milliseconds: 30));
      expect(adapter.paths.where((p) => p == 'POST /prompt'), hasLength(1),
          reason: '第二条必须排队，不许并发打到服务端');
      gate.complete();
      final r1 = await f1;
      final r2 = await f2;
      expect(r1.paths, isNotEmpty);
      expect(r2.paths, isNotEmpty);
      expect(maxPending, 1, reason: '同一时刻只允许一条在飞');
      expect(svc.hasActive, isFalse);
    });

    test('前一条失败不断链：后一条照常跑完', () async {
      final adapter = _FakeAdapter((call, i) {
        if (call.method == 'POST' && call.path == '/prompt') {
          return i == 0
              ? jsonReply({'error': 'boom'}, 400) // 第一条按脚本失败
              : jsonReply({'prompt_id': 'pid-1'});
        }
        if (call.path.startsWith('/history/')) {
          return jsonReply(_completedHistory());
        }
        if (call.path == '/view') return bytesReply([1]);
        return none();
      });
      final svc = make(adapter);
      final f1 = _failureOf(svc.generate(
        backend: _backend(),
        workflow: _workflow(),
        kind: MediaKind.image,
        args: _args(),
      ));
      final f2 = svc.generate(
        backend: _backend(),
        workflow: _workflow(),
        kind: MediaKind.image,
        args: _args(prompt: '第二张'),
      );
      expect(await f1, isA<MediaGenException>());
      final r2 = await f2;
      expect(r2.paths, isNotEmpty, reason: '前一条失败不许把后一条拖死');
    });
  });

  // =========================================================================
  group('checkHealth（绝不抛，只出结论）', () {
    test('连接失败 → reachable false 且文案含下一步', () async {
      final adapter =
          _FakeAdapter((c, i) => const _NetFail(DioExceptionType.connectionError));
      final h = await make(adapter).checkHealth(_backend());
      expect(h.reachable, isFalse);
      expect(h.authorized, isFalse);
      expect(h.healthy, isFalse);
      expect(h.errorKind, MediaGenErrorKind.unreachable);
      expect(h.message, contains('下一步'));
    });

    test('超时 → 报"无响应"而不是抛 TimeoutException', () async {
      final adapter =
          _FakeAdapter((c, i) => const _NetFail(DioExceptionType.receiveTimeout));
      final h = await make(adapter).checkHealth(_backend());
      expect(h.reachable, isFalse);
      expect(h.errorKind, MediaGenErrorKind.timeout);
      expect(h.message, contains('超时'));
    });

    test('免鉴权 200 → 可达已授权，system/devices 决定 systemOk', () async {
      final adapter = _FakeAdapter((c, i) => jsonReply({
            'system': {'os': 'windows', 'comfyui_version': '0.3.40'},
            'devices': [
              {
                'name': 'cuda:0 NVIDIA GeForce RTX 4090 : cudaMallocAsync',
                'vram_total': 25769803776
              }
            ]
          }));
      final h = await make(adapter).checkHealth(_backend(apiKey: ''));
      expect(h.reachable, isTrue);
      expect(h.authorized, isTrue);
      expect(h.systemOk, isTrue);
      expect(h.healthy, isTrue);
      expect(h.message, contains('0.3.40'));
      expect(h.message, contains('RTX 4090'));
      expect(h.message, contains('24.0G'));
      expect(adapter.calls.single.hasAuth, isFalse, reason: '第一段必须免鉴权');
    });

    // 真机载荷（2026-11-30 抓自 tailnet 上的 ComfyUI 0.46.0 / RTX 5060 Ti）：
    // 设备名两头带 `cuda:0 ` 前缀与 ` : cudaMallocAsync` 后缀，显存字段叫
    // vram_total（不是 memory_total），版本在 system.comfyui_version。
    test('真机 system_stats 载荷：设备名剥两头、显存与版本进结构化字段', () async {
      final adapter = _FakeAdapter((c, i) => jsonReply({
            'system': {
              'os': 'win32',
              'ram_total': 50868064256,
              'ram_free': 28916649984,
              'comfyui_version': '0.46.0',
              'required_frontend_version': '1.59.10',
              'python_version': '3.12.13 (main)'
            },
            'devices': [
              {
                'name': 'cuda:0 NVIDIA GeForce RTX 5060 Ti : cudaMallocAsync',
                'type': 'cuda',
                'index': 0,
                'vram_total': 17102864384,
                'vram_free': 15908995072,
                'torch_vram_total': 0,
                'torch_vram_free': 0
              }
            ]
          }));
      final h = await make(adapter).checkHealth(_backend(apiKey: ''));
      expect(h.systemOk, isTrue);
      expect(h.deviceName, 'NVIDIA GeForce RTX 5060 Ti',
          reason: '`cuda:0 ` 前缀与 ` : cudaMallocAsync` 后缀都得剥掉');
      expect(h.vramBytes, 17102864384);
      expect(h.version, '0.46.0');
      expect(h.message, contains('RTX 5060 Ti'), reason: '中文文案照旧给人看');
    });

    test('要求鉴权且没填 key → 可达但未授权，并提示去哪儿填', () async {
      final adapter = _FakeAdapter((c, i) => jsonReply({'error': 'no'}, 401));
      final h = await make(adapter).checkHealth(_backend(apiKey: ''));
      expect(h.reachable, isTrue);
      expect(h.authorized, isFalse);
      expect(h.errorKind, MediaGenErrorKind.unauthorized);
      expect(h.message, contains('密钥'));
    });

    test('两段式：免鉴权 401 → 带 key 再打一次；key 错就报无效', () async {
      final adapter = _FakeAdapter((c, i) => c.hasAuth
          ? jsonReply({'error': 'bad key'}, 401)
          : jsonReply({'error': 'need auth'}, 401));
      final h = await make(adapter).checkHealth(_backend());
      expect(h.reachable, isTrue);
      expect(h.authorized, isFalse);
      expect(h.message, contains('API key 无效'));
      expect(adapter.paths.where((p) => p == 'GET /system_stats'), hasLength(2),
          reason: '先免鉴权、再带 key，两段都要试');
      expect(adapter.calls.last.hasAuth, isTrue);
    });

    test('免鉴权 401 但带 key 200 → 绿灯', () async {
      final adapter = _FakeAdapter((c, i) => c.hasAuth
          ? jsonReply({
              'system': {'comfyui_version': '0.3.40'},
              'devices': [
                {'name': 'cpu'}
              ]
            })
          : jsonReply({'error': 'need auth'}, 401));
      final h = await make(adapter).checkHealth(_backend());
      expect(h.reachable, isTrue);
      expect(h.authorized, isTrue);
      expect(h.systemOk, isTrue);
      expect(h.healthy, isTrue);
    });

    test('HTTP 500 → 可达但不健康，不抛', () async {
      final adapter = _FakeAdapter((c, i) => jsonReply({'err': 1}, 500));
      final h = await make(adapter).checkHealth(_backend());
      expect(h.reachable, isTrue);
      expect(h.systemOk, isFalse);
      expect(h.message, contains('500'));
      expect(h.message, contains('下一步'));
    });

    test('200 但没有 system/devices → systemOk false', () async {
      final adapter = _FakeAdapter((c, i) => jsonReply({'foo': 'bar'}));
      final h = await make(adapter).checkHealth(_backend());
      expect(h.reachable, isTrue);
      expect(h.systemOk, isFalse);
    });

    test('只给 devices（老版不给 system）也算活着', () async {
      final adapter = _FakeAdapter((c, i) => jsonReply({
            'devices': [
              {'name': 'cpu'}
            ]
          }));
      final h = await make(adapter).checkHealth(_backend(apiKey: ''));
      expect(h.systemOk, isTrue, reason: '别把能出图的服务判死');
    });

    test('未配置 / 未启用 → 直接出结论，不发请求', () async {
      final adapter = _FakeAdapter((c, i) => none());
      final svc = make(adapter);
      final h1 = await svc.checkHealth(_backend(baseUrl: '   '));
      expect(h1.reachable, isFalse);
      expect(h1.errorKind, MediaGenErrorKind.notConfigured);
      final h2 = await svc.checkHealth(_backend().copyWith(enabled: false));
      expect(h2.reachable, isFalse);
      expect(adapter.calls, isEmpty);
    });
  });

  // =========================================================================
  group('probe 能力矩阵（绝不抛）', () {
    test('发现图片+视频能力、设备显存与 checkpoint 列表', () async {
      final adapter = _FakeAdapter((call, i) {
        if (call.path == '/system_stats') {
          return jsonReply({
            'system': {'os': 'windows', 'comfyui_version': '0.3.40'},
            'devices': [
              {
                'name': 'cuda:0 NVIDIA GeForce RTX 4090 : cudaMallocAsync',
                'vram_total': 25769803776
              }
            ],
            'custom_nodes': {'A': {}, 'B': {}, 'C': {}}
          });
        }
        if (call.path == '/object_info/SaveImage' ||
            call.path == '/object_info/VHS_VideoCombine') {
          return jsonReply({
            'X': {'input': {'required': {}}}
          });
        }
        if (call.path == '/object_info/CheckpointLoaderSimple') {
          return jsonReply({
            'CheckpointLoaderSimple': {
              'input': {
                'required': {
                  'ckpt_name': [
                    ['sd_xl.safetensors', 'flux.safetensors'],
                    {'default': 'sd_xl.safetensors'}
                  ]
                }
              }
            }
          });
        }
        return jsonReply({}, 404); // 没装的节点
      });
      final p = await make(adapter).probe(_backend());
      expect(p.ok, isTrue);
      expect(
          p.capabilities,
          containsAll(<MediaCapability>[
            MediaCapability.image,
            MediaCapability.video
          ]));
      expect(p.capabilities.contains(MediaCapability.music), isFalse);
      expect(p.nodes, containsAll(<String>['SaveImage', 'VHS_VideoCombine']));
      expect(p.deviceName, 'NVIDIA GeForce RTX 4090');
      expect(p.vramBytes, 25769803776);
      // 结构化字段（面板直显，不再解析中文 message）。
      expect(p.version, '0.3.40');
      expect(p.customNodeCount, 3);
      expect(p.models, ['sd_xl.safetensors', 'flux.safetensors']);
      expect(p.message, contains('自定义节点 3 个'));
      expect(p.message, contains('不支持：音乐'));
      // 「体积很大，只取需要的」：绝不打整包 GET /object_info。
      expect(adapter.paths.contains('GET /object_info'), isFalse);
      expect(adapter.paths.where((p) => p.startsWith('GET /object_info/')),
          contains('GET /object_info/SaveAudio'));
    });

    test('服务端不给 custom_nodes（真机 0.46.0 就这样）→ customNodeCount 留 null，不填 0',
        () async {
      final adapter = _FakeAdapter((call, i) {
        if (call.path == '/system_stats') {
          return jsonReply({
            'system': {'os': 'win32', 'comfyui_version': '0.46.0'},
            'devices': [
              {
                'name': 'cuda:0 NVIDIA GeForce RTX 5060 Ti : cudaMallocAsync',
                'vram_total': 17102864384
              }
            ]
          });
        }
        if (call.path == '/object_info/SaveImage') {
          return jsonReply({
            'X': {'input': {'required': {}}}
          });
        }
        return jsonReply({}, 404);
      });
      final p = await make(adapter).probe(_backend());
      expect(p.ok, isTrue);
      expect(p.version, '0.46.0');
      expect(p.deviceName, 'NVIDIA GeForce RTX 5060 Ti');
      expect(p.vramBytes, 17102864384);
      expect(p.customNodeCount, isNull,
          reason: '没这个字段就是"未知"，填 0 会被面板读成"一个自定义节点都没装"——假话');
      expect(p.message, isNot(contains('自定义节点')));
    });

    test('一个保存节点都没有 → 能力空但文案给下一步', () async {
      final adapter = _FakeAdapter((call, i) => call.path == '/system_stats'
          ? jsonReply({
              'system': {'comfyui_version': '0.3.40'},
              'devices': [
                {'name': 'cpu'}
              ]
            })
          : jsonReply({}, 404));
      final p = await make(adapter).probe(_backend());
      expect(p.capabilities, isEmpty);
      expect(p.nodes, isEmpty);
      expect(p.message, contains('VideoHelperSuite'));
      expect(p.message, contains('下一步'));
    });

    test('连不上时只出结论不抛', () async {
      final adapter =
          _FakeAdapter((c, i) => const _NetFail(DioExceptionType.connectionError));
      final p = await make(adapter).probe(_backend());
      expect(p.ok, isFalse);
      expect(p.capabilities, isEmpty);
      expect(p.message, contains('下一步'));
    });

    test('鉴权失败 → ok false 且提示密钥', () async {
      final adapter = _FakeAdapter((c, i) => jsonReply({'err': 'no'}, 401));
      final p = await make(adapter).probe(_backend());
      expect(p.ok, isFalse);
      expect(p.message, contains('密钥'));
    });

    test('未配置 → 直接出结论，不打任何端点', () async {
      final adapter = _FakeAdapter((c, i) => none());
      final p = await make(adapter).probe(_backend(baseUrl: ''));
      expect(p.ok, isFalse);
      expect(adapter.calls, isEmpty);
    });
  });

  // =========================================================================
  group('uploadImage（图生视频的入参）', () {
    test('multipart 上传：字段 image / type=input，返回服务端 name', () async {
      final png = File(pJoin(docs.path, 'in.png'))
        ..writeAsBytesSync([0x89, 0x50, 0x4e, 0x47, 1, 2, 3, 4]);
      final adapter = _FakeAdapter((c, i) =>
          jsonReply({'name': 'in.png', 'subfolder': '', 'type': 'input'}));
      final name = await make(adapter).uploadImage(_backend(), png.path);
      expect(name, 'in.png');
      final call = adapter.calls.single;
      expect(call.method, 'POST');
      expect(call.path, '/upload/image');
      expect(call.header('content-type'), contains('multipart/form-data'));
      expect(call.body, contains('name="image"'));
      expect(call.body, contains('in.png'));
      expect(call.body, contains('name="type"'));
      expect(call.body, contains('input'));
      expect(call.header('authorization'), 'Bearer sk-test');
    });

    test('带 subfolder/overwrite 时才发这两个字段', () async {
      final jpg = File(pJoin(docs.path, 'a.jpg'))..writeAsBytesSync([1, 2, 3]);
      final adapter = _FakeAdapter((c, i) => jsonReply({'name': 'sub/a.jpg'}));
      final name = await make(adapter)
          .uploadImage(_backend(), jpg.path, subfolder: 'sub', overwrite: true);
      expect(name, 'sub/a.jpg');
      final body = adapter.calls.single.body;
      expect(body, contains('name="subfolder"'));
      expect(body, contains('name="overwrite"'));
    });

    test('本地图不存在 → decode 且零请求', () async {
      final adapter = _FakeAdapter((c, i) => none());
      final err = await _failureOf2(make(adapter)
          .uploadImage(_backend(), pJoin(docs.path, 'nope.png')));
      expect((err as MediaGenException).kind, MediaGenErrorKind.decode);
      expect(adapter.calls, isEmpty);
    });

    test('上传 401 → unauthorized（不是含糊的服务端错）', () async {
      final png = File(pJoin(docs.path, 'p.png'))..writeAsBytesSync([1]);
      final adapter = _FakeAdapter((c, i) => jsonReply({'err': 'no'}, 401));
      final err = await _failureOf2(
          make(adapter).uploadImage(_backend(), png.path));
      expect((err as MediaGenException).kind, MediaGenErrorKind.unauthorized);
    });

    test('generate 里的入参图：先上传、再灌进 image 绑定、并回显 meta', () async {
      final png = File(pJoin(docs.path, 'frame.png'))..writeAsBytesSync([1, 2, 3]);
      final adapter = _FakeAdapter((call, i) {
        if (call.path == '/upload/image') {
          return jsonReply({'name': 'frame.png'});
        }
        if (call.method == 'POST' && call.path == '/prompt') {
          return jsonReply({'prompt_id': 'pid-1'});
        }
        if (call.path.startsWith('/history/')) {
          return jsonReply({
            'pid-1': {
              'outputs': {
                '21': {
                  'videos': [
                    {'filename': 'out.mp4', 'subfolder': '', 'type': 'output'}
                  ]
                }
              },
              'status': {'completed': true}
            }
          });
        }
        if (call.path == '/view') return bytesReply([4, 5, 6]);
        return none();
      });
      final wf = _workflow(
        kind: MediaKind.video,
        argBindings: {
          ..._bindings(),
          'image': [
            ['22', 'image']
          ],
        },
        workflowJson: {
          ..._graph(),
          '22': {
            'class_type': 'LoadImage',
            'inputs': {'image': 'placeholder.png'}
          },
        },
      );
      final r = await make(adapter).generate(
        backend: _backend(),
        workflow: wf,
        kind: MediaKind.video,
        args: _args(prompt: '让它动起来', inputImagePaths: [png.path]),
      );
      expect(submittedGraph(adapter)['22']['inputs']['image'], 'frame.png',
          reason: '上传返回的名字必须写进 LoadImage');
      expect(r.meta['inputImages'], ['frame.png']);
      // 落盘名规则（与服务实现一致）：净化后的服务端 basename + _<序号>_<promptId
      // 前 8 位> + 原扩展名 —— 所以 `out.mp4` 在磁盘上是 `out_1_pid-1.mp4`，
      // 断言要按规则拆开，不能拿"原名连续"当判据。
      final videoName = pBasename(r.paths.single);
      expect(videoName, startsWith('out_'), reason: '服务端 basename 留在最前面');
      expect(videoName, endsWith('.mp4'));
      expect(videoName, contains('_1_pid-1'));
      // 上传必须发生在提交之前（服务端得先看得见这张图）。
      expect(adapter.paths.indexOf('POST /upload/image'),
          lessThan(adapter.paths.indexOf('POST /prompt')));
    });

    // 真机实锤（2026-12-01 K40，智能体三步链）：模型按 generate_video 的说明传了
    // input_image，而 provisioned 的 MiniMax AV 工作流**根本没有 LoadImage 节点**
    // —— 旧代码只往 warnings 里塞一句话就照旧提交，产出纯文生视频，而且工具层
    // 回填给模型的文本只读 meta['applied']、从不读 meta['warnings']，那句话连模型
    // 都到不了。货不对板的东西白烧几分钟显卡，比报错糟糕得多。
    // 口令通道（/视）永不带 input_image，所以这条只有智能体路径能触发。
    test('要求图生视频但工作流接不住：必须报错停下，不许悄悄出文生视频', () async {
      final png = File(pJoin(docs.path, 'poster.png'))..writeAsBytesSync([1]);
      final adapter = _FakeAdapter((c, i) {
        if (c.method == 'POST' && c.path == '/upload/image') {
          return jsonReply({'name': 'poster.png'});
        }
        if (c.method == 'POST' && c.path == '/prompt') {
          return jsonReply({'prompt_id': 'pid-should-not-happen'});
        }
        return none();
      });
      // 图里只有文生视频节点（没有 LoadImage），argBindings 也没有 image 落点。
      final wf = _workflow(kind: MediaKind.video, argBindings: _bindings());
      final err = await _failureOf(make(adapter).generate(
        backend: _backend(),
        workflow: wf,
        kind: MediaKind.video,
        args: _args(prompt: '让海报动起来', inputImagePaths: [png.path]),
      )) as MediaGenException;
      expect(err.kind, MediaGenErrorKind.workflow);
      expect(err.message, contains('接不住'));
      expect(err.message, contains('纯文生视频'),
          reason: '必须给出可执行的下一步（改工作流绑定 or 明确放弃入参图）');
      expect(adapter.paths, isNot(contains('POST /prompt')),
          reason: '接不住就不该提交任务——否则用户拿到一条货不对板的视频');
    });

    test('绑定写错时连上传都不该发生（填图闸在上传之前）', () async {
      final png = File(pJoin(docs.path, 'x.png'))..writeAsBytesSync([1]);
      final adapter = _FakeAdapter((c, i) => none());
      final err = await _failureOf(make(adapter).generate(
        backend: _backend(),
        workflow: _workflow(
            argBindings: const {
              'prompt': [
                ['6', 'text']
              ],
              'width': [
                ['404', 'width']
              ]
            },
            presets: const {}),
        kind: MediaKind.image,
        args: _args(width: 512, inputImagePaths: [png.path]),
      ));
      expect((err as MediaGenException).kind, MediaGenErrorKind.workflow);
      expect(adapter.calls, isEmpty, reason: '绑定写错就一条请求都不发，包括上传');
    });
  });

  // =========================================================================
  // 契约里的四个纯函数（本服务的技术核心：填错参数不报错、只出废图，所以
  // 类型收敛与绑定点名必须在纯函数层就钉死，真机联调永远验不到这一层）。
  // =========================================================================
  group('契约纯函数：parseComfyuiWorkflow', () {
    test('UI 格式（含 nodes/links）被拒，并告诉用户去哪儿导 API 格式', () {
      final r = parseComfyuiWorkflow(
          '{"nodes":[{"id":1,"type":"KSampler"}],"links":[[1,2,0,3,1,"LATENT"]]}');
      expect(r.ok, isFalse);
      expect(r.graph, isNull);
      expect(r.error, contains('UI 格式'));
      expect(r.error, contains('API 格式'), reason: '文案要能自解答');
    });

    test('API 格式成功；{"prompt":{…}} 包一层也自动剥壳', () {
      final api = parseComfyuiWorkflow(
          '{"6":{"class_type":"CLIPTextEncode","inputs":{"text":"hi"}}}');
      expect(api.ok, isTrue);
      expect(api.graph, isNotNull);
      expect(api.graph!['6']['class_type'], 'CLIPTextEncode');

      final wrapped = parseComfyuiWorkflow(
          '{"prompt":{"6":{"class_type":"CLIPTextEncode","inputs":{"text":"hi"}}}}');
      expect(wrapped.ok, isTrue);
      expect(wrapped.graph!.keys, ['6'], reason: '老导出格式包一层也得能用');
    });

    test('脏输入逐类给中文文案（空/非法 JSON/顶层非对象/缺 inputs）', () {
      expect(parseComfyuiWorkflow('   ').error, contains('工作流为空'));
      expect(parseComfyuiWorkflow('{oops').error, contains('不是合法 JSON'));
      expect(parseComfyuiWorkflow('[1,2]').error, contains('顶层必须是对象'));
      expect(parseComfyuiWorkflow('{}').error, contains('没有任何节点'));
      expect(parseComfyuiWorkflow('{"6":{"class_type":"X"}}').error,
          contains('缺少 inputs'));
      expect(parseComfyuiWorkflow('{"6":"不是对象"}').error, contains('不是对象'));
    });
  });

  group('契约纯函数：detectComfyuiBindings', () {
    test('CLIPTextEncode.text / ckpt_name / KSampler 数值项都能自动发现', () {
      final out = detectComfyuiBindings(_graph());
      expect(out['prompt'], [
        ['6', 'text']
      ]);
      expect(out['negative'], [
        ['7', 'text']
      ], reason: '负向节点单独归到 negative');
      expect(out['model'], [
        ['3', 'ckpt_name']
      ]);
      expect(out['seed'], [
        ['10', 'seed']
      ]);
      expect(out['steps'], [
        ['10', 'steps']
      ]);
      expect(out['cfg'], [
        ['10', 'cfg']
      ]);
      expect(out['width'], [
        ['9', 'width']
      ]);
      expect(out['height'], [
        ['9', 'height']
      ]);
    });

    test('正向提示词绝不落到负向节点；连线的 text 不入选（会断图）', () {
      final g = <String, dynamic>{
        '6': {
          'class_type': 'CLIPTextEncode',
          'inputs': {
            'text': ['5', 0] // 连线：不能当可填字段
          }
        },
        '7': {
          'class_type': 'CLIPNegativeEncode',
          'inputs': {'text': '糊'}
        },
      };
      final out = detectComfyuiBindings(g);
      expect(out.containsKey('prompt'), isFalse, reason: '唯一的 text 是连线 → 不预选');
      expect(out['negative'], [
        ['7', 'text']
      ]);
    });
  });

  group('契约纯函数：fillComfyuiWorkflow', () {
    Map<String, dynamic> graphWithBool() => {
          '9': {
            'class_type': 'EmptyLatentImage',
            'inputs': {'width': 512, 'height': 512, 'batch_size': 1}
          },
          '10': {
            'class_type': 'KSampler',
            'inputs': {'seed': 0, 'steps': 20, 'cfg': 5.0, 'denoise': true}
          },
        };

    test('int 写回仍是 int（不许变字符串），bool 仍是 bool，float 仍是 float', () {
      final res = fillComfyuiWorkflow(
        graphWithBool(),
        {
          'width': [
            ['9', 'width']
          ],
          'seed': [
            ['10', 'seed']
          ],
          'cfg': [
            ['10', 'cfg']
          ],
          'flag': [
            ['10', 'denoise']
          ],
        },
        {
          'width': '1024', // 字符串也要收敛成 int
          'seed': 42.0, // double 收成 int
          'cfg': '7.5', // 字符串收敛成 double
          'flag': 'true', // 字符串收敛成 bool
        },
      );
      expect(res.ok, isTrue);
      final inputs = res.graph!['10']['inputs'] as Map;
      expect(res.graph!['9']['inputs']['width'], 1024);
      expect(res.graph!['9']['inputs']['width'], isA<int>());
      expect(inputs['seed'], 42);
      expect(inputs['seed'], isA<int>(), reason: 'seed 变成字符串会被 ComfyUI 拒');
      expect(inputs['cfg'], 7.5);
      expect(inputs['cfg'], isA<double>());
      expect(inputs['denoise'], isTrue);
      expect(inputs['denoise'], isA<bool>());
    });

    test('没绑定的参数一个都不许动（含 presets 里的野字段）', () {
      final res = fillComfyuiWorkflow(graphWithBool(), {
        'width': [
          ['9', 'width']
        ]
      }, {
        'width': 1024,
        'steps': 99, // 没绑定 → 忽略
        'seed': 555, // 没绑定 → 忽略
        'nonsense': 'x', // 根本不存在的槽位
      });
      expect(res.ok, isTrue);
      final inputs = res.graph!['10']['inputs'] as Map;
      expect(inputs['steps'], 20, reason: '未绑定的参数不许回退乱猜');
      expect(inputs['seed'], 0);
      expect(res.graph!.length, 2);
      expect(res.applied.keys, ['width']);
    });

    test('绑定指向不存在的节点 → 报错点名，不静默跳过', () {
      final res = fillComfyuiWorkflow(graphWithBool(), {
        'width': [
          ['404', 'width']
        ]
      }, {'width': 512});
      expect(res.ok, isFalse);
      expect(res.graph, isNull);
      expect(res.error, contains('404'));
      expect(res.error, contains('width'));
    });

    test('节点没有该输入 / 想写连线 → 报错而不是塞坏图', () {
      final missing = fillComfyuiWorkflow(graphWithBool(), {
        'width': [
          ['9', 'nope']
        ]
      }, {'width': 512});
      expect(missing.ok, isFalse);
      expect(missing.error, contains('nope'));

      final linked = fillComfyuiWorkflow({
        '9': {
          'class_type': 'EmptyLatentImage',
          'inputs': {
            'width': ['8', 0]
          }
        }
      }, {
        'width': [
          ['9', 'width']
        ]
      }, {'width': 512});
      expect(linked.ok, isFalse);
      expect(linked.error, contains('连线'));
    });

    test('类型收敛不了就报错，绝不静默塞字符串进去', () {
      final res = fillComfyuiWorkflow(graphWithBool(), {
        'width': [
          ['9', 'width']
        ]
      }, {'width': '宽一点'});
      expect(res.ok, isFalse);
      expect(res.error, contains('类型不匹配'));
    });

    test('applied 如实反映写入了哪些槽位（卡片照妖镜的数据源）', () {
      final res = fillComfyuiWorkflow(graphWithBool(), {
        'width': [
          ['9', 'width']
        ],
        'seed': [
          ['10', 'seed']
        ],
      }, {'width': 1024, 'seed': 8, 'steps': 30});
      expect(res.applied, {
        'width': ['9', 'width', 1024],
        'seed': ['10', 'seed', 8],
      }, reason: '没写入的 steps 不许出现在 applied 里');
    });
  });

  group('契约纯函数：validateComfyuiBindings', () {
    test('坏绑定逐条点名（未知参数名 / 空绑定 / 不完整 / 节点或字段不存在）', () {
      final errs = validateComfyuiBindings(_graph(), {
        'unknown_slot': [
          ['6', 'text']
        ],
        'seed': const [],
        'steps': [
          ['10']
        ],
        'width': [
          ['404', 'width']
        ],
        'height': [
          ['9', 'nope']
        ],
      });
      expect(errs.any((e) => e.contains('unknown_slot')), isTrue);
      expect(errs.any((e) => e.contains('没有绑定任何节点')), isTrue);
      expect(errs.any((e) => e.contains('不完整')), isTrue);
      expect(errs.any((e) => e.contains('404')), isTrue);
      expect(errs.any((e) => e.contains('nope')), isTrue);
      expect(errs, hasLength(5));
    });

    test('好绑定 → 空列表（导入工作流时能直接当绿灯用）', () {
      expect(validateComfyuiBindings(_graph(), _bindings()), isEmpty);
    });

    test('kMediaArgSlots 与 kMediaArgInputHints 键一致（新增槽位不漏候选名）', () {
      for (final slot in kMediaArgSlots) {
        expect(kMediaArgInputHints.containsKey(slot), isTrue,
            reason: '槽位 $slot 没有候选输入名，面板自动发现会永远选不到它');
        expect(kMediaArgInputHints[slot], isNotEmpty);
      }
    });
  });

  // =========================================================================
  group('错误分型：哪些能重试、哪些不能', () {
    test('502/503/504 → serverBusy 且 isTransient（代理先答/服务在重启）', () async {
      for (final code in [502, 503, 504]) {
        final adapter = _FakeAdapter((c, i) => jsonReply({'err': 'bad gateway'}, code));
        final err = await _failureOf(make(adapter).generate(
          backend: _backend(),
          workflow: _workflow(),
          kind: MediaKind.image,
          args: _args(),
        ));
        final ex = err as MediaGenException;
        expect(ex.kind, MediaGenErrorKind.serverBusy, reason: 'HTTP $code');
        expect(ex.isTransient, isTrue, reason: 'HTTP $code 必须可重试');
        expect(ex.message, contains('下一步'));
      }
    });

    test('500 → server 且不可重试（节点内部炸了，重试还是失败）', () async {
      final adapter = _FakeAdapter((c, i) => jsonReply({'err': 'boom'}, 500));
      final err = await _failureOf(make(adapter).generate(
        backend: _backend(),
        workflow: _workflow(),
        kind: MediaKind.image,
        args: _args(),
      ));
      final ex = err as MediaGenException;
      expect(ex.kind, MediaGenErrorKind.server);
      expect(ex.isTransient, isFalse);
    });

    test('取件 502 → serverBusy 可重试；404 → decode 不可重试', () async {
      Future<MediaGenException> viewFailure(int code) {
        final adapter = _FakeAdapter((call, i) {
          if (call.method == 'POST' && call.path == '/prompt') {
            return jsonReply({'prompt_id': 'pid-1'});
          }
          if (call.path.startsWith('/history/')) {
            return jsonReply(_completedHistory(outputs: {
              '12': {
                'images': [
                  {'filename': 'a.png', 'subfolder': '', 'type': 'output'}
                ]
              }
            }));
          }
          if (call.path == '/view') return jsonReply({'err': 'x'}, code);
          return none();
        });
        return _failureOf(make(adapter).generate(
          backend: _backend(),
          workflow: _workflow(),
          kind: MediaKind.image,
          args: _args(),
        )).then((e) => e as MediaGenException);
      }

      final busy = await viewFailure(502);
      expect(busy.kind, MediaGenErrorKind.serverBusy);
      expect(busy.isTransient, isTrue, reason: '代理先答，重试有可能成功');
      final missing = await viewFailure(404);
      expect(missing.kind, MediaGenErrorKind.decode);
      expect(missing.isTransient, isFalse);
      expect(missing.message, contains('output'));
    });

    test('连接被拒 → unreachable 可重试；401 / 400 / 校验失败 不可重试', () async {
      final refused = _FakeAdapter(
          (c, i) => const _NetFail(DioExceptionType.connectionError));
      final e1 = await _failureOf(make(refused).generate(
        backend: _backend(),
        workflow: _workflow(),
        kind: MediaKind.image,
        args: _args(),
      )) as MediaGenException;
      expect(e1.kind, MediaGenErrorKind.unreachable);
      expect(e1.isTransient, isTrue);

      final denied = _FakeAdapter((c, i) => jsonReply({}, 401));
      final e2 = await _failureOf(make(denied).generate(
        backend: _backend(),
        workflow: _workflow(),
        kind: MediaKind.image,
        args: _args(),
      )) as MediaGenException;
      expect(e2.kind, MediaGenErrorKind.unauthorized);
      expect(e2.isTransient, isFalse);

      final rejected = _FakeAdapter((c, i) => jsonReply({'error': 'bad'}, 400));
      final e3 = await _failureOf(make(rejected).generate(
        backend: _backend(),
        workflow: _workflow(),
        kind: MediaKind.image,
        args: _args(),
      )) as MediaGenException;
      expect(e3.kind, MediaGenErrorKind.workflow);
      expect(e3.isTransient, isFalse);

      final badBind = _FakeAdapter((c, i) => none());
      final e4 = await _failureOf(make(badBind).generate(
        backend: _backend(),
        workflow: _workflow(presets: const {'steps': '很多'}),
        kind: MediaKind.image,
        args: _args(),
      )) as MediaGenException;
      expect(e4.kind, MediaGenErrorKind.workflow);
      expect(e4.isTransient, isFalse);
      expect(badBind.calls, isEmpty);
    });

    test('提交卡死（代理不回包）→ timeout 且可重试', () async {
      final hanging = Completer<void>();
      final adapter = _FakeAdapter(
          (c, i) => hanging.future.then((_) => jsonReply({'prompt_id': 'x'})));
      final err = await _failureOf(make(adapter).generate(
        backend: MediaBackend(
          id: 'b1',
          name: '慢代理',
          kind: MediaBackendKind.comfyui,
          baseUrl: 'http://127.0.0.1:8188',
          submitTimeout: const Duration(milliseconds: 60),
        ),
        workflow: _workflow(),
        kind: MediaKind.image,
        args: _args(),
      ));
      final ex = err as MediaGenException;
      expect(ex.kind, MediaGenErrorKind.timeout);
      expect(ex.isTransient, isTrue);
      expect(ex.message, contains('提交任务超时'));
      expect(ex.message, contains('下一步'));
      hanging.complete();
    });

    test('取消不算瞬态（工具层不该拿"已取消"去自动重试）', () async {
      late ComfyuiGenService svc;
      final adapter = _FakeAdapter((call, i) {
        if (call.method == 'POST' && call.path == '/prompt') {
          return jsonReply({'prompt_id': 'pid-1'});
        }
        if (call.path.startsWith('/history/')) {
          if (i == 0) svc.cancelActive();
          return jsonReply({});
        }
        return jsonReply({});
      });
      svc = make(adapter);
      final ex = await _failureOf(svc.generate(
        backend: _backend(),
        workflow: _workflow(),
        kind: MediaKind.image,
        args: _args(),
      )) as MediaGenException;
      expect(ex.kind, MediaGenErrorKind.cancelled);
      expect(ex.isTransient, isFalse);
    });
  });

  // =========================================================================
  // 产物键名不可信（真机 2026-12-01 抓出来的坑）
  //
  // geekpro ComfyUI 0.46.0 实测：官方 `SaveVideo` 把 mp4 挂在 **`images`** 键下 ——
  //   outputs['10'] = {'images': [{'filename': 'TongYiLite_00002_.mp4', …}],
  //                    'animated': …}
  // 当时 kComfyuiOutputKeys[video] 只写 videos/gifs/video，手机于是报
  // "任务完成但未找到产物（限定节点：10）"，而服务器上 mp4 实实在在已生成 ——
  // 用户视角 = 白等一分钟一无所获。判据从"键名"改成"扩展名"后修复。
  // =========================================================================
  group('产物挑选按扩展名判定（不按键名）', () {
    test('SaveVideo 把 mp4 挂在 images 键下也必须取到', () async {
      final adapter = _FakeAdapter(successScript(
        outputs: {
          '10': {
            'images': [
              {
                'filename': 'TongYiLite_00002_.mp4',
                'subfolder': '',
                'type': 'output',
                'metadata': {
                  'kind': 'video',
                  'width': 512,
                  'height': 512,
                  'duration': 4.875,
                  'fps': 8.0,
                  'frame_count': 39
                }
              }
            ],
            'animated': 'fake',
          }
        },
        bytes: (i) => [0x00, 0x00, 0x00, 0x20, 0x66, 0x74, 0x79, 0x70, i],
      ));
      final r = await make(adapter).generate(
        backend: _backend(),
        workflow: _workflow(kind: MediaKind.video, outputNodeIds: const ['10']),
        kind: MediaKind.video,
        args: _args(),
      );
      expect(r.paths, hasLength(1), reason: '产物在 images 键下也要挑得出来');
      expect(r.paths.single, endsWith('.mp4'));
      expect(adapter.calls.where((c) => c.path == '/view'), hasLength(1));
    });

    test('跨介质不许误收：音乐任务不能把同节点里的 mp4 当产物', () async {
      final adapter = _FakeAdapter(successScript(
        outputs: {
          '10': {
            'images': [
              {'filename': 'wrong.mp4', 'subfolder': '', 'type': 'output'}
            ],
            'audio': [
              {'filename': 'right.flac', 'subfolder': 'aud', 'type': 'output'}
            ],
          }
        },
        bytes: (i) => [0x66, 0x4c, 0x61, 0x43, i],
      ));
      final r = await make(adapter).generate(
        backend: _backend(),
        workflow: _workflow(kind: MediaKind.music, outputNodeIds: const ['10']),
        kind: MediaKind.music,
        args: _args(),
      );
      expect(r.paths.single, endsWith('.flac'));
      expect(adapter.calls
          .where((c) => c.path == '/view')
          .map((c) => c.query['filename']), ['right.flac']);
    });

    test('限定节点里真没有该介质产物时，报错要说清扫了哪些节点', () async {
      final adapter = _FakeAdapter(successScript(
        outputs: {
          '10': {
            'images': [
              {'filename': 'only_a_picture.png', 'subfolder': '', 'type': 'output'}
            ]
          }
        },
      ));
      final e = await _failureOf(make(adapter).generate(
        backend: _backend(),
        workflow: _workflow(kind: MediaKind.video, outputNodeIds: const ['10']),
        kind: MediaKind.video,
        args: _args(),
      ));
      expect(e, isA<MediaGenException>());
      expect((e as MediaGenException).message, contains('10'));
    });
  });
  // =========================================================================
  // 告警口径（真机 2026-12-01 两轮才修对）
  //
  // 卡片实拍同时挂着两条自相矛盾的告警：
  //   ⚠ 这些参数在工作流里没有绑定落点，不会生效：duration
  //   ⚠ 已按输入名自动写入：duration（图里落点唯一，所以直接生效了…）
  // 根因：unbound 用"没勾 + 图里有候选"当判据，与自动兜底是**同一个**判据，于是同一批
  // 参数被报两遍。正确判据是"图里有候选但最终没写进去" = `detected − applied`，
  // 因此必须在 fill **之后**计算。以下用真机那张 AV 图（10 节点，时长输入名是 length）
  // 原样钉住三件事。
  // =========================================================================
  group('参数告警口径（真机 AV 图，时长输入叫 length）', () {
    Map<String, dynamic> avGraph() => {
          '1': {
            'class_type': 'UNETLoader',
            'inputs': {'unet_name': 'minimax_h3_fl2va.safetensors', 'weight_dtype': 'default'}
          },
          '2': {
            'class_type': 'CLIPLoader',
            'inputs': {'clip_name': 'qwen3vl.safetensors', 'type': 'minimax', 'device': 'default'}
          },
          '3': {'class_type': 'VAELoader', 'inputs': {'vae_name': 'minimax_h3_video_vae.safetensors'}},
          '4': {'class_type': 'CLIPTextEncode', 'inputs': {'text': 'cinematic', 'clip': ['2', 0]}},
          '5': {'class_type': 'CLIPTextEncode', 'inputs': {'text': 'blurry', 'clip': ['2', 0]}},
          '6': {
            'class_type': 'EmptyMiniMaxH3LatentAV',
            'inputs': {'width': 512, 'height': 512, 'length': 33}
          },
          '7': {
            'class_type': 'KSampler',
            'inputs': {
              'model': ['1', 0], 'seed': 1, 'steps': 4, 'cfg': 5.0,
              'sampler_name': 'euler', 'scheduler': 'simple', 'denoise': 1.0,
              'positive': ['4', 0], 'negative': ['5', 0], 'latent_image': ['6', 0]
            }
          },
          '8': {'class_type': 'VAEDecode', 'inputs': {'samples': ['7', 0], 'vae': ['3', 0]}},
          '9': {'class_type': 'CreateVideo', 'inputs': {'images': ['8', 0], 'fps': 8.0}},
          '10': {
            'class_type': 'SaveVideo',
            'inputs': {'video': ['9', 0], 'filename_prefix': 'TongYiLite', 'format': 'auto'}
          },
        };

    MediaWorkflow avWorkflow() => MediaWorkflow(
          id: 'wf_minimax_av',
          name: 'MiniMax H3 短片',
          backendId: 'b1',
          kind: MediaKind.video,
          workflowJson: avGraph(),
          // 装机配方实际勾了这些：注意**没有** duration（它叫 length，用户勾不到）
          argBindings: const {
            'prompt': [
              ['4', 'text']
            ],
            'negative': [
              ['5', 'text']
            ],
            'seed': [
              ['7', 'seed']
            ],
            'steps': [
              ['7', 'steps']
            ],
            'cfg': [
              ['7', 'cfg']
            ],
            'width': [
              ['6', 'width']
            ],
            'height': [
              ['6', 'height']
            ],
            'fps': [
              ['9', 'fps']
            ],
          },
          outputNodeIds: ['10'],
        );

    _Responder avScript() => (call, i) {
          if (call.method == 'POST' && call.path == '/prompt') {
            return jsonReply({'prompt_id': 'pid-av'});
          }
          if (call.method == 'GET' && call.path == '/prompt') {
            return jsonReply({
              'exec_info': {'queue_remaining': 0}
            });
          }
          if (call.path.startsWith('/history/')) {
            return i < 1
                ? jsonReply({})
                : jsonReply(_completedHistory(outputs: {
                    '10': {
                      'images': [
                        {
                          'filename': 'TongYiLite_00004_.mp4',
                          'subfolder': '',
                          'type': 'output',
                          'metadata': {'kind': 'video', 'fps': 12.0, 'frame_count': 17}
                        }
                      ]
                    }
                  }));
          }
          if (call.path == '/view') {
            return bytesReply([0x00, 0x00, 0x20, 0x66, 0x66, 0x74, 0x79, 0x70, i]);
          }
          return none();
        };

    // 行为变更（2026-12-01）：本组原先有两条测试**明文主张** duration 必须自动写进
    // `6.length`（`expect(applied['duration'][2], 17)`）。那是把 24 倍单位错误固化成了
    // 期望值：H3 的 length 是 24fps 帧数，17 秒被写成 17 帧（真机产物
    // `TongYiLite_00010_.mp4` 就是 5 帧 @fps8 ≈ 0.6 秒的废片）。守卫见
    // kDurationAmbiguousInputs；两条旧断言按新语义重写如下，旧意图的原文留在注释里。
    test('duration 不许被自动兜到 length 上，且必须如实报"不会生效"', () async {
      final adapter = _FakeAdapter(avScript());
      final r = await make(adapter).generate(
        backend: _backend(),
        workflow: avWorkflow(),
        kind: MediaKind.video,
        args: _args(width: 512, height: 512, steps: 4, cfg: 5.0, durationSec: 17, fps: 12),
      );
      // 旧断言：warnings 里不许出现"不会生效"、applied 里 duration=[6,length,17]。
      expect(r.warnings.any((w) => w.contains('不会生效') && w.contains('duration')),
          isTrue,
          reason: '秒与帧不能自动撮合，宁可不生效也要说出来');
      expect(r.warnings.any((w) => w.contains('自动写入') && w.contains('duration')),
          isFalse,
          reason: '更不许报"已自动写入"——那是拿猜的数冒充已生效');
      final applied = r.meta['applied']! as Map;
      expect(applied.containsKey('duration'), isFalse);
      final submitted = submittedGraph(adapter);
      expect((submitted['6'] as Map)['inputs']['length'], 33,
          reason: '图内帧数必须原地不动（33），不能被秒数覆盖');
      // 模型真机反馈的第二个缺陷（它自己发现并提醒了用户）：参数没生效时，结果头部
      // 仍回显「时长 5.0 秒」—— 那是**请求值**冒充成片属性。没验证过的数字不许报。
      expect(r.durationSec, isNull,
          reason: 'duration 没写进任何节点，就不许在结果里报"时长 X 秒"');
      expect(r.fps, 12, reason: 'fps 是真写进 9.fps 的，可以报');
      // 其余参数照常生效，守卫不能顺手把别的也拦了。
      expect((submitted['9'] as Map)['inputs']['fps'], 12.0);
      expect((applied['width']! as List)[2], 512);
    });

    test('图里根本没有该输入的参数，一条告警都不发（图片任务里的 duration 不再被骂）', () async {
      final adapter = _FakeAdapter(successScript());
      final r = await make(adapter).generate(
        backend: _backend(),
        workflow: _workflow(), // 默认出图图：没有 duration/fps 这类输入
        kind: MediaKind.image,
        args: _args(durationSec: 30, fps: 8),
      );
      expect(r.warnings.where((w) => w.contains('不会生效')), isEmpty,
          reason: '参数对本图无意义 ≠ 用户配错了，报出来只是噪音');
    });

    test('唯一候选也不许猜：duration 对 length 一律报"没有绑定落点"', () async {
      // 旧用例靠"再造一个 length 让候选不唯一"来触发这条告警——因为那时**唯一
      // 候选会被自动兜住**。守卫之后不再需要制造歧义：唯一也好、多个也好，
      // duration 都不许自动命中 length，两条路径都得如实说出来。
      final g = avGraph();
      // 再造一个 length 输入：duration 的落点不再唯一
      g['6b'] = {
        'class_type': 'EmptyMiniMaxH3LatentAV',
        'inputs': {'width': 256, 'height': 256, 'length': 9}
      };
      final adapter = _FakeAdapter(avScript());
      final r = await make(adapter).generate(
        backend: _backend(),
        workflow: MediaWorkflow(
          id: 'wf_two_len',
          name: '两个 length 的图',
          backendId: 'b1',
          kind: MediaKind.video,
          workflowJson: g,
          argBindings: const {
            'width': [
              ['6', 'width']
            ],
          },
          outputNodeIds: ['10'],
        ),
        kind: MediaKind.video,
        args: _args(durationSec: 17),
      );
      expect(r.warnings.any((w) => w.contains('不会生效') && w.contains('duration')), isTrue,
          reason: '两个候选都不许写，必须明说没生效');
      expect(r.warnings.any((w) => w.contains('自动写入') && w.contains('duration')), isFalse);
    });

    test('守卫不许误伤别的槽位：唯一候选的 fps 仍应被自动兜住并说明是猜的', () async {
      // 只封 duration↔length 这一对（单位歧义）。若哪天有人把守卫写宽（例如
      // "length 一律不自动绑"或"所有槽位都不许自动绑"），这条会立刻红。
      final adapter = _FakeAdapter(avScript());
      final wf = avWorkflow();
      final noFps = MediaWorkflow(
        id: wf.id,
        name: wf.name,
        backendId: wf.backendId,
        kind: wf.kind,
        workflowJson: wf.workflowJson,
        // 故意从 argBindings 里去掉 fps：让 9.fps 只能靠自动发现兜住。
        argBindings: const {
          'prompt': [
            ['4', 'text']
          ],
          'negative': [
            ['5', 'text']
          ],
        },
        outputNodeIds: ['10'],
      );
      final r = await make(adapter).generate(
        backend: _backend(),
        workflow: noFps,
        kind: MediaKind.video,
        args: _args(durationSec: 17, fps: 12),
      );
      expect(r.warnings.any((w) => w.contains('自动写入') && w.contains('fps')), isTrue,
          reason: '无歧义槽位的自动兜底是既有能力，守卫不能顺手关掉');
      expect((submittedGraph(adapter)['9'] as Map)['inputs']['fps'], 12.0);
      // 同一张图上的 duration 依旧不生效、依旧报出来。
      expect(r.warnings.any((w) => w.contains('不会生效') && w.contains('duration')), isTrue);
    });
  });
}


// ---------------------------------------------------------------------------
// 路径小工具（测试里不引 package:path，够用即可）
// ---------------------------------------------------------------------------

final String _sep = Platform.pathSeparator;

String pJoin(String a, String b) => '$a$_sep$b';

String pBasename(String path) => path.split(_sep).last;

String pDirname(String path) {
  final i = path.lastIndexOf(_sep);
  return i <= 0 ? path : path.substring(0, i);
}
