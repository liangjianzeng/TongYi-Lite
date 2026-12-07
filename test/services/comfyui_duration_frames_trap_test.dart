// `duration`(秒) 与 `length`(帧) 的单位陷阱（2026-12-01 真机踩过）。
//
// 场景：MiniMax H3 的 `MiniMaxH3ImageToVideo.length` / `EmptyMiniMaxH3LatentAV.length`
// 是**24fps 下的帧数**（节点 tooltip：124 ≈ 5s），而模型侧 `duration` 传的是**秒**。
// `kMediaArgInputHints['duration']` 的候选名里含 `length`，绑定层又是
// `[nodeId, input]` 纯映射（无换算能力），所以把 duration 绑到 length 会让
// `duration: 5` 变成 5 帧 ≈ 0.2 秒的废片 —— 而且**一路没有任何报错**，
// 因为 5 恰好在节点的合法区间内（min 5）。
//
// 真机两次三番：
//  ① 装机工作流 argBindings **没有**绑 duration，`detectComfyuiBindings`
//     （"全图唯一就兜住"）替它绑上，产出 `TongYiLite_00010_.mp4` = 5 帧 @fps8；
//  ② 加守卫后只把候选摘掉、不说话了 ⇒ 参数从"错 24 倍"变成"悄悄没生效"，
//     于是另开 `detectRefusedAutoBindings` 把"为什么不生效"讲出来。
//
// 本文件既钉住这个事实，也钉住**提示文本本身**：模型会把这段照抄给用户，
// 它含糊，用户就被误导（真机上模型曾据旧提示给出"8fps 下 5 秒 = 40 帧"的错算）。

import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';
import 'package:path/path.dart' as p;

import 'package:dio/dio.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:path_provider_platform_interface/path_provider_platform_interface.dart';

import 'package:tongyi_lite/models/media_backend.dart';
import 'package:tongyi_lite/services/comfyui_gen_service.dart';

// ---------------------------------------------------------------------------
// 假适配器（与 comfyui_gen_service_test.dart 同源，按本文件需要精简）
// ---------------------------------------------------------------------------

/// path_provider 在 VM 测试里没有实现，上传/落盘路径会打插件通道 —— 桩掉。
class _TestPathProvider extends PathProviderPlatform {
  _TestPathProvider(this.root);
  final String root;
  @override
  Future<String?> getApplicationDocumentsPath() async => p.join(root, 'documents');
  @override
  Future<String?> getExternalStoragePath() async => p.join(root, 'external');
  // getExternalStorageDirectoryPath：当前 path_provider_platform_interface 版本
  // 已无此方法（analyze: override_on_non_overriding_member），死代码删除。
  @override
  Future<String?> getTemporaryPath() async => root;
}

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
}

class _Reply {
  const _Reply(this.status, this.body, {this.rawBytes}) : _raw = null;
  final int status;
  final String body;
  final List<int>? rawBytes;
  final String? _raw;

  List<int> get bytes => rawBytes ?? utf8.encode(_raw ?? body);
  bool get asJson => rawBytes == null && _raw == null;
}

_Reply jsonReply(Object? obj, [int status = 200]) => _Reply(status, jsonEncode(obj));
_Reply bytesReply(List<int> bytes) => _Reply(200, '', rawBytes: bytes);
_Reply none([int status = 200]) => _Reply(status, '{}');

typedef _Responder = Object Function(_Call call, int samePathIndex);

class _FakeAdapter implements HttpClientAdapter {
  _FakeAdapter(this.onCall);

  final _Responder onCall;
  final List<_Call> calls = [];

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
    final idx = calls
        .where((c) => c.method == call.method && c.path == call.path)
        .length;
    final r = await onCall(call, idx - 1) as _Reply;
    return ResponseBody.fromBytes(r.bytes, r.status, headers: {
      HttpHeaders.contentTypeHeader: [
        r.asJson ? 'application/json' : 'application/octet-stream'
      ],
    });
  }

  @override
  void close({bool force = false}) {}
}

ComfyuiGenService make(_FakeAdapter adapter) => ComfyuiGenService(
      dio: Dio(BaseOptions(connectTimeout: const Duration(seconds: 1)))
        ..httpClientAdapter = adapter,
      pollInterval: const Duration(milliseconds: 1),
      pollMaxInterval: const Duration(milliseconds: 2),
    );

/// 与真机 I2V 工作流同构的最小图（节点类名与线上装机一致）。
Map<String, dynamic> _h3Graph({required int length}) => {
      '1': {
        'class_type': 'UNETLoader',
        'inputs': {'unet_name': 'minimax_h3_fl2va_pruned_int8_convrot.safetensors'}
      },
      '2': {
        'class_type': 'CLIPLoader',
        'inputs': {'clip_name': 'qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors'}
      },
      '3': {
        'class_type': 'VAELoader',
        'inputs': {'vae_name': 'minimax_h3_video_vae_fp16.safetensors'}
      },
      '11': {
        'class_type': 'LoadImage',
        'inputs': {'image': '__必须传input_image__.png'}
      },
      '6': {
        'class_type': 'MiniMaxH3ImageToVideo',
        'inputs': {
          'clip': ['2', 0],
          'vae': ['3', 0],
          'prompt': '镜头缓慢推近',
          'width': 512,
          'height': 512,
          'length': length,
          'first_frame': ['11', 0],
        }
      },
      '7': {
        'class_type': 'KSampler',
        'inputs': {
          'model': ['1', 0],
          'seed': 1,
          'steps': 4,
          'cfg': 5.0,
          'sampler_name': 'euler',
          'scheduler': 'simple',
          'denoise': 1.0,
          'positive': ['6', 0],
          'negative': ['6', 0],
          'latent_image': ['6', 1],
        }
      },
      '8': {
        'class_type': 'VAEDecode',
        'inputs': {'samples': ['7', 0], 'vae': ['3', 0]}
      },
      '9': {
        'class_type': 'CreateVideo',
        'inputs': {'images': ['8', 0], 'fps': 24.0}
      },
      '10': {
        'class_type': 'SaveVideo',
        'inputs': {'video': ['9', 0], 'filename_prefix': 'TongYiLite'}
      },
    };

MediaBackend _backend() => MediaBackend(
      id: 'b1',
      name: 'geekpro 5060Ti · ComfyUI',
      kind: MediaBackendKind.comfyui,
      baseUrl: 'http://127.0.0.1:8188/',
      apiKey: 'sk-test',
    );

MediaWorkflow _i2vWorkflow({Map<String, List<List<String>>>? argBindings}) =>
    MediaWorkflow(
      id: 'wf_minimax_i2v',
      name: 'MiniMax H3 图生视频（需入参图做首帧）',
      backendId: 'b1',
      kind: MediaKind.video,
      workflowJson: _h3Graph(length: 125),
      // 线上装机配方的关键决定：**不绑 duration**。
      argBindings: argBindings ??
          const {
            'prompt': [
              ['6', 'prompt']
            ],
            'image': [
              ['11', 'image']
            ],
          },
      outputNodeIds: const ['10'],
    );

late final String _posterPath; // setUpAll 里落一张真文件：服务会校验它存在

MediaGenArgs _args({String prompt = '镜头推近', double? durationSec, int? fps}) =>
    MediaGenArgs(
        prompt: prompt,
        durationSec: durationSec,
        fps: fps,
        inputImagePaths: [_posterPath]);

/// 一次成功的 I2V 应答脚本（产物 125 帧 @24fps）。
_Responder _i2vScript() => (call, i) {
      if (call.method == 'POST' && call.path == '/prompt') {
        return jsonReply({'prompt_id': 'pid-i2v'});
      }
      if (call.method == 'GET' && call.path == '/prompt') {
        return jsonReply({
          'exec_info': {'queue_remaining': 0}
        });
      }
      if (call.path.startsWith('/history/')) {
        return i < 1
            ? jsonReply({})
            : jsonReply({
                'pid-i2v': {
                  'outputs': {
                    '10': {
                      'images': [
                        {
                          'filename': 'TongYiLiteI2V_00001_.mp4',
                          'subfolder': '',
                          'type': 'output',
                          'metadata': {
                            'kind': 'video',
                            'fps': 24.0,
                            'frame_count': 125
                          }
                        }
                      ]
                    }
                  },
                  'status': {'completed': true}
                }
              });
      }
      if (call.path == '/view') {
        return bytesReply([0, 0, 0x20, 0x66, 0x66, 0x74, 0x79, 0x70, i]);
      }
      if (call.path == '/upload/image') {
        return jsonReply({'name': 'poster.png', 'type': 'input'});
      }
      return none();
    };

Map<String, dynamic> submittedGraph(_FakeAdapter adapter) {
  final post =
      adapter.calls.firstWhere((c) => c.method == 'POST' && c.path == '/prompt');
  return post.jsonBody['prompt']! as Map<String, dynamic>;
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  setUpAll(() {
    final dir = Directory.systemTemp.createTempSync('i2v_trap');
    // 内容无关紧要（服务只读字节上传），但要够长过掉空文件检查。
    PathProviderPlatform.instance = _TestPathProvider(dir.path);
    _posterPath = '${dir.path}/poster.png';
    File(_posterPath).writeAsBytesSync(List<int>.filled(2048, 0x80));
  });

  test('把 duration 绑到 length 会静默把秒当帧（绑定层无换算，装机文件禁止这么绑）',
      () {
    final r = fillComfyuiWorkflow(_h3Graph(length: 125), {
      'prompt': [
        ['6', 'prompt']
      ],
      // ↓ 就是这一行造成的事故：duration 是秒，length 是 24fps 帧数。
      'duration': [
        ['6', 'length']
      ],
    }, {'prompt': '镜头缓慢推近', 'duration': 5.0});

    expect(r.ok, isTrue, reason: '填充器不会拦——它只做纯映射：${r.error}');
    expect(r.graph!['6']['inputs']['length'], 5,
        reason: '5（秒）原样落进帧数字段：这就是废片的成因');
    expect(5, isNot(124),
        reason: '5 秒真正该写的帧数是 124 —— 官方 tooltip：min=5、step=17、default=124（≈5s）。'
            '125 不在 17k+5 网格上，会被节点向上吸成 141（实测）');
  });

  // 真机上模型拿到拒绝说明后，给用户开的补救方子是「8fps 下 5 秒 = 40 帧」——
  // 它把**播放**帧率当成了生成帧率。根因是提示只说"24fps 下 1 秒=24 帧"，
  // 没讲清 length 恒按 24fps 计、播放速度另由 CreateVideo.fps 决定。
  // 提示文本由模型照抄给用户，所以把公式钉在这里：含糊就要红。
  test('拒绝说明必须自带算帧公式与"播放帧率"的区分（模型会照抄给用户）', () async {
    final adapter = _FakeAdapter(_i2vScript());
    final r = await make(adapter).generate(
      backend: _backend(),
      workflow: _i2vWorkflow(),
      kind: MediaKind.video,
      args: _args(durationSec: 5.0),
    );
    final w = r.warnings.firstWhere((w) => w.startsWith('duration 不会生效'),
        orElse: () => fail('必须有拒绝说明：${r.warnings}'));
    expect(w, contains('× 24'), reason: '要给出秒→帧的乘数，不能只说"设够"');
    expect(w, contains('124'), reason: '要给"5 秒 = 124 帧"这个现成答案，省得模型算错');
    expect(w, isNot(contains('应填 125')),
        reason: '125 不在 17k+5 网格上（会被吸成 141 播成 5.875 秒）—— 这串文案是给模型'
            '照抄成 UI 的，写错一次就误导所有用户（2026-12-02 被官方 tooltip 证伪：'
            'min=5、step=17、default=124）');
    expect(w, contains('17k+5'), reason: '要说清吸附网格，否则模型填任何数都以为原样生效');
    expect(w, contains('播放'), reason: '必须区分播放帧率，否则模型拿 fps 去除 length');
    expect(w, contains('length ÷ fps'), reason: '播放时长公式要说出来');
  });

  test('事故复现（K40 2026-12-01）：自动发现不许把 duration 猜到 length 上', () async {
    final detected = detectComfyuiBindings(_h3Graph(length: 125));
    expect(detected.containsKey('duration'), isFalse,
        reason: 'length 是帧数，单位有歧义，自动发现不许猜（见 kDurationAmbiguousInputs）');

    // 端到端：与线上一致的"无 duration 绑定 + 自动发现兜底"，帧数必须原地不动。
    final adapter = _FakeAdapter(_i2vScript());
    final r = await make(adapter).generate(
      backend: _backend(),
      workflow: _i2vWorkflow(),
      kind: MediaKind.video,
      args: _args(durationSec: 5.0),
    );
    expect(submittedGraph(adapter)['6'], isNotNull);
    expect((submittedGraph(adapter)['6'] as Map)['inputs']['length'], 125,
        reason: '模型传秒、节点要帧，二者不许被自动撮合');
    expect(r.durationSec, isNull,
        reason: 'duration 没写进任何节点，就不许在结果里报"时长 X 秒"（真机模型自己发现过这个谎）');
  });

  test('但显式绑定仍然生效：ACE-Step 一类后端的 length 真的是秒，不能一刀切', () {
    final r = fillComfyuiWorkflow(_h3Graph(length: 125), {
      'duration': [
        ['6', 'length']
      ], // 用户/装机文件明知单位仍要这么绑
    }, {'duration': 125.0});
    expect(r.ok, isTrue, reason: r.error);
    expect(r.graph!['6']['inputs']['length'], 125,
        reason: '显式意图要尊重 —— 封的只是"自动猜"这条通道');
  });

  test('无歧义的时长候选名照旧能被自动发现（守卫不能误伤）', () {
    final detected = detectComfyuiBindings({
      '1': {
        'class_type': 'SomeNode',
        'inputs': {'duration_seconds': 30, 'fps': 24}
      },
    });
    expect(detected['duration'], [
      ['1', 'duration_seconds']
    ], reason: 'duration_seconds 自描述单位，该命中的还得命中');
  });

  test('契约里 duration 的候选名仍含 length —— 提醒就靠这条测试与常量旁注释', () {
    expect(kMediaArgInputHints['duration'], contains('length'),
        reason: '若哪天把 length 从候选里摘掉，说明已改成显式换算，'
            '请同步删除本文件第一条测试与常量旁的警告注释');
  });
}
