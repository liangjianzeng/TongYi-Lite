/// 智能体媒体链路集成回归（2026-12-01）。
///
/// 起因（用户质问）："生成图/视频都是一个指令办事，LLM 辅助过程没有？那与 agent
/// 能力还有鸡毛关系"。查下来：此前所有真机验收走的都是 `/图 /乐 /视` **口令旁路**
/// （按设计不经 LLM），"模型自己决定调哪个工具、把自然语言折成参数、再拿上一步的
/// 产物去喂下一步"这条**智能体主路**一次都没被端到端验过。
///
/// 本文件补的就是这段，且专挑只有"串起来"才暴露的三件事：
///  1. 模型给的散文 → 参数折算 → **真的落到节点输入上**（不是只落进 args 对象）；
///  2. **跨工具串链**：generate_image 回填的本地路径，被模型原样交给
///     generate_video 后，必须**先上传**、再以服务端返回的名字绑进 LoadImage 节点；
///  3. 音乐必须被 ACE-Step  specialists 抢走，而不是被"能力表里也写了音乐"的
///     ComfyUI 截胡（那是 §17 的架构性回归点）。
///
/// 与 `media_tools_test.dart` 的分工：那边测**工具层**（参数翻译/门控/报错话术，
/// 用的是假 dispatcher）；这边测**回合层**（假 LLM 吐 toolCalls → 注册表 → dispatcher
/// → 两个真后端的假 HTTP 出口），中间没有一环被 mock 掉。
library;

import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:dio/dio.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:tongyi_lite/agent/builtin_tools/media_tools.dart';
import 'package:tongyi_lite/agent/llm/adapter.dart';
import 'package:tongyi_lite/agent/loop/agent.dart';
import 'package:tongyi_lite/agent/loop/config.dart';
import 'package:tongyi_lite/agent/loop/failure.dart';
import 'package:tongyi_lite/agent/session/session.dart';
import 'package:tongyi_lite/agent/tool_definition.dart';
import 'package:tongyi_lite/agent/tool_registry.dart';
import 'package:tongyi_lite/services/acestep_gen_service.dart';
import 'package:tongyi_lite/services/comfyui_gen_service.dart';
import 'package:tongyi_lite/services/media_dispatcher.dart';

import '../helpers/fake_llm.dart';
import '../services/acestep_gen_service_test.dart';

// ===========================================================================
// 假后端：把两个真服务的 HTTP 出口接住，并留下可供断言的现场
// ===========================================================================

class _Call {
  _Call(this.method, this.path, this.query, this.raw, this.contentType);
  final String method;
  final String path;
  final Map<String, String> query;

  /// 原始请求体（JSON 是序列化后的串；multipart 也是原始字节解码，
  /// 所以"有没有真的把文件传上去"能在这里直接看出来）。
  final String raw;
  final String contentType;
  bool get isMultipart => contentType.contains('multipart');
  bool get hasFileBytes => raw.length > 200;
  Map<String, dynamic> get json =>
      raw.isEmpty ? <String, dynamic>{} : Map<String, dynamic>.from(jsonDecode(raw) as Map);
}

typedef _Responder = (int, List<int>)? Function(_Call call, int index);

class _RecordingAdapter implements HttpClientAdapter {
  _RecordingAdapter(this.onCall);

  final _Responder onCall;
  final List<_Call> calls = [];

  @override
  Future<ResponseBody> fetch(
    RequestOptions options,
    Stream<Uint8List>? requestStream,
    Future<dynamic>? cancelFuture,
  ) async {
    var raw = '';
    if (requestStream != null) {
      final chunks = <int>[];
      await for (final c in requestStream) {
        chunks.addAll(c);
      }
      raw = utf8.decode(chunks, allowMalformed: true);
    }
    final call = _Call(
      options.method.toUpperCase(),
      options.uri.path,
      options.uri.queryParameters,
      raw,
      options.headers['Content-Type']?.toString() ?? '',
    );
    calls.add(call);
    final reply = onCall(call, calls.length - 1);
    if (reply == null) {
      throw StateError('未预期的请求 ${call.method} ${call.path}');
    }
    return ResponseBody.fromBytes(reply.$2, reply.$1,
        headers: {
          Headers.contentTypeHeader: [Headers.jsonContentType],
        });
  }

  @override
  void close({bool force = false}) {}

  List<_Call> where(String method, String path) =>
      calls.where((c) => c.method == method && c.path == path).toList();

  _Call one(String method, String path) {
    final list = where(method, path);
    expect(list, hasLength(1), reason: '期望恰好一个 $method $path，实到 ${list.length}');
    return list.single;
  }
}

// ===========================================================================
// 图与后端（形状抄自 docs/tongyilite_media_config.sample.json 的真机配置）
// ===========================================================================

MediaBackend comfyBackend() => const MediaBackend(
      id: 'comfy',
      name: 'ComfyUI（geekpro）',
      kind: MediaBackendKind.comfyui,
      baseUrl: 'http://127.0.0.1:8188',
      enabled: true,
      capabilities: const [
        MediaCapability.image,
        MediaCapability.video,
        MediaCapability.music, // 谎报：音乐必须被让给 ACE-Step
      ],
    );

MediaWorkflow imageWorkflow() => MediaWorkflow(
      id: 'wf_img',
      name: '出图',
      backendId: 'comfy',
      kind: MediaKind.image,
      isDefault: true,
      workflowJson: {
        '3': {
          'class_type': 'CheckpointLoaderSimple',
          'inputs': {'ckpt_name': 'm.safetensors'}
        },
        '6': {
          'class_type': 'CLIPTextEncode',
          'inputs': {'text': '占位', 'clip': ['3', 1]}
        },
        '7': {
          'class_type': 'CLIPNegativeEncode',
          'inputs': {'text': '占位负'}
        },
        '9': {
          'class_type': 'EmptyLatentImage',
          'inputs': {'width': 512, 'height': 512, 'batch_size': 1}
        },
        '10': {
          'class_type': 'KSampler',
          'inputs': {'seed': 0, 'steps': 4, 'cfg': 5.0, 'sampler_name': 'euler'}
        },
        '12': {
          'class_type': 'SaveImage',
          'inputs': {'filename_prefix': 'ComfyUI', 'images': ['10', 0]}
        },
      },
      // 只绑提示词：宽高/seed 故意**不绑**，考 fallbackBindings 的按输入名兜底。
      argBindings: const {
        'prompt': [
          ['6', 'text']
        ]
      },
    );

/// 真机那个案子的现场复现：用户把音乐换成 ACE-Step 之后，**旧的 ComfyUI 音乐配方
/// 往往还留在设置里**，而且物种上完全合法（ComfyUI 本来就能出音乐）、还带节点图
/// "更像能提交"、还排在前面 —— 于是它把音乐劫持回 ComfyUI（logcat 实锤
/// `backend=comfyui_default workflow=wf_fake_music`）。没有这条僵尸配方，专精偏好
/// 的测试就是假绿：narrowed 空会自动回退全池，照样选中 ACE-Step，改坏了也测不出。
MediaWorkflow comfyMusicWorkflow() => MediaWorkflow(
      id: 'wf_fake_music',
      name: '出乐（僵尸遗留）',
      backendId: 'comfy',
      kind: MediaKind.music,
      isDefault: true,
      workflowJson: {
        '20': {
          'class_type': 'CheckpointLoaderSimple',
          'inputs': {'ckpt_name': 'audio.safetensors'}
        },
        '21': {
          'class_type': 'CLIPTextEncode',
          'inputs': {'text': '占位'}
        },
        '22': {'class_type': 'KSampler', 'inputs': {'seed': 0, 'steps': 4}},
        '23': {
          'class_type': 'SaveAudio',
          'inputs': {'filename_prefix': 'ComfyUI', 'audio': ['22', 0]}
        },
      },
      argBindings: const {
        'prompt': [
          ['21', 'text']
        ]
      },
    );

MediaWorkflow avWorkflow() => MediaWorkflow(
      id: 'wf_av',
      name: '短片（AV 联合）',
      backendId: 'comfy',
      kind: MediaKind.video,
      isDefault: true,
      workflowJson: {
        '4': {
          'class_type': 'LoadImage',
          'inputs': {'image': 'placeholder.png'}
        },
        '6': {
          'class_type': 'EmptyMiniMaxH3LatentAV',
          'inputs': {'width': 512, 'height': 512, 'length': 17}
        },
        '7': {
          'class_type': 'CLIPTextEncode',
          'inputs': {'text': '占位'}
        },
        '8': {
          'class_type': 'KSampler',
          'inputs': {'seed': 0, 'steps': 4, 'cfg': 5.0}
        },
        '9': {
          'class_type': 'CreateVideo',
          'inputs': {'images': ['8', 0], 'fps': 8.0}
        },
        '11': {
          'class_type': 'SaveVideo',
          'inputs': {'filename_prefix': 'ComfyUI', 'video': ['9', 0], 'format': 'auto'}
        },
      },
      // 时长/帧率故意不绑：真机踩过的坑（时长输入叫 length，不叫 duration）。
      argBindings: const {
        'prompt': [
          ['7', 'text']
        ]
      },
    );

Map<String, dynamic> _history(String filename, String type) => {
      'pid-1': {
        'outputs': {
          '12': {
            // SaveVideo 也把 mp4 放在 images 键下（§17 真机定案的坑，这里照抄真实形状）
            'images': [
              {'filename': filename, 'subfolder': '', 'type': 'output'}
            ]
          }
        }
      }
    };

void main() {
  late Directory docs;

  setUp(() async {
    docs = await Directory.systemTemp.createTemp('agent_chain');
    ComfyuiGenService.docsDirOverride = () async => docs;
    AceStepGenService.docsDirOverride = () async => docs;
  });
  tearDown(() async {
    ComfyuiGenService.docsDirOverride = null;
    AceStepGenService.docsDirOverride = null;
    if (docs.existsSync()) await docs.delete(recursive: true);
  });

  /// 一次跑完"图 → 视频 → 音乐"的智能体回合，返回现场供断言。
  Future<({ReactLoopAgent agent, FakeLlmAdapter llm, _RecordingAdapter comfy, _RecordingAdapter ace})>
      runChain({
    required String imagePrompt,
    required String videoPrompt,
    required String musicPrompt,
    String? inputImage,
    Map<String, Object?> videoArgs = const {'duration': 6, 'fps': 12},
  }) async {
    // ---- ComfyUI 假出口 ----
    final comfy = _RecordingAdapter((call, i) {
      if (call.method == 'POST' && call.path == '/prompt') {
        final n = call.json['prompt']! as Map<String, dynamic>;
        // 有 SaveVideo 节点 = 视频那次；产物名必须带对应扩展名，取件才走对分支。
        final isVideo = n.values.any((v) => (v as Map)['class_type'] == 'SaveVideo');
        return (200,
            utf8.encode(jsonEncode({'prompt_id': isVideo ? 'pid-video' : 'pid-image'})));
      }
      if (call.method == 'POST' && call.path == '/upload/image') {
        return (200,
            utf8.encode(jsonEncode({'name': 'uploaded_from_agent.png', 'subfolder': '', 'type': 'input'})));
      }
      if (call.method == 'GET' && call.path.startsWith('/history/')) {
        // 按 prompt_id 分发产物：视频给 mp4、出图给 png（服务端就是这么区分的）。
        final isVideo = call.path.contains('video');
        final name = isVideo ? 'ComfyUI_00002_.mp4' : 'ComfyUI_00001_.png';
        return (200, utf8.encode(jsonEncode(_history(name, isVideo ? 'video' : 'image'))));
      }
      if (call.method == 'GET' && call.path == '/view') {
        final name = (call.query['filename'] ?? '').toString();
        final bytes = name.endsWith('.mp4')
            ? <int>[0, 0, 0, 0x20, 0x66, 0x74, 0x79, 0x70] // 伪 mp4 魔数
            : <int>[0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]; // png 魔数
        return (200, bytes);
      }
      if (call.path == '/system_stats' || call.path == '/object_info') {
        return (200, utf8.encode(jsonEncode(<String, dynamic>{})));
      }
      return null;
    });

    // ---- ACE-Step 假出口 ----
    final ace = _RecordingAdapter((call, i) {
      if (call.method == 'POST' && call.path == '/music') {
        return (200, utf8.encode(jsonEncode(musicResp(seconds: 30, seed: 11))));
      }
      if (call.method == 'GET' && call.path.startsWith('/music/')) {
        return (200, List.filled(256, 7));
      }
      if (call.method == 'GET' && call.path == '/health') {
        return (200, utf8.encode(jsonEncode({'service': 'acestep', 'handler_ready': true})));
      }
      return null;
    });

    final dispatcher = MediaDispatcher(
      comfyui: ComfyuiGenService(
        dio: Dio(BaseOptions(connectTimeout: const Duration(seconds: 2)))..httpClientAdapter = comfy,
        pollInterval: const Duration(milliseconds: 1),
        pollMaxInterval: const Duration(milliseconds: 2),
      ),
      acestep: AceStepGenService(
        dio: Dio(BaseOptions(baseUrl: 'http://127.0.0.1:8190'))..httpClientAdapter = ace,
      ),
      // 关键设定：ComfyUI 排在最前且**谎称也能出音乐** —— specialist 偏好
      // 必须把音乐让给 ACE-Step（§17 的架构性回归点）。图/视频仍归它。
    );
    dispatcher.settingsLoader = () async => MediaSettingsSnapshot(
          // 关键设定：ComfyUI 排最前且**谎称也能出音乐** —— specialist 偏好必须
          // 把音乐让给 ACE-Step（§17 的架构性回归点）。图/视频仍归它。
          backends: [comfyBackend(), aceBackend(baseUrl: 'http://127.0.0.1:8190')],
          workflows: [
            comfyMusicWorkflow(), // 僵尸在前，考的就是它抢不走
            imageWorkflow(),
            avWorkflow(),
            aceWorkflow(backendId: 'ace1'),
          ],
        );

    final registry = ToolRegistry();
    for (final t in createMediaTools(
      dispatcher: dispatcher,
      catalog: () => [imageWorkflow(), avWorkflow()],
    )) {
      registry.register(t);
    }

    final llm = FakeLlmAdapter([
      LlmResult(text: '', toolCalls: [
        ToolCall(id: 'c1', name: 'generate_image', arguments: {'prompt': imagePrompt, 'size': '832x1216', 'seed': 5}),
      ]),
      LlmResult(text: '', toolCalls: [
        ToolCall(id: 'c2', name: 'generate_video', arguments: {
          'prompt': videoPrompt,
          'duration': 6,
          'fps': 12,
          if (inputImage != null) 'input_image': inputImage,
        }),
      ]),
      LlmResult(text: '', toolCalls: [
        ToolCall(id: 'c3', name: 'generate_music', arguments: {'prompt': musicPrompt, 'duration': 30, 'seed': 11}),
      ]),
      const LlmResult(text: '三件都好了', toolCalls: []),
    ]);

    final agent = ReactLoopAgent(
      session: SessionLog.fromEvents(const []),
      adapter: llm,
      registry: registry,
      modelId: 'test-model',
      providerKind: ProviderKind.local,
      systemPrompt: 'sys',
      config: const AgentConfig(),
      compaction: const NoCompactionPlugin(),
    );
    await agent.kick('帮我做一条短片素材');
    return (agent: agent, llm: llm, comfy: comfy, ace: ace);
  }

  group('智能体主路：模型吐 toolCalls → 注册表 → 真分派 → 后端', () {
    test('三件套串链：两次 POST /prompt + 一次 POST /music，全部经模型触发', () async {
      final r = await runChain(
        imagePrompt: '赛博朋克雨夜街头，霓虹灯反射湿地面',
        videoPrompt: '镜头缓慢推近，霓虹灯闪烁，雨丝飘落',
        musicPrompt: '爵士，萨克斯，深夜氛围，30 秒',
      );

      expect(r.comfy.where('POST', '/prompt'), hasLength(2),
          reason: '图与视频各提交一次节点图');
      expect(r.ace.where('POST', '/music'), hasLength(1));
      // 模型必须真的被喂回过产物路径（否则它下一step 无从"用这张图"）。
      final fedBack = r.llm.allMessages[2] // 第 3 次 generate 前：前两个工具结果已在历史里
          .map((m) => m['content'].toString())
          .join('\n');
      expect(fedBack, contains('.png'), reason: '出图路径未回填给模型，串链必然断在第二步');
      expect(fedBack, contains('.mp4'));
    });

    test('模型给的散文与尺寸落到节点输入（含未绑定项的按输入名兜底）', () async {
      final r = await runChain(
        imagePrompt: '赛博朋克雨夜街头，霓虹灯反射湿地面',
        videoPrompt: '镜头缓慢推近，霓虹灯闪烁，雨丝飘落',
        musicPrompt: '爵士，萨克斯，深夜氛围',
      );
      final imgGraph = r.comfy
          .where('POST', '/prompt')
          .first
          .json['prompt']! as Map<String, dynamic>;
      expect((imgGraph['6']! as Map)['inputs']!['text'], '赛博朋克雨夜街头，霓虹灯反射湿地面');
      // 宽高/seed 在 argBindings 里没有，靠 fallbackBindings 按唯一输入名兜住。
      final latent = (imgGraph['9']! as Map)['inputs']! as Map<String, dynamic>;
      expect(latent['width'], 832, reason: '模型给 size 832x1216，必须落到 EmptyLatentImage');
      expect(latent['height'], 1216);
      expect(((imgGraph['10']! as Map)['inputs']! as Map)['seed'], 5);
      // 没让模型碰的参数不许被顺手动掉。
      expect(((imgGraph['10']! as Map)['inputs']! as Map)['sampler_name'], 'euler');
    });

    test('串链关键腿：上一步的图 → 先上传 → 以服务端返回名绑进 LoadImage', () async {
      final r = await runChain(
        imagePrompt: '海报',
        videoPrompt: '推镜',
        musicPrompt: '爵士',
        inputImage: _writeSrcPng().path,
      );
      final uploads = r.comfy.where('POST', '/upload/image');
      expect(uploads, hasLength(1), reason: '模型给的是本地路径，必须先上传再引用');
      expect(uploads.single.isMultipart, isTrue, reason: '上传必须是 multipart');
      expect(uploads.single.hasFileBytes, isTrue,
          reason: 'multipart 体里必须有真实文件字节（空体 = 传了个寂寞）');
      final avGraph = r.comfy
          .where('POST', '/prompt')
          .last
          .json['prompt']! as Map<String, dynamic>;
      expect((avGraph['4']! as Map)['inputs']!['image'], 'uploaded_from_agent.png',
          reason: '绑的必须是服务端回的名字，不是手机本地路径（服务端读不到那条路径）');
    });

    test('视频时长/帧率：模型说 6 秒 12 帧 → 落到 length 与 fps（真机踩过的坑）', () async {
      final r = await runChain(
        imagePrompt: '海报',
        videoPrompt: '推镜',
        musicPrompt: '爵士',
      );
      final avGraph = r.comfy
          .where('POST', '/prompt')
          .last
          .json['prompt']! as Map<String, dynamic>;
      final latent = (avGraph['6']! as Map)['inputs']! as Map<String, dynamic>;
      expect(latent['length'], isNotNull, reason: '时长必须落进 length —— argBindings 没绑，兜底得接住');
      expect((latent['length']! as num).toInt() >= 6, isTrue,
          reason: '模型说 6 秒，length 是帧数，兜底折算后不许缩到 6 帧以下');
      final createVideo = (avGraph['9']! as Map)['inputs']! as Map<String, dynamic>;
      expect((createVideo['fps']! as num).toDouble(), 12.0);
    });

    test('本地图不存在 → 明确报错，绝不静默提交占位图', () async {
      final r = await runChain(
        imagePrompt: '海报',
        videoPrompt: '推镜',
        musicPrompt: '爵士',
        inputImage: '${docs.path}/definitely_not_here.png',
      );
      // 一次图提交（只有出图），视频那次必须在上传前就被拦下。
      expect(r.comfy.where('POST', '/prompt'), hasLength(1));
      expect(r.comfy.where('POST', '/upload/image'), isEmpty);
      // 模型必须被告知"下一步该干什么"，否则它会换个路径瞎重试到撞轮次上限。
      final fedBack = r.llm.allMessages
          .expand((m) => m.map((e) => e['content'].toString()))
          .join('\n');
      expect(fedBack, contains('本地图不存在'));
      expect(fedBack, contains('export_file'), reason: '报错要可执行：告诉模型去哪拿合法路径');
    });

    test('音乐被 ACE-Step 抢走，不被谎报能力的 ComfyUI 截胡', () async {
      final r = await runChain(
        imagePrompt: '海报',
        videoPrompt: '推镜',
        musicPrompt: '爵士，萨克斯，深夜氛围',
      );
      // 先钉选择路本身：只断言"ACE-Step 收到了请求"是假绿 —— 上一段 ComfyUI
      // 音乐配方在位时，若专精偏好失效，被提交的是 ComfyUI，ACE-Step 只是没被叫到。
      final probeDispatcher = MediaDispatcher();
      probeDispatcher.settingsLoader = () async => MediaSettingsSnapshot(
            backends: [comfyBackend(), aceBackend(baseUrl: 'http://127.0.0.1:8190')],
            workflows: [
              comfyMusicWorkflow(),
              imageWorkflow(),
              avWorkflow(),
              aceWorkflow(backendId: 'ace1'),
            ],
          );
      final r2res = await probeDispatcher.resolve(kind: MediaKind.music);
      expect(r2res.ok, isTrue, reason: r2res.error ?? '解析失败');
      expect(r2res.backend!.kind, MediaBackendKind.acestep,
          reason: '音乐必须落到专精引擎，不能被"更完备"的通用引擎抢走');
      expect(r2res.workflow!.id, 'wf_ace_music');
      expect(r2res.workflow!.id, isNot('wf_fake_music'));

      final body = r.ace.one('POST', '/music').json;
      expect(body['mood'], '爵士，萨克斯，深夜氛围');
      expect(body['caption'], '爵士，萨克斯，深夜氛围');
      expect((body['seconds']! as num).toInt(), 30, reason: '模型给的 duration 折成服务端 seconds');
      expect((body['seed']! as num).toInt(), 11);
      expect(body['instrumental'], true, reason: '没给歌词就该是纯乐');
      // ComfyUI 一次都不许收到 /music（它能力表里被谎报了音乐）。
      expect(r.comfy.calls.any((c) => c.path == '/music'), isFalse);
    });
  });
}

/// 造一张真存在的 png（服务端读不到手机本地路径，所以本地文件必须真在盘上，
/// 服务才会走上传；用真文件而不是 mock，才能验到 multipart 里真有字节）。
File _writeSrcPng() {
  final dir = Directory.systemTemp.createTempSync('agent_chain_src');
  final f = File('${dir.path}/src_poster.png');
  f.writeAsBytesSync(<int>[
    0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, // png 魔数
    ...List.filled(512, 0x42), // 够长的"文件体"，让 hasFileBytes 有意义
  ]);
  return f;
}
