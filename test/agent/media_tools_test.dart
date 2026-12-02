// 三个媒体工具的**契约测试**（模型看见的那一层）。
//
// 为什么值得单独钉：工具是模型与真实后端之间唯一的门。参数解析错一位、
// 门控漏一次、错误文案少一句"下一步做什么"，表现都不是崩溃而是"模型学会做错事"
// ——比如后端没配就去重试、把 401 当瞬态错反复打、或并发提交把单卡显存挤爆。
// 所以这里用替身 dispatcher 把每条路径逼出来：不调真服务，不发真请求。
//
// 与 comfyui/unsloth 两个服务测试的分工：那边验"HTTP 与节点图填得对不对"，
// 这边验"模型递进来的东西怎么被翻译、失败时模型被告知了什么"。
import 'package:flutter_test/flutter_test.dart';

import 'package:tongyi_lite/agent/builtin_tools/media_tools.dart';
import 'package:tongyi_lite/agent/tool_definition.dart';
import 'package:tongyi_lite/services/media_dispatcher.dart';

/// 替身调度器：resolve 用注入的快照，run 记录参数并回放预置结果/异常。
class _FakeDispatcher extends MediaDispatcher {
  _FakeDispatcher({
    MediaBackend? backend,
    MediaWorkflow? workflow,
    this.resolveError,
    this.runResult,
    this.runError,
  }) {
    settingsLoader = () async => MediaSettingsSnapshot(
          backends: backend == null ? const [] : [backend],
          workflows: workflow == null ? const [] : [workflow],
        );
    _pinnedBackend = backend;
    _pinnedWorkflow = workflow;
  }

  MediaBackend? _pinnedBackend;
  MediaWorkflow? _pinnedWorkflow;
  final String? resolveError;
  final MediaGenResult? runResult;
  final Object? runError;

  MediaGenArgs? lastArgs;
  MediaKind? lastKind;
  int runCalls = 0;
  String? lastBackendId;
  String? lastWorkflowId;

  @override
  Future<MediaResolution> resolve({
    required MediaKind kind,
    String? workflowId,
    String? backendId,
  }) async {
    lastBackendId = backendId;
    lastWorkflowId = workflowId;
    if (resolveError != null) return MediaResolution(error: resolveError);
    if (_pinnedBackend == null || _pinnedWorkflow == null) {
      return const MediaResolution(error: '未配置');
    }
    return MediaResolution(
        backend: _pinnedBackend, workflow: _pinnedWorkflow);
  }

  @override
  Future<MediaGenResult> run(
      MediaBackend backend, MediaWorkflow workflow, MediaKind kind, MediaGenArgs args) async {
    runCalls++;
    lastKind = kind;
    lastArgs = args;
    if (runError != null) throw runError!;
    return runResult!;
  }
}

MediaBackend _backend() => const MediaBackend(
      id: 'comfyui_default',
      name: 'ComfyUI（本机 GPU）',
      kind: MediaBackendKind.comfyui,
      baseUrl: 'http://10.0.0.9:8188',
      capabilities: [
        MediaCapability.image,
        MediaCapability.music,
        MediaCapability.video,
      ],
    );

MediaWorkflow _wf(MediaKind kind, {bool enabled = true}) => MediaWorkflow(
      id: 'wf_${mediaKindName(kind)}_default',
      name: '默认${mediaKindLabel(kind)}',
      backendId: 'comfyui_default',
      kind: kind,
      isDefault: true,
      enabled: enabled,
    );

MediaGenResult _result(MediaKind kind,
        {Map<String, dynamic>? meta, List<String> warnings = const []}) =>
    MediaGenResult(
      paths: const ['/data/media/out.$mediaExt'],
      kind: kind,
      backendId: 'comfyui_default',
      seed: 42,
      model: 'ltx-2.5-22b',
      ms: 12345,
      warnings: warnings,
      meta: meta ?? const {},
    );

const mediaExt = 'mp4';

ToolDefinition _tool(List<ToolDefinition> tools, String name) =>
    tools.firstWhere((t) => t.name == name);

void main() {
  group('注册面：三个工具的静态契约', () {
    test('名字固定为 generate_image / generate_music / generate_video', () {
      final tools = createMediaTools(dispatcher: _FakeDispatcher());
      expect(tools.map((t) => t.name),
          ['generate_image', 'generate_music', 'generate_video']);
    });

    test('prompt 是唯一必填参数，其余全可选（模型少给不能被判死）', () {
      for (final t in createMediaTools(dispatcher: _FakeDispatcher())) {
        expect(t.parameters['required'], ['prompt'], reason: t.name);
        final props = t.parameters['properties'] as Map;
        expect(props.containsKey('prompt'), isTrue);
        expect(props.containsKey('workflow'), isTrue,
            reason: '模型要能按用户的话换配方');
        expect(props.containsKey('backend'), isTrue,
            reason: '用户点名机器时模型要有路走');
      }
    });

    test('介质专属参数各归各位（图有 size、乐有 lyrics、视有 fps/input_image）', () {
      final tools = createMediaTools(dispatcher: _FakeDispatcher());
      final img = _tool(tools, 'generate_image').parameters['properties'] as Map;
      final mus = _tool(tools, 'generate_music').parameters['properties'] as Map;
      final vid = _tool(tools, 'generate_video').parameters['properties'] as Map;
      expect(img.containsKey('size'), isTrue);
      expect(mus.containsKey('size'), isFalse);
      expect(mus.containsKey('lyrics'), isTrue);
      expect(vid.containsKey('fps'), isTrue);
      expect(vid.containsKey('input_image'), isTrue);
    });

    test('三个工具都禁并发（单卡串行是物理事实）', () {
      for (final t in createMediaTools(dispatcher: _FakeDispatcher())) {
        expect(t.isConcurrencySafe!.call(const {}), isFalse, reason: t.name);
      }
    });

    test('超时预算 6/12/25 分钟，且比服务端预算宽松（不互相掐）', () {
      final tools = createMediaTools(dispatcher: _FakeDispatcher());
      expect(_tool(tools, 'generate_image').timeout, const Duration(minutes: 6));
      expect(_tool(tools, 'generate_music').timeout, const Duration(minutes: 12));
      expect(_tool(tools, 'generate_video').timeout, const Duration(minutes: 25));
    });

    test('description 里带着三条纪律：怎么写提示词、复述 seed、别自行换后端', () {
      final tools = createMediaTools(dispatcher: _FakeDispatcher());
      for (final t in tools) {
        expect(t.description.contains('seed'), isTrue, reason: t.name);
        expect(t.description.contains('不要自行换后端') ||
                t.description.contains('不要') ,
            isTrue,
            reason: '${t.name} 必须告诫模型别自作聪明换后端');
        expect(t.description.length, lessThan(1600),
            reason: '描述过长会挤爆小模型的上下文预算');
      }
    });

    test('catalog 提供时把可用工作流列进 description（模型才知道有什么可选）', () {
      final tools = createMediaTools(
        dispatcher: _FakeDispatcher(),
        catalog: () => [_wf(MediaKind.image), _wf(MediaKind.music)],
      );
      final img = _tool(tools, 'generate_image').description;
      expect(img, contains('默认图片'));
      expect(img, isNot(contains('默认音乐')), reason: '只列同介质的配方');
    });

    test('被停用的配方不进 description（列出来就是怂恿模型去点一条注定报错的路）', () {
      final tools = createMediaTools(
        dispatcher: _FakeDispatcher(),
        catalog: () => [
          MediaWorkflow(
            id: 'wf_off',
            name: '今天不想用它',
            backendId: 'comfyui_default',
            kind: MediaKind.image,
            isDefault: true,
            enabled: false,
          ),
          _wf(MediaKind.image),
        ],
      );
      final img = _tool(tools, 'generate_image').description;
      expect(img, contains('默认图片'), reason: '启用的那条照旧要列出来');
      expect(img, isNot(contains('今天不想用它')),
          reason: '报错文案长在调度器里，模型照着"可选"点一条被停用的配方，'
              '只会把一句中文错原样转告用户 —— 清单必须只报启用的');
    });
  });

  group('门控与入参校验', () {
    test('isEnabled 返回 false → 明确指向媒体后端面板，且一次 run 都不发', () async {
      final d = _FakeDispatcher(
          backend: _backend(), workflow: _wf(MediaKind.image));
      final t = _tool(
        createMediaTools(
            dispatcher: d, isEnabled: (k) async => false),
        'generate_image',
      );
      final r = await t.execute({'prompt': '柴犬'});
      expect(r.isError, isTrue);
      expect(r.content, contains('未启用'));
      expect(r.content, contains('媒体后端'));
      expect(d.runCalls, 0, reason: '门控关了就一个请求都不该发');
    });

    test('门控必须**逐介质**生效（关掉总开关后配乐/短片也不许注册成功）', () async {
      // 回归：门控一度写成"只有 image 看总开关"，结果关掉开关后音乐/视频照跑。
      final d = _FakeDispatcher(
          backend: _backend(), workflow: _wf(MediaKind.image),
          runResult: _result(MediaKind.image));
      final tools = createMediaTools(
          dispatcher: d, isEnabled: (k) async => k == MediaKind.image);
      final img = await _tool(tools, 'generate_image').execute({'prompt': 'p'});
      expect(img.isError, isFalse, reason: img.content);
      for (final name in ['generate_music', 'generate_video']) {
        final r = await _tool(tools, name).execute({'prompt': 'p'});
        expect(r.isError, isTrue, reason: '$name 该被门控挡住');
        expect(r.content, contains('未启用'));
      }
      expect(d.runCalls, 1, reason: '只该有图片那一次真跑');
    });

    test('空 prompt / 全空格 prompt → 报缺参数，不打后端', () async {
      final d = _FakeDispatcher(
          backend: _backend(), workflow: _wf(MediaKind.image));
      final t = _tool(createMediaTools(dispatcher: d), 'generate_image');
      for (final bad in ['', '   ', '\n']) {
        final r = await t.execute({'prompt': bad});
        expect(r.isError, isTrue);
        expect(r.content, contains('prompt'));
      }
      expect(d.runCalls, 0);
    });

    test('prompt 缺失（模型压根没给键）也不崩', () async {
      final t = _tool(
          createMediaTools(
              dispatcher: _FakeDispatcher(
                  backend: _backend(), workflow: _wf(MediaKind.image))),
          'generate_image');
      final r = await t.execute({});
      expect(r.isError, isTrue);
    });
  });

  group('参数翻译：模型给的形状 → MediaGenArgs', () {
    test('size "832x1216" 拆成 width/height；已显式给的 width 不被覆盖', () async {
      final d = _FakeDispatcher(
          backend: _backend(), workflow: _wf(MediaKind.image),
          runResult: _result(MediaKind.image));
      final t = _tool(createMediaTools(dispatcher: d), 'generate_image');
      await t.execute({'prompt': '竖版海报', 'size': '832x1216'});
      expect(d.lastArgs!.width, 832);
      expect(d.lastArgs!.height, 1216);

      await t.execute({
        'prompt': '竖版海报', 'size': '832x1216', 'width': 1024,
      });
      expect(d.lastArgs!.width, 1024, reason: '显式参数优先于 size 串');
      expect(d.lastArgs!.height, 1216);
    });

    test('size 的分隔符宽容（x / X / * / × 都认），认不出就不填', () async {
      final d = _FakeDispatcher(
          backend: _backend(), workflow: _wf(MediaKind.image),
          runResult: _result(MediaKind.image));
      final t = _tool(createMediaTools(dispatcher: d), 'generate_image');
      for (final s in ['1024x1024', '1024X1024', '1024*1024', '1024 × 1024']) {
        await t.execute({'prompt': 'p', 'size': s});
        expect(d.lastArgs!.width, 1024, reason: s);
        expect(d.lastArgs!.height, 1024, reason: s);
      }
      await t.execute({'prompt': 'p', 'size': '超清'});
      expect(d.lastArgs!.width, isNull, reason: '认不出就留空，别瞎猜');
    });

    test('字符串数字也收（模型常把 seed 写成 "7"）', () async {
      final d = _FakeDispatcher(
          backend: _backend(), workflow: _wf(MediaKind.video),
          runResult: _result(MediaKind.video));
      final t = _tool(createMediaTools(dispatcher: d), 'generate_video');
      final r = await t.execute({
        'prompt': '推镜', 'seed': '7', 'fps': '8', 'cfg': '1.5', 'duration': '4',
      });
      expect(r.isError, isFalse, reason: r.content);
      expect(d.lastArgs!.seed, 7);
      expect(d.lastArgs!.fps, 8);
      expect(d.lastArgs!.cfg, 1.5);
      expect(d.lastArgs!.durationSec, 4.0);
    });

    test('input_image 单路径 → inputImagePaths；不给就是空表', () async {
      final d = _FakeDispatcher(
          backend: _backend(), workflow: _wf(MediaKind.video),
          runResult: _result(MediaKind.video));
      final t = _tool(createMediaTools(dispatcher: d), 'generate_video');
      await t.execute({'prompt': '推镜', 'input_image': '/sdcard/a.png'});
      expect(d.lastArgs!.inputImagePaths, ['/sdcard/a.png']);
      await t.execute({'prompt': '推镜'});
      expect(d.lastArgs!.inputImagePaths, isEmpty);
    });

    test('workflow / backend 透传给 resolve，空串按"没给"处理', () async {
      final d = _FakeDispatcher(
          backend: _backend(), workflow: _wf(MediaKind.image),
          runResult: _result(MediaKind.image));
      final t = _tool(createMediaTools(dispatcher: d), 'generate_image');
      await t.execute({'prompt': 'p', 'workflow': 'wf_image_default', 'backend': 'comfyui_default'});
      expect(d.lastWorkflowId, 'wf_image_default');
      expect(d.lastBackendId, 'comfyui_default');
      await t.execute({'prompt': 'p', 'workflow': '   ', 'backend': ''});
      expect(d.lastWorkflowId, isNull);
      expect(d.lastBackendId, isNull);
    });

    test('介质路由正确：三个工具各自把对应 kind 交给 dispatcher', () async {
      for (final e in {
        'generate_image': MediaKind.image,
        'generate_music': MediaKind.music,
        'generate_video': MediaKind.video,
      }.entries) {
        final d = _FakeDispatcher(
            backend: _backend(), workflow: _wf(e.value),
            runResult: _result(e.value));
        final t = _tool(createMediaTools(dispatcher: d), e.key);
        await t.execute({'prompt': 'p'});
        expect(d.lastKind, e.value, reason: e.key);
      }
    });
  });

  group('失败时模型被告知什么（这条决定模型会不会乱试）', () {
    test('解析失败 → 原样回传带下一步的中文，且一次 run 都不发', () async {
      final d = _FakeDispatcher(resolveError: '还没有配置任何媒体后端（左栏「媒体后端」图标 → 新增后端）');
      final t = _tool(createMediaTools(dispatcher: d), 'generate_image');
      final r = await t.execute({'prompt': '柴犬'});
      expect(r.isError, isTrue);
      expect(r.content, contains('新增后端'));
      expect(d.runCalls, 0, reason: '没解析出后端就发请求 = 拿用户的时间去撞墙');
    });

    test('瞬态错误 → 文案含"可稍后重试一次"并明令**不要换后端**', () async {
      final d = _FakeDispatcher(
          backend: _backend(), workflow: _wf(MediaKind.image),
          runError: const MediaGenException(MediaGenErrorKind.unreachable, '连不上：连接被拒'));
      final t = _tool(createMediaTools(dispatcher: d), 'generate_image');
      final r = await t.execute({'prompt': '柴犬'});
      expect(r.isError, isTrue);
      expect(r.content, contains('连接被拒'));
      expect(r.content, contains('重试一次'));
      expect(r.content, contains('不要'),
          reason: '模型私自换后端会产出风格完全不同的东西还报成功');
    });

    test('非瞬态错误 → 不诱导重试', () async {
      final d = _FakeDispatcher(
          backend: _backend(), workflow: _wf(MediaKind.image),
          runError: const MediaGenException(MediaGenErrorKind.unauthorized, '401 未授权'));
      final t = _tool(createMediaTools(dispatcher: d), 'generate_image');
      final r = await t.execute({'prompt': '柴犬'});
      expect(r.isError, isTrue);
      expect(r.content, contains('401'));
      expect(r.content.contains('重试一次'), isFalse,
          reason: '鉴权失败反复重试只是刷日志');
    });

    test('服务层抛了没分型的异常 → 兜底成错误而不是让工具崩', () async {
      final d = _FakeDispatcher(
          backend: _backend(), workflow: _wf(MediaKind.image),
          runError: StateError('服务层漏网之鱼'));
      final t = _tool(createMediaTools(dispatcher: d), 'generate_image');
      final r = await t.execute({'prompt': '柴犬'});
      expect(r.isError, isTrue);
      expect(r.content, contains('服务层漏网之鱼'));
    });

    test('任务"成功"但没有产物 → 报工作流输出节点问题（不许回空串）', () async {
      final d = _FakeDispatcher(
          backend: _backend(), workflow: _wf(MediaKind.image),
          runResult: const MediaGenResult(
              paths: [], kind: MediaKind.image, backendId: 'c'));
      final t = _tool(createMediaTools(dispatcher: d), 'generate_image');
      final r = await t.execute({'prompt': '柴犬'});
      expect(r.isError, isTrue);
      expect(r.content, contains('输出节点'));
    });
  });

  group('成功回填：模型照抄给用户的那段文本', () {
    // 后端写进 meta['warnings'] 的话（"参数被忽略""已按输入名自动绑定"等），
    // 旧 _report 只读 meta['applied']，警告**从没回填给模型**：模型不知道自己
    // 要的东西被丢了，用户也看不见，只有翻 ComfyUI 控制台的人才知道。
    // 智能体路径独有的价值就在这儿 —— 模型能据此改口再试、能如实告知用户。
    test('后端 warnings 必须回填给模型（否则「参数被忽略」是静默失败）', () async {
      final d = _FakeDispatcher(
          backend: _backend(),
          workflow: _wf(MediaKind.image),
          runResult: _result(MediaKind.image, meta: {
            'warnings': ['额外参数 count 在工作流里没有落点，已忽略'],
          }));
      final t = _tool(createMediaTools(dispatcher: d), 'generate_image');
      final r = await t.execute({'prompt': '柴犬'});
      expect(r.isError, isFalse, reason: r.content);
      expect(r.content, contains('额外参数 count'),
          reason: '警告原文要进模型看得见的文本');
      expect(r.content, contains('⚠️'), reason: '要看得出这是后端提示而非产物');
    });

    // 正规字段而不是 meta 副本：ACE-Step 只写 `warnings:` 字段
    // （acestep_gen_service.dart），只读 meta['warnings'] 会把它的警告整批吞掉。
    test('只写在 MediaGenResult.warnings 字段里的警告也必须回填给模型', () async {
      final d = _FakeDispatcher(
          backend: _backend(),
          workflow: _wf(MediaKind.music),
          runResult: _result(MediaKind.music,
              warnings: const ['服务端忽略了 bpm 参数（当前模型不支持）']));
      final t = _tool(createMediaTools(dispatcher: d), 'generate_music');
      final r = await t.execute({'prompt': '慵懒爵士'});
      expect(r.isError, isFalse, reason: r.content);
      expect(r.content, contains('服务端忽略了 bpm'),
          reason: '字段里的警告不能因为不在 meta 里就消失');
      expect(r.content, contains('⚠️'));
    });

    test('字段与 meta 副本同时存在时不重复刷屏', () async {
      const w = '参数 count 没有落点，已忽略';
      final d = _FakeDispatcher(
          backend: _backend(),
          workflow: _wf(MediaKind.image),
          runResult: _result(MediaKind.image,
              warnings: const [w], meta: {'warnings': [w]}));
      final t = _tool(createMediaTools(dispatcher: d), 'generate_image');
      final r = await t.execute({'prompt': '柴犬'});
      expect('⚠️'.allMatches(r.content).length, 1, reason: '同一条只该出现一次:\n${r.content}');
    });

    test('含 seed、模型名、用时、路径与"实际生效参数"（照妖镜）', () async {
      final d = _FakeDispatcher(
          backend: _backend(),
          workflow: _wf(MediaKind.image),
          runResult: _result(MediaKind.image, meta: {
            'applied': {
              'prompt': ['7', 'text', '柴犬'],
              'seed': ['3', 'seed', 42],
            }
          }));
      MediaGenResult? cbResult;
      String? cbPrompt;
      MediaKind? cbKind;
      final t = _tool(
        createMediaTools(dispatcher: d, onGenerated: (r, p, k) {
          cbResult = r;
          cbPrompt = p;
          cbKind = k;
        }),
        'generate_image',
      );
      final r = await t.execute({'prompt': '赛博朋克柴犬'});
      expect(r.isError, isFalse, reason: r.content);
      expect(r.content, contains('seed 42'), reason: '用户可能要复现');
      expect(r.content, contains('ltx-2.5-22b'));
      expect(r.content, contains('12.3 秒'));
      expect(r.content, contains('/data/media/out.mp4'));
      expect(r.content, contains('提示词：赛博朋克柴犬'));
      expect(r.content, contains('实际生效参数'));
      expect(r.content, contains('prompt → [7, text, 柴犬]'));
      // 落库回调必须带上原始 prompt 与介质（卡片要显示）。
      expect(cbPrompt, '赛博朋克柴犬');
      expect(cbKind, MediaKind.image);
      expect(cbResult!.seed, 42);
    });

    test('没有 applied 时不硬塞空标题（免得卡片出现空洞）', () async {
      final d = _FakeDispatcher(
          backend: _backend(),
          workflow: _wf(MediaKind.music),
          runResult: _result(MediaKind.music));
      final t = _tool(createMediaTools(dispatcher: d), 'generate_music');
      final r = await t.execute({'prompt': 'lo-fi'});
      expect(r.content.contains('实际生效参数'), isFalse);
    });
  });

  // ---- 改图（img2img）那条链（2026-12-02 用户）：用户上传一张图说"把她改成…"。
  // 当时实况是**只有视频工具**声明了 `input_image`，图工具的执行器虽然认这个键，
  // schema 里没有 ⇒ 模型无从传图 ⇒ 必然退化成纯文生图。三条路径都得钉：
  // 模型不传、模型传错、模型压根不知道有这能力。
  group('改图入参：模型不填也能把本轮附件送进去', () {
    MediaWorkflow wfWithImageBinding() => MediaWorkflow(
          id: 'wf_image_edit',
          name: '图生图改图',
          backendId: 'comfyui_default',
          kind: MediaKind.image,
          argBindings: const {
            'prompt': [
              ['4', 'text']
            ],
            'image': [
              ['10', 'image']
            ],
          },
        );

    test('图工具的参数面必须有 input_image（模型才看得见这能力）', () {
      final props = _tool(createMediaTools(dispatcher: _FakeDispatcher()),
              'generate_image')
          .parameters['properties'] as Map<String, dynamic>;
      expect(props.containsKey('input_image'), isTrue,
          reason: '执行器认 input_image 却不声明 = 模型永远不知道能传图，'
              '这正是"图编辑总被当成纯文生图"的根因');
      final mp = _tool(createMediaTools(dispatcher: _FakeDispatcher()),
              'generate_music')
          .parameters['properties'] as Map<String, dynamic>;
      expect(mp.containsKey('input_image'), isFalse,
          reason: '音乐没有"入参图"这回事，别给模型假选项');
    });

    test('模型明确指定文件时以它为准，本轮附件不得覆盖', () async {
      final d = _FakeDispatcher(
          backend: _backend(),
          workflow: wfWithImageBinding(),
          runResult: _result(MediaKind.image));
      final t = _tool(
          createMediaTools(dispatcher: d, turnImages: () => const ['/x/turn.png']),
          'generate_image');
      await t.execute({'prompt': '改图', 'input_image': '/x/model.png'});
      expect(d.lastArgs?.inputImagePaths, ['/x/model.png'],
          reason: '用户点名某个文件时，附件不能抢它的位');
    });

    test('工作流显式绑了 image 槽 → 本轮附件自动灌进去（模型不必知道路径）', () async {
      final d = _FakeDispatcher(
          backend: _backend(),
          workflow: wfWithImageBinding(),
          runResult: _result(MediaKind.image));
      final t = _tool(
          createMediaTools(
              dispatcher: d, turnImages: () => const ['/x/a.png', '/x/b.png']),
          'generate_image');
      await t.execute({'prompt': '把她改成笑'});
      expect(d.lastArgs?.inputImagePaths, ['/x/a.png', '/x/b.png'],
          reason: '模型看得见画面却拿不到本机路径，这条线必须由宿主接上');
    });

    test('纯文生图工作流（没绑 image 槽）绝不自动灌图', () async {
      final d = _FakeDispatcher(
          backend: _backend(),
          workflow: _wf(MediaKind.image),
          runResult: _result(MediaKind.image));
      final t = _tool(
          createMediaTools(
              dispatcher: d, turnImages: () => const ['/x/a.png']),
          'generate_image');
      await t.execute({'prompt': '画只猫'});
      expect(d.lastArgs?.inputImagePaths, isEmpty,
          reason: '判据用 argBindings 而不是工作流名字：名字会改会写错，'
              '绑定才是机器可验的事实。没绑还硬塞只会让后端报错或悄悄出新图');
    });

    test('没接 turnImages 时行为回到从前（不炸、不猜）', () async {
      final d = _FakeDispatcher(
          backend: _backend(),
          workflow: wfWithImageBinding(),
          runResult: _result(MediaKind.image));
      final t = _tool(createMediaTools(dispatcher: d), 'generate_image');
      final r = await t.execute({'prompt': '改图'});
      expect(d.lastArgs?.inputImagePaths, isEmpty);
      expect(r.isError, isFalse, reason: '宿主没给附件源，工具不该因此失败');
    });
  });
}
