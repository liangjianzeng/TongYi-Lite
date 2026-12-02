/// 媒体生成工具（模型可见的三个语义工具）。
///
/// 设计要点（为什么是"三个固定工具 + 具名工作流"，而不是把节点图/后端暴露给模型）：
/// 1. **schema 稳定**：加一个后端、加一条工作流，工具的参数表一个字都不变，
///    模型学到的用法不会随用户配置漂移；
/// 2. **报错可执行**：解析失败返回的是"去左栏媒体后端面板勾选 X 能力"这种
///    下一步动作，而不是 ComfyUI 的 400 天书 —— 模型据此能直接转告用户；
/// 3. **独占执行**：`isConcurrencySafe: false`。单卡串行是物理事实，两个并发
///    生图请求只会互相拖慢并撞爆显存（与旧 generate_image 同口径）；
/// 4. **提示词纪律走 description，不改 agent_prompt.dart**：那个文件被
///    `test/agent/api_prompt_byte_identity_test.dart` 逐字节冻结，往系统提示词里
///    塞媒体规则会直接打挂冻结测试。规则只能写在工具 description 里。
library;

import '../../services/media_dispatcher.dart';
import '../tool_definition.dart';

/// 产物落库回调（chat_provider 用它写媒体卡消息，工具层不碰存储）。
typedef MediaGeneratedCallback = void Function(
    MediaGenResult result, String prompt, MediaKind kind);

/// 可用工作流清单（动态拼进 description，让模型知道"有哪些配方可选"）。
typedef MediaWorkflowCatalog = List<MediaWorkflow> Function();

/// **本轮用户附的图片路径**（本地绝对路径）。
///
/// 为什么要宿主给：模型看得见画面（visionCapable 那条链），却**拿不到本机路径** ——
/// 而 img2img/编辑工作流要的是能上传给 ComfyUI 的路径。过去只有视频工具有
/// `input_image` 参数，图工具连这个口子都没开，于是"把图里的人改一下"必然被
/// 当成纯文生图（2026-12-02 用户实测：模型回"纯文生图，不吃入参图"）。
typedef MediaTurnImages = List<String> Function();

/// 创建三个媒体工具。
///
/// [dispatcher] 注入便于单测替身；[catalog] 缺省时 description 不列工作流名
/// （模型仍可用 default，只是少了提示）。
List<ToolDefinition> createMediaTools({
  required MediaDispatcher dispatcher,
  MediaGeneratedCallback? onGenerated,
  MediaWorkflowCatalog? catalog,
  Future<bool> Function(MediaKind kind)? isEnabled,
  MediaTurnImages? turnImages,
}) {
  return [
    _mediaTool(
      kind: MediaKind.image,
      name: 'generate_image',
      dispatcher: dispatcher,
      onGenerated: onGenerated,
      catalog: catalog,
      isEnabled: isEnabled,
      turnImages: turnImages,
      extraProps: {
        'size': {
          'type': 'string',
          'description': '尺寸档位，如 1024x1024 / 832x1216（竖版海报）。留空用工作流默认',
        },
      },
      usage: '产出图片文件。提示词写"画什么"（主体、风格、光线、构图），中文英文皆可。\n'
          '用户附了图要**改图**（换风格/重绘/改气质）时，选名字含"图生图/编辑/img2img"的工作流：'
          '本轮附件会**自动**作为入参图灌进去，不必你手写路径。'
          '注意本机权重只能做"照着原图重绘"，**做不到**"按指令只改表情/只换角度"——'
          '那种要编辑专用权重，别向用户承诺。',
    ),
    _mediaTool(
      kind: MediaKind.music,
      name: 'generate_music',
      dispatcher: dispatcher,
      onGenerated: onGenerated,
      catalog: catalog,
      isEnabled: isEnabled,
      extraProps: {
        'lyrics': {
          'type': 'string',
          'description': '歌词（可选）。若 prompt 已含"歌词如下：…"则不必重复填',
        },
      },
      usage: '产出音频文件。提示词写风格/情绪/乐器/BPM/时长，例如 '
          '"lo-fi hip hop，暖音，60 BPM，适合深夜学习"。需要歌词时用 lyrics 参数。',
    ),
    _mediaTool(
      kind: MediaKind.video,
      name: 'generate_video',
      dispatcher: dispatcher,
      onGenerated: onGenerated,
      catalog: catalog,
      isEnabled: isEnabled,
      extraProps: {
        'fps': {
          'type': 'integer',
          'description': '帧率（可选，常见 8/12/16/24）',
        },
        'input_image': {
          'type': 'string',
          'description': '图生视频的输入图**本地绝对路径**（可选）',
        },
      },
      usage: '产出视频文件。提示词写运镜与画面变化（"镜头缓慢推近，雪花飘落"）。'
          '视频是分钟级任务，调用前先告诉用户你要开始生成了。',
    ),
  ];
}

ToolDefinition _mediaTool({
  required MediaKind kind,
  required String name,
  required MediaDispatcher dispatcher,
  required MediaGeneratedCallback? onGenerated,
  required MediaWorkflowCatalog? catalog,
  required Future<bool> Function(MediaKind kind)? isEnabled,
  required Map<String, dynamic> extraProps,
  required String usage,
  MediaTurnImages? turnImages,
}) {
  final label = mediaKindLabel(kind);

  final props = <String, dynamic>{
    'prompt': {
      'type': 'string',
      'description': '生成描述（必填）',
    },
    'workflow': {
      'type': 'string',
      'description': '使用的工作流名或 id（可选）。留空＝该$label的默认工作流',
    },
    'backend': {
      'type': 'string',
      'description': '指定后端名（可选）。仅在用户明确点名某台机器时才填，'
          '否则交给系统按能力选择',
    },
    'seed': {
      'type': 'integer',
      'description': '随机种子（可选）。想复现上次结果时填上次的 seed',
    },
    'width': {'type': 'integer', 'description': '宽（可选）'},
    'height': {'type': 'integer', 'description': '高（可选）'},
    'steps': {'type': 'integer', 'description': '采样步数（可选，越大越慢）'},
    'cfg': {'type': 'number', 'description': '提示词引导强度（可选）'},
    'duration': {
      'type': 'number',
      'description': '时长秒数（可选，仅乐/视频有意义）',
    },
    'count': {'type': 'integer', 'description': '产出条数（可选，默认 1）'},
    if (kind == MediaKind.image)
      'denoise': {
        'type': 'number',
        'description': '改动幅度 0-1（可选，仅图生图/编辑类工作流有效）。'
            '0.3~0.5＝小改（保构图与配色），0.6~0.8＝明显重绘。'
            '纯文生图工作流填了无效（那边没有入参图可改）。',
      },
    if (kind == MediaKind.image)
      'input_image': {
        'type': 'string',
        'description': '入参图的本地路径（可选）。用户附图要改图时**留空即可**：'
            '选图生图/编辑类工作流后本轮附件会自动灌进去；'
            '只有用户明确指了别的文件才填绝对路径。',
      },
    ...extraProps,
  };

  // description 里教三件事：什么时候用、怎么写提示词、失败了怎么转告用户。
  // 这三条原本想进系统提示词，但那份文本被冻结测试钉死，只能放这儿。
  final desc = StringBuffer()
    ..writeln('生成$label。$usage')
    ..writeln('返回结果里带文件路径、seed 与实际生效参数；'
        '把路径告诉用户，并把 seed 复述一遍（用户可能要复现）。');
  if (catalog != null) {
    try {
      // 只列**启用**的配方：把被用户停用的那条写进"可选工作流"，等于怂恿模型去点
      // 一条注定报错的路径（报错还长在调度器里，模型只会照抄一句中文给用户）。
      final names = catalog()
          .where((w) => w.kind == kind && w.enabled)
          .map((w) => '${w.name}${w.isDefault ? '(默认)' : ''}')
          .join('、');
      if (names.isNotEmpty) {
        desc.writeln('可选工作流：$names。用户说"换张海报风格"这类话时才指定 workflow。');
      }
    } catch (_) {}
  }
  desc.write('失败时把返回的错误原文要点转告用户（里面已含该去哪个面板改什么），'
      '不要自行换后端重试，除非用户要求。');

  return ToolDefinition(
    name: name,
    description: desc.toString().trim(),
    parameters: {
      'type': 'object',
      'properties': props,
      'required': const ['prompt'],
    },
    isConcurrencySafe: (_) => false, // 单卡串行，禁并发
    timeout: switch (kind) {
      MediaKind.image => const Duration(minutes: 6),
      MediaKind.music => const Duration(minutes: 12),
      MediaKind.video => const Duration(minutes: 25),
    },
    execute: (args) async {
      if (isEnabled != null) {
        try {
          if (!await isEnabled(kind)) {
            return ToolResult.error(
                '媒体生成功能未启用（左栏「媒体后端」面板里开启$label能力）');
          }
        } catch (_) {
          // 开关读取失败不阻断：让后面的解析去报更具体的错。
        }
      }

      final prompt = (args['prompt'] ?? '').toString().trim();
      if (prompt.isEmpty) return ToolResult.error('缺少 prompt 参数');

      // size "1024x1024" → width/height（图片工具专属，其它工具忽略）。
      int? width = _asInt(args['width']);
      int? height = _asInt(args['height']);
      final size = (args['size'] ?? '').toString().trim();
      if (size.isNotEmpty) {
        final m = RegExp(r'^(\d+)\s*[xX*×]\s*(\d+)$').firstMatch(size);
        if (m != null) {
          width ??= int.tryParse(m.group(1)!);
          height ??= int.tryParse(m.group(2)!);
        }
      }

      MediaResolution res;
      try {
        res = await dispatcher.resolve(
          kind: kind,
          workflowId: _norm(args['workflow']),
          backendId: _norm(args['backend']),
        );
      } catch (e) {
        return ToolResult.error('媒体后端解析失败：$e');
      }
      if (!res.ok) {
        return ToolResult.error(res.error ?? '媒体后端未配置（左栏「媒体后端」面板）');
      }

      final genArgs = MediaGenArgs(
        prompt: prompt,
        negative: _norm(args['negative']),
        lyrics: _norm(args['lyrics']),
        seed: _asInt(args['seed']),
        width: width,
        height: height,
        steps: _asInt(args['steps']),
        cfg: _asDouble(args['cfg']),
        durationSec: _asDouble(args['duration']),
        fps: _asInt(args['fps']),
        count: _asInt(args['count']),
        inputImagePaths: () {
          final p = _norm(args['input_image']);
          if (p != null) return [p]; // 模型明确指了文件，以它为准
          // 模型没填 → 本轮附件顶上，但**只在选中的工作流真能吃图时**。
          // 判据用 argBindings 而不是工作流名字里有没有"图生图"：名字是人起的，
          // 会改、会写错；绑定才是机器可验的事实（同 kComfyuiImageSlot 的抛错口径）。
          // 没绑 image 槽就硬塞，只会让后端把请求打回（那正是我们要的报错），
          // 而不是悄悄出一张跟原图无关的新图。
          if (kind != MediaKind.image || turnImages == null) return const <String>[];
          final wf = res.workflow;
          // 只认 argBindings：显式声明过的工作流才允许被自动灌图。
          // （fillComfyuiWorkflow 的 fallbackBindings 是它的**入参**、不是配方字段，
          //  指望自动探测来放行等于把判据交给运行时猜——自动探测能填出图，
          //  也可能是别的同名输入，这条链的判据必须钉在配方上。）
          final binds = wf != null &&
              (wf.argBindings.containsKey('image') ||
                  wf.argBindings.containsKey('images'));
          if (!binds) return const <String>[];
          return turnImages().where((e) => e.isNotEmpty).toList();
        }(),
      );

      try {
        final result =
            await dispatcher.run(res.backend!, res.workflow!, kind, genArgs);
        if (result.paths.isEmpty) {
          return ToolResult.error('$label任务完成但没有产物（检查该工作流的输出节点）');
        }
        onGenerated?.call(result, prompt, kind);
        return ToolResult(content: _report(result, kind, prompt));
      } on MediaGenException catch (e) {
        // 文案已含下一步动作；瞬态错（网络/忙/超时）明确告诉模型"别自作聪明换后端"。
        final hint = e.isTransient
            ? '（瞬态错误，可稍后重试一次；**不要**自行改用其它后端）'
            : '';
        return ToolResult.error('${mediaKindLabel(kind)}失败：${e.message}$hint');
      } catch (e) {
        return ToolResult.error('${mediaKindLabel(kind)}失败：$e');
      }
    },
  );
}

/// 回填给模型的文本：**先给可复现要素，再给路径**（模型会照抄这段给用户）。
String _report(MediaGenResult r, MediaKind kind, String prompt) {
  final parts = <String>[
    '已生成 ${r.paths.length} 个${mediaKindLabel(kind)}文件'
        '（${(r.ms / 1000).toStringAsFixed(1)} 秒）',
    if (r.model != null) '模型 ${r.model}',
    if (r.size != null) '尺寸 ${r.size}',
    if (r.seed != null) 'seed ${r.seed}',
    if (r.durationSec != null) '时长 ${r.durationSec!.toStringAsFixed(1)} 秒',
    if (r.fps != null) '${r.fps} fps',
    if (r.backendId.isNotEmpty) '后端 ${r.backendId}',
    if (r.promptId != null) '任务 ${r.promptId}',
  ];
  final buf = StringBuffer()..writeln(parts.join(' · '));
  if (prompt.isNotEmpty) buf.writeln('提示词：$prompt');
  // 软警告必须回给模型：模型能据此改口再试、能如实对用户说明"这次没用上那张图"，
  // 而用户自己改不了工作流绑定。此前 _report 只读 meta['applied']， warnings
  // 写进 meta 后从没上过屏也没回填给模型 —— 于是"参数被忽略"这类事只有
  // 翻 ComfyUI 控制台的人才知道。智能体路径的价值之一就是让模型自己纠这个偏。
  // 以 [MediaGenResult.warnings] **正规字段**为准，`meta['warnings']` 只是
  // ComfyUI 侧的同一份副本 —— 只读 meta 会漏掉只写字段的后端（ACE-Step 就是
  // `warnings: warnings` 单写，见 acestep_gen_service.dart）。
  final warnings = <String>{
    ...r.warnings,
    ...?r.meta['warnings'] is List
        ? (r.meta['warnings'] as List).whereType<String>()
        : null,
  }.toList();
  if (warnings.isNotEmpty) {
    buf.writeln('注意（后端提示，转述给用户或据此调整下一步）：');
    for (final w in warnings) {
      buf.writeln('  ⚠️ $w');
    }
  }
  final applied = r.meta['applied'];
  if (applied is Map && applied.isNotEmpty) {
    // 照妖镜：这里列的是**实际写进节点**的值，与用户要求的对不上就是绑定填错了。
    buf.writeln('实际生效参数：');
    for (final e in applied.entries) {
      buf.writeln('  ${e.key} → ${e.value}');
    }
  }
  buf.write(r.paths.join('\n'));
  return buf.toString();
}

String? _norm(Object? v) {
  final s = v?.toString().trim();
  return (s == null || s.isEmpty) ? null : s;
}

int? _asInt(Object? v) => v is int
    ? v
    : (v is num ? v.toInt() : (v == null ? null : int.tryParse('$v')));

double? _asDouble(Object? v) => v is double
    ? v
    : (v is num ? v.toDouble() : (v == null ? null : double.tryParse('$v')));
