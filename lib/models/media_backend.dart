/// 媒体后端工作流的数据契约（2026-11-30 方案：媒体后端智能体）。
///
/// 三层解耦的**唯一真源**，本文件刻意零依赖（纯 Dart、无 Flutter/dart:io），
/// 以便 ComfyUI 服务、Unsloth 服务、工具层、设置页、单测共用同一套类型：
///
///   工具层（generate_image/music/video，模型可见，语义固定）
///     ↓ 按 kind + workflow 解析出「用哪个后端、跑哪张图」
///   工作流槽位层 [MediaWorkflow]（具名、可增删、带参数绑定 nodeMap）
///     ↓ 按 backend.kind 分发
///   后端对象层 [MediaBackend]（多实例）＋ 适配器（ComfyUI 主 / Unsloth 辅）
///
/// 为什么必须分三层：ComfyUI 是「提交节点图 → 轮询 → /view 取件」，Unsloth 是
/// 「OpenAI 兼容语义参数 → 直接回 b64」。让模型直面对象图，它只会瞎拼节点、
/// 报错全是天书。故模型只说「画只柴犬，用海报工作流」，节点填充在本地由
/// [fillComfyuiWorkflow] 完成 —— 加后端不改工具层一个字。
library;

import 'video_budget.dart';
import 'dart:convert';

/// 介质类型。产物类别的**唯一**枚举（卡片、落库、上下文闸门都按它分派）。
enum MediaKind { image, music, video }

String mediaKindName(MediaKind k) => switch (k) {
      MediaKind.image => 'image',
      MediaKind.music => 'music',
      MediaKind.video => 'video',
    };

MediaKind? mediaKindFromName(String? s) => switch (s) {
      'image' => MediaKind.image,
      'music' => MediaKind.music,
      'video' => MediaKind.video,
      _ => null,
    };

/// 介质中文名（报错文案 / 卡片标题共用，避免三处各写一份）。
String mediaKindLabel(MediaKind k) => switch (k) {
      MediaKind.image => '图片',
      MediaKind.music => '音乐',
      MediaKind.video => '视频',
    };

/// 聊天区媒体卡的 **id 前缀表（单真源）**。
///
/// 卡片判定、上下文回灌闸门（chat_provider）、增量导入过滤三处都吃这张表 ——
/// 历史上前缀写死 `imggen_` 一处，加介质就得改代码，是本项目最容易漏的口子。
const Map<MediaKind, String> kMediaIdPrefix = {
  MediaKind.image: 'imggen_',
  MediaKind.music: 'musgen_',
  MediaKind.video: 'vidgen_',
};

/// 该 id 是否为媒体卡（任一介质）。
bool isMediaCardId(String? id) {
  if (id == null) return false;
  for (final p in kMediaIdPrefix.values) {
    if (id.startsWith(p)) return true;
  }
  return false;
}

/// 该 id 是否属于指定介质的媒体卡。
bool isMediaCardIdOf(String? id, MediaKind kind) =>
    id != null && id.startsWith(kMediaIdPrefix[kind]!);

/// 后端物种。
///
/// - [comfyui]：**主接入**。节点图执行体，工作流由用户从 ComfyUI
///   「Save (API Format)」导出粘贴，参数由 [MediaWorkflow.argBindings] 灌入。
/// - [unsloth]：辅接入。OpenAI 兼容（`/v1/images/generations`），并有
///   `/v1/videos`、`/v1/audio/run` 两类任务型端点。
/// - [generic]：兜底逃生舱 —— 任何「提交 → 轮询 → 取件」形状的第三方服务，
///   靠 [MediaBackend.defaults] 里手填路径即可接进来，不改代码。
///   **别把它当万能适配器**：它走的是 Unsloth 那套 `/v1/audio/run` 契约，
///   契约对不上的服务（如 ACE-Step 的 `POST /music`）会得到 422/404 而不是能用，
///   该老实加物种就加物种（见 [MediaBackendKind.acestep] 的来历）。
/// - [acestep]：**音乐专用**。X-Theater 自部署的常驻 ACE-Step 1.5 服务
///   （`POST /music` 同步返回 `{id,file,url,seconds,gen_seconds,warmup_seconds…}`，
///   `GET /music/{id}/file` 取 wav，`GET /health` 报显存与 `handler_ready`）。
///   它的"常驻 + 用完释放显存"设计正是 16G 单卡的解药：首次 68s（含 42s 上卡），
///   热态 20s —— 故服务层必须提供[预热]，否则用户第一条必等一分钟。
enum MediaBackendKind { comfyui, unsloth, generic, acestep }

MediaBackendKind? mediaBackendKindFromName(String? s) => switch (s) {
      'comfyui' => MediaBackendKind.comfyui,
      'unsloth' => MediaBackendKind.unsloth,
      'generic' => MediaBackendKind.generic,
      'acestep' => MediaBackendKind.acestep,
      _ => null,
    };

String mediaBackendKindName(MediaBackendKind k) => k.name;

/// 该物种**物理上**能产出的介质（能力白名单）。
///
/// 为什么要有它：能力是用户勾的、装机文件按设计**不覆盖**能力（抢用户的勾选会让
/// 用户在列表里认不出自己那台）。两条规则叠起来就会出现"ACE-Step 勾了出图"这种
/// **永远不可能成立**的组合 —— 模型调 generate_image 解析到它，服务端要么 404
/// 要么出一堆天书，而用户完全不知道是谁勾的。所以在**载入与保存时按物种裁剪**：
/// 不可能的一律留不住，可可能的一律由用户说了算（探测只"发现"不"扩权"）。
const Map<MediaBackendKind, Set<MediaCapability>> kCapabilitiesAllowedForKind = {
  MediaBackendKind.comfyui: {
    MediaCapability.image,
    MediaCapability.music,
    MediaCapability.video,
  },
  MediaBackendKind.unsloth: {
    MediaCapability.image,
    MediaCapability.music,
    MediaCapability.video,
  },
  MediaBackendKind.generic: {
    MediaCapability.image,
    MediaCapability.music,
    MediaCapability.video,
  },
  // ACE-Step 是纯音乐引擎：给它勾图片/视频等于给模型挖坑。
  MediaBackendKind.acestep: {MediaCapability.music},
};

/// 按物种裁剪能力，返回**越界被丢掉的**那些（供调用方留痕；空 = 没裁掉任何东西）。
List<MediaCapability> stripImpossibleCapabilities(
  MediaBackendKind kind,
  List<MediaCapability> caps,
) =>
    caps
        .where((c) => !(kCapabilitiesAllowedForKind[kind] ?? const <MediaCapability>{}).contains(c))
        .toList();

/// 后端能力位（= [MediaKind] 的可空集合，独立枚举以便 JSON 里显式声明）。
enum MediaCapability { image, music, video }

MediaCapability mediaCapabilityOf(MediaKind k) => switch (k) {
      MediaKind.image => MediaCapability.image,
      MediaKind.music => MediaCapability.music,
      MediaKind.video => MediaCapability.video,
    };

MediaKind mediaKindOfCapability(MediaCapability c) => switch (c) {
      MediaCapability.image => MediaKind.image,
      MediaCapability.music => MediaKind.music,
      MediaCapability.video => MediaKind.video,
    };

/// 后端对象：一台机器/一个服务 = 一条记录，可配多个（对齐 ApiModelConfig 惯例）。
class MediaBackend {
  /// 本地唯一 id（uuid；空 id 在解析层补稳定 id，见 settings_service 的 _parse*）。
  final String id;

  /// 显示名，如「家里 4090 · ComfyUI」。
  final String name;

  final MediaBackendKind kind;

  /// 服务根地址。ComfyUI 通常 `http://192.168.x.x:8188`；
  /// Unsloth 走 Tailscale 时是 `https://<机器>.<tailnet>.ts.net:8888`。
  /// **留空 = 未配置**（[isConfigured] 为 false，工具报「去媒体后端面板配置」）。
  final String baseUrl;

  /// Bearer 令牌。沿用本仓既有口径：明文入 settings JSON
  /// （与 apiModels.apiKey 同性质，见 api_model.dart 头注释）。
  final String apiKey;

  final bool enabled;

  /// 显式声明的能力。**空 = 交给能力探测自动填**；
  /// 非空 = 用户钉死（探测失败也按这个走，避免"探测抖动导致能力忽有忽无"）。
  final List<MediaCapability> capabilities;

  /// 后端级默认参数（`image.model` / `music.duration` / `video.fps` …）。
  /// 工作流未表态时回落到这里。
  final Map<String, dynamic> defaults;

  /// 提交类请求超时（POST /prompt、POST /v1/videos 这种"应该秒回"的请求）。
  final Duration submitTimeout;

  /// 整任务超时（含排队 + 轮询）。按介质可在 [MediaWorkflow.presets] 覆盖。
  final Map<MediaKind, Duration> jobTimeouts;

  /// 上次能力探测成功时间（null = 从未探测）。面板显示"上次探测 · …"用。
  final DateTime? lastProbeAt;

  /// 上次探测的结论文案（面板直接显示；null = 无）。
  final String? lastProbeNote;

  const MediaBackend({
    required this.id,
    required this.name,
    required this.kind,
    required this.baseUrl,
    this.apiKey = '',
    this.enabled = true,
    this.capabilities = const [],
    this.defaults = const {},
    this.submitTimeout = const Duration(seconds: 15),
    this.jobTimeouts = const {},
    this.lastProbeAt,
    this.lastProbeNote,
  });

  String get effectiveBaseUrl {
    var s = baseUrl.trim();
    while (s.endsWith('/')) {
      s = s.substring(0, s.length - 1);
    }
    return s;
  }

  bool get isConfigured => enabled && effectiveBaseUrl.isNotEmpty;

  bool supports(MediaKind k) => capabilities.contains(mediaCapabilityOf(k));

  /// 生效任务超时：后端覆盖 → 介质默认（图 5 分钟 / 乐 10 分钟 / 视 20 分钟）。
  Duration jobTimeoutFor(MediaKind k) =>
      jobTimeouts[k] ??
      switch (k) {
        MediaKind.image => const Duration(minutes: 5),
        MediaKind.music => const Duration(minutes: 10),
        MediaKind.video => const Duration(minutes: 20),
      };

  MediaBackend copyWith({
    String? name,
    MediaBackendKind? kind,
    String? baseUrl,
    String? apiKey,
    bool? enabled,
    List<MediaCapability>? capabilities,
    Map<String, dynamic>? defaults,
    Duration? submitTimeout,
    Map<MediaKind, Duration>? jobTimeouts,
    DateTime? lastProbeAt,
    String? lastProbeNote,
    bool clearProbe = false,
  }) =>
      MediaBackend(
        id: id, // id 不可变（对齐 ApiModelConfig）
        name: name ?? this.name,
        kind: kind ?? this.kind,
        baseUrl: baseUrl ?? this.baseUrl,
        apiKey: apiKey ?? this.apiKey,
        enabled: enabled ?? this.enabled,
        capabilities: capabilities ?? this.capabilities,
        defaults: defaults ?? this.defaults,
        submitTimeout: submitTimeout ?? this.submitTimeout,
        jobTimeouts: jobTimeouts ?? this.jobTimeouts,
        lastProbeAt: clearProbe ? null : (lastProbeAt ?? this.lastProbeAt),
        lastProbeNote:
            clearProbe ? null : (lastProbeNote ?? this.lastProbeNote),
      );

  Map<String, dynamic> toJson() => {
        'id': id,
        'name': name,
        'kind': mediaBackendKindName(kind),
        'baseUrl': baseUrl,
        'apiKey': apiKey,
        'enabled': enabled,
        'capabilities': capabilities.map((c) => c.name).toList(),
        'defaults': defaults,
        'submitTimeoutMs': submitTimeout.inMilliseconds,
        'jobTimeoutMs': {
          for (final e in jobTimeouts.entries) e.key.name: e.value.inMilliseconds,
        },
        'lastProbeAt': lastProbeAt?.toIso8601String(),
        'lastProbeNote': lastProbeNote,
      };

  factory MediaBackend.fromJson(Map<String, dynamic> json) {
    final kind = mediaBackendKindFromName(json['kind'] as String?) ??
        MediaBackendKind.comfyui;
    final allowed = kCapabilitiesAllowedForKind[kind] ?? const <MediaCapability>{};
    // 载入即裁剪：历史数据里可能有"ACE-Step 勾了出图"这类不可能组合（见白名单注释）。
    final caps = _parseCapabilities(json['capabilities']).where(allowed.contains).toList();
    return MediaBackend(
      id: json['id'] as String? ?? '',
      name: json['name'] as String? ?? '',
      kind: kind,
      baseUrl: json['baseUrl'] as String? ?? '',
      apiKey: json['apiKey'] as String? ?? '',
      enabled: json['enabled'] as bool? ?? true,
      capabilities: caps,
      defaults: json['defaults'] is Map
          ? Map<String, dynamic>.from(json['defaults'] as Map)
          : const {},
      submitTimeout: _durMs(json['submitTimeoutMs']) ??
          const Duration(seconds: 15),
      jobTimeouts: _parseJobTimeouts(json['jobTimeoutMs']),
      lastProbeAt:
          DateTime.tryParse((json['lastProbeAt'] as String?) ?? ''),
      lastProbeNote: json['lastProbeNote'] as String?,
    );
  }
}

/// 工作流槽位：一次"可命名的生产配方"。
///
/// ComfyUI 场景＝一张 API-format 节点图 + 参数绑定；Unsloth 场景＝一份 preset
/// （无节点图，[argBindings] 直接映射到请求体字段）。两者共用本类型，
/// 工具层的 `workflow` 参数因此对两种后端语义一致。
class MediaWorkflow {
  final String id;

  /// 显示名，模型也能看见（进工具 description 的动态拼装）：「海报·竖版」。
  final String name;

  final String backendId;

  final MediaKind kind;

  /// 同 (kind) 只允许一条 default；解析层负责去重（保留首条）。
  ///
  /// **默认配方 = 该介质选型的第一优先**（调度器只在 enabled 的池子里认它，
  /// 见 media_dispatcher.resolve 的优先级注释）。
  final bool isDefault;

  /// 停用开关，**默认开**。
  ///
  /// 关掉 = 这条配方不参与选型，但**配置一个字都不动**：节点图、参数绑定、预设
  /// 全留着。用户"今天别再用那个假后端"不需要删配方、更不需要重贴 10 万字符的
  /// JSON —— 这正是它比"删除"灵活的地方，也是后端那边早就有 [MediaBackend.enabled]
  /// 之后工作流必须补齐的对称件（只有后端能关时，想绕开一条烂配方只能删或改绑）。
  final bool enabled;

  /// ComfyUI：`{"6":{"class_type":"CLIPTextEncode","inputs":{"text":"..."}}}`。
  /// Unsloth/generic：null（或一份可提交的默认请求体，走 [presets]）。
  final Map<String, dynamic>? workflowJson;

  /// **参数绑定（本方案的全部魔法）**：语义参数名 → 落点列表。
  ///
  /// `{'prompt': [['6','text']], 'seed': [['22','seed']], 'width': [['22','width']]}`
  /// 一个语义参数可绑多个节点（如正负提示词两个 CLIPTextEncode）。
  /// 工具只传语义参数，落点由 [fillComfyuiWorkflow] 在本地写入。
  final Map<String, List<List<String>>> argBindings;

  /// 固定值（steps/cfg/duration/fps/model…）。模型没给参数时用它兜。
  final Map<String, dynamic> presets;

  /// 产物节点 id（SaveImage / SaveAudio / SaveVideo）。空 = 全 history 扫产物。
  final List<String> outputNodeIds;

  /// 出厂模板标记：用户删了能还原（不硬编回代码，仍走设置持久化）。
  final bool builtin;

  const MediaWorkflow({
    required this.id,
    required this.name,
    required this.backendId,
    required this.kind,
    this.isDefault = false,
    this.enabled = true,
    this.workflowJson,
    this.argBindings = const {},
    this.presets = const {},
    this.outputNodeIds = const [],
    this.builtin = false,
  });

  bool get isUsable =>
      id.isNotEmpty &&
      backendId.isNotEmpty &&
      name.isNotEmpty &&
      (kind != MediaKind.image || workflowJson != null || presets.isNotEmpty);

  /// 工具层可读的参数名清单（进工具 description，教模型这个工作流吃什么参数）。
  List<String> get acceptedArgs => argBindings.keys.toList()
    ..sort();

  MediaWorkflow copyWith({
    String? name,
    String? backendId,
    MediaKind? kind,
    bool? isDefault,
    bool? enabled,
    Map<String, dynamic>? workflowJson,
    Map<String, List<List<String>>>? argBindings,
    Map<String, dynamic>? presets,
    List<String>? outputNodeIds,
    bool? builtin,
    bool clearWorkflowJson = false,
  }) =>
      MediaWorkflow(
        id: id,
        name: name ?? this.name,
        backendId: backendId ?? this.backendId,
        kind: kind ?? this.kind,
        isDefault: isDefault ?? this.isDefault,
        enabled: enabled ?? this.enabled,
        workflowJson:
            clearWorkflowJson ? null : (workflowJson ?? this.workflowJson),
        argBindings: argBindings ?? this.argBindings,
        presets: presets ?? this.presets,
        outputNodeIds: outputNodeIds ?? this.outputNodeIds,
        builtin: builtin ?? this.builtin,
      );

  Map<String, dynamic> toJson() => {
        'id': id,
        'name': name,
        'backendId': backendId,
        'kind': kind.name,
        'isDefault': isDefault,
        'enabled': enabled,
        'workflowJson': workflowJson,
        'argBindings': {
          for (final e in argBindings.entries)
            e.key: e.value.map((b) => b.toList()).toList(),
        },
        'presets': presets,
        'outputNodeIds': outputNodeIds,
        'builtin': builtin,
      };

  factory MediaWorkflow.fromJson(Map<String, dynamic> json) {
    return MediaWorkflow(
      id: json['id'] as String? ?? '',
      name: json['name'] as String? ?? '',
      backendId: json['backendId'] as String? ?? '',
      kind: mediaKindFromName(json['kind'] as String?) ?? MediaKind.image,
      isDefault: json['isDefault'] as bool? ?? false,
      // 缺键 = 启用：老配置（本字段之前落盘的）一律保持"照旧能用"，
      // 绝不能因为升级把用户配好的配方静默停掉（那就等于凭空删了配方）。
      enabled: json['enabled'] as bool? ?? true,
      workflowJson: json['workflowJson'] is Map
          ? Map<String, dynamic>.from(json['workflowJson'] as Map)
          : null,
      argBindings: _parseArgBindings(json['argBindings']),
      presets: json['presets'] is Map
          ? Map<String, dynamic>.from(json['presets'] as Map)
          : const {},
      outputNodeIds: (json['outputNodeIds'] as List?)?.whereType<String>().toList() ?? const [],
      builtin: json['builtin'] as bool? ?? false,
    );
  }
}

// ---------------------------------------------------------------------------
// 结果与错误（两个适配器共用同一口径，工具层只 catch 这一种异常）
// ---------------------------------------------------------------------------

/// 一次媒体生成的产物（路径已落盘）。形状对齐 ImageGenResult，字段更通用。
class MediaGenResult {
  /// 已落盘的本地文件绝对路径（图可多张；乐/视通常 1 个）。
  final List<String> paths;

  final MediaKind kind;

  /// 溯源（面板与聊天卡都要回显；模型给的与实际生效的必须可比对 ——
  /// nodeMap 填错时 ComfyUI **不报错只是参数没生效**，回显是唯一的照妖镜）。
  final int? seed;
  final String? size; // 图片：1024x1024
  final double? durationSec; // 乐/视
  final int? fps;
  final int ms;
  final String? model;
  final String backendId;
  final String? workflowId;

  /// ComfyUI 的 prompt_id（排障 / 二次取消用）。
  final String? promptId;

  /// 额外溯源（steps/cfg/…），卡片可展开显示。
  ///
  /// 跨后端约定键（面板与排障统一读这几个，别再各自发明）：
  /// `applied`（实际写入的 node.field=真值）/ `seedSource`（history|request|none）
  /// / `endpoint` / `responseKeys` / `polls` / `artifacts[].via` / `clientId`
  /// / `queueRemaining`。
  final Map<String, dynamic> meta;

  /// 非致命告警（"绑了但没生效"、"槽位没绑定"这类**必须让用户看见**但不影响
  /// 出片的事）。卡片直显，别藏进 meta——参数没生效正是最需要被看见的那类事。
  final List<String> warnings;

  const MediaGenResult({
    required this.paths,
    required this.kind,
    required this.backendId,
    this.seed,
    this.size,
    this.durationSec,
    this.fps,
    this.ms = 0,
    this.model,
    this.workflowId,
    this.promptId,
    this.meta = const {},
    this.warnings = const [],
  });

  /// 烤进消息 content 的溯源串（**单真源**）：
  /// `🎨 生图（qwen-image · 1024x1024 · seed 123 · 12.3s）：一只柴犬`
  String traceLine(String prompt) {
    final parts = <String>[
      if (model != null && model!.isNotEmpty) model!,
      if (size != null) size!,
      if (seed != null) 'seed $seed',
      if (durationSec != null) '${durationSec!.toStringAsFixed(1)}s',
      if (fps != null) '${fps}fps',
      if (ms > 0) '${(ms / 1000).toStringAsFixed(1)}s',
    ];
    final head = switch (kind) {
      MediaKind.image => '🎨 生图',
      MediaKind.music => '🎵 生乐',
      MediaKind.video => '🎬 生视频',
    };
    final tail = parts.isEmpty ? '' : '（${parts.join(' · ')}）';
    return '$head$tail：$prompt';
  }
}

/// 错误分型：文案必须含「下一步动作」（模型据此决定重试还是转告用户）。
enum MediaGenErrorKind {
  notConfigured,
  unreachable,
  unauthorized,
  serverBusy,
  timeout,
  cancelled,
  decode,
  server,
  workflow, // 节点图/绑定本身有问题（导入即报，不用等提交）
}

class MediaGenException implements Exception {
  final MediaGenErrorKind kind;
  final String message;

  /// 可重试（瞬态）：网络抖动/服务忙/超时 —— 工具层据此决定"不自作聪明换后端"。
  bool get isTransient =>
      kind == MediaGenErrorKind.unreachable ||
      kind == MediaGenErrorKind.serverBusy ||
      kind == MediaGenErrorKind.timeout;

  const MediaGenException(this.kind, this.message);

  @override
  String toString() => 'MediaGenException(${kind.name}): $message';
}

// ---------------------------------------------------------------------------
// 健康度 / 能力探测结果（两个适配器共用，**放契约里**：
// 若在各自服务文件里定义，chat_provider 与工具层同时 import 两个服务就会撞同名
// 符号，得 hide 才能编过 —— 2026-11-30 agent-4 提出，归属真源在此）。
// ---------------------------------------------------------------------------

/// 一次生成请求的全部语义入参（散参数收成一个对象，服务层签名不再无限膨胀）。
///
/// 服务层**不许**从这里猜节点：图类参数写进节点图要靠
/// [MediaWorkflow.argBindings] 声明过的落点，未声明的一律忽略。
class MediaGenArgs {
  /// 正向提示词（必填；空由服务层折算成 notConfigured/workflow 类错误）。
  final String prompt;

  final String? negative;

  /// 歌词（音乐类；与 prompt 分开，ACE-Step / MiniMax 类节点要的是分开的歌词）。
  final String? lyrics;

  final int? seed;
  final int? width;
  final int? height;
  final int? steps;
  final double? cfg;

  /// 时长（秒，乐/视）。
  final double? durationSec;
  final int? fps;

  /// 产出张数（图片）/ 条数。
  final int? count;

  /// 模型/权重名（ComfyUI 的 ckpt_name、API 端点的 model 字段）。
  ///
  /// 给了它 = 模型显式点名，优先级高于 workflow.presets 与 backend.defaults；
  /// 没给才由配方与后端决定。缺这个字段时模型永远改不动权重，只能让用户去
  /// 面板改预设——那不是智能体，那是遥控器的换台键。
  final String? model;

  /// 输入图（图生视频、图生图）。服务层自行决定是否先 upload。
  final List<String> inputImagePaths;

  /// 真实进度回调（**拿不到真进度就不许调**，卡片会退化成秒表）。
  final void Function(double value, double max)? onProgress;

  const MediaGenArgs({
    required this.prompt,
    this.negative,
    this.lyrics,
    this.seed,
    this.width,
    this.height,
    this.steps,
    this.cfg,
    this.durationSec,
    this.fps,
    this.count,
    this.model,
    this.inputImagePaths = const [],
    this.onProgress,
  });

  /// 语义参数视图（喂给 [fillComfyuiWorkflow] 的 values；null 项被剔除）。
  Map<String, dynamic> toValues() => {
        // 空串不算"给了值"：灌进节点等于把提示词清空（ComfyUI 会拿空文本出图，
        // 不报错，出一张噪声图）——空串与没给，语义必须一致。
        if (prompt.trim().isNotEmpty) 'prompt': prompt,
        if (negative != null) 'negative': negative,
        if (lyrics != null) 'lyrics': lyrics,
        if (seed != null) 'seed': seed,
        if (width != null) 'width': width,
        if (height != null) 'height': height,
        if (steps != null) 'steps': steps,
        if (cfg != null) 'cfg': cfg,
        if (durationSec != null) 'duration': durationSec,
        if (fps != null) 'fps': fps,
        if (count != null) 'count': count,
        if (model != null && model!.trim().isNotEmpty) 'model': model!.trim(),
      };
}

/// 后端可达性/鉴权结论。**服务层 checkHealth 绝不抛异常**，一切折算成这里。
class MediaHealth {
  /// TCP/TLS 层可达（地址本身通）。
  final bool reachable;

  /// 带 Bearer 鉴权的请求通过。
  final bool authorized;

  /// 服务本身的业务健康（ComfyUI 看 /system_stats 的 system；Unsloth 看 /api/health）。
  final bool systemOk;

  /// 面板直接显示的中文结论，含**下一步动作**（照 ImageGenHealth 的口径）。
  final String message;

  /// 错误分型（可达时可为 null）。
  final MediaGenErrorKind? errorKind;

  /// 结构化事实（面板显示用；**不许靠解析 message 得到这些**）。
  final String? deviceName;
  final int vramBytes;
  final String? version;

  const MediaHealth({
    required this.reachable,
    required this.authorized,
    required this.systemOk,
    required this.message,
    this.errorKind,
    this.deviceName,
    this.vramBytes = 0,
    this.version,
  });

  bool get healthy => reachable && authorized && systemOk;
}

/// 能力探测结论（面板的"能力矩阵"与工具侧的"能力缺失显式报错"都吃它）。
class MediaProbe {
  final bool ok;

  /// 探测到的能力。**探测只负责"发现"，不许静默扩能力**：后端对象上显式声明的
  /// capabilities 优先，这里的结果用于提示用户勾选，不直接改写生效能力。
  final List<MediaCapability> capabilities;

  /// 模型名（Unsloth 来自 /v1/models；ComfyUI 来自 checkpoint 目录）。
  final List<String> models;

  /// 节点名（ComfyUI 专用，来自 /object_info；其它后端为空）。
  final List<String> nodes;

  final String? deviceName;

  /// 显存（字节；未知为 0）。
  final int vramBytes;

  /// 一句话结论（含失败原因与下一步动作）。
  final String message;

  /// 服务端版本（ComfyUI 的 system_stats.version；未知 null，**没有就留 null，不编**）。
  final String? version;

  /// 自定义节点个数（ComfyUI 专用；服务端没给就留 null，别填 0 冒充"没装插件"）。
  final int? customNodeCount;

  const MediaProbe({
    required this.ok,
    this.capabilities = const [],
    this.models = const [],
    this.nodes = const [],
    this.deviceName,
    this.vramBytes = 0,
    this.message = '',
    this.version,
    this.customNodeCount,
  });
}

// ---------------------------------------------------------------------------
// ComfyUI 工作流：导入解析 / 绑定自动发现 / 参数填充（纯函数，单测直测）
// ---------------------------------------------------------------------------

/// ComfyUI 语义参数的规范名（工具参数与 [MediaWorkflow.argBindings] 的键都从这里取）。
const List<String> kMediaArgSlots = [
  'prompt',
  'negative',
  'seed',
  'width',
  'height',
  'steps',
  'cfg',
  'duration',
  'fps',
  'lyrics',
  'count',
  'model',
  // 入参图（图生图 / 图生视频的首帧）。没有这两个槽位，`image → LoadImage.image`
  // 会被 validateComfyuiBindings 判成「未知参数名」，面板根本存不下这条绑定
  // ——图生视频整条链路就死在配置阶段（2026-11-30 agent-3 报告，已实机侧确认）。
  'image',
  'images',
];

/// 语义参数 → 节点输入的**候选名**（自动发现用）。
///
/// 判据只用来给 UI 预选，用户可改；宁可多选候选也别漏（填错的表现是
/// "参数没生效"而非报错，所以填充后会回显实际生效值做比对）。
const Map<String, List<String>> kMediaArgInputHints = {
  'prompt': ['text', 'prompt', 'value'],
  'negative': ['text', 'prompt', 'value'],
  'seed': ['seed', 'noise_seed'],
  'width': ['width'],
  'height': ['height'],
  'steps': ['steps'],
  'cfg': ['cfg', 'guidance_scale'],
  // ⚠️ `length` 是**帧数**候选，不是秒数候选：MiniMax H3 的
  // `MiniMaxH3ImageToVideo.length` / `EmptyMiniMaxH3LatentAV.length` 都是
  // "24fps 下的帧数"（节点 tooltip：124 ≈ 5s），而模型传的 duration 是**秒**。
  // 绑定层是 [nodeId, input] 纯映射、没有换算能力，把 duration 绑到 length 会让
  // duration:5 变成 5 帧（≈0.2 秒的废片，且一路无报错）—— 2026-12-01 真机踩过，
  // 判据见 test/services/comfyui_duration_frames_trap_test.dart。
  // 真要支持"按秒出片"，得先给绑定加换算（duration → length×24 并 snap 到 17k+5 网格）。
  'duration': ['duration', 'seconds', 'duration_seconds', 'length'],
  'fps': ['fps', 'frame_rate'],
  'lyrics': ['lyrics', 'text'],
  'count': ['batch_size', 'count'],
  'model': ['ckpt_name', 'model_name', 'unet_name'],
  'image': ['image', 'images', 'input_image'],
  'images': ['images', 'image', 'input_images'],
};

// ---------------------------------------------------------------------------
// ComfyUI 工作流：导入解析 / 绑定自动发现 / 参数填充（纯函数，单测直测）
//
// 这三个函数是 ComfyUI 主接入的**技术核心**，全部无 IO、无 Dio、无 Flutter，
// 因此可以（也必须）被单测完全覆盖 —— 真机联调只能验通，验不了填错参数。
// ---------------------------------------------------------------------------

/// [parseComfyuiWorkflow] 的结果。判成败用 [ok]，别判 null。
class ComfyuiWorkflowParseResult {
  /// 节点图 `{nodeId: {class_type, inputs, …}}`；失败为 null。
  final Map<String, dynamic>? graph;

  /// 失败原因（含"下一步动作"文案）。
  final String? error;

  const ComfyuiWorkflowParseResult._(this.graph, this.error);

  bool get ok => error == null && graph != null;
}

/// [fillComfyuiWorkflow] 的结果。
class ComfyuiFillResult {
  final bool ok;

  /// 填好的节点图（成功时非空，可直接作为 `POST /prompt` 的 `prompt` 字段）。
  final Map<String, dynamic>? graph;

  /// 失败原因。**失败即不发请求** —— 让 ComfyUI 返回 400 天书是最差体验。
  final String? error;

  /// 实际生效值：`参数名 → [节点id, 输入名, 写入后的值]`。
  ///
  /// 这是"照妖镜"：nodeMap 绑定填错时 ComfyUI **不报错，只是参数没生效**
  /// （seed/尺寸照旧），回显实际写入值是唯一能发现它的地方，卡片必须显示。
  final Map<String, List<Object?>> applied;

  /// 被**自动发现**兜住（用户没在面板勾）的参数名。
  ///
  /// 为什么需要单独记：这些参数确实生效了，但落点是代码猜的 —— 卡片要说一句
  /// "建议去面板固定"，否则用户永远不知道自己其实没配过它（下次换图就失效）。
  final List<String> autoBound;

  /// 填值过程中**主动改过**用户/模型给的值时要说的话（目前只有视频尺寸预算）。
  /// 与 autoBound 同性质：参数确实生效了，但生效的不是他给的那个数 —— 不说就是骗人。
  final List<String> notes;

  const ComfyuiFillResult._(this.ok, this.graph, this.error, this.applied,
      [this.autoBound = const [], this.notes = const []]);

  factory ComfyuiFillResult.success(Map<String, dynamic> graph,
          Map<String, List<Object?>> applied,
          {List<String> autoBound = const [], List<String> notes = const []}) =>
      ComfyuiFillResult._(true, graph, null, applied, autoBound, notes);

  factory ComfyuiFillResult.failure(String error) =>
      ComfyuiFillResult._(false, null, error, const {});
}

/// 解析用户粘贴的 ComfyUI「Save (API Format)」JSON。
///
/// 容错两种常见误贴：`{"prompt": {…}}` 包一层（老导出）自动剥壳；
/// `{"nodes":…, "links":…}` 是 **UI 格式**，明确告诉用户去哪儿导 API 格式
/// —— 这两种占实际失败的绝大多数，文案写清楚能省一轮来回。
ComfyuiWorkflowParseResult parseComfyuiWorkflow(String raw) {
  final s = raw.trim();
  if (s.isEmpty) return const ComfyuiWorkflowParseResult._(null, '工作流为空');
  dynamic json;
  try {
    json = jsonDecodeStatic(s);
  } on FormatException catch (e) {
    return ComfyuiWorkflowParseResult._(null, '不是合法 JSON：${e.message}');
  } catch (e) {
    return ComfyuiWorkflowParseResult._(null, '不是合法 JSON：$e');
  }
  if (json is! Map) {
    return const ComfyuiWorkflowParseResult._(
        null, '顶层必须是对象（节点 id → 节点定义）');
  }
  var map = Map<String, dynamic>.from(json);

  if (map.containsKey('prompt') && map['prompt'] is Map) {
    map = Map<String, dynamic>.from(map['prompt'] as Map);
  } else if (map.containsKey('nodes') && map['links'] != null) {
    return const ComfyuiWorkflowParseResult._(null,
        '这是 ComfyUI **UI 格式**（含 nodes/links），需要「Save (API Format)」'
        '或菜单 Export → (API) 导出的 API 格式');
  }

  if (map.isEmpty) {
    return const ComfyuiWorkflowParseResult._(null, '工作流没有任何节点');
  }
  for (final entry in map.entries) {
    final node = entry.value;
    if (node is! Map) {
      return ComfyuiWorkflowParseResult._(
          null, '节点「${entry.key}」不是对象，疑似非 API 格式');
    }
    if (node['inputs'] == null) {
      return ComfyuiWorkflowParseResult._(
          null, '节点「${entry.key}」缺少 inputs 字段，疑似非 API 格式');
    }
  }
  return ComfyuiWorkflowParseResult._(map, null);
}

/// **单位歧义**的（语义参数, 候选输入名）对：自动发现**不许猜**，只许用户显式绑。
///
/// `duration` 传的是**秒**，而 `length` 在 MiniMax H3 系节点里是 **24fps 下的帧数**
/// （节点 tooltip：124 ≈ 5s）。绑定层是 `[nodeId, input]` 纯映射、没有换算能力，
/// 自动发现又只看"输入名命中候选 + 全图唯一"，于是 `duration: 5`（秒）会被原样
/// 写进 `length` ⇒ **5 帧 ≈ 0.2 秒废片，且一路无报错**。
///
/// 真机实锤（2026-12-01 K40 `8b1e8747`）：I2V 工作流的 argBindings **没有**绑
/// duration，模型传 `duration:5` 后仍被自动发现写成 `length:5`，产出
/// `TongYiLite_00010_.mp4`（5 帧 @fps8）。而更早就有一条同族缺陷：自动绑定会写进
/// `meta['warnings']`，工具层过去从不读它 ⇒ 连模型都不知道参数被这样填了。
///
/// 只封**自动发现**这一条通道：用户显式写 `argBindings['duration'] = [['6','length']]`
/// 仍然生效 —— ACE-Step 等后端的 `length` 确实就是秒，不能一刀切。
const Set<String> kDurationAmbiguousInputs = {'length'};

/// 自动发现参数绑定：扫节点图，给出每个语义参数的候选落点（面板预选用，用户可改）。
///
/// 规则（保守，宁缺勿滥）：
/// - 值必须是**字面量**（`[nodeId, slot]` 是连线，绑上去会断图 → 跳过）；
/// - 输入名命中 [kMediaArgInputHints] 才算候选；
/// - **单位有歧义的不猜**：`duration` 不许自动命中 [kDurationAmbiguousInputs]
///   （`length` 可能是帧也可能是秒，猜错就是 24 倍，见常量旁注释）；
/// - `negative` 只认 class_type 含 negative 的节点，`prompt` 明确排除之 ——
///   把正向提示词灌进负向节点是「图很怪但没报错」的头号根因。
Map<String, List<List<String>>> detectComfyuiBindings(
    Map<String, dynamic> graph) {
  final out = <String, List<List<String>>>{};
  for (final entry in graph.entries) {
    final node = entry.value;
    if (node is! Map) continue;
    final inputs = node['inputs'];
    if (inputs is! Map) continue;
    final classType = (node['class_type'] ?? '').toString().toLowerCase();
    final isNegative = classType.contains('negative');
    for (final slot in kMediaArgSlots) {
      if (slot == 'prompt' && isNegative) continue;
      if (slot == 'negative' && !isNegative) continue;
      for (final hint in kMediaArgInputHints[slot]!) {
        if (!inputs.containsKey(hint)) continue;
        // 单位有歧义的候选不自动命中（duration 秒 vs length 帧）：宁可这个参数
        // 这次不生效，也不要静默产出 24 倍错误的片子。详见 kDurationAmbiguousInputs。
        if (slot == 'duration' && kDurationAmbiguousInputs.contains(hint)) continue;
        if (inputs[hint] is List) continue; // 连线，不动
        (out[slot] ??= <List<String>>[]).add([entry.key, hint]);
      }
    }
  }
  return out;
}

/// 扫"图里有候选、但被**刻意**拒绝自动绑定"的语义参数（见 [kDurationAmbiguousInputs]）。
///
/// 为什么单独要这一个：`不会生效` 那条告警的判据是 `detected − applied`，而
/// [detectComfyuiBindings] 已经把这类候选**摘掉**了 —— 光加守卫会让参数静默消失，
/// 正是守卫想避免的那件事。所以另开一个扫描，把"为什么不生效"如实说出来。
/// 返回 `{'duration': ['6.length']}`；无则空 map。
Map<String, List<String>> detectRefusedAutoBindings(Map<String, dynamic> graph) {
  final out = <String, List<String>>{};
  for (final entry in graph.entries) {
    final node = entry.value;
    if (node is! Map) continue;
    final inputs = node['inputs'];
    if (inputs is! Map) continue;
    for (final slot in kMediaArgSlots) {
      final hints = kMediaArgInputHints[slot];
      if (hints == null) continue;
      for (final hint in hints) {
        // 只关心"本会被自动命中、但因单位歧义被摘掉"的那些。
        if (slot != 'duration' || !kDurationAmbiguousInputs.contains(hint)) continue;
        if (!inputs.containsKey(hint)) continue;
        if (inputs[hint] is List) continue; // 连线，本来就不动
        (out[slot] ??= <String>[]).add('${entry.key}.$hint');
      }
    }
  }
  return out;
}

/// 语义参数 → 节点图 的**填充器**（纯函数）。
///
/// 只写 [MediaWorkflow.argBindings] 声明过的落点；未声明的参数**忽略而不回退乱猜**
/// （自动猜节点＝静默改坏用户的图）。类型按节点原值收敛，收敛不了当场报错。
///
/// [fallbackBindings]（一般传 [detectComfyuiBindings] 的结果）是**唯一的例外**：
/// 用户没勾、但图里该输入**只有一个**候选落点时兜住，并记进 [ComfyuiFillResult.autoBound]
/// 供卡片说明。真机案例：AV 短片图用 `length` 控制时长，`duration` 槽没人勾 →
/// 以前直接报"不会生效"让用户白配；现在按 hints 认到 `length` 并提示去面板固定。
/// **多候选一律不猜**（宁缺勿错，写错节点是"图很怪但没报错"的头号根因）。
/// 宽容取整：`width/height` 常被模型写成 `512.0` 或 `"512"`，
/// 取值失败返回 null 交给下游类型校验去报错（这里不猜、不改写）。
int? _asNumInt(Object? v) {
  if (v is int) return v;
  if (v is double) return v.isFinite ? v.round() : null;
  if (v is num) return v.toInt();
  if (v is String) return int.tryParse(v.trim()) ?? (double.tryParse(v.trim())?.round());
  return null;
}

ComfyuiFillResult fillComfyuiWorkflow(
  Map<String, dynamic> graph,
  Map<String, List<List<String>>> argBindings,
  Map<String, dynamic> values, {
  Map<String, List<List<String>>>? fallbackBindings,
  int? videoPixelBudget,
}) {
  final out = <String, dynamic>{};
  for (final e in graph.entries) {
    out[e.key] =
        e.value is Map ? Map<String, dynamic>.from(e.value as Map) : e.value;
  }
  final applied = <String, List<Object?>>{};
  final autoBound = <String>[];

  // 合并落点：显式绑定优先；缺失的槽位仅当自动发现**唯一**候选时补上。
  final effective = <String, List<List<String>>>{...argBindings};
  if (fallbackBindings != null) {
    for (final e in fallbackBindings.entries) {
      if (effective.containsKey(e.key)) continue;
      if (!values.containsKey(e.key)) continue;
      final only = e.value.length == 1 ? e.value.first : null;
      if (only == null || only.length < 2) continue; // 多候选不猜
      effective[e.key] = [only];
      autoBound.add(e.key);
    }
  }

  // 视频像素预算：把 width/height **成对**收进档位。分开收会出现"宽被收、高没被收"
  // 的压扁结果，那比慢更糟。key 用绑定目标（节点id.输入名），因为同一个槽可能绑多处。
  final sizeSnap = <String, VideoBudgetSnap>{};
  if (videoPixelBudget != null && videoPixelBudget > 0) {
    int? reqW, reqH;
    String? wTarget, hTarget;
    for (final e in effective.entries) {
      if (e.key != 'width' && e.key != 'height') continue;
      if (!values.containsKey(e.key)) continue;
      final v = _asNumInt(values[e.key]);
      if (v == null) continue;
      final t = e.value.isEmpty ? null : '${e.value.first[0]}.${e.value.first[1]}';
      if (t == null) continue;
      if (e.key == 'width') {
        reqW = v;
        wTarget = t;
      } else {
        reqH = v;
        hTarget = t;
      }
    }
    if (reqW != null && reqH != null) {
      final snap = snapVideoSizeToBudget(reqW, reqH, budget: videoPixelBudget);
      if (snap != null) {
        // 同一对尺寸（同一节点）的两个输入都记住收档结果。
        for (final t in [wTarget, hTarget]) {
          if (t != null) sizeSnap[t] = snap;
        }
      }
    }
  }
  final notes = <String>[];

  for (final bind in effective.entries) {
    final slot = bind.key;
    if (!values.containsKey(slot)) continue;
    final raw = values[slot];
    if (raw == null) continue;
    if (raw is String && raw.trim().isEmpty) continue;
    for (final target in bind.value) {
      if (target.length < 2) {
        return ComfyuiFillResult.failure('参数「$slot」的绑定不完整（需要 节点id + 输入名）');
      }
      final nodeId = target[0];
      final input = target[1];
      final node = out[nodeId];
      if (node is! Map) {
        return ComfyuiFillResult.failure('绑定指向不存在的节点「$nodeId」（参数 $slot）');
      }
      final nodeMap = Map<String, dynamic>.from(node);
      final inputs = nodeMap['inputs'];
      if (inputs is! Map) {
        return ComfyuiFillResult.failure('节点「$nodeId」没有 inputs，无法写入参数 $slot');
      }
      final inputMap = Map<String, dynamic>.from(inputs);
      if (!inputMap.containsKey(input)) {
        return ComfyuiFillResult.failure(
            '节点「$nodeId」没有输入「$input」可写参数 $slot（请在媒体面板里重新勾选绑定）');
      }
      if (inputMap[input] is List) {
        return ComfyuiFillResult.failure(
            '节点「$nodeId」的「$input」是连线，不能直接写值（参数 $slot）');
      }
      final coerced = _coerceTo(raw, inputMap[input]);
      if (coerced == _badValue) {
        return ComfyuiFillResult.failure(
            '参数 $slot 的值「$raw」与节点「$nodeId」.「$input」类型不匹配'
            '（原值类型 ${inputMap[input].runtimeType}）');
      }
      var finalValue = coerced;
      final snap = sizeSnap['$nodeId.$input'];
      if (snap != null && (slot == 'width' || slot == 'height')) {
        finalValue = slot == 'width' ? snap.width : snap.height;
        final note = snap.describe();
        if (!notes.contains(note)) notes.add(note);
      }
      inputMap[input] = finalValue;
      nodeMap['inputs'] = inputMap;
      out[nodeId] = nodeMap;
      // 第三段存**收敛后的真值**（不是字符串化）：这是回显给用户的照妖镜，
      // 打成字符串就看不出 int/bool 有没有被服务端静默降级了。
      applied[slot] = [nodeId, input, finalValue];
    }
  }
  return ComfyuiFillResult.success(out, applied,
      autoBound: autoBound.toList()..sort(), notes: notes);
}

/// 校验绑定是否全部可解析（导入后立即跑，**不等提交**就把错报给用户）。
List<String> validateComfyuiBindings(
    Map<String, dynamic> graph, Map<String, List<List<String>>> argBindings) {
  final errs = <String>[];
  for (final e in argBindings.entries) {
    if (!kMediaArgSlots.contains(e.key)) {
      errs.add('未知参数名「${e.key}」');
      continue;
    }
    if (e.value.isEmpty) {
      errs.add('参数「${e.key}」没有绑定任何节点');
      continue;
    }
    for (final b in e.value) {
      if (b.length < 2) {
        errs.add('参数「${e.key}」的绑定不完整（需要 节点id + 输入名）');
        continue;
      }
      final node = graph[b[0]];
      if (node is! Map) {
        errs.add('参数「${e.key}」指向不存在的节点「${b[0]}」');
        continue;
      }
      final inputs = node['inputs'];
      if (inputs is! Map || !inputs.containsKey(b[1])) {
        errs.add('节点「${b[0]}」没有输入「${b[1]}」（参数「${e.key}」）');
      }
    }
  }
  return errs;
}

/// 按原值类型收敛新值（ComfyUI 对类型敏感，错类型通常直接 400）。
Object _coerceTo(Object value, Object? prototype) {
  if (prototype is int) {
    if (value is int) return value;
    if (value is double) return value.round();
    return int.tryParse('$value') ?? _badValue;
  }
  if (prototype is double) {
    if (value is double) return value;
    if (value is num) return value.toDouble();
    return double.tryParse('$value') ?? _badValue;
  }
  if (prototype is bool) {
    if (value is bool) return value;
    final s = '$value'.toLowerCase();
    if (s == 'true' || s == '1') return true;
    if (s == 'false' || s == '0') return false;
    return _badValue;
  }
  if (value is String) return value;
  if (value is num || value is bool) return value;
  return '$value';
}

final Object _badValue = Object();

// ---------------------------------------------------------------------------
// 解析辅助（settings_service 的 _parse* 惯例同款：脏数据不崩，逐条过滤）
// ---------------------------------------------------------------------------

List<MediaCapability> _parseCapabilities(dynamic raw) {
  if (raw is! List) return const [];
  final out = <MediaCapability>{};
  for (final e in raw) {
    switch (e?.toString()) {
      case 'image':
        out.add(MediaCapability.image);
      case 'music':
        out.add(MediaCapability.music);
      case 'video':
        out.add(MediaCapability.video);
    }
  }
  return out.toList();
}

Map<MediaKind, Duration> _parseJobTimeouts(dynamic raw) {
  if (raw is! Map) return const {};
  final out = <MediaKind, Duration>{};
  for (final e in raw.entries) {
    final k = mediaKindFromName(e.key?.toString());
    final ms = (e.value is num) ? (e.value as num).toInt() : null;
    if (k != null && ms != null && ms > 0) {
      out[k] = Duration(milliseconds: ms);
    }
  }
  return out;
}

Map<String, List<List<String>>> _parseArgBindings(dynamic raw) {
  if (raw is! Map) return const {};
  final out = <String, List<List<String>>>{};
  for (final e in raw.entries) {
    final key = e.key?.toString() ?? '';
    if (key.isEmpty || e.value is! List) continue;
    final targets = <List<String>>[];
    for (final t in (e.value as List)) {
      if (t is List && t.length >= 2) {
        targets.add([t[0].toString(), t[1].toString()]);
      }
    }
    if (targets.isNotEmpty) out[key] = targets;
  }
  return out;
}

Duration? _durMs(dynamic raw) {
  if (raw is! num) return null;
  final v = raw.toInt();
  return v > 0 ? Duration(milliseconds: v) : null;
}

/// 注入点：单测可替身（与仓内 `docsDirOverride` 同款可测性手法）。
/// 默认直连 `dart:convert` 的 jsonDecode；用函数 tear-off（不用闭包包一层，
/// 否则顶层函数会被 tree-shake 掉，release 包里直接崩在解析工作流那一刻）。
Object? Function(String) jsonDecodeStatic = jsonDecode;
