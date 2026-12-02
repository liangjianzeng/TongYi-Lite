/// Unsloth Studio（OpenAI 兼容网关）辅接入适配器 —— 媒体后端智能体方案
/// （2026-11-30）里的**辅**适配器；主适配器是 ComfyUI（`comfyui_gen_service.dart`，
/// 另一人并行实现）。本文件不依赖它，它也不该依赖本文件（编排层
/// `media_dispatcher.dart` 才同时 import 两者）。`MediaBackendKind.generic`
/// （兜底逃生舱）也走本适配器——所有端点/字段名都可经 `backend.defaults` 配置。
///
/// 与 [ImageGenService]（`image_gen_service.dart`）的关系：那是「单一生图配置」的
/// 旧通路（设置 → API 接入 → 图像生成），本文件是「多后端对象 + 工作流槽位」新
/// 通路中的 Unsloth 方言。工程手法刻意照抄那一份（Dio 构造口径、单飞队列、
/// CancelToken、`docsDirOverride`、`_fromDio` 全枚举分型、checkHealth 两段式），
/// **但不 import 它**：尺寸档位也在本地重定义一份 [kUnslothSizes]，两条通路互不
/// 牵扯（旧通路将来下线时不必回来拆依赖）。
///
/// 三条端点（2026-11-30 实测 + 公开资料；路径不确定的全部可配置）：
/// - 图：`POST /v1/images/generations`（已跑通）→ `{data:[{b64_json}]}`。
/// - 视：`POST /v1/videos` 建任务 → `GET /v1/videos/{task_id}` 轮询。状态机两套
///   词形都认：OpenAI 的 `queued/in_progress/completed/failed` 与部分网关的
///   `processing/succeeded`。产物取 `data[].url`（再下载）或响应内 b64。
/// - 乐：路径**不确定** → `backend.defaults['musicEndpoint']` 可覆盖（默认
///   `/v1/audio/run`，另有 `/v1/audio/speech`、`/v1/audio/generate`）；workflow
///   字段名/取值也可配（默认 `workflow=music`）。响应形态未知 → 解码走
///   「b64_json / audio / data[].b64 / url」四路全试，全失败时把**响应顶层 key
///   列表**写进报错文案（一次定位字段名，不用来回抓包）。
///
/// TLS：服务端是 `tailscale serve` 的 HTTPS（`https://<机器>.<tailnet>.ts.net:8888`
/// → `http://127.0.0.1:8888`，tailnet-only）。TS 自签证书链在 Android 系统信任库里
/// **通常不被信任**，一刀切严格校验 = 手机连不上。故默认 `acceptInsecureCertificates:
/// true`：只对 `*.ts.net`、CGNAT `100.64/10`、RFC1918/回环/链路本地/ULA 等**私有
/// 地址**放行自签证书，公网 https 域名仍严格校验。判据是纯函数
/// [unslothShouldAcceptCert]，单测直测返回值，不做真握手。
///
/// 纪律：
/// - 纯 Dart + dio，零新依赖、零平台通道，`dart analyze` / `flutter test` 全覆盖。
/// - 单飞队列 `_queueTail`：服务端单卡（RTX 5060 Ti 16G）串行，客户端排队防连点打爆。
/// - 服务不持有全局可变设置：`MediaBackend` / `MediaWorkflow` 快照每次由调用方传入。
/// - `checkHealth` / `probe` 任何异常都折算成结论，**绝不抛**（面板红绿灯直接消费）。
/// - 进度回调守契约纪律：**拿不到服务端真进度就不调**（卡片会退化成秒表）。
library;

import 'dart:async' show TimeoutException, unawaited;
import 'dart:convert';
import 'dart:io';
import 'dart:math';
import 'dart:typed_data' show Uint8List;

import 'package:dio/dio.dart';
import 'package:dio/io.dart' show IOHttpClientAdapter;
import 'package:path/path.dart' as p;
import 'package:path_provider/path_provider.dart';

import '../models/media_backend.dart';

// ---------------------------------------------------------------------------
// 常量（档位与端点默认值；面板可直接引用，不必 import 旧生图服务）
// ---------------------------------------------------------------------------

/// 允许的尺寸档位 —— 与旧通路 `kImageGenSizes` **同款口径**（那四档是服务端实测
/// 调过参的），此处本地重定义以免与 `image_gen_service.dart` 耦合。
const List<String> kUnslothSizes = [
  '512x512',
  '1024x1024',
  '1440x1440',
  '2048x2048',
];

/// 脏尺寸 / 未配置时的兜底档（与旧通路一致）。
const String kUnslothDefaultSize = '1024x1024';

/// 单次最多出图张数（旧通路 `n.clamp(1,4)` 同口径）。
const int kUnslothMaxImages = 4;

/// 端点默认值（全部可被 `backend.defaults` / `workflow.presets` 覆盖，
/// 键名规则见 [_endpointFor]：`<Kind>Endpoint` / `<kind>.endpoint` / `endpoint`）。
const String kUnslothImagesEndpoint = '/v1/images/generations';
const String kUnslothVideosEndpoint = '/v1/videos';
const String kUnslothMusicEndpoint = '/v1/audio/run';

/// 音频 workflow 字段默认名 / 取值（`/v1/audio/run` 的 Audio 页 workflow 之一：
/// clone/speak/edit/convert/**music**/separate）。
const String kUnslothMusicWorkflowField = 'workflow';
const String kUnslothMusicWorkflowValue = 'music';

/// 任务轮询：1.5s 起、指数退避、封顶 5s（总预算走 `backend.jobTimeoutFor`）。
const Duration kUnslothPollBase = Duration(milliseconds: 1500);
const Duration kUnslothPollMax = Duration(milliseconds: 5000);

/// 连续未知状态容忍次数（超过即报 decode —— 服务端换状态词形时不静默干等）。
const int kUnslothMaxUnknownStatus = 3;

/// 轮询单跳 GET 的超时（状态查询应当秒回；卡死说明连接死了，让下一跳重来）。
const Duration kUnslothPollHopTimeout = Duration(seconds: 20);

/// 产物下载（`data[].url`）的单次预算。
const Duration kUnslothDownloadTimeout = Duration(seconds: 120);

/// 建任务请求的预算地板：建任务本应秒回（默认 `submitTimeout` 15s），但**同步
/// 实现**的网关会在这次 POST 里把整活干完，15s 会把它掐死 —— 给一个 45s 地板。
const Duration kUnslothSubmitFloor = Duration(seconds: 45);

// ---------------------------------------------------------------------------
// TLS：自签 / 私有 CA 放行判据（纯函数，单测直测，不碰真握手）
// ---------------------------------------------------------------------------

/// 是否为「自己的机器」：Tailscale 域名与 CGNAT 段、RFC1918、回环、链路本地、
/// ULA、`.local` / 裸主机名（局域网 mDNS/NetBIOS）。判据刻意保守：只有明显是
/// 自建/内网的地址才放行自签证书，公网域名一律严格校验。
bool unslothIsPrivateHost(String host) {
  final h = host.trim().toLowerCase();
  if (h.isEmpty) return false;
  final bare =
      h.startsWith('[') && h.endsWith(']') ? h.substring(1, h.length - 1) : h;
  if (bare == 'localhost' ||
      bare.endsWith('.localhost') ||
      bare.endsWith('.local')) {
    return true;
  }
  // tailscale serve / tsnet：<name>.<tailnet>.ts.net
  if (bare == 'ts.net' || bare.endsWith('.ts.net')) return true;
  // IPv4 私有段 + 回环 + 链路本地 + Tailscale CGNAT 100.64.0.0/10
  final segs = bare.split('.');
  if (segs.length == 4 && segs.every((s) => int.tryParse(s) != null)) {
    final a = int.parse(segs[0]);
    final b = int.parse(segs[1]);
    if (a == 10 || a == 127) return true;
    if (a == 192 && b == 168) return true;
    if (a == 172 && b >= 16 && b <= 31) return true;
    if (a == 100 && b >= 64 && b <= 127) return true;
    if (a == 169 && b == 254) return true;
    return false;
  }
  // IPv6 回环 / ULA / 链路本地
  if (bare.contains(':')) {
    if (bare == '::' || bare == '::1') return true;
    if (bare.startsWith('fd') || bare.startsWith('fc') || bare.startsWith('fe80')) {
      return true;
    }
    return false;
  }
  // 裸主机名（无点，局域网单标签）算自建；其余按公网。
  return !bare.contains('.');
}

/// 是否放行该主机名的自签 / 私有 CA 证书。
///
/// **只对 https 生效**：http 无证书可言，返回 false 表示「本判据不适用」。
/// [acceptInsecure]=false 时一律拒绝（回到系统信任库严格校验）。
bool unslothShouldAcceptCert(
  String scheme,
  String host, {
  bool acceptInsecure = true,
}) {
  if (!acceptInsecure) return false;
  if (scheme.trim().toLowerCase() != 'https') return false;
  return unslothIsPrivateHost(host);
}

// ---------------------------------------------------------------------------
// 尺寸：档位收敛 + 超时分档（纯函数）
// ---------------------------------------------------------------------------

/// 把任意宽高收敛到最近档位（逐轴就近，保留长宽比意图）。
///
/// 为什么不直发任意 `WxH`：服务端只对 [kUnslothSizes] 四档做过显存/精度验证
/// （16G 单卡，2048² 已是上限），任意尺寸要么被网关拒要么 OOM——就近收敛比
/// 「报错让用户重填」更可用。原始宽高仍原样写进 [MediaGenResult.meta] 供回显。
String unslothSnapSize(int? w, int? h) {
  if (w == null && h == null) return kUnslothDefaultSize;
  final base = max(w ?? h!, h ?? w!);
  var best = kUnslothSizes.first;
  var bestGap = 1 << 62;
  for (final s in kUnslothSizes) {
    final side = int.tryParse(s.split('x').first) ?? 0;
    final gap = (side - base).abs();
    if (gap < bestGap) {
      bestGap = gap;
      best = s;
    }
  }
  return best;
}

/// 解析并收敛尺寸字符串（`1024x1024` / `1024*1024` / `1024`）；脏值返回 null。
String? unslothParseSize(Object? raw) {
  if (raw == null) return null;
  final s = raw.toString().trim().toLowerCase().replaceAll('*', 'x');
  if (s.isEmpty) return null;
  final m = RegExp(r'^(\d{2,5})(?:x(\d{2,5}))?$').firstMatch(s);
  if (m == null) return null;
  final w = int.tryParse(m.group(1)!);
  final h = int.tryParse(m.group(2) ?? m.group(1)!) ?? w;
  if (w == null || h == null || w < 64 || h < 64 || w > 8192 || h > 8192) {
    return null;
  }
  return unslothSnapSize(w, h);
}

/// 图请求预算按尺寸分档（旧通路同款：≥2048 → 300s，其余 120s）。
Duration unslothTimeoutForSize(String size) {
  final parts = size.split('x');
  final w = int.tryParse(parts.first) ?? 1024;
  final h = parts.length > 1 ? (int.tryParse(parts[1]) ?? w) : w;
  return max(w, h) >= 2048
      ? const Duration(seconds: 300)
      : const Duration(seconds: 120);
}

// ---------------------------------------------------------------------------
// 任务态归一（两套网关词形都认）
// ---------------------------------------------------------------------------

/// 任务态。[unknown] 按「继续等」处理，但连续超过 [kUnslothMaxUnknownStatus]
/// 次即报 decode（服务端换状态词形时不至于干等到超时）。
enum UnslothTaskState { queued, running, completed, failed, unknown }

/// `queued/pending/created…`、`in_progress/processing/running…`、
/// `completed/succeeded/done…`、`failed/error/canceled…` → 归一到边枚举。
UnslothTaskState unslothTaskStateOf(Object? raw) {
  final s = raw?.toString().trim().toLowerCase() ?? '';
  switch (s) {
    case 'completed':
    case 'complete':
    case 'succeeded':
    case 'succeed':
    case 'success':
    case 'done':
    case 'finished':
    case 'ok':
      return UnslothTaskState.completed;
    case 'failed':
    case 'failure':
    case 'error':
    case 'errored':
    case 'cancelled':
    case 'canceled':
    case 'expired':
    case 'rejected':
    case 'aborted':
      return UnslothTaskState.failed;
    case 'queued':
    case 'queue':
    case 'pending':
    case 'waiting':
    case 'created':
    case 'scheduled':
    case 'accepted':
    case 'enqueued':
      return UnslothTaskState.queued;
    case 'in_progress':
    case 'in-progress':
    case 'inprogress':
    case 'processing':
    case 'running':
    case 'started':
    case 'generating':
    case 'working':
    case 'downloading':
      return UnslothTaskState.running;
    default:
      return UnslothTaskState.unknown;
  }
}

// ---------------------------------------------------------------------------
// /v1/models 能力矩阵（按 task 分桶，纯函数）
// ---------------------------------------------------------------------------

/// 一个后端的模型清单按介质分桶的结果（[UnslothProbe] 的载荷）。
class UnslothModelIndex {
  /// 服务端列出的全部 id（原序）。
  final List<String> all;

  /// 按介质分桶（无命中的介质不出现在键里）。
  final Map<MediaKind, List<String>> byKind;

  /// 原始 `task` 字面量 → 条数（面板排障用：网关用了什么词形一眼看见）。
  final Map<String, int> taskCounts;

  /// 既无 task、id 也猜不出介质的 id。
  final List<String> unclassified;

  const UnslothModelIndex({
    required this.all,
    required this.byKind,
    required this.taskCounts,
    required this.unclassified,
  });

  const UnslothModelIndex.empty()
      : all = const [],
        byKind = const {},
        taskCounts = const {},
        unclassified = const [];

  List<String> idsFor(MediaKind k) => byKind[k] ?? const [];

  String? firstFor(MediaKind k) {
    final l = idsFor(k);
    return l.isEmpty ? null : l.first;
  }

  /// 探测出的能力位（面板据此提示用户勾选；**不自动改写生效能力**）。
  List<MediaCapability> get capabilities {
    final out = <MediaCapability>[];
    for (final k in MediaKind.values) {
      if (idsFor(k).isNotEmpty) out.add(mediaCapabilityOf(k));
    }
    return out;
  }
}

/// 单条 task/id 字面量的介质归类（纯函数，直测）。
///
/// 判据顺序**先视频、再音乐、后图像**：`image-to-video` 含 image 但属视频；
/// `text-to-audio`/TTS 归到音乐（本层「音乐」是"音频产物"统称，原始 task 仍
/// 原样记在 [UnslothModelIndex.taskCounts]，不丢信息）。
MediaKind? classifyUnslothTask(String raw) {
  final t = raw.toLowerCase();
  bool any(List<String> ks) => ks.any(t.contains);
  if (any(['video', 'sora', 'kling', 'veo', 'ltx', 'hunyuan', 'wan2',
      'frame_rate', 'quicktime'])) {
    return MediaKind.video;
  }
  if (any(['music', 'song', 'lyric', 'audio', 'sound', 'tts', 'speech',
      'ace-step', 'stable-audio', 'metavoice', 'vocal'])) {
    return MediaKind.music;
  }
  if (any(['image', 'flux', 'sdxl', 'sd3', 'qwen-image', 'diffusion', 'photo',
      'poster'])) {
    return MediaKind.image;
  }
  return null;
}

/// `/v1/models` 响应 → 能力矩阵。脏响应（非 Map / data 非 List / id 非字符串）
/// 逐条跳过，绝不抛。
UnslothModelIndex indexUnslothModels(dynamic modelsResponse) {
  final dynamic list = modelsResponse is Map ? modelsResponse['data'] : null;
  if (list is! List) return const UnslothModelIndex.empty();
  final all = <String>[];
  final byKind = <MediaKind, List<String>>{};
  final taskCounts = <String, int>{};
  final unclassified = <String>[];
  for (final e in list) {
    if (e is! Map) continue;
    final id = e['id'] is String ? (e['id'] as String).trim() : '';
    if (id.isEmpty) continue;
    all.add(id);
    final task = e['task'] is String ? (e['task'] as String).trim() : '';
    if (task.isNotEmpty) {
      taskCounts[task] = (taskCounts[task] ?? 0) + 1;
    }
    final kind = classifyUnslothTask('$task $id');
    if (kind == null) {
      unclassified.add(id);
    } else {
      (byKind[kind] ??= <String>[]).add(id);
    }
  }
  return UnslothModelIndex(
    all: all,
    byKind: byKind,
    taskCounts: taskCounts,
    unclassified: unclassified,
  );
}

/// 兼容旧口径的挑模型 helper（与 `pickImageModelIds` 同语义：优先图像类模型，
/// 服务端不带 task 字段时回退全量）。
List<String> pickUnslothImageModelIds(dynamic modelsResponse) {
  final idx = indexUnslothModels(modelsResponse);
  final t2i = idx.idsFor(MediaKind.image);
  return t2i.isEmpty ? idx.all : t2i;
}

// ---------------------------------------------------------------------------
// 三级参数回落（纯函数）
// ---------------------------------------------------------------------------

bool _present(Object? v) => v != null && !(v is String && v.trim().isEmpty);

/// 参数优先级单一实现：**模型给的 > workflow.presets > backend.defaults**。
///
/// 每层都接受三种键名写法（面板与手改 JSON 都能命中）：`key`、`<kind>.key`
/// （契约注释里的规范写法）、`<Kind>Key` 驼峰（面板常用）。空串/纯空白算「未
/// 表态」，继续回落。模型层只认裸键（工具层不感知 kind 前缀这种细节）。
Object? unslothLookup({
  required String key,
  Map<String, dynamic> modelArgs = const {},
  Map<String, dynamic> presets = const {},
  Map<String, dynamic> defaults = const {},
  MediaKind? kind,
}) {
  final kn = kind == null ? null : mediaKindName(kind);
  // 面板常用的两种驼峰写法都要认：`musicModel`（lowerCamel，任务书与面板口径）
  // 与 `MusicModel`（手改 JSON 的人常这么写）。
  final lowerCamel =
      kn == null ? null : '$kn${key[0].toUpperCase()}${key.substring(1)}';
  final upperCamel = kn == null
      ? null
      : '${kn[0].toUpperCase()}${kn.substring(1)}${key[0].toUpperCase()}${key.substring(1)}';
  if (_present(modelArgs[key])) return modelArgs[key];
  for (final k in [
    key,
    if (kn != null) '$kn.$key',
    if (lowerCamel != null) lowerCamel,
    if (upperCamel != null) upperCamel,
  ]) {
    if (_present(presets[k])) return presets[k];
  }
  for (final k in [
    if (kn != null) '$kn.$key',
    key,
    if (lowerCamel != null) lowerCamel,
    if (upperCamel != null) upperCamel,
    if (kn != null) '${kn}_$key',
  ]) {
    if (_present(defaults[k])) return defaults[k];
  }
  return null;
}

int? _asInt(Object? v) {
  if (v is int) return v;
  if (v is num) return v.toInt();
  if (v is String) return int.tryParse(v.trim());
  return null;
}

double? _asDouble(Object? v) {
  if (v is double) return v;
  if (v is num) return v.toDouble();
  if (v is String) return double.tryParse(v.trim());
  return null;
}

int? unslothLookupInt({
  required String key,
  Map<String, dynamic> modelArgs = const {},
  Map<String, dynamic> presets = const {},
  Map<String, dynamic> defaults = const {},
  MediaKind? kind,
}) =>
    _asInt(unslothLookup(
      key: key,
      modelArgs: modelArgs,
      presets: presets,
      defaults: defaults,
      kind: kind,
    ));

double? unslothLookupDouble({
  required String key,
  Map<String, dynamic> modelArgs = const {},
  Map<String, dynamic> presets = const {},
  Map<String, dynamic> defaults = const {},
  MediaKind? kind,
}) =>
    _asDouble(unslothLookup(
      key: key,
      modelArgs: modelArgs,
      presets: presets,
      defaults: defaults,
      kind: kind,
    ));

String? unslothLookupString({
  required String key,
  Map<String, dynamic> modelArgs = const {},
  Map<String, dynamic> presets = const {},
  Map<String, dynamic> defaults = const {},
  MediaKind? kind,
}) {
  final v = unslothLookup(
    key: key,
    modelArgs: modelArgs,
    presets: presets,
    defaults: defaults,
    kind: kind,
  );
  return v?.toString().trim();
}

// ---------------------------------------------------------------------------
// 产物解码（宽容：形态未知就四路全试）
// ---------------------------------------------------------------------------

/// 一条候选产物：已有字节，或还 needing 一次下载的 url。
class UnslothArtifact {
  final List<int>? bytes;
  final String? url;

  /// 命中的字段路径（写进 [MediaGenResult.meta]，排障时不必再抓包）。
  final String via;
  final String? contentType;

  const UnslothArtifact({
    required this.via,
    this.bytes,
    this.url,
    this.contentType,
  });

  bool get hasBytes => bytes != null && bytes!.isNotEmpty;
  bool get hasUrl => url != null && url!.isNotEmpty;
}

/// 认作 base64 载荷的字段名（四路中的前三路）。
const List<String> kUnslothB64Keys = [
  'b64_json',
  'b64',
  'audio',
  'audio_base64',
  'audio_b64',
  'video_b64',
  'video_base64',
  'bytes_base64',
  'data_url',
  'output',
];

/// 认作下载直链的字段名（第四路）。
const List<String> kUnslothUrlKeys = [
  'url',
  'audio_url',
  'video_url',
  'image_url',
  'download_url',
  'file_url',
];

/// 可能藏 task id / 状态的字段名。
const List<String> kUnslothTaskIdKeys = [
  'id',
  'task_id',
  'taskId',
  'job_id',
  'request_id',
];
const List<String> kUnslothStatusKeys = ['status', 'state', 'task_status', 'phase'];

/// 宽容解码：把响应里所有候选产物按「b64 优先、url 其次」收出来。
///
/// 覆盖：顶层 `b64_json` / `audio` / `data_url`、`data[].b64_json|b64|audio`、
/// `data[].url`、顶层 `url`、`output`/`result` 等包壳下钻一层、以及**整个响应
/// 就是 base64 文本 / 裸字节**（音频网关常见）。
List<UnslothArtifact> unslothExtractArtifacts(dynamic json) {
  final out = <UnslothArtifact>[];

  void addB64(String? s, String via) {
    if (s == null) return;
    final t = _stripDataUri(s.trim());
    if (t.isEmpty) return;
    final bytes = _tryBase64(t);
    if (bytes == null) return; // 不像 base64（可能是文案字段），丢弃
    out.add(UnslothArtifact(via: via, bytes: bytes));
  }

  void addUrl(String? s, String via) {
    if (s == null) return;
    final t = s.trim();
    if (t.isEmpty) return;
    out.add(UnslothArtifact(via: via, url: t));
  }

  void scanMap(Map map, String prefix) {
    for (final k in kUnslothB64Keys) {
      if (map[k] is String) addB64(map[k] as String, '$prefix$k');
    }
    for (final k in kUnslothUrlKeys) {
      if (map[k] is String) addUrl(map[k] as String, '$prefix$k');
    }
    final data = map['data']; // OpenAI 形状（图/乐/视共用）
    if (data is List) {
      for (var i = 0; i < data.length; i++) {
        final e = data[i];
        if (e is Map) {
          scanMap(e, '${prefix}data[$i].');
        } else if (e is String) {
          addB64(e, '${prefix}data[$i]');
        }
      }
    } else if (data is String) {
      addB64(data, '${prefix}data');
    }
    // 常见包壳下钻一层（不递归到底，免得把无关嵌套当产物）。
    for (final k in ['output', 'result', 'outputs', 'artifacts', 'video']) {
      final v = map[k];
      if (v is Map) {
        scanMap(v, '$prefix$k.');
      } else if (v is List) {
        for (var i = 0; i < v.length; i++) {
          final e = v[i];
          if (e is Map) {
            scanMap(e, '$prefix$k[$i].');
          } else if (e is String) {
            addB64(e, '$prefix$k[$i]');
          }
        }
      }
    }
  }

  if (json is Map) {
    scanMap(json, '');
  } else if (json is List<int>) {
    out.add(UnslothArtifact(via: '<body:原始字节>', bytes: json));
  } else if (json is List) {
    scanMap({'data': json}, '');
  } else if (json is String) {
    addB64(json, '<body:裸 base64>');
  }

  // 稳定排序：拿到字节的排前面；同组保持发现顺序。
  out.sort((a, b) => (a.hasBytes ? 0 : 1) - (b.hasBytes ? 0 : 1));
  return out;
}

/// 「四路都试完仍无产物」的排障文案：**带上响应顶层 key 列表**，一次就能看清
/// 网关把产物藏在哪个字段（省一轮抓包）。
String unslothDecodeFailureNote(dynamic json, MediaKind kind) {
  final keys = <String>[];
  if (json is Map) {
    keys.addAll(json.keys.map((k) => k.toString()));
  } else if (json is List<int>) {
    keys.add('<裸字节 ${json.length}B，非 JSON>');
  } else if (json is List) {
    keys.add('<List(${json.length})>');
    for (final e in json.take(3)) {
      if (e is Map) keys.addAll(e.keys.map((k) => 'data[].$k'));
    }
  } else if (json is String) {
    keys.add('<String:${json.length} 字符，非 JSON>');
  } else if (json == null) {
    keys.add('<空响应>');
  } else {
    keys.add('<${json.runtimeType}>');
  }
  return '无法从响应中解析出${mediaKindLabel(kind)}产物'
      '（已试 b64_json / audio / data[].b64 / url 四路）。'
      '响应顶层字段：[${keys.join(', ')}]'
      '——若产物藏在别的字段，把字段名加进后端 defaults 的 <kind>.body 或告知即可扩解码白名单。';
}

String _stripDataUri(String s) {
  if (!s.startsWith('data:')) return s;
  final i = s.indexOf(',');
  return (i > 0 && i < 64) ? s.substring(i + 1) : s;
}

List<int>? _tryBase64(String s) {
  // 容忍：带换行/空白的 MIME base64、缺 `=` 填充、url-safe 字符集（- _）。
  final cleaned = s.replaceAll(RegExp(r'\s'), '');
  if (cleaned.length < 8) return null;
  final pad = cleaned.length % 4;
  final fixed = pad == 0 ? cleaned : cleaned + '=' * (4 - pad);
  for (final codec in <Base64Codec>[base64, base64Url]) {
    try {
      final bytes = codec.decode(fixed);
      if (bytes.isNotEmpty) return bytes;
    } catch (_) {
      // 换下一种字符集再试
    }
  }
  return null;
}

/// content-type → 扩展名（拿不到再走魔数嗅探）。
String? unslothExtFromContentType(String? contentType) {
  final c = contentType?.toLowerCase() ?? '';
  if (c.isEmpty) return null;
  bool has(String n) => c.contains(n);
  if (has('image/png')) return 'png';
  if (has('image/jpeg') || has('image/jpg')) return 'jpg';
  if (has('image/webp')) return 'webp';
  if (has('image/gif')) return 'gif';
  if (has('audio/mpeg') || has('audio/mp3')) return 'mp3';
  if (has('audio/wav') || has('audio/x-wav') || has('audio/wave')) return 'wav';
  if (has('audio/ogg') || has('opus')) return 'ogg';
  if (has('audio/flac')) return 'flac';
  if (has('audio/aac')) return 'aac';
  if (has('audio/mp4') || has('audio/m4a')) return 'm4a';
  if (has('video/webm') || has('video/x-matroska') || has('video/mkv')) return 'webm';
  if (has('video/mp4') || has('video/m4v')) return 'mp4';
  if (has('video/quicktime')) return 'mov';
  return null;
}

/// 魔数嗅探（content-type 缺失或是 application/octet-stream 时的兜底）。
///
/// 长度门槛**逐条判**（不再一刀切要求 12 字节）：11 字节的 `ID3` 头是合法的
/// mp3 片段，一刀切会把它误存成 .wav。
String? unslothSniffExt(List<int> b) {
  if (b.isEmpty) return null;
  int at(int i) => i < b.length ? b[i] & 0xff : -1;
  bool starts(List<int> sig, [int off = 0]) {
    if (b.length < off + sig.length) return false;
    for (var i = 0; i < sig.length; i++) {
      if (at(off + i) != sig[i]) return false;
    }
    return true;
  }

  if (starts(const [0x89, 0x50, 0x4e, 0x47])) return 'png';
  if (starts(const [0xff, 0xd8, 0xff])) return 'jpg';
  if (starts('GIF8'.codeUnits)) return 'gif';
  if (starts('RIFF'.codeUnits)) {
    return (b.length >= 12 && String.fromCharCodes(b.sublist(8, 12)) == 'WEBP')
        ? 'webp'
        : 'wav';
  }
  if (starts('ID3'.codeUnits)) return 'mp3';
  if (starts('OggS'.codeUnits)) return 'ogg';
  if (starts('fLaC'.codeUnits)) return 'flac';
  if (at(0) == 0x1a && at(1) == 0x45 && at(2) == 0xdf && at(3) == 0xa3) {
    return 'webm';
  }
  if (at(4) == 0x66 && at(5) == 0x74 && at(6) == 0x79 && at(7) == 0x70) {
    if (b.length < 12) return 'mp4';
    final brand = String.fromCharCodes(b.sublist(8, 12)).toLowerCase();
    return brand.contains('qt') ? 'mov' : 'mp4';
  }
  // 裸 MP3（无 ID3 头）：帧同步 0xFF Ex/Fx。
  if (at(0) == 0xff && (at(1) & 0xe0) == 0xe0) return 'mp3';
  return null;
}

/// 取件 URL 是否与后端同源（决定取件请求要不要带 Bearer）。
///
/// 两个方向都真出过事：相对路径 `/files/x.png` **不带**鉴权 → 自建网关 401，用户
/// 只看到「图生成了却取不回来」；第三方 CDN **带了**鉴权 → 把密钥发给别人家服务器。
/// 故按 scheme+host+port 判同源，只有同源才带密钥。
bool unslothSameOrigin(String url, String base) {
  try {
    final u = Uri.parse(url);
    if (!u.hasScheme) return true; // 后端自己发的相对路径
    final b = Uri.parse(base);
    return u.scheme == b.scheme && u.host == b.host && u.port == b.port;
  } catch (_) {
    return false;
  }
}

/// 最终扩展名：content-type > 魔数 > 介质默认（图 png / 乐 wav / 视 mp4）。
String unslothResolveExt({
  required MediaKind kind,
  List<int>? bytes,
  String? contentType,
}) {
  final byType = unslothExtFromContentType(contentType);
  if (byType != null) return byType;
  if (bytes != null && bytes.isNotEmpty) {
    final sniff = unslothSniffExt(bytes);
    if (sniff != null) return sniff;
  }
  switch (kind) {
    case MediaKind.image:
      return 'png';
    case MediaKind.music:
      return 'wav';
    case MediaKind.video:
      return 'mp4';
  }
}

// ---------------------------------------------------------------------------
// 能力探测结论（契约 MediaProbe 的 Unsloth 方言）
// ---------------------------------------------------------------------------

/// `/v1/models` 按 `task` 分桶出的能力矩阵。
///
/// 通用字段走契约 [MediaProbe]（面板跨后端统一消费），Unsloth 专有信息
/// （分桶明细 / task 词形 / 错误分型 / 探测时刻）留在本类——不把专有字段塞进契约。
class UnslothProbe extends MediaProbe {
  /// 完整分桶结果（含 `taskCounts` 与 `unclassified`，面板排障用）。
  final UnslothModelIndex index;

  /// 失败分型（成功时 null）——面板据此决定「重试 / 去配置」而不是只看文案。
  final MediaGenErrorKind? errorKind;

  final DateTime? probedAt;

  const UnslothProbe({
    required bool ok,
    String message = '',
    List<String> models = const [],
    List<MediaCapability> capabilities = const [],
    List<String> nodes = const [],
    String? deviceName,
    int vramBytes = 0,
    required this.index,
    this.errorKind,
    this.probedAt,
  }) : super(
          ok: ok,
          message: message,
          models: models,
          capabilities: capabilities,
          nodes: nodes,
          deviceName: deviceName,
          vramBytes: vramBytes,
        );

  factory UnslothProbe.failed(String message, MediaGenErrorKind kind) =>
      UnslothProbe(
        ok: false,
        message: message,
        index: const UnslothModelIndex.empty(),
        errorKind: kind,
        probedAt: DateTime.now(),
      );

  int get modelCount => index.all.length;

  List<String> modelsFor(MediaKind k) => index.idsFor(k);

  String? firstModelFor(MediaKind k) => index.firstFor(k);

  Map<String, int> get taskCounts => index.taskCounts;

  List<String> get unclassified => index.unclassified;

  /// 一句话摘要（面板「上次探测」行）。
  String get summary => ok ? unslothModelSummary(index) : message;
}

/// 能力矩阵的一句话摘要（[UnslothProbe.summary] 与 probe() 内部共用一份实现）。
String unslothModelSummary(UnslothModelIndex index) {
  if (index.all.isEmpty) return '可达，但 /v1/models 未列出任何模型 id';
  final parts = <String>[
    for (final k in MediaKind.values)
      if (index.idsFor(k).isNotEmpty) '${mediaKindLabel(k)} ${index.idsFor(k).length}',
  ];
  final tail = parts.isEmpty
      ? '${index.all.length} 个模型（未标 task）'
      : parts.join(' · ');
  final tasks = (index.taskCounts.keys.toList())..sort();
  return '可达：$tail${tasks.isEmpty ? '' : '（task: ${tasks.join('/')}）'}';
}

// ---------------------------------------------------------------------------
// 服务本体
// ---------------------------------------------------------------------------

class UnslothGenService {
  /// [dio] 注入即**接管 TLS**（单测 / 共享客户端场景）：此时自签放行由调用方负责，
  /// 本服务不再改适配器，[certPolicy] 为 null。
  ///
  /// [acceptInsecureCertificates]=true（默认）时仅对 `*.ts.net` / 私有地址放行自签
  /// 证书（`badCertificateCallback`，只对 https 生效），公网 https 域名仍严格校验。
  /// 这一条不加，手机连不上 `tailscale serve` 的 HTTPS 服务端。
  UnslothGenService({Dio? dio, bool acceptInsecureCertificates = true})
      : _dio = dio ?? _buildDio(acceptInsecureCertificates),
        certPolicy = dio != null
            ? null
            : _policyOf(acceptInsecureCertificates);

  static final UnslothGenService instance = UnslothGenService();

  final Dio _dio;

  /// 实际装到 HttpClient 上的放行判据（host → 是否接受其自签证书）；注入 dio 时
  /// 为 null（TLS 归调用方）。单测据此断言放行范围，无需真握手。
  final bool Function(String host)? certPolicy;

  /// 测试注入口：覆盖**文档目录**（单测不走 path_provider 插件）；
  /// `<kind>/YYYYMMDD` 子目录结构照常生效（顺带覆盖落盘布局）。
  static Future<Directory> Function()? docsDirOverride;

  /// 测试注入口：覆盖轮询退避的等待（单测把 1.5s 退避压成零等待）。
  /// 默认 `Future.delayed`，用静态方法 tear-off 而非闭包包装。
  static Future<void> Function(Duration delay)? delayOverride;

  static Future<void> _realSleep(Duration d) => Future<void>.delayed(d);

  static Dio _buildDio(bool acceptInsecure) {
    final d = Dio(BaseOptions(
      connectTimeout: const Duration(seconds: 10),
      // 有意不设 receiveTimeout（image_gen_service / openai_service 同款口径）：
      // 出图出片本身就是分钟级长请求，预算在请求级 Future.timeout 分档控制。
    ));
    d.httpClientAdapter = IOHttpClientAdapter(
      createHttpClient: () => HttpClient()
        ..badCertificateCallback =
            (X509Certificate cert, String host, int port) =>
                unslothShouldAcceptCert('https', host,
                    acceptInsecure: acceptInsecure),
    );
    return d;
  }

  static bool Function(String host) _policyOf(bool acceptInsecure) =>
      (String host) =>
          unslothShouldAcceptCert('https', host, acceptInsecure: acceptInsecure);

  // ---- 单飞队列（Future 链；服务端单卡串行）----
  Future<void> _queueTail = Future<void>.value();
  CancelToken? _activeToken;

  /// 在飞任务（视频/音乐任务型）的 task id 与落点，取消时尽力通知服务端。
  String? _activeTaskId;
  String? _activeTaskBase;
  String? _activeTaskEndpoint;

  /// 当前是否有请求在飞。
  bool get hasActive => _activeToken != null;

  /// 取消当前在飞请求（排队中的不取消——队列深度通常为 0/1）。
  /// 任务已建（拿到 task id）时额外尽力 `DELETE` / `POST …/cancel`，**失败静默**。
  void cancelActive() {
    final token = _activeToken;
    final id = _activeTaskId;
    final base = _activeTaskBase;
    final endpoint = _activeTaskEndpoint;
    token?.cancel('用户取消');
    if (id != null && base != null) {
      unawaited(_bestEffortCancelTask(base, id, endpoint));
    }
  }

  /// 队列化执行一次生成（签名与编排层 `media_dispatcher.dart` 对齐）。
  Future<MediaGenResult> generate({
    required MediaBackend backend,
    required MediaWorkflow workflow,
    required MediaKind kind,
    required MediaGenArgs args,
  }) {
    return _enqueue(
      () => _generate(
        backend: backend,
        workflow: workflow,
        kind: kind,
        args: args,
      ),
    );
  }

  Future<T> _enqueue<T>(Future<T> Function() job) {
    final run = _queueTail.then((_) => job());
    // 链继续挂接：本任务失败（含取消）不断链——后续任务照常执行。
    _queueTail = run.then<void>((_) {}, onError: (_) {});
    return run;
  }

  // ------------------------------- 主流程 ---------------------------------

  Future<MediaGenResult> _generate({
    required MediaBackend backend,
    required MediaWorkflow workflow,
    required MediaKind kind,
    required MediaGenArgs args,
  }) async {
    if (!backend.isConfigured) {
      throw MediaGenException(
        MediaGenErrorKind.notConfigured,
        backend.enabled
            ? '未配置服务地址（媒体后端面板 → ${backend.name} → 服务地址）'
            : '后端未启用（媒体后端面板 → ${backend.name}）',
      );
    }
    final promptTrimmed = args.prompt.trim();
    final lyricsTrimmed = (args.lyrics ?? '').trim();
    if (promptTrimmed.isEmpty && lyricsTrimmed.isEmpty) {
      throw MediaGenException(MediaGenErrorKind.notConfigured, '提示词为空');
    }

    final base = backend.effectiveBaseUrl;
    final presets = workflow.presets;
    final defaults = backend.defaults;
    // 模型给的语义参数（契约的 toValues 已剔 null）。
    final modelArgs = args.toValues();
    int? i(String key) => unslothLookupInt(
          key: key,
          modelArgs: modelArgs,
          presets: presets,
          defaults: defaults,
          kind: kind,
        );
    double? d(String key) => unslothLookupDouble(
          key: key,
          modelArgs: modelArgs,
          presets: presets,
          defaults: defaults,
          kind: kind,
        );
    String? s(String key) => unslothLookupString(
          key: key,
          modelArgs: modelArgs,
          presets: presets,
          defaults: defaults,
          kind: kind,
        );

    // 模型名：MediaGenArgs 里没有 model 字段（模型不该瞎猜服务端 id），故
    // workflow.presets['model'] → backend.defaults['<kind>.model']（含 `musicModel`
    // 驼峰变体）。**workflow.name 绝不参与**——它是给人看的显示名，塞进请求体
    // 只会换来一个 400。都没有则报「去面板配默认模型」。
    final model = (s('model') ?? '').trim();
    if (model.isEmpty) {
      // generic 后端常常只是「submit → poll → fetch」的一层壳，压根没有模型名这个
      // 概念，所以给它一个**显式**逃生舱：后端 defaults 里写 `allowEmptyModel: true`
      // 就允许不带 model 提交。unsloth 本体仍强制要求——模型名是它的必填参数。
      final allowsEmpty = backend.kind == MediaBackendKind.generic &&
          (unslothLookup(
                key: 'allowEmptyModel',
                modelArgs: modelArgs,
                presets: presets,
                defaults: defaults,
                kind: kind,
              ) ==
              true);
      if (!allowsEmpty) {
        final hint = backend.kind == MediaBackendKind.generic
            ? '；若该后端本就不需要模型名，在其 defaults 里加 "allowEmptyModel": true'
            : '';
        throw MediaGenException(
          MediaGenErrorKind.notConfigured,
          '该后端未配置${mediaKindLabel(kind)}默认模型名'
          '（媒体后端面板 → ${backend.name} → 默认模型）$hint',
        );
      }
    }

    final actualSeed = i('seed') ?? Random().nextInt(1 << 31);
    final negativeText = s('negative');
    final size = _resolveSize(i, s);
    final token = CancelToken();
    _activeToken = token;
    _activeTaskId = null;
    _activeTaskBase = null;
    _activeTaskEndpoint = null;
    final sw = Stopwatch()..start();
    try {
      switch (kind) {
        case MediaKind.image:
          return await _generateImage(
            backend: backend,
            workflow: workflow,
            base: base,
            model: model,
            prompt: promptTrimmed,
            negative: negativeText,
            size: size,
            seed: actualSeed,
            steps: i('steps'),
            cfg: d('cfg') ?? d('guidance_scale'),
            count: (i('count') ?? i('n') ?? 1).clamp(1, kUnslothMaxImages),
            rawWidth: args.width,
            rawHeight: args.height,
            inputImagePaths: args.inputImagePaths,
            presets: presets,
            defaults: defaults,
            token: token,
            sw: sw,
          );
        case MediaKind.music:
        case MediaKind.video:
          return await _generateTaskMedia(
            backend: backend,
            workflow: workflow,
            kind: kind,
            base: base,
            model: model,
            prompt: promptTrimmed,
            negative: negativeText,
            lyrics: lyricsTrimmed.isEmpty ? null : lyricsTrimmed,
            size: size,
            seed: actualSeed,
            steps: i('steps'),
            cfg: d('cfg') ?? d('guidance_scale'),
            durationSec: d('duration'),
            fps: kind == MediaKind.video ? (i('fps') ?? i('frame_rate')) : null,
            rawWidth: args.width,
            rawHeight: args.height,
            presets: presets,
            defaults: defaults,
            token: token,
            sw: sw,
            onProgress: args.onProgress,
          );
      }
    } finally {
      _activeToken = null;
      _activeTaskId = null;
      _activeTaskBase = null;
      _activeTaskEndpoint = null;
    }
  }

  /// 尺寸：模型给 width/height（就近收敛）> presets/defaults 的 size 字符串 >
  /// 默认档。任何档位外取值都收进 [kUnslothSizes]（理由见 [unslothSnapSize]）。
  String _resolveSize(int? Function(String) i, String? Function(String) s) {
    final w = i('width');
    final h = i('height');
    if (w != null || h != null) return unslothSnapSize(w, h);
    return unslothParseSize(s('size') ?? s('resolution')) ?? kUnslothDefaultSize;
  }

  // ------------------------------- 图像 -----------------------------------

  Future<MediaGenResult> _generateImage({
    required MediaBackend backend,
    required MediaWorkflow workflow,
    required String base,
    required String model,
    required String prompt,
    required String size,
    required int seed,
    required int count,
    required List<String> inputImagePaths,
    required Map<String, dynamic> presets,
    required Map<String, dynamic> defaults,
    required CancelToken token,
    required Stopwatch sw,
    String? negative,
    int? steps,
    double? cfg,
    int? rawWidth,
    int? rawHeight,
  }) async {
    // **改了再发**：绑了 image 槽的工作流就是"编辑这张图"，没有入参图时绝不能
    // 照发纯文生图 —— 那正是 ComfyUI 侧早就堵掉的坑（用户说"把她改成笑"，回来
    // 一张和原图无关的新图，且没有任何提示）。两侧口径必须对称：一侧抛错，
    // 另一侧也不能装没事（2026-12-02 对齐）。
    final wantsImage =
        workflow.argBindings.containsKey('image') ||
            workflow.argBindings.containsKey('images');
    if (wantsImage && inputImagePaths.isEmpty) {
      throw MediaGenException(
        MediaGenErrorKind.workflow,
        '工作流「${workflow.name}」需要入参图（绑了 image 槽），但这次没有图。'
        '下一步：在输入框附上要改的那张图再说一遍；'
        '若是想纯文生图，就换不带"图生图/编辑"的默认出图工作流。',
      );
    }

    final endpoint = _endpointFor(MediaKind.image, presets, defaults);
    final url = _abs(base, endpoint, kUnslothImagesEndpoint);
    final budget = backend.jobTimeouts.containsKey(MediaKind.image)
        ? backend.jobTimeoutFor(MediaKind.image)
        : unslothTimeoutForSize(size);

    final body = <String, dynamic>{
      // generic 后端开了 allowEmptyModel 时 model 为空：字段直接不发，
      // 比发一个空串好（空串常被服务端当合法模型名去查表，报 404 更迷惑）。
      if (model.isNotEmpty) 'model': model,
      'prompt': prompt,
      'n': count,
      'size': size,
      'seed': seed,
      'response_format': 'b64_json',
      if (negative != null && negative.isNotEmpty) 'negative_prompt': negative,
      if (steps != null) 'steps': steps,
      if (cfg != null) 'guidance_scale': cfg,
      ..._inputImages(inputImagePaths),
      ..._extraBody(MediaKind.image, presets, defaults),
    };

    final Response<dynamic> resp;
    try {
      resp = await _dio
          .post<dynamic>(
            url,
            data: body,
            cancelToken: token,
            options: _options(backend, send: const Duration(seconds: 30)),
          )
          .timeout(budget);
    } on TimeoutException {
      token.cancel('超时');
      throw MediaGenException(
        MediaGenErrorKind.timeout,
        '出图超时（$size 预算 ${budget.inSeconds}s，可换小尺寸，'
        '或在后端把 image 任务超时调大）',
      );
    } on DioException catch (e) {
      throw _fromDio(e, stage: '出图请求');
    }
    final json = _asJson(resp.data);
    final artifacts = unslothExtractArtifacts(json);
    var usable = artifacts.where((a) => a.hasBytes).toList();
    if (usable.isEmpty) {
      usable = await _downloadAll(artifacts, base, token, MediaKind.image, backend);
    }
    if (usable.isEmpty) {
      throw MediaGenException(
          MediaGenErrorKind.decode, unslothDecodeFailureNote(json, MediaKind.image));
    }
    final dir = await _dayDir(MediaKind.image);
    final ts = DateTime.now().millisecondsSinceEpoch;
    final paths = <String>[];
    final via = <String>[];
    for (var i = 0; i < usable.length; i++) {
      final a = usable[i];
      final bytes = a.bytes!;
      final ext = unslothResolveExt(
          kind: MediaKind.image, bytes: bytes, contentType: a.contentType);
      // 命名口径（任务书）：img-<ts>-<seed>_<i>.png —— 序号前是**下划线**。
      final file = File(p.join(dir.path, 'img-$ts-${seed}_${i + 1}.$ext'));
      await file.writeAsBytes(bytes, flush: true);
      paths.add(file.path);
      via.add(a.via);
    }
    sw.stop();
    return MediaGenResult(
      paths: paths,
      kind: MediaKind.image,
      backendId: backend.id,
      workflowId: workflow.id,
      seed: seed,
      size: size,
      model: model.isEmpty ? null : model,
      ms: sw.elapsedMilliseconds,
      meta: {
        'endpoint': url,
        'responseKeys': _topKeys(json),
        'via': via,
        if (steps != null) 'steps': steps,
        if (cfg != null) 'cfg': cfg,
        if (rawWidth != null) 'requestWidth': rawWidth,
        if (rawHeight != null) 'requestHeight': rawHeight,
        if (inputImagePaths.isNotEmpty) 'inputImages': inputImagePaths,
      },
    );
  }

  // --------------------------- 音乐 / 视频（任务型）--------------------------

  Future<MediaGenResult> _generateTaskMedia({
    required MediaBackend backend,
    required MediaWorkflow workflow,
    required MediaKind kind,
    required String base,
    required String model,
    required String prompt,
    required String size,
    required int seed,
    required Map<String, dynamic> presets,
    required Map<String, dynamic> defaults,
    required CancelToken token,
    required Stopwatch sw,
    String? negative,
    String? lyrics,
    int? steps,
    double? cfg,
    double? durationSec,
    int? fps,
    int? rawWidth,
    int? rawHeight,
    void Function(double value, double max)? onProgress,
  }) async {
    final endpoint = _endpointFor(kind, presets, defaults);
    final fallback =
        kind == MediaKind.video ? kUnslothVideosEndpoint : kUnslothMusicEndpoint;
    final url = _abs(base, endpoint, fallback);
    final budget = backend.jobTimeoutFor(kind);

    final body = <String, dynamic>{
      // generic 后端开了 allowEmptyModel 时 model 为空：字段直接不发，
      // 比发一个空串好（空串常被服务端当合法模型名去查表，报 404 更迷惑）。
      if (model.isNotEmpty) 'model': model,
      'prompt': prompt,
      'seed': seed,
      if (negative != null && negative.isNotEmpty) 'negative_prompt': negative,
      if (lyrics != null && lyrics.isNotEmpty) 'lyrics': lyrics,
      if (kind == MediaKind.video) ...{
        'size': size,
        if (fps != null) 'fps': fps,
        if (durationSec != null) ...{
          // OpenAI Videos 用 `seconds`（字符串），自建网关常见 `duration`（数值）：
          // 两种词形都发，服务端各取所需，多发字段被忽略无副作用。
          'seconds': _numText(durationSec),
          'duration': durationSec,
        },
      },
      if (kind == MediaKind.music && durationSec != null) ...{
        'duration': durationSec,
        'seconds': _numText(durationSec),
      },
      if (steps != null) 'steps': steps,
      if (cfg != null) 'guidance_scale': cfg,
      ..._workflowFields(kind, presets, defaults),
      ..._extraBody(kind, presets, defaults),
    };

    // 视频/音乐的 POST：视频按 JSON 收（OpenAI Videos 建任务**定义**就是 JSON），
    // 音乐按 bytes 收（`/v1/audio/run` 常同步回裸音频字节，非 JSON）。两条路都经
    // [_asJson] 归一：JSON 文本/裸 base64/裸字节都能兜住。
    // 注意：这里必须取 `.data` —— 把整个 Response 交给解码器会让所有任务型路径
    // 认不出 task id，报出「响应顶层字段：[<Response<dynamic>>]」（已踩过）。
    dynamic submit;
    String? submitType;
    final submitBudget =
        kind == MediaKind.music ? budget : _submitBudget(backend);
    try {
      final resp = await _dio
          .post<dynamic>(
            url,
            data: body,
            cancelToken: token,
            options: _options(
              backend,
              send: const Duration(seconds: 30),
              rawBytes: kind == MediaKind.music,
            ),
          )
          .timeout(submitBudget);
      submit = _asJson(resp.data);
      submitType = resp.headers.value(Headers.contentTypeHeader);
    } on TimeoutException {
      token.cancel('超时');
      throw MediaGenException(
        MediaGenErrorKind.timeout,
        '${mediaKindLabel(kind)}提交超时（预算 ${submitBudget.inSeconds}s，'
        '服务可能没启动或排队已满；可在后端调大提交/任务超时）',
      );
    } on DioException catch (e) {
      throw _fromDio(e, stage: '${mediaKindLabel(kind)}提交');
    }

    var work = submit;
    var artifacts = _artifactsOf(submit, contentType: submitType);
    var polls = 0;
    String? state;
    String? taskId;

    if (artifacts.isEmpty) {
      taskId = _readTaskId(submit);
      if (taskId != null) {
        _activeTaskId = taskId;
        _activeTaskBase = base;
        _activeTaskEndpoint = endpoint;
      }
      final st = unslothTaskStateOf(_readStatus(submit));
      final looksAsync = taskId != null ||
          st == UnslothTaskState.queued ||
          st == UnslothTaskState.running ||
          st == UnslothTaskState.unknown;
      if (!looksAsync) {
        throw MediaGenException(
          MediaGenErrorKind.decode,
          unslothDecodeFailureNote(submit, kind),
        );
      }
      final polled = await _pollTask(
        base: base,
        url: _pollUrl(base, endpoint, fallback, taskId),
        kind: kind,
        backend: backend,
        budget: budget,
        token: token,
        onProgress: onProgress,
      );
      polls = (polled['polls'] as int?) ?? 0;
      state = (polled['status'] as String?) ?? _readStatus(polled['json'])?.toString();
      work = polled['json'];
      artifacts = _artifactsOf(work);
    } else {
      state = _readStatus(submit)?.toString();
      taskId = _readTaskId(submit);
    }

    if (artifacts.isEmpty) {
      throw MediaGenException(
        MediaGenErrorKind.decode,
        unslothDecodeFailureNote(work, kind),
      );
    }
    // b64 优先；只剩 url 才去下载。
    var usable = artifacts.where((a) => a.hasBytes).toList();
    if (usable.isEmpty) {
      usable = await _downloadAll(artifacts, base, token, kind, backend);
      if (usable.isEmpty) {
        throw MediaGenException(
          MediaGenErrorKind.decode,
          unslothDecodeFailureNote(work, kind),
        );
      }
    }

    final bytes = usable.first.bytes!;
    final ext = unslothResolveExt(
      kind: kind,
      bytes: bytes,
      contentType: usable.first.contentType,
    );
    final ts = DateTime.now().millisecondsSinceEpoch;
    final dir = await _dayDir(kind);
    final stem = kind == MediaKind.music ? 'mus' : 'vid';
    final file = File(p.join(dir.path, '$stem-$ts-${seed}.$ext'));
    await file.writeAsBytes(bytes, flush: true);

    sw.stop();
    return MediaGenResult(
      paths: [file.path],
      kind: kind,
      backendId: backend.id,
      workflowId: workflow.id,
      seed: seed,
      size: kind == MediaKind.video ? size : null,
      durationSec: durationSec,
      fps: fps,
      model: model.isEmpty ? null : model,
      promptId: taskId,
      ms: sw.elapsedMilliseconds,
      meta: {
        'endpoint': url,
        'responseKeys': _topKeys(work),
        'via': usable.first.via,
        if (state != null) 'status': state,
        if (taskId != null) 'taskId': taskId,
        'polls': polls,
        'bytes': bytes.length,
        if (steps != null) 'steps': steps,
        if (cfg != null) 'cfg': cfg,
        if (rawWidth != null) 'requestWidth': rawWidth,
        if (rawHeight != null) 'requestHeight': rawHeight,
      },
    );
  }

  /// 轮询：1.5s 起、指数退避封顶 5s、总预算 `backend.jobTimeoutFor(kind)`。
  /// `failed` 折成人话；未知状态按 in_progress 继续，但连续超过
  /// [kUnslothMaxUnknownStatus] 次报 decode。返回 `{json, status, polls}`。
  Future<Map<String, dynamic>> _pollTask({
    required String base,
    required String url,
    required MediaKind kind,
    required MediaBackend backend,
    required Duration budget,
    required CancelToken token,
    void Function(double value, double max)? onProgress,
  }) async {
    final sw = Stopwatch()..start();
    var delay = kUnslothPollBase;
    var unknownStreak = 0;
    var polls = 0;
    var sawRealProgress = false;
    while (true) {
      if (token.isCancelled) {
        throw MediaGenException(MediaGenErrorKind.cancelled, '已取消');
      }
      dynamic json;
      try {
        final resp = await _dio
            .get<dynamic>(
              url,
              cancelToken: token,
              options: _options(backend, receive: kUnslothPollHopTimeout),
            )
            .timeout(kUnslothPollHopTimeout);
        json = _asJson(resp.data);
      } on TimeoutException {
        // 单跳卡死 ≠ 整任务超时：吞掉继续下一跳，总预算兜底。
        json = null;
      } on DioException catch (e) {
        if (CancelToken.isCancel(e)) {
          throw MediaGenException(MediaGenErrorKind.cancelled, '已取消');
        }
        throw _fromDio(e, stage: '${mediaKindLabel(kind)}状态查询');
      }
      polls++;
      final statusRaw = _readStatus(json);
      final state = unslothTaskStateOf(statusRaw);
      switch (state) {
        case UnslothTaskState.completed:
          if (sawRealProgress) _report(onProgress, 100);
          return {
            'json': json,
            'status': statusRaw?.toString(),
            'polls': polls,
          };
        case UnslothTaskState.failed:
          throw MediaGenException(
            MediaGenErrorKind.server,
            '${mediaKindLabel(kind)}任务失败：${_humanizeError(json, kind)}',
          );
        case UnslothTaskState.queued:
        case UnslothTaskState.running:
          unknownStreak = 0;
          break;
        case UnslothTaskState.unknown:
          unknownStreak++;
          if (unknownStreak > kUnslothMaxUnknownStatus) {
            throw MediaGenException(
              MediaGenErrorKind.decode,
              '任务状态词形无法识别（连续 $unknownStreak 次「${statusRaw ?? '空'}」），'
              '已按 in_progress 兜底仍无产物。'
              '${unslothDecodeFailureNote(json, kind)}',
            );
          }
          break;
      }
      // 契约纪律：**只有服务端给了真进度才回调**，否则卡片会退化成秒表。
      final real = _serverProgress(json);
      if (real != null) {
        sawRealProgress = true;
        _report(onProgress, real);
      }
      if (sw.elapsedMilliseconds + delay.inMilliseconds > budget.inMilliseconds) {
        throw MediaGenException(
          MediaGenErrorKind.timeout,
          '${mediaKindLabel(kind)}超时（预算 ${budget.inSeconds}s，已轮询 $polls 次；'
          '可在后端把 ${mediaKindName(kind)} 任务超时调大）',
        );
      }
      await (delayOverride ?? _realSleep)(delay);
      final next = (delay.inMilliseconds * 2)
          .clamp(kUnslothPollBase.inMilliseconds, kUnslothPollMax.inMilliseconds);
      delay = Duration(milliseconds: next);
    }
  }

  void _report(void Function(double, double)? cb, double value) {
    if (cb == null) return;
    try {
      cb(value.clamp(0, 100).toDouble(), 100);
    } catch (_) {
      // 进度回调是装饰性的，绝不允许它掀翻生成任务。
    }
  }

  /// 服务端真进度（0~1 或 0~100 都归一到 0~100）；没有就返回 null（不猜）。
  double? _serverProgress(dynamic json) {
    if (json is! Map) return null;
    for (final k in ['progress', 'percent', 'percent_complete', 'progress_pct']) {
      final v = json[k];
      final d = v is num ? v.toDouble() : (v is String ? double.tryParse(v.trim()) : null);
      if (d == null) continue;
      return (d <= 1 ? d * 100 : d).clamp(0, 99).toDouble();
    }
    return null;
  }

  // ----------------------------- 请求与解码工具 ------------------------------

  Options _options(
    MediaBackend backend, {
    Duration? send,
    Duration? receive,
    bool rawBytes = false,
  }) {
    return Options(
      headers: {
        if (backend.apiKey.trim().isNotEmpty)
          'Authorization': 'Bearer ${backend.apiKey.trim()}',
      },
      responseType: rawBytes ? ResponseType.bytes : ResponseType.json,
      sendTimeout: send,
      // receiveTimeout 只在「应当秒回」的请求上给（轮询、下载）；长请求靠请求级
      // Future.timeout 分档，与 image_gen_service 口径一致。
      receiveTimeout: receive,
    );
  }

  Duration _submitBudget(MediaBackend backend) =>
      backend.submitTimeout < kUnslothSubmitFloor ? kUnslothSubmitFloor : backend.submitTimeout;

  /// dio 的 `data` 归一成可解码对象：content-type 不是 json 时 dio 直接回 String
  /// 或 bytes（见 SyncTransformer），这里补一次本地解析，免得"形态没兜住"。
  dynamic _asJson(dynamic data) {
    // 防御：忘了取 `.data` 会把整个 Response 当响应，解码全灭且报错文案指向
    // 「<Response<dynamic>>」这种看不出根因的字段名——这里直接剥开（回归过）。
    if (data is Response) return _asJson(data.data);
    if (data is String) {
      final t = data.trim();
      if (t.isEmpty) return null;
      if (t.startsWith('{') || t.startsWith('[')) {
        try {
          return jsonDecode(t);
        } catch (_) {
          return data; // 交给解码器当裸 base64 试。
        }
      }
      return data;
    }
    if (data is Uint8List || data is List<int>) {
      return _bytesToJson(data as List<int>);
    }
    return data;
  }

  /// 裸字节 → JSON（内容是 JSON 就解，否则原样返回字节让解码器按音频兜）。
  dynamic _bytesToJson(List<int> bytes) {
    if (bytes.isEmpty) return null;
    var i = 0;
    while (i < bytes.length &&
        (bytes[i] == 0x20 || bytes[i] == 0x09 || bytes[i] == 0x0a || bytes[i] == 0x0d)) {
      i++;
    }
    if (i >= bytes.length) return null;
    final c = bytes[i] & 0xff;
    if (c == 0x7b || c == 0x5b) {
      try {
        return jsonDecode(utf8.decode(bytes.sublist(i), allowMalformed: true));
      } catch (_) {
        return bytes;
      }
    }
    return bytes;
  }

  /// 取产物候选（裸字节响应直接算一条已解码产物）。
  List<UnslothArtifact> _artifactsOf(dynamic decoded, {String? contentType}) {
    if (decoded is List<int>) {
      if (decoded.isEmpty) return const [];
      // 裸字节响应的扩展名只能靠 content-type / 魔数：把响应头的 content-type 带下去，
      // 否则 `/v1/audio/run` 直回 mp3 会被存成 .wav（名字骗人，播放器只是碰巧认）。
      return [
        UnslothArtifact(
          via: '<body:原始字节>',
          bytes: decoded,
          contentType: _usableType(contentType),
        ),
      ];
    }
    return unslothExtractArtifacts(decoded);
  }

  /// `application/json` 之类的包壳类型对**裸字节**产物毫无意义，返回 null 让魔数说话。
  static String? _usableType(String? type) {
    final t = type?.toLowerCase() ?? '';
    if (t.isEmpty || t.contains('json') || t.contains('text/')) return null;
    return type;
  }

  Map<String, dynamic> _topKeys(dynamic json) {
    if (json is Map) {
      return {for (final k in json.keys) k.toString(): json[k]?.runtimeType.toString()};
    }
    if (json is List<int>) return {'<bytes>': json.length};
    if (json is List) return {'<List>': json.length};
    if (json is String) return {'<string>': json.length};
    return const {};
  }

  Object? _readStatus(dynamic json) {
    if (json is! Map) return null;
    Object? pick(Map m) {
      for (final k in kUnslothStatusKeys) {
        if (m[k] != null) return m[k];
      }
      return null;
    }

    final top = pick(json);
    if (top != null) return top;
    for (final wrapper in ['data', 'task', 'job', 'result']) {
      final v = json[wrapper];
      if (v is Map) {
        final inner = pick(v);
        if (inner != null) return inner;
      }
    }
    return null;
  }

  String? _readTaskId(dynamic json) {
    if (json is! Map) return null;
    for (final k in kUnslothTaskIdKeys) {
      final v = json[k];
      if (v is String && v.trim().isNotEmpty) return v.trim();
      if (v is num) return '$v';
    }
    for (final wrapper in ['data', 'task', 'job', 'result']) {
      final v = json[wrapper];
      if (v is Map) {
        final id = _readTaskId(v);
        if (id != null) return id;
      }
      if (v is String && v.trim().isNotEmpty && _looksId(v)) return v.trim();
    }
    return null;
  }

  bool _looksId(String s) {
    final t = s.trim();
    return t.length >= 4 &&
        t.length <= 128 &&
        !t.startsWith('http') &&
        !t.startsWith('data:') &&
        RegExp(r'^[\w\-:.]+$').hasMatch(t);
  }

  String _pollUrl(String base, String endpoint, String fallback, String? taskId) {
    final head = _abs(base, endpoint, fallback);
    return taskId == null ? head : '$head/$taskId';
  }

  /// 端点可配置：`<Kind>Endpoint` / `<kind>.endpoint` / `endpoint`（presets 先于
  /// defaults，与参数优先级同构）。相对路径补前导 `/`，绝对 URL 原样放行。
  String _endpointFor(
      MediaKind kind, Map<String, dynamic> presets, Map<String, dynamic> defaults) {
    final kn = mediaKindName(kind);
    final lowerCamel = '${kn}Endpoint';
    final upperCamel = '${kn[0].toUpperCase()}${kn.substring(1)}Endpoint';
    final keys = [
      lowerCamel, // 任务书/面板口径：musicEndpoint
      upperCamel,
      '$kn.endpoint',
      '${kn}_endpoint',
      'endpoint',
    ];
    for (final src in [presets, defaults]) {
      for (final k in keys) {
        final v = src[k];
        if (v is String && v.trim().isNotEmpty) return v.trim();
      }
    }
    switch (kind) {
      case MediaKind.image:
        return kUnslothImagesEndpoint;
      case MediaKind.music:
        return kUnslothMusicEndpoint;
      case MediaKind.video:
        return kUnslothVideosEndpoint;
    }
  }

  /// workflow 字段：音乐默认 `workflow=music`（[kUnslothMusicWorkflowField]），
  /// 字段名/取值都可配（`musicWorkflowField` / `musicWorkflowValue`，视频同理）。
  Map<String, dynamic> _workflowFields(
      MediaKind kind, Map<String, dynamic> presets, Map<String, dynamic> defaults) {
    final kn = mediaKindName(kind);
    final lowerCamel = kn; // musicWorkflowField（任务书口径）
    final upperCamel = '${kn[0].toUpperCase()}${kn.substring(1)}';
    String? pick(String suffix) {
      for (final src in [presets, defaults]) {
        for (final k in [
          '$lowerCamel$suffix',
          '$upperCamel$suffix',
          '$kn.$suffix',
          '${kn}_$suffix',
          suffix,
        ]) {
          final v = src[k];
          if (v is String && v.trim().isNotEmpty) return v.trim();
          if (v != null && v is! String) return '$v';
        }
      }
      return null;
    }

    final field = pick('WorkflowField') ??
        (kind == MediaKind.music ? kUnslothMusicWorkflowField : null);
    final value = pick('WorkflowValue') ??
        (kind == MediaKind.music ? kUnslothMusicWorkflowValue : null);
    if (field == null || field.isEmpty || value == null || value.isEmpty) {
      return const {};
    }
    return {field: value};
  }

  /// 逃生舱：`defaults['<kind>.body']` / `presets['<kind>.body']`（或裸 `body`）
  /// 里的 Map 原样并进请求体 —— 网关字段名对不上时改设置即可接进来（generic 后端
  /// 全靠它）。
  Map<String, dynamic> _extraBody(
      MediaKind kind, Map<String, dynamic> presets, Map<String, dynamic> defaults) {
    final kn = mediaKindName(kind);
    final out = <String, dynamic>{};
    for (final src in [presets, defaults]) {
      for (final k in ['$kn.body', '${kn}Body', 'body']) {
        final v = src[k];
        if (v is Map) out.addAll(Map<String, dynamic>.from(v));
      }
    }
    return out;
  }

  /// 图生图输入：本地文件转 base64（字段名 `image`；网关不认时由 [_extraBody] 覆盖）。
  Map<String, dynamic> _inputImages(List<String> paths) {
    if (paths.isEmpty) return const {};
    final list = <String>[];
    for (final path in paths) {
      final f = File(path);
      if (!f.existsSync()) {
        throw MediaGenException(
            MediaGenErrorKind.workflow, '输入图片不存在：$path（检查附件是否已落盘）');
      }
      final b = f.readAsBytesSync();
      if (b.isEmpty) {
        throw MediaGenException(MediaGenErrorKind.workflow, '输入图片为空文件：$path');
      }
      list.add(base64Encode(b));
    }
    return {'image': list.length == 1 ? list.first : list};
  }

  /// 拼绝对 URL：endpoint 已是 http(s) 直用；相对路径补前导 `/` 再拼 base。
  String _abs(String base, String endpoint, String fallback) {
    final e = endpoint.trim().isEmpty ? fallback : endpoint.trim();
    if (e.startsWith('http://') || e.startsWith('https://')) return e;
    return '$base${e.startsWith('/') ? e : '/$e'}';
  }

  String _numText(double v) =>
      v == v.roundToDouble() ? v.toStringAsFixed(0) : '$v';

  /// 把 `data[].url` / 顶层 `url` 的产物下载回来（相对路径按 base 解析）。
  Future<List<UnslothArtifact>> _downloadAll(
    List<UnslothArtifact> artifacts,
    String base,
    CancelToken token,
    MediaKind kind,
    MediaBackend backend,
  ) async {
    final out = <UnslothArtifact>[];
    final key = backend.apiKey.trim();
    for (final a in artifacts.where((x) => x.hasUrl)) {
      final u = a.url!;
      final url = _isAbsolute(u) ? u : '$base${u.startsWith('/') ? '' : '/'}$u';
      try {
        final resp = await _dio
            .get<List<int>>(
              url,
              cancelToken: token,
              options: Options(
                responseType: ResponseType.bytes,
                receiveTimeout: kUnslothDownloadTimeout,
                sendTimeout: const Duration(seconds: 30),
                // 同源才带密钥：网关常把产物挂在自家 /files/ 下并要求鉴权（不带就
                // 401「图生成了却取不回来」），而第三方 CDN 绝不能拿到密钥。
                headers: {
                  if (key.isNotEmpty && unslothSameOrigin(url, base))
                    'Authorization': 'Bearer $key',
                },
              ),
            )
            .timeout(kUnslothDownloadTimeout);
        final bytes = resp.data;
        if (bytes == null || bytes.isEmpty) continue;
        out.add(UnslothArtifact(
          via: '${a.via}(下载)',
          bytes: bytes,
          contentType: resp.headers.value(Headers.contentTypeHeader),
        ));
      } on TimeoutException {
        token.cancel('下载超时');
        throw MediaGenException(MediaGenErrorKind.timeout,
            '${mediaKindLabel(kind)}产物下载超时：$url');
      } on DioException catch (e) {
        if (CancelToken.isCancel(e)) {
          throw MediaGenException(MediaGenErrorKind.cancelled, '已取消');
        }
        final ex = _fromDio(e, stage: '产物下载');
        throw MediaGenException(ex.kind, '产物下载失败（$url）：${ex.message}');
      }
    }
    return out;
  }

  bool _isAbsolute(String u) =>
      u.startsWith('http://') || u.startsWith('https://');

  /// 服务端 `failed` 的 error 折成人话：OpenAI 形状 `{error:{message}}`、裸串、
  /// `detail`/`message`/`reason`、`data.error` 都认；全没有时把响应字段带上。
  String _humanizeError(dynamic json, MediaKind kind) {
    final bits = <String>[];
    void grab(dynamic m, String from) {
      if (m is! Map) return;
      for (final k in ['message', 'error', 'detail', 'reason', 'failure_reason']) {
        final v = m[k];
        if (v is String && v.trim().isNotEmpty) {
          bits.add('${from.isEmpty ? '' : '$from.'}$k=${v.trim()}');
        } else if (v is Map) {
          grab(v, from.isEmpty ? k : '$from.$k');
        }
      }
    }

    if (json is Map) {
      grab(json, '');
      final data = json['data'];
      if (data is Map) grab(data, 'data');
    } else if (json is String && json.trim().isNotEmpty) {
      bits.add(json.trim());
    }
    if (bits.isEmpty) {
      return '服务端未给出原因（${unslothDecodeFailureNote(json, kind).split('响应顶层字段：').last}）';
    }
    return bits.join('；');
  }

  /// DioException → 带「下一步动作」的 [MediaGenException]（全枚举分型：Tailscale /
  /// 401 / 429 / 404 / 超时 / 证书 各有专属文案 —— 模型据此决定重试还是转告用户）。
  MediaGenException _fromDio(DioException e, {String? stage}) {
    final at = stage == null ? '' : '$stage：';
    if (CancelToken.isCancel(e) || e.type == DioExceptionType.cancel) {
      return MediaGenException(MediaGenErrorKind.cancelled, '已取消');
    }
    final code = e.response?.statusCode ?? 0;
    switch (e.type) {
      case DioExceptionType.connectionTimeout:
      case DioExceptionType.sendTimeout:
      case DioExceptionType.receiveTimeout:
      // dio 存量别名（等同 receiveTimeout，仍在枚举里）。
      case DioExceptionType.transformTimeout:
        return MediaGenException(
          MediaGenErrorKind.timeout,
          '${at}连接超时（服务可能未启动或被防火墙拦住；'
          '首请求含模型加载时可在后端把超时调大）',
        );
      case DioExceptionType.connectionError:
        return MediaGenException(
          MediaGenErrorKind.unreachable,
          '${at}服务不可达（确认服务端已启动：Tailscale 地址 *.ts.net 需手机 Tailscale '
          '已连同一 tailnet 且 tailscale serve 在跑；局域网地址需同网段并放行端口）',
        );
      case DioExceptionType.badResponse:
        if (code == 401 || code == 403) {
          return MediaGenException(
            MediaGenErrorKind.unauthorized,
            '${at}鉴权失败（HTTP $code，API key 错误或已吊销 —— 媒体后端面板 → 密钥）',
          );
        }
        if (code == 429) {
          return MediaGenException(
            MediaGenErrorKind.serverBusy,
            '${at}服务端正忙（429），请稍后重试；单卡串行，先排掉并发任务',
          );
        }
        if (code == 404) {
          return MediaGenException(
            MediaGenErrorKind.decode,
            '${at}端点不存在（HTTP 404）——端点路径可能不对，可在后端 defaults 里覆盖 '
            'imageEndpoint / musicEndpoint / videoEndpoint',
          );
        }
        if (code >= 500) {
          return MediaGenException(
            MediaGenErrorKind.serverBusy,
            '${at}服务端异常（HTTP $code），多半是模型加载失败或显存不足，'
            '去服务端控制台看日志',
          );
        }
        return MediaGenException(
          MediaGenErrorKind.server,
          '${at}服务端错误（HTTP $code）：${_bodyHint(e.response?.data)}',
        );
      case DioExceptionType.cancel:
        return MediaGenException(MediaGenErrorKind.cancelled, '已取消');
      case DioExceptionType.badCertificate:
        return MediaGenException(
          MediaGenErrorKind.unreachable,
          '${at}证书校验失败（tailscale serve 的 TS 证书链常不被系统信任：'
          '开启后端「允许自签证书」，或改用局域网 http 地址）',
        );
      case DioExceptionType.unknown:
        return MediaGenException(
          MediaGenErrorKind.unreachable,
          '${at}网络错误：${e.message ?? e.error ?? '未知'}',
        );
    }
  }

  String _bodyHint(dynamic data) {
    var d = data;
    if (d is List<int>) {
      // 视频/音乐按 bytes 收，错误体也是字节：先按 utf8 文本化再判 JSON。
      try {
        d = utf8.decode(d, allowMalformed: true);
      } catch (_) {
        return '二进制响应(${data.length}B)';
      }
    }
    if (d == null) return '空响应';
    if (d is String) {
      final t = d.replaceAll('\n', ' ').trim();
      if (t.startsWith('{') || t.startsWith('[')) {
        try {
          return _bodyHint(jsonDecode(t));
        } catch (_) {
          // 不是合法 JSON，按原文截断显示。
        }
      }
      return t.length <= 160 ? t : '${t.substring(0, 160)}…';
    }
    if (d is Map) {
      for (final k in ['error', 'message', 'detail']) {
        final v = d[k];
        if (v is String && v.isNotEmpty) return v;
        if (v is Map && v['message'] is String) return '${v['message']}';
      }
      return '字段[${d.keys.join(',')}]';
    }
    return d.toString();
  }

  /// 尽力通知服务端取消（**失败静默**：用户已经走了，别为收尾请求再弹错）。
  Future<void> _bestEffortCancelTask(
      String base, String taskId, String? endpoint) async {
    final head = _abs(base, endpoint ?? kUnslothVideosEndpoint, kUnslothVideosEndpoint);
    final opts = Options(
      connectTimeout: const Duration(seconds: 5),
      receiveTimeout: const Duration(seconds: 5),
      sendTimeout: const Duration(seconds: 5),
      validateStatus: (_) => true,
    );
    try {
      await _dio.delete<dynamic>('$head/$taskId', options: opts)
          .timeout(const Duration(seconds: 6));
      return;
    } catch (_) {
      // 换 cancel 端点再试一次
    }
    try {
      await _dio
          .post<dynamic>('$head/$taskId/cancel', options: opts)
          .timeout(const Duration(seconds: 6));
    } catch (_) {
      // 静默：服务端可能压根不支持取消
    }
  }

  // --------------------------- 健康检查 / 能力探测 ---------------------------

  /// 两段式健康检查（照 image_gen_service 的口径，但更宽容）：
  /// 1) 免鉴权 `GET /api/health` 测可达：**拿到任何 HTTP 应答就算可达**（不少网关
  ///    没实现 /api/health，404 也证明服务活着）；2xx 另记为 [MediaHealth.systemOk]。
  /// 2) 带 Bearer `GET /v1/models` 测鉴权，顺带把模型清单/能力矩阵填进结论消息。
  /// 任何异常都折算成结论，**绝不抛**——面板红绿灯直接消费。
  Future<MediaHealth> checkHealth(MediaBackend backend) async {
    final base = backend.effectiveBaseUrl;
    if (!backend.enabled || base.isEmpty) {
      return const MediaHealth(
        reachable: false,
        authorized: false,
        systemOk: false,
        message: '后端未启用或未配置地址（左栏「媒体后端」面板 → 该后端 → 服务地址）',
        errorKind: MediaGenErrorKind.notConfigured,
      );
    }
    // —— 第一段：可达性 + 业务健康（免鉴权 /api/health）——
    var systemOk = false;
    var healthNote = '';
    try {
      final resp = await _dio
          .get<dynamic>(
            '$base/api/health',
            options: Options(
              connectTimeout: const Duration(seconds: 8),
              receiveTimeout: const Duration(seconds: 6),
              // 状态码全收：本段只判"有没有人应答"，好坏交下面判。
              validateStatus: (_) => true,
            ),
          )
          .timeout(const Duration(seconds: 10));
      final code = resp.statusCode ?? 0;
      systemOk = code >= 200 && code < 300;
      if (!systemOk) {
        // 404/405 = 该网关没实现这个端点，不等于服务不健康（不误伤绿灯）。
        healthNote = (code == 404 || code == 405)
            ? '（该服务未实现 /api/health，按可达处理）'
            : '（/api/health 返回 HTTP $code，服务本身可能异常）';
        systemOk = code == 404 || code == 405;
      }
    } on DioException catch (e) {
      if (e.response?.statusCode != null) {
        // 有 HTTP 应答 = 可达，继续第二段（业务健康判不了，按可达放行）。
        systemOk = true;
        healthNote = '（/api/health 异常：HTTP ${e.response?.statusCode}）';
      } else {
        final ex = _fromDio(e, stage: '健康检查');
        return MediaHealth(
          reachable: false,
          authorized: false,
          systemOk: false,
          message: '服务不可达：${ex.message}',
          errorKind: ex.kind,
        );
      }
    } catch (e) {
      return MediaHealth(
        reachable: false,
        authorized: false,
        systemOk: false,
        message: '服务不可达：$e',
        errorKind: MediaGenErrorKind.unreachable,
      );
    }
    // —— 第二段：鉴权 + 模型清单（带 Bearer /v1/models）——
    try {
      final resp = await _dio
          .get<dynamic>(
            '$base/v1/models',
            options: Options(
              connectTimeout: const Duration(seconds: 8),
              receiveTimeout: const Duration(seconds: 6),
              headers: {
                if (backend.apiKey.trim().isNotEmpty)
                  'Authorization': 'Bearer ${backend.apiKey.trim()}',
              },
            ),
          )
          .timeout(const Duration(seconds: 10));
      final idx = indexUnslothModels(_asJson(resp.data));
      final models =
          idx.idsFor(MediaKind.image).isNotEmpty ? idx.idsFor(MediaKind.image) : idx.all;
      return MediaHealth(
        reachable: true,
        authorized: true,
        systemOk: systemOk,
        message: idx.all.isEmpty
            ? '已连接，但未列出任何模型 id（面板里手填默认模型即可）$healthNote'
            : '已连接：${models.take(3).join('、')}'
                '${models.length > 3 ? ' 等 ${models.length} 个' : ''}$healthNote',
      );
    } on DioException catch (e) {
      final code = e.response?.statusCode ?? 0;
      if (code == 401 || code == 403) {
        return MediaHealth(
          reachable: true,
          authorized: false,
          systemOk: systemOk,
          message: '服务可达，但 API key 无效（HTTP $code）—— 媒体后端面板 → 该后端 → 密钥',
          errorKind: MediaGenErrorKind.unauthorized,
        );
      }
      // /v1/models 个别网关未实现：health 已过即保守放行。
      final ex = _fromDio(e, stage: '模型列表');
      return MediaHealth(
        reachable: true,
        authorized: true,
        systemOk: systemOk,
        message: '已连接（模型列表不可用：${ex.message}）$healthNote',
      );
    } catch (e) {
      return MediaHealth(
        reachable: true,
        authorized: true,
        systemOk: systemOk,
        message: '已连接（模型列表不可用：$e）$healthNote',
      );
    }
  }

  /// 能力探测：`GET /v1/models` 按 `task` 分桶出能力矩阵（面板勾能力、
  /// 填默认模型的数据源）。与 checkHealth 同款纪律：**任何异常折成结论，绝不抛**。
  Future<UnslothProbe> probe(MediaBackend backend) async {
    final base = backend.effectiveBaseUrl;
    if (!backend.enabled || base.isEmpty) {
      return UnslothProbe.failed(
        '后端未启用或未配置地址（左栏「媒体后端」面板 → 该后端 → 服务地址）',
        MediaGenErrorKind.notConfigured,
      );
    }
    try {
      final resp = await _dio
          .get<dynamic>(
            '$base/v1/models',
            options: Options(
              connectTimeout: const Duration(seconds: 8),
              receiveTimeout: const Duration(seconds: 8),
              headers: {
                if (backend.apiKey.trim().isNotEmpty)
                  'Authorization': 'Bearer ${backend.apiKey.trim()}',
              },
            ),
          )
          .timeout(const Duration(seconds: 12));
      final json = _asJson(resp.data);
      final idx = indexUnslothModels(json);
      final device = _readDevice(json);
      if (idx.all.isEmpty) {
        return UnslothProbe(
          ok: false,
          message: '可达，但 /v1/models 未列出任何模型 id'
              '（面板里手填 imageModel / musicModel / videoModel 即可用）',
          index: idx,
          errorKind: MediaGenErrorKind.decode,
          deviceName: device,
          probedAt: DateTime.now(),
        );
      }
      return UnslothProbe(
        ok: true,
        message: unslothModelSummary(idx),
        models: idx.all,
        capabilities: idx.capabilities,
        index: idx,
        deviceName: device,
        probedAt: DateTime.now(),
      );
    } on DioException catch (e) {
      final ex = _fromDio(e, stage: '能力探测');
      return UnslothProbe.failed(ex.message, ex.kind);
    } catch (e) {
      return UnslothProbe.failed('能力探测失败：$e', MediaGenErrorKind.unreachable);
    }
  }

  /// 顺带读一嘴硬件信息（网关愿意报就用，不报不强求，省一次 /system_stats 往返）。
  String? _readDevice(dynamic json) {
    if (json is! Map) return null;
    for (final k in ['device', 'device_name', 'gpu', 'model_name']) {
      final v = json[k];
      if (v is String && v.trim().isNotEmpty) return v.trim();
    }
    final meta = json['meta'];
    if (meta is Map) {
      for (final k in ['device', 'device_name', 'gpu']) {
        final v = meta[k];
        if (v is String && v.trim().isNotEmpty) return v.trim();
      }
    }
    return null;
  }

  /// 落盘目录：`文档目录/<kind>/YYYYMMDD/`（图 image、乐 music、视 video）。
  /// 与旧通路的 `imagegen/` 分开，两条通路互不覆盖。先只增不删（清理策略后定）。
  static Future<Directory> _dayDir(MediaKind kind) async {
    final override = docsDirOverride;
    final docs = override != null
        ? await override()
        : await getApplicationDocumentsDirectory();
    final now = DateTime.now();
    final mm = now.month.toString().padLeft(2, '0');
    final dd = now.day.toString().padLeft(2, '0');
    final dir = Directory(
        p.join(docs.path, mediaKindName(kind), '${now.year}$mm$dd'));
    if (!dir.existsSync()) await dir.create(recursive: true);
    return dir;
  }
}
