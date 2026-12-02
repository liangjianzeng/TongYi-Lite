/// ComfyUI 主接入服务（2026-11-30「媒体后端智能体」方案的**主适配器**）。
///
/// 与 `image_gen_service.dart`（Unsloth / OpenAI 兼容，一步 POST 回 b64）的分工：
/// ComfyUI 是任务型服务 —— 「`POST /prompt` 提交 API-format 节点图 →
/// 轮询 `GET /history/{prompt_id}` → `GET /view` 取件」。参数不是请求体字段，
/// 而是**节点 inputs 里的字面量**，所以填图一律走契约里的纯函数
/// [fillComfyuiWorkflow]：本服务自己一行"猜节点"的代码都不写。模型只给语义
/// 参数（prompt/seed/…），落点由 [MediaWorkflow.argBindings] 在本地决定 ——
/// 加后端不改工具层一个字。
///
/// 纪律（与 image_gen_service 同款，别顺手"优化"掉）：
/// - **纯 Dart + dio，零新依赖**：不用 WebSocket（移动端后台会断，且 dio 做 ws
///   要额外依赖），进度只转达服务端真报的数字，**拿不到就不报**。
/// - **BaseOptions 有意不设 receiveTimeout**：生视频/生乐是分钟级长请求，
///   超时在请求级 `Future.timeout` 与任务级 [MediaBackend.jobTimeoutFor] 上控。
/// - **单飞队列** [_enqueue]：ComfyUI 单卡串行，客户端排队防连点打爆；
///   失败（含取消）不断链。"是否独占执行"由工具层的 isConcurrencySafe 负责。
/// - **错误文案必须含「下一步动作」**（模型据此决定重试还是转告用户）。
/// - **取消是尽力而为**：掐 CancelToken + 通知服务端 `/interrupt`（+ 清队列），
///   服务端通知失败**静默** —— 取消绝不能因"取消失败"而抛。
/// - **回显实际生效值**：[ComfyuiFillResult.applied] 进
///   [MediaGenResult.meta]`['applied']`。nodeMap 填错时 ComfyUI **不报错、只是
///   参数没生效**（seed/尺寸照旧），回显是唯一照妖镜，卡片必须显示。
library;

import 'dart:async' show TimeoutException, unawaited;
import 'dart:io';
import 'dart:developer' as developer;

import 'package:dio/dio.dart';
import 'package:path/path.dart' as p;
import 'package:path_provider/path_provider.dart';
import 'package:uuid/uuid.dart';

import '../models/media_backend.dart';
import '../models/video_budget.dart';

/// ComfyUI 各介质的**候选产物键**：`history[prompt_id].outputs[nodeId]` 下的字段名。
///
/// **这张表只是"去哪些键里找"的候选，不是判据** —— 真机（geekpro ComfyUI 0.46.0，
/// 2026-12-01）实测打脸过：官方 `SaveVideo` 的产物挂在 **`images`** 键下
/// （`outputs['10'] = {images:[{filename:'…mp4', metadata:{kind:'video'}}], animated:…}`），
/// 而这张表当时写着 `videos/gifs/video`，于是手机报"任务完成但未找到产物"，
/// 服务器上 mp4 却实实在在躺着。键名由节点自己随便起（`SaveAnimatedWEBP` 也用
/// `images`），所以 `_pickOutputs` 实际是**扫全部键 + 按文件扩展名判定介质**，
/// 这张表退化为"优先看的键"（保留是为了让日志能说明白找了哪些地方）。
const Map<MediaKind, List<String>> kComfyuiOutputKeys = {
  MediaKind.image: ['images'],
  MediaKind.music: ['audio', 'audios'],
  // 视频：images 必须在内（SaveVideo 实测用它），其余是第三方节点的别名。
  MediaKind.video: ['videos', 'gifs', 'video', 'images'],
};

/// 介质 → 可接受的产物扩展名（**真正的判据**，见 [kComfyuiOutputKeys] 的教训）。
const Map<MediaKind, Set<String>> kComfyuiOutputExtensions = {
  MediaKind.image: {'.png', '.jpg', '.jpeg', '.webp', '.bmp'},
  MediaKind.music: {'.flac', '.wav', '.mp3', '.ogg', '.oga', '.m4a'},
  MediaKind.video: {'.mp4', '.webm', '.mov', '.gif', '.mkv', '.avi'},
};

/// ComfyUI 各介质的**产物节点类**（能力探测判据；面板"能力矩阵"吃它）。
const Map<MediaKind, List<String>> kComfyuiOutputClasses = {
  MediaKind.image: ['SaveImage'],
  MediaKind.music: ['SaveAudio', 'SaveAudioBatch'],
  MediaKind.video: ['SaveVideo', 'VHS_VideoCombine', 'SaveAnimatedWEBP'],
};

/// 图生视频/图生乐的入参落点名（ComfyUI 的 `LoadImage.image` 是节点约定）。
///
/// 两个名字都已在契约 [kMediaArgSlots] / [kMediaArgInputHints] 里（2026-11-30
/// 落地），面板自动发现与 [validateComfyuiBindings] 都放行；这里导出常量是为了
/// 让"往哪个槽位灌上传结果"只有一处真相。
const String kComfyuiImageSlot = 'image';
const String kComfyuiImagesSlot = 'images';

/// `/system_stats` 里可选的自定义节点数字段（改版给了才有，拿不到就报"未知"）。
const String kComfyuiCustomNodesField = 'custom_nodes';

/// 单次任务最多落几个产物（防疯护栏，**不是**默认张数：见 [_artifactLimit]）。
const int kComfyuiMaxArtifacts = 32;

class ComfyuiGenService {
  ComfyuiGenService({
    Dio? dio,
    this.pollInterval = kPollInterval,
    this.pollMaxInterval = kPollMaxInterval,
    this.clearQueueOnCancel = true,
  }) : _dio = dio ??
            Dio(BaseOptions(
              connectTimeout: const Duration(seconds: 10),
              // 有意不设 receiveTimeout（image_gen_service 同款口径）：长任务
              // 动辄几分钟，收流超时只会误杀；预算在请求级 .timeout 上控。
            ));

  /// 单例（工具层/编排层默认用它；单测用带假 adapter 的新实例，互不干扰）。
  static final ComfyuiGenService instance = ComfyuiGenService();

  final Dio _dio;

  /// 测试注入口：覆盖**文档目录**（单测不走 path_provider 插件），
  /// `<docs>/<kind>/YYYYMMDD` 的落盘布局照常生效（测试顺带覆盖目录结构）。
  static Future<Directory> Function()? docsDirOverride;

  // ---- 轮询节奏：1.5s 起、指数退避封顶 5s（单测压到毫秒级免挂机）----
  static const Duration kPollInterval = Duration(milliseconds: 1500);
  static const Duration kPollMaxInterval = Duration(milliseconds: 5000);
  final Duration pollInterval;
  final Duration pollMaxInterval;

  /// 取消时是否顺手 `POST /queue {"clear": true}`。
  ///
  /// 默认 true：本仓的 ComfyUI 是个人机，宁可清干净也别把下次提交堵死。
  /// 将来接共享/公共 ComfyUI 时面板要能关掉，否则会清掉别人的排队。
  final bool clearQueueOnCancel;

  /// 进程内固定 client_id：`POST /prompt` 带上，便于 `/interrupt` 与将来接
  /// `/ws` 时服务端认出同一客户端（同进程复用，不每次新生成）。
  static final String clientId = const Uuid().v4();

  // ---- 各请求的级预算（任务级预算另见 MediaBackend.jobTimeoutFor）----
  static const Duration _pollRequestTimeout = Duration(seconds: 20);
  static const Duration _viewTimeout = Duration(seconds: 120);
  static const Duration _healthTimeout = Duration(seconds: 10);
  static const Duration _objectInfoTimeout = Duration(seconds: 12);
  static const Duration _cancelNotifyTimeout = Duration(seconds: 8);
  static const Duration _uploadFloor = Duration(seconds: 60);

  // ---- 单飞队列（Future 链；服务端单卡串行）----
  Future<void> _queueTail = Future<void>.value();
  CancelToken? _activeToken;

  // 取消路径要知道"在飞的是哪台服务、哪个任务"（token 掐了之后 request 已不可得）。
  String? _activeBaseUrl;
  String? _activeApiKey;
  String? _activePromptId;

  /// 当前是否有请求在飞。
  bool get hasActive => _activeToken != null;

  /// 取消当前在飞请求：①掐 CancelToken ②尽力通知 ComfyUI（`/interrupt` +
  /// 清队列，**失败静默**）。排队中的不取消（队列深度通常 0/1）。
  void cancelActive() {
    final token = _activeToken;
    final base = _activeBaseUrl;
    final key = _activeApiKey;
    final pid = _activePromptId;
    // 先清状态：停止按钮的 UI 态不该等在飞请求自己收尾。
    _activeToken = null;
    _activeBaseUrl = null;
    _activeApiKey = null;
    _activePromptId = null;
    if (token != null && !token.isCancelled) {
      token.cancel('用户取消');
    }
    if (base != null && pid != null) {
      unawaited(_interruptAndClear(base, key ?? '', pid));
    }
  }

  Future<T> _enqueue<T>(Future<T> Function() job) {
    final run = _queueTail.then((_) => job());
    // 链继续挂接：本任务失败（含取消）不断链——后续任务照常执行。
    _queueTail = run.then<void>((_) {}, onError: (_) {});
    return run;
  }

  // =========================================================================
  // 生成主链路：填图 → 提交 → 轮询 → 挑产物 → /view 落盘
  // =========================================================================

  /// 队列化跑一次 ComfyUI 生成，返回已落盘的本地产物路径与溯源。
  ///
  /// 参数优先级（[ComfyuiFillResult.applied] 原样回显最终生效值）：
  /// **模型给的 [MediaGenArgs] > [MediaWorkflow.presets] > [MediaBackend.defaults]**。
  /// 未在工作流里绑定的参数**忽略而不回退乱猜**，但会写进 `meta['warnings']`
  /// —— "参数没生效"这件事必须看得见。
  Future<MediaGenResult> generate({
    required MediaBackend backend,
    required MediaWorkflow workflow,
    required MediaKind kind,
    required MediaGenArgs args,
  }) {
    return _enqueue(
        () => _generate(backend, workflow, kind, args));
  }

  Future<MediaGenResult> _generate(MediaBackend backend,
      MediaWorkflow workflow, MediaKind kind, MediaGenArgs args) async {
    final label = mediaKindLabel(kind);
    final base = backend.effectiveBaseUrl;

    // ---- 1. 配置闸：一条请求都不发，文案里给"去哪儿改" ----
    if (base.isEmpty) {
      throw MediaGenException(
          MediaGenErrorKind.notConfigured,
          '后端「${backend.name}」未配置服务地址。下一步：设置 → 媒体后端 → 该后端'
              '→ 服务地址（ComfyUI 默认 http://<内网IP>:8188，跨网用 Tailscale 地址）');
    }
    if (!backend.enabled) {
      throw MediaGenException(
          MediaGenErrorKind.notConfigured,
          '后端「${backend.name}」未启用。下一步：设置 → 媒体后端里勾选启用，'
              '或换一条已启用的后端');
    }
    if (backend.kind != MediaBackendKind.comfyui) {
      throw MediaGenException(
          MediaGenErrorKind.notConfigured,
          '后端「${backend.name}」类型是 ${mediaBackendKindName(backend.kind)}，'
              '不该由 ComfyUI 适配器执行。下一步：检查该后端的「类型」是否选错');
    }
    if (workflow.backendId != backend.id) {
      throw MediaGenException(
          MediaGenErrorKind.workflow,
          '工作流「${workflow.name}」属于后端 ${workflow.backendId}，'
              '与要提交的后端 ${backend.id}（${backend.name}）不符。'
              '下一步：换一条挂在该后端下的工作流');
    }
    if (workflow.kind != kind) {
      throw MediaGenException(
          MediaGenErrorKind.workflow,
          '工作流「${workflow.name}」是${mediaKindLabel(workflow.kind)}工作流，'
              '不能用来产出$label。下一步：换一条${label}工作流，'
              '或在面板里把它的介质改成$label');
    }
    if (args.prompt.trim().isEmpty &&
        (args.lyrics == null || args.lyrics!.trim().isEmpty)) {
      throw MediaGenException(
          MediaGenErrorKind.notConfigured,
          '提示词为空，$label无法生成。下一步：给 prompt 传一句描述'
          '${kind == MediaKind.music ? '（或只填 lyrics 走纯歌词生成）' : ''}'
          '，或换一条不需要提示词的工作流');
    }
    final graph = workflow.workflowJson;
    if (graph == null || graph.isEmpty) {
      throw MediaGenException(
          MediaGenErrorKind.workflow,
          '工作流「${workflow.name}」没有节点图。下一步：设置 → 媒体后端 → 工作流里'
              '粘贴 ComfyUI「Save (API Format)」导出的 API 格式 JSON');
    }

    // ---- 2. 参数合并：后端默认 → 工作流固定值 → 模型给的（最高优先级）----
    final values = <String, dynamic>{};
    for (final e in backend.defaults.entries) {
      values[e.key] = e.value;
    }
    for (final e in workflow.presets.entries) {
      values[e.key] = e.value;
    }
    values.addAll(args.toValues()); // 模型说的算（toValues 已剔 null）

    // ---- 3. 填图：绑定错了当场报，**不发任何请求** ----
    // （让 ComfyUI 回一串 400 天书是最差体验；类型收敛也在 fillComfyuiWorkflow 里）
    //
    // 告警口径（真机 2026-12-01 两轮才修对）：
    //   · 图里**根本没有**这个输入的槽位（图片任务里的 duration/fps）→ 不报，那是
    //     "参数对本图无意义"，报出来只是噪音；
    //   · 有落点且**已经写进去**（用户勾的，或被自动发现兜住的）→ 不报"不会生效"。
    //     兜住的那种另发一条"建议去面板固定"（生效了但落点是猜的，必须让用户知道）；
    //   · 有候选却**最终没写进去**（多候选不敢猜）→ 才报"没有绑定落点"。
    // 曾经踩的坑：用"没勾 + 图里有候选"当告警判据，结果与自动兜底用的是**同一个**判据，
    // 于是同一批参数在卡片上被报两遍 —— 一条说"不会生效"，一条说"已自动写入"，
    // 自相矛盾（真机卡片实拍为证）。所以 unbound 必须在 fill **之后**算，判据是
    // `detected − applied`，而不是 `− argBindings`。
    final detected = detectComfyuiBindings(graph);
    // `fill` 会被入参图那一步重跑一次（见下），所以必须是 var。
    var fill = fillComfyuiWorkflow(graph, workflow.argBindings, values,
        fallbackBindings: detected, videoPixelBudget: _videoBudget(kind));
    if (!fill.ok) throw _bindFailure(fill.error);
    if (fill.autoBound.isNotEmpty) {
      developer.log('[Media] comfyui autoBound=${fill.autoBound} '
          'applied=${{for (final e in fill.applied.entries) e.key: e.value}}',
          name: 'flutter');
    }
    final unbound = <String>[
      for (final k in values.keys)
        if (kMediaArgSlots.contains(k) &&
            detected.containsKey(k) &&
            !fill.applied.containsKey(k))
          k,
    ]..sort();
    final warnings = <String>[
      if (unbound.isNotEmpty)
        '这些参数在工作流里没有绑定落点，不会生效：${unbound.join('、')}'
            '（在面板里给它们勾选节点 + 输入名）',
      if (fill.autoBound.isNotEmpty)
        '已按输入名自动写入：${fill.autoBound.join('、')}'
            '（图里落点唯一，所以直接生效了；建议在面板里给它们固定绑定）',
      // 单位有歧义、被刻意拒绝自动绑定的参数（duration 秒 vs length 帧）：
      // 它们已从 detected 里被摘掉，上面那条"不会生效"扫不到，必须单独说明，
      // 否则就退回"模型传了时长、片子照样出不提一句"的静默错误。
      for (final e in detectRefusedAutoBindings(graph).entries)
        if (values.containsKey(e.key) && !fill.applied.containsKey(e.key))
          '${e.key} 不会生效：图里 ${e.value.join('、')} 名字对得上但**单位不同**'
              '（这里传的是秒，那个字段是帧数），自动绑会把 5 秒变成 5 帧，'
              '所以不敢绑。算帧数（别拿 CreateVideo.fps 去除 length，那是**播放**帧率）：'
              'length 恒按 24fps 计数（目标秒数 × 24），并且会**向上吸附到 17k+5 网格**'
              '（5,22,39,…,124,141,…；MiniMaxH3ImageToVideo.length 官方 min=5、step=17）。'
              '所以 5 秒要填 **124**（5×24=120 → 吸到 124）—— 填 125 不在网格上，'
              '实测会被改成 141 播成 5.875 秒。播放时长 = 吸附后的 length ÷ '
              'CreateVideo.fps（简式 length ÷ fps）：124÷24≈5.17 秒；**要精确 5 秒就 length=124 配 '
              'CreateVideo.fps=24.8**（≈5.0 秒）。实测 33 帧 @fps8 播出来 4 秒。'
              '或者换一条输入名自带秒语义的节点，我再传 ${e.key} 就能直接生效。',
      // 填值层主动改过的东西（目前=视频尺寸收档）必须在这里出声：
      // 参数"生效了但生效的不是他给的那个数"，比不生效更难发现。
      ...fill.notes,
    ];

    // ---- 4. 入参图：先落到 ComfyUI 的 input/ 目录，再把名字灌进图 ----
    // 顺序刻意是"填图校验通过之后才上传"：绑定写错时一个请求都不该发出去。
    final uploaded = <String>[];
    if (args.inputImagePaths.isNotEmpty) {
      for (final path in args.inputImagePaths) {
        uploaded.add(await uploadImage(backend, path));
      }
      values[kComfyuiImageSlot] = uploaded.first;
      if (uploaded.length > 1) {
        values[kComfyuiImagesSlot] = uploaded.join(',');
      }
      final bound = workflow.argBindings.containsKey(kComfyuiImageSlot) ||
          workflow.argBindings.containsKey(kComfyuiImagesSlot) ||
          detected.containsKey(kComfyuiImageSlot) ||
          detected.containsKey(kComfyuiImagesSlot);
      if (!bound) {
        // **抛错，不是警告**。旧行为只往 warnings 里塞一句话然后照旧提交：
        // 出的是纯文生视频，用户和模型都看不出来（真机实锤：模型按
        // generate_video 的说明传了 input_image，ComfyUI 收到一张没有任何
        // 节点引用的上传图，产物仍是文生视频）。更糟的是工具层回填给模型的
        // 文本只读 meta['applied']、从不读 meta['warnings']，那句话**连模型
        // 都到不了**，等于彻底静默。
        // 用户/模型"明确要求用这张图"而工作流接不住，是**做不到**而不是做差了：
        // 宁可报"接不住"，也不交一个货不对板的东西白烧几分钟显卡。
        // 口令通道（/图 /视）永不带 input_image，所以这条只有智能体路径能触发
        // —— 又一次印证：只验口令等于没验。
        throw MediaGenException(
            MediaGenErrorKind.workflow,
            '工作流「${workflow.name}」没有可用的入参图落点，接不住这 '
            '${uploaded.length} 张入参图（LoadImage 无处可绑）。下一步二选一：'
            '①改用支持图生视频的工作流（把 $kComfyuiImageSlot 绑到 '
            'LoadImage.image）；②本次按纯文生视频重做、不要传 input_image，'
            '并如实告诉用户这次没用上那张图。');
      }
      // image 不在 kMediaArgSlots 内，重跑一次纯函数把上传名写进节点。
      fill = fillComfyuiWorkflow(graph, workflow.argBindings, values,
          fallbackBindings: detected, videoPixelBudget: _videoBudget(kind));
      if (!fill.ok) {
        throw MediaGenException(
            MediaGenErrorKind.workflow,
            '${fill.error}。下一步：核对 image 绑定是否指向 LoadImage 节点'
                '（它的输入名就叫 image）');
      }
    }

    return _run(
      backend: backend,
      workflow: workflow,
      kind: kind,
      base: base,
      submitGraph: fill.graph!,
      applied: fill.applied,
      values: values,
      warnings: warnings,
      uploaded: uploaded,
      onProgress: args.onProgress,
    );
  }

  MediaGenException _bindFailure(String? error) => MediaGenException(
      MediaGenErrorKind.workflow,
      '${error ?? '参数绑定无法写入节点图'}。下一步：设置 → 媒体后端 → 工作流 → '
      '参数绑定，点「自动发现」重勾落点（高频根因：指向已被删的节点、'
      '或把连线字段当成可填值）');

  /// 提交 → 轮询 → 取件（[generate] 的后半程：已在队列里、已过参数闸）。
  Future<MediaGenResult> _run({
    required MediaBackend backend,
    required MediaWorkflow workflow,
    required MediaKind kind,
    required String base,
    required Map<String, dynamic> submitGraph,
    required Map<String, List<Object?>> applied,
    required Map<String, dynamic> values,
    required List<String> warnings,
    required List<String> uploaded,
    void Function(double value, double max)? onProgress,
  }) async {
    final label = mediaKindLabel(kind);
    final jobTimeout = backend.jobTimeoutFor(kind);
    final token = CancelToken();
    _activeToken = token;
    _activeBaseUrl = base;
    _activeApiKey = backend.apiKey.trim();
    _activePromptId = null;
    final sw = Stopwatch()..start(); // 全程耗时：含排队后的提交 + 轮询 + 取件
    final diag = <String, dynamic>{};
    try {
      final promptId = await _submitPrompt(base, backend, token, submitGraph);
      _activePromptId = promptId;

      final entry = await _pollHistory(
        base: base,
        backend: backend,
        token: token,
        promptId: promptId,
        jobTimeout: jobTimeout,
        sw: sw,
        onProgress: onProgress,
        diag: diag,
        label: label,
      );

      final outputs = entry['outputs'];
      final picked = _pickOutputs(
        outputs is Map ? outputs : const {},
        kind,
        workflow.outputNodeIds,
        _artifactLimit(values['count'], workflow),
      );
      if (picked.isEmpty) {
        final scanned = workflow.outputNodeIds.isNotEmpty
            ? '限定节点：${workflow.outputNodeIds.join('、')}'
            : '已扫描全部输出节点';
        throw MediaGenException(
            MediaGenErrorKind.decode,
            '任务完成但未找到产物（检查工作流里的 SaveImage/SaveAudio/SaveVideo 节点）'
                '：$label，$scanned。下一步：确认图里有对应介质的保存节点'
                '（音乐要 SaveAudio；视频要 SaveVideo，或装 VideoHelperSuite 拿 '
                'VHS_VideoCombine），并且它接在链路末端');
      }

      final dir = await _dayDir(kind);
      final paths = <String>[];
      for (var i = 0; i < picked.length; i++) {
        paths.add(await _download(
            base, backend, token, picked[i], dir, i, promptId));
      }

      // ---- 溯源回显（照妖镜）----
      final seedBack = _readSeed(entry);
      final requestedSeed = _asInt(values['seed']);
      final meta = <String, dynamic>{
        // 实际写进节点的参数：绑定填错时唯一看得见的地方。
        'applied': applied,
        if (diag['queueRemaining'] != null)
          'queueRemaining': diag['queueRemaining'],
        'seedSource': seedBack != null
            ? 'history'
            : (requestedSeed != null ? 'request' : 'none'),
        if (uploaded.isNotEmpty) 'inputImages': uploaded,
        if (warnings.isNotEmpty) 'warnings': warnings,
        'outputs': picked.map((a) => a.filename).toList(),
        if (workflow.name.isNotEmpty) 'workflowName': workflow.name,
        if (backend.name.isNotEmpty) 'backendName': backend.name,
        'clientId': clientId,
      };
      sw.stop();
      return MediaGenResult(
        paths: paths,
        kind: kind,
        backendId: backend.id,
        warnings: warnings,
        seed: seedBack ?? requestedSeed,
        size: _sizeOf(applied, values),
        // 只报**实际写进节点**的值，绝不拿"请求值"兜底。
        // 旧写法 `?? _asDouble(values['duration'])` 会在参数根本没生效时，仍然把
        // 用户/模型要的那个数字回显成成片属性 —— 真机上模型自己都发现了并如实提醒
        // 用户：「结果头部回显的『时长 5.0 秒』是请求回显值，未经证实为真实成片时长，
        // 请以实际播放的文件为准」（2026-12-01 K40）。产品让人来核对，就是没说完话：
        // 没生效就留 null，界面按约定省略，比报一个没验证过的数诚实。
        durationSec: _asDouble(applied['duration']?[2]),
        fps: _asInt(applied['fps']?[2]),
        ms: sw.elapsedMilliseconds,
        model: _readModel(entry) ?? _asText(values['model']),
        workflowId: workflow.id,
        promptId: promptId,
        meta: meta,
      );
    } finally {
      if (identical(_activeToken, token)) {
        _activeToken = null;
        _activeBaseUrl = null;
        _activeApiKey = null;
        _activePromptId = null;
      }
    }
  }

  /// 本次取几件：模型 count → 工作流 presets['count'] → 1，钳在 1..8。
  /// 产物条数上限。
  ///
  /// **用户没显式给 `count` 时绝不替 ComfyUI 丢图**：出几张由图里的 `batch_size`
  /// 决定（服务端才知道），我们把它截成 1 张就是静默吞产物。只留一个防疯护栏，
  /// 免得工作流写错 / history 脏数据时一次拖回几百个文件把手机存储写满。
  int _artifactLimit(Object? raw, MediaWorkflow workflow) {
    final explicit = _asInt(raw) ?? _asInt(workflow.presets['count']);
    var n = explicit ?? kComfyuiMaxArtifacts;
    if (n < 1) n = 1;
    if (n > kComfyuiMaxArtifacts) n = kComfyuiMaxArtifacts;
    return n;
  }

  // ---- 提交 ----------------------------------------------------------------

  /// `POST /prompt`：body `{"prompt": 节点图, "client_id": uuid}` → `prompt_id`。
  ///
  /// **400 是本链路最高频的失败面**（节点参数非法、模型名不存在、必填输入缺失），
  /// 服务端把原因放在 `error` / `error_message` / `node_errors` 里，这里必须
  /// 抽成人话 —— 否则模型只会转述一句"HTTP 400"，用户来回三轮。
  /// `validateStatus` 放开：400 也要拿到 body 自己判，不让 dio 抢先丢掉响应。
  Future<String> _submitPrompt(
    String base,
    MediaBackend backend,
    CancelToken token,
    Map<String, dynamic> graph,
  ) async {
    Response<dynamic> resp;
    try {
      resp = await _dio
          .post<dynamic>(
            '$base/prompt',
            data: {'prompt': graph, 'client_id': clientId},
            options: Options(
              headers: _authHeaders(backend.apiKey),
              contentType: Headers.jsonContentType, // ComfyUI 只认 JSON body
              responseType: ResponseType.json,
              validateStatus: (_) => true,
              sendTimeout: backend.submitTimeout,
              receiveTimeout: backend.submitTimeout,
            ),
            cancelToken: token,
          )
          .timeout(backend.submitTimeout);
    } on TimeoutException {
      throw MediaGenException(
          MediaGenErrorKind.timeout,
          '提交任务超时（预算 ${backend.submitTimeout.inSeconds}s，'
              'ComfyUI 可能正在加载模型或被别的任务占住）。'
              '下一步：先在浏览器打开 $base 看它是不是卡在加载权重，'
              '或在设置 → 媒体后端里把「提交超时」调大');
    } catch (e) {
      throw _mapError(e, token);
    }

    final code = resp.statusCode ?? 0;
    final dynamic data = resp.data;
    if (code == 400) throw _promptRejected(data);
    if (code == 401 || code == 403) {
      throw MediaGenException(
          MediaGenErrorKind.unauthorized,
          '提交被拒（HTTP $code）：ComfyUI 前置了鉴权但密钥不对。'
              '下一步：设置 → 媒体后端 → 密钥 重新填（自建 ComfyUI 也可直接清空）');
    }
    if (code == 404) {
      throw MediaGenException(
          MediaGenErrorKind.server,
          '服务上没有 /prompt（HTTP 404）。下一步：核对 $base 是不是 ComfyUI 本体'
              '（默认 8188），别填成前端静态站或反向代理的地址');
    }
    if (code == 429) {
      throw MediaGenException(
          MediaGenErrorKind.serverBusy,
          'ComfyUI 正忙（HTTP 429，队列已满）。下一步：等前面的任务跑完再提交，'
              '或先按停止把当前任务掐掉');
    }
    if (code == 502 || code == 503 || code == 504) {
      // 网关类 5xx 通常是反向代理先答了（服务在重启 / 还在加载权重）——瞬态。
      throw MediaGenException(
          MediaGenErrorKind.serverBusy,
          'ComfyUI 暂时不可用（HTTP $code，通常是服务正在重启或还在加载模型）。'
              '下一步：等十几秒重试；持续这样就看 ComfyUI 控制台是不是崩了');
    }
    if (code >= 500) {
      throw MediaGenException(
          MediaGenErrorKind.server,
          'ComfyUI 服务端错误（HTTP $code）。下一步：看 ComfyUI 控制台的异常栈'
              '（通常是节点内部炸了，不是网络问题，原样重试大概率还是失败）');
    }
    if (code >= 300) {
      throw MediaGenException(
          MediaGenErrorKind.server,
          '提交任务返回意外状态 HTTP $code。下一步：浏览器打开 $base/prompt 复现，'
              '或先在媒体面板跑一次「测试连接」');
    }
    final id = data is Map ? data['prompt_id'] : null;
    if (id is! String || id.isEmpty) {
      throw MediaGenException(
          MediaGenErrorKind.decode,
          '提交成功但响应里没有 prompt_id（拿到的是 ${data.runtimeType}）。'
              '下一步：确认 $base 指向 ComfyUI 后端而不是反向代理页，'
              '或升级 ComfyUI（过老的版本没有该接口）');
    }
    return id;
  }

  /// 400 → 人话：`error` / `error_message` / `node_errors{节点: {errors:[…]}}`。
  MediaGenException _promptRejected(dynamic data) {
    String? top;
    String? type;
    final nodeLines = <String>[];
    if (data is Map) {
      type = _asText(data['type']);
      top = _asText(data['error']) ?? _asText(data['error_message']);
      final nodeErrors = data['node_errors'];
      if (nodeErrors is Map) {
        for (final e in nodeErrors.entries) {
          final detail = <String>[];
          final value = e.value;
          if (value is Map) {
            final errors = value['errors'];
            if (errors is List) {
              for (final x in errors) {
                if (x is! Map) continue;
                final msg = _asText(x['detail']) ??
                    _asText(x['message']) ??
                    _asText(x['type']);
                if (msg != null && msg.isNotEmpty) detail.add(msg);
              }
            }
          } else if (value != null) {
            detail.add('$value');
          }
          nodeLines.add(
              '节点 ${e.key}${detail.isEmpty ? '' : '：${detail.join('；')}'}');
          if (nodeLines.length >= 4) break; // 再多模型也读不完，留最有用的头几条
        }
      }
    } else if (data is String && data.trim().isNotEmpty) {
      top = data.trim();
    }
    final sb = StringBuffer('工作流被 ComfyUI 拒绝（HTTP 400')
      ..write(type != null ? ' · $type' : '')
      ..write('）：')
      ..write(top ?? '服务端没给出 error 字段');
    if (nodeLines.isNotEmpty) sb.write('；${nodeLines.join(' / ')}');
    sb.write('。下一步：把这张图在 ComfyUI 网页里 Load 后手动跑一次，按红色节点定位'
        '（高频根因：模型名不存在、必填输入没填、给连线字段塞了字面值），'
        '或到设置 → 媒体后端 → 工作流重新勾选参数绑定');
    return MediaGenException(MediaGenErrorKind.workflow, sb.toString());
  }

  // ---- 轮询 ----------------------------------------------------------------

  /// 轮询 `GET /history/{prompt_id}`：完成才有 outputs。
  ///
  /// 节奏 1.5s 起、每轮翻倍、封顶 5s；总预算 = [MediaBackend.jobTimeoutFor]。
  /// 连续 3 次轮询请求失败才放弃（手机切网抖动不该杀掉一个已经跑了 15 分钟的
  /// 生视频）；404 / 空 body 一律按"还没写完"继续等。
  /// 进度只在服务端**真报了**步数时才转给 [onProgress]，拿不到就不报 ——
  /// 伪造进度比没进度更坏（卡片会显示一个假的推进条）。
  Future<Map<String, dynamic>> _pollHistory({
    required String base,
    required MediaBackend backend,
    required CancelToken token,
    required String promptId,
    required Duration jobTimeout,
    required Stopwatch sw,
    required void Function(double value, double max)? onProgress,
    required Map<String, dynamic> diag,
    required String label,
  }) async {
    var interval = pollInterval;
    var consecutiveErrors = 0;
    var queueProbed = false;
    while (true) {
      if (token.isCancelled) {
        throw const MediaGenException(MediaGenErrorKind.cancelled, '已取消');
      }
      dynamic body;
      try {
        final resp = await _dio
            .get<dynamic>(
              '$base/history/$promptId',
              options: Options(
                headers: _authHeaders(backend.apiKey),
                responseType: ResponseType.json,
                validateStatus: (_) => true,
                receiveTimeout: _pollRequestTimeout,
              ),
              cancelToken: token,
            )
            .timeout(_pollRequestTimeout);
        final code = resp.statusCode ?? 0;
        if (code == 401 || code == 403) {
          throw MediaGenException(
              MediaGenErrorKind.unauthorized,
              '轮询结果被拒（HTTP $code）：密钥不对。'
                  '下一步：设置 → 媒体后端 → 密钥 重新填');
        }
        if (code >= 400) {
          // 404/500：任务可能已被清出 history，或服务端刚重启 —— 先按抖动处理。
          consecutiveErrors++;
          if (consecutiveErrors >= 3) {
            throw MediaGenException(
                MediaGenErrorKind.server,
                '读不到任务结果（/history/$promptId 连续 $consecutiveErrors 次返回 '
                    'HTTP $code）。下一步：到 ComfyUI 网页看队列与历史里是否还有 '
                    '$promptId，必要时直接去 output 目录取件');
          }
        } else {
          body = resp.data;
          consecutiveErrors = 0;
        }
      } catch (e) {
        if (e is MediaGenException) rethrow; // 自己判出的结论不再计数
        final mapped = _mapError(e, token);
        if (mapped.kind == MediaGenErrorKind.cancelled) throw mapped;
        consecutiveErrors++;
        if (consecutiveErrors >= 3) throw mapped;
      }

      final entry = _historyEntry(body, promptId);
      if (entry != null) {
        final progress = _progressOf(entry);
        if (progress != null) onProgress?.call(progress.value, progress.max);
        final executionError = _executionErrorOf(entry);
        if (executionError != null) throw executionError;
        final outputs = entry['outputs'];
        if (outputs is Map && outputs.isNotEmpty) return entry;
        // 已完成但没产物：不再空转，交给调用方按「挑不到产物」报。
        final status = entry['status'];
        if (status is Map && status['completed'] == true) return entry;
      } else if (!queueProbed) {
        // 首次仍未就绪：顺手看一眼排了多少队（只为把超时文案写实，失败静默）。
        queueProbed = true;
        final remaining = await _queueRemaining(base, backend, token);
        if (remaining != null) diag['queueRemaining'] = remaining;
      }

      if (sw.elapsed >= jobTimeout) {
        final queued = diag['queueRemaining'];
        throw MediaGenException(
            MediaGenErrorKind.timeout,
            '${label}任务超时（预算 ${_budgetText(jobTimeout)}'
            '${queued is int && queued > 0 ? '，提交时前面还排着 $queued 个任务' : ''}'
            '，prompt_id $promptId）。下一步：到 ComfyUI 网页确认它是真在跑还是卡在'
            '加载权重；确实慢就在设置 → 媒体后端把「$label任务超时」调大，'
            '或降尺寸 / 减步数 / 换小模型再试');
      }
      await _sleep(interval, token);
      if (token.isCancelled) {
        throw const MediaGenException(MediaGenErrorKind.cancelled, '已取消');
      }
      final next = interval.inMilliseconds * 2;
      interval = Duration(
          milliseconds: next > pollMaxInterval.inMilliseconds
              ? pollMaxInterval.inMilliseconds
              : next);
    }
  }

  /// 预算的人话写法：亚秒级预算别印成"预算 0s"（测试与调试都会撞到这个，
  /// 印成 0s 用户只会以为我们没给预算）。
  String _budgetText(Duration d) {
    if (d.inMilliseconds < 1000) return '${d.inMilliseconds}ms';
    final s = d.inSeconds;
    if (s < 60) return '${s}s';
    final m = d.inMinutes;
    return d.inSeconds % 60 == 0 ? '$m 分钟' : '$m 分 ${d.inSeconds - m * 60} 秒';
  }

  /// 可被取消打断的等待：取消时立刻返回，让调用方在下一行折算成 cancelled。
  Future<void> _sleep(Duration d, CancelToken token) async {
    await Future.any<void>([
      Future<void>.delayed(d),
      token.whenCancel.then<void>((_) {}),
    ]);
  }

  /// `GET /history/{id}` 的 body 形如 `{"<prompt_id>": {outputs, status, prompt…}}`；
  /// 未就绪时是 `{}`（或旧版 404），返回 null 让调用方继续等。
  Map<String, dynamic>? _historyEntry(dynamic body, String promptId) {
    if (body is! Map || body.isEmpty) return null;
    final direct = body[promptId];
    if (direct is Map) return Map<String, dynamic>.from(direct);
    if (body.length == 1) {
      final only = body.values.first;
      if (only is Map) return Map<String, dynamic>.from(only);
    }
    return null;
  }

  /// 服务端真报的步数进度（`status.progress` 或 `status.messages` 里的 progress 项）。
  /// 两处都没有 → null，调用方**不许**编一个数。
  ({double value, double max})? _progressOf(Map<String, dynamic> entry) {
    final status = entry['status'];
    if (status is! Map) return null;
    final direct = _progressPair(status['progress']);
    if (direct != null) return direct;
    final messages = status['messages'];
    if (messages is List) {
      for (final m in messages.reversed) {
        if (m is List && m.length >= 2 && '${m[0]}' == 'progress') {
          final pair = _progressPair(m[1]);
          if (pair != null) return pair;
        }
      }
    }
    return null;
  }

  ({double value, double max})? _progressPair(dynamic raw) {
    if (raw is! Map) return null;
    final v = raw['value'];
    final m = raw['max'];
    if (v is num && m is num && m.toDouble() > 0) {
      return (value: v.toDouble(), max: m.toDouble());
    }
    return null;
  }

  /// 执行期报错（`status.status_str == 'error'` 或 messages 里的 execution_error）。
  ///
  /// 与 400 的区别：400 是"图没通过校验"，这里是"图跑起来了但节点内部炸了"
  /// （显存不够、模型文件缺失、上游输出类型不对）。两者都归 workflow，
  /// 因为**改图**才是出路，原样重试无效。
  MediaGenException? _executionErrorOf(Map<String, dynamic> entry) {
    final status = entry['status'];
    if (status is! Map) return null;
    final statusStr = _asText(status['status_str']);
    String? nodeMsg;
    final messages = status['messages'];
    if (messages is List) {
      for (final m in messages) {
        if (m is List &&
            m.length >= 2 &&
            '${m[0]}' == 'execution_error' &&
            m[1] is Map) {
          final d = m[1] as Map;
          nodeMsg = <String?>[
            '节点 ${_asText(d['node_id']) ?? '?'}',
            _asText(d['class_type']),
            _asText(d['exception_type']),
            _asText(d['exception_message']),
          ].whereType<String>().where((s) => s.isNotEmpty).join(' · ');
        }
      }
    }
    if (statusStr != 'error' && nodeMsg == null) return null;
    return MediaGenException(
        MediaGenErrorKind.workflow,
        'ComfyUI 跑这张图时报错：${nodeMsg ?? statusStr ?? '未知'}。'
        '下一步：在 ComfyUI 网页里手动跑一次同一张图，按红色节点定位'
        '（高频：模型文件缺失或改名、显存不够、上游输出类型不对）；'
        '原样重试同一张图通常无效');
  }

  /// `GET /prompt` 的 `queue_remaining`（只为把超时文案写实，任何失败返回 null）。
  Future<int?> _queueRemaining(
      String base, MediaBackend backend, CancelToken token) async {
    try {
      final resp = await _dio
          .get<dynamic>(
            '$base/prompt',
            options: Options(
              headers: _authHeaders(backend.apiKey),
              responseType: ResponseType.json,
              validateStatus: (_) => true,
              receiveTimeout: const Duration(seconds: 6),
            ),
            cancelToken: token,
          )
          .timeout(const Duration(seconds: 8));
      final data = resp.data;
      if (data is Map) {
        // 真机形状是 `{"exec_info": {"queue_remaining": N}}`（ComfyUI 官方），
        // 少数改版拍平成顶层 —— 两个位置都认，读不到就 null（文案里就不提排队）。
        final execInfo = data['exec_info'];
        if (execInfo is Map) {
          final n = _asInt(execInfo['queue_remaining']);
          if (n != null) return n;
        }
        return _asInt(data['queue_remaining']);
      }
    } catch (_) {
      // 静默：这只是诊断信息，不该因为它把任务弄失败。
    }
    return null;
  }

  // ---- 产物挑选与取件 --------------------------------------------------------

  /// 按 `workflow.outputNodeIds` 优先（只收这些节点的产物），为空则全节点扫；
  /// 按介质挑产物：**扫节点下所有键**，用**文件扩展名**判定介质；(type, subfolder,
  /// filename) 去重；上限 [limit] 件。
  ///
  /// 为什么不按 [kComfyuiOutputKeys] 的键取：见那张表上方的实测教训 —— 官方
  /// `SaveVideo` 把 mp4 挂在 `images` 键下，按键名取就会得到"任务完成但没有产物"，
  /// 而产物其实已在服务器上（用户视角 = 白等一分钟然后一无所获，最难查的一类坑）。
  List<_Artifact> _pickOutputs(
    Map outputs,
    MediaKind kind,
    List<String> outputNodeIds,
    int limit,
  ) {
    final exts = kComfyuiOutputExtensions[kind] ?? const <String>{};
    final preferred = kComfyuiOutputKeys[kind] ?? const ['images'];
    final scanIds = outputNodeIds.isNotEmpty ? outputNodeIds : outputs.keys;
    final out = <_Artifact>[];
    final seen = <String>{};

    void consider(Map node) {
      // 优先键先扫，再补扫其余键（键名不可信，但顺序影响同批次内的取舍偏好）。
      final keys = <String>[
        ...preferred.where(node.containsKey),
        ...node.keys.where((k) => !preferred.contains(k)),
      ];
      for (final key in keys) {
        final list = node[key];
        if (list is! List) continue;
        for (final item in list) {
          if (item is! Map) continue;
          final filename = _asText(item['filename']);
          if (filename == null || filename.isEmpty) continue;
          // 判据是扩展名，不是键名：这样 SaveVideo(images) 与未来的自定义保存
          // 节点都能被认出来；同时把"把 png 当视频返回"这种跨介质误收挡掉。
          if (!exts.contains(p.extension(filename).toLowerCase())) continue;
          final subfolder = _asText(item['subfolder']) ?? '';
          final type = _asText(item['type']) ?? 'output';
          if (!seen.add('$type/$subfolder/$filename')) continue;
          out.add(_Artifact(filename, subfolder, type));
          if (out.length >= limit) return;
        }
      }
    }

    for (final id in scanIds) {
      final node = outputs[id];
      if (node is! Map) continue;
      consider(node);
      if (out.length >= limit) return out;
    }
    return out;
  }

  /// `GET /view?filename=&subfolder=&type=output`（bytes）→ 落盘，返回本地绝对路径。
  Future<String> _download(
    String base,
    MediaBackend backend,
    CancelToken token,
    _Artifact artifact,
    Directory dir,
    int index,
    String promptId,
  ) async {
    Response<dynamic> resp;
    try {
      resp = await _dio
          .get<dynamic>(
            '$base/view',
            queryParameters: {
              'filename': artifact.filename,
              'subfolder': artifact.subfolder,
              'type': artifact.type,
            },
            options: Options(
              headers: _authHeaders(backend.apiKey),
              responseType: ResponseType.bytes,
              validateStatus: (_) => true,
              receiveTimeout: _viewTimeout, // 视频几十 MB：给足但也不是无限等
            ),
            cancelToken: token,
          )
          .timeout(_viewTimeout);
    } on TimeoutException {
      throw MediaGenException(
          MediaGenErrorKind.timeout,
          '取回产物超时（${artifact.filename}，预算 ${_viewTimeout.inSeconds}s）。'
              '下一步：文件已在服务端 output 目录里，可先在 ComfyUI 网页取用；'
              '手机侧请确认 Tailscale / 局域网没掉线再重试');
    } catch (e) {
      throw _mapError(e, token);
    }
    final code = resp.statusCode ?? 0;
    if (code != 200) {
      // 分型要准：502 是代理先答（瞬态，可重试），404 才是"文件不在 output 里"。
      if (code == 401 || code == 403) {
        throw MediaGenException(
            MediaGenErrorKind.unauthorized,
            '取回产物被拒（HTTP $code · ${artifact.filename}）：密钥不对。'
                '下一步：设置 → 媒体后端 → 密钥 重新填');
      }
      if (code == 502 || code == 503 || code == 504) {
        throw MediaGenException(
            MediaGenErrorKind.serverBusy,
            '取回产物时 ComfyUI 暂时不可用（HTTP $code · ${artifact.filename}）。'
                '下一步：等十几秒重试；文件已在服务端 output 目录里，'
                '也可以先在 ComfyUI 网页取用');
      }
      if (code >= 500) {
        throw MediaGenException(
            MediaGenErrorKind.server,
            '取回产物时 ComfyUI 报错（HTTP $code · ${artifact.filename}）。'
                '下一步：看 ComfyUI 控制台，或去 output 目录直接取件');
      }
      throw MediaGenException(
          MediaGenErrorKind.decode,
          '取回产物失败（HTTP $code · ${artifact.filename}）。下一步：确认该文件还在 '
              'ComfyUI 的 output 目录里（被清理或路径穿越被拒都会这样），必要时重跑');
    }
    final bytes = resp.data;
    if (bytes is! List<int> || bytes.isEmpty) {
      throw MediaGenException(
          MediaGenErrorKind.decode,
          '/view 返回空内容（${artifact.filename}）。下一步：确认 output 目录里这个'
              '文件非空（磁盘满 / 被删都会这样），必要时重跑');
    }
    final file = File(p.join(dir.path, _fileNameOf(artifact, index, promptId)));
    await file.writeAsBytes(bytes, flush: true);
    return file.path;
  }

  /// 本地文件名：保留服务端原始名（排障时能在 output 目录里对上号），追加
  /// 序号与 prompt_id 前 8 位防同名覆盖。
  String _fileNameOf(_Artifact a, int index, String? promptId) {
    final stem = p
        .basenameWithoutExtension(a.filename)
        .replaceAll(RegExp(r'[^A-Za-z0-9._-]'), '_');
    final ext = p.extension(a.filename);
    final tag = (promptId == null || promptId.isEmpty)
        ? ''
        : (promptId.length <= 8 ? promptId : promptId.substring(0, 8));
    final head = stem.isEmpty ? 'media' : stem;
    final name = tag.isEmpty
        ? '${head}_${index + 1}$ext'
        : '${head}_${index + 1}_$tag$ext';
    if (name.length <= 150) return name;
    final cut = head.length > 60 ? head.substring(0, 60) : head;
    return '${cut}_${index + 1}$ext';
  }

  // ---- history 回读（真实 seed / 模型名）------------------------------------

  /// 从 history 回读**真实 seed**：`extra_data.seed` → 回读图里 KSampler 的
  /// `seed`/`noise_seed` → 产物条目里的 seed。都拿不到返回 null，由调用方回落
  /// 到本次请求值并在 `meta['seedSource']` 里标明来源，不冒充服务端确认过。
  int? _readSeed(Map<String, dynamic> entry) {
    final extra = entry['extra_data'];
    if (extra is Map) {
      final s = _asInt(extra['seed']);
      if (s != null) return s;
    }
    final graph = _graphFromHistory(entry);
    if (graph != null) {
      for (final node in graph.values) {
        if (node is! Map) continue;
        final inputs = node['inputs'];
        if (inputs is! Map) continue;
        final s = _asInt(inputs['seed']) ?? _asInt(inputs['noise_seed']);
        if (s != null) return s;
      }
    }
    final outputs = entry['outputs'];
    if (outputs is Map) {
      for (final node in outputs.values) {
        if (node is! Map) continue;
        for (final key in const ['images', 'audio', 'videos', 'gifs']) {
          final list = node[key];
          if (list is! List) continue;
          for (final item in list) {
            if (item is Map) {
              final s = _asInt(item['seed']);
              if (s != null) return s;
            }
          }
        }
      }
    }
    return null;
  }

  /// 从 history 回读模型名（回读图里的 `ckpt_name` / `model_name` / `unet_name`）。
  String? _readModel(Map<String, dynamic> entry) {
    final graph = _graphFromHistory(entry);
    if (graph == null) return null;
    for (final node in graph.values) {
      if (node is! Map) continue;
      final inputs = node['inputs'];
      if (inputs is! Map) continue;
      for (final key in const ['ckpt_name', 'model_name', 'unet_name']) {
        final v = _asText(inputs[key]);
        if (v != null && v.isNotEmpty) return v;
      }
    }
    return null;
  }

  /// `history[prompt_id]['prompt']` 在 ComfyUI 里是
  /// `[编号, prompt_id, 节点图, extra_data, outputs]`；个别改版直接给图。
  Map<String, dynamic>? _graphFromHistory(Map<String, dynamic> entry) {
    final pack = entry['prompt'];
    if (pack is List) {
      for (final e in pack) {
        if (e is Map &&
            e.values.any(
                (v) => v is Map && v.containsKey('inputs'))) {
          return Map<String, dynamic>.from(e);
        }
      }
      return null;
    }
    if (pack is Map) return Map<String, dynamic>.from(pack);
    return null;
  }

  /// 尺寸回显：只在宽高都真写进节点时才拼 `WxH`（写进去了才算生效）。
  String? _sizeOf(
      Map<String, List<Object?>> applied, Map<String, dynamic> values) {
    final w = _asInt(applied['width']?[2]) ?? _asInt(values['width']);
    final h = _asInt(applied['height']?[2]) ?? _asInt(values['height']);
    if (w == null || h == null) return null;
    return '${w}x$h';
  }

  // ---- 上传（图生视频的入参）--------------------------------------------------

  /// `POST /upload/image`（multipart：字段 `image`、`type=input`、可选
  /// `subfolder`/`overwrite`）→ 服务端返回的 `name`，可直接喂 LoadImage。
  ///
  /// 不入单飞队列（本地小文件上传，常在 generate 之前被工具层单独调），
  /// 但在空闲时占住在飞槽位，让"停止"按钮也能掐掉一次大文件上传。
  Future<String> uploadImage(MediaBackend backend, String path,
      {String? subfolder, bool overwrite = false}) async {
    final base = backend.effectiveBaseUrl;
    if (base.isEmpty) {
      throw MediaGenException(
          MediaGenErrorKind.notConfigured,
          '后端「${backend.name}」未配置服务地址，无法上传入参图。'
              '下一步：设置 → 媒体后端 → 服务地址');
    }
    final file = File(path);
    if (!file.existsSync()) {
      throw MediaGenException(
          MediaGenErrorKind.decode,
          '待上传的本地图不存在：$path。下一步：先把它导出到应用目录'
              '（export_file 返回的路径）再作为 inputImagePaths 传入');
    }
    final form = FormData();
    form.fields
      ..add(const MapEntry('type', 'input'))
      ..add(MapEntry('overwrite', overwrite ? 'true' : 'false'));
    if (subfolder != null && subfolder.trim().isNotEmpty) {
      form.fields.add(MapEntry('subfolder', subfolder.trim()));
    }
    form.files.add(MapEntry(
        'image',
        await MultipartFile.fromFile(path,
            filename: p.basename(path), contentType: _mimeFor(path))));

    final token = CancelToken();
    final ownsSlot = _activeToken == null;
    if (ownsSlot) {
      _activeToken = token;
      _activeBaseUrl = base;
      _activeApiKey = backend.apiKey.trim();
    }
    try {
      final budget = backend.submitTimeout > _uploadFloor
          ? backend.submitTimeout
          : _uploadFloor;
      Response<dynamic> resp;
      try {
        resp = await _dio
            .post<dynamic>(
              '$base/upload/image',
              data: form, // FormData 自带 multipart 边界，别再手填 contentType
              options: Options(
                headers: _authHeaders(backend.apiKey),
                responseType: ResponseType.json,
                validateStatus: (_) => true,
                sendTimeout: budget,
                receiveTimeout: budget,
              ),
              cancelToken: token,
            )
            .timeout(budget);
      } on TimeoutException {
        throw MediaGenException(
            MediaGenErrorKind.timeout,
            '上传入参图超时（预算 ${budget.inSeconds}s）。下一步：把图压到 1024 边长'
                '以内再传，或确认网络没掉线');
      } catch (e) {
        throw _mapError(e, token);
      }
      final code = resp.statusCode ?? 0;
      if (code == 401 || code == 403) {
        throw MediaGenException(MediaGenErrorKind.unauthorized,
            '上传被拒（HTTP $code）：密钥不对。下一步：设置 → 媒体后端 → 密钥');
      }
      if (code == 413) {
        throw MediaGenException(MediaGenErrorKind.decode,
            '入参图过大被拒（HTTP 413）。下一步：把图压到 1024 边长以内再传');
      }
      if (code >= 400) {
        throw MediaGenException(
            MediaGenErrorKind.server,
            '上传入参图失败（HTTP $code）。下一步：确认 $base 是 ComfyUI 本体'
                '（默认 8188）且正在运行');
      }
      final data = resp.data;
      final name = data is Map ? _asText(data['name']) : null;
      if (name == null || name.isEmpty) {
        throw MediaGenException(
            MediaGenErrorKind.decode,
            '上传成功但响应里没有 name（拿到 ${data.runtimeType}）。'
                '下一步：确认 $base/upload/image 的响应没被反向代理改写');
      }
      return name;
    } finally {
      if (ownsSlot && identical(_activeToken, token)) {
        _activeToken = null;
        _activeBaseUrl = null;
        _activeApiKey = null;
      }
    }
  }

  /// multipart 里图片的 MIME（`DioMediaType` 是 dio 对 http_parser.MediaType 的
  /// 别名，不另引依赖）。认不出来回 null —— ComfyUI 只看 filename，缺 MIME
  /// 不影响入库，硬塞一个错的反而误导排障。
  static DioMediaType? _mimeFor(String path) {
    switch (p.extension(path).toLowerCase()) {
      case '.png':
        return DioMediaType('image', 'png');
      case '.jpg':
      case '.jpeg':
        return DioMediaType('image', 'jpeg');
      case '.webp':
        return DioMediaType('image', 'webp');
      case '.gif':
        return DioMediaType('image', 'gif');
      case '.bmp':
        return DioMediaType('image', 'bmp');
      default:
        return null;
    }
  }

  // ---- 取消通知（尽力而为，绝不抛）-------------------------------------------

  /// `POST /interrupt` 掐当前执行，`POST /queue {"clear": true}` 清排队。
  ///
  /// **仅取消路径**调用；两次请求都吞异常 —— 取消失败也必须让用户看到"已取消"，
  /// 不能让服务端不回话就把取消变成一次新报错。
  Future<void> _interruptAndClear(
      String base, String apiKey, String promptId) async {
    Options opts() => Options(
          headers: _authHeaders(apiKey),
          contentType: Headers.jsonContentType,
          responseType: ResponseType.json,
          validateStatus: (_) => true,
          connectTimeout: const Duration(seconds: 6),
          sendTimeout: const Duration(seconds: 6),
          receiveTimeout: const Duration(seconds: 6),
        );
    try {
      await _dio
          .post<dynamic>('$base/interrupt',
              data: {'prompt_id': promptId, 'client_id': clientId},
              options: opts())
          .timeout(_cancelNotifyTimeout);
    } catch (_) {
      // 静默：老版本 ComfyUI 的 /interrupt 不收 body，回 400 也无所谓。
    }
    if (!clearQueueOnCancel) return;
    try {
      await _dio
          .post<dynamic>('$base/queue',
              data: {'clear': true}, options: opts())
          .timeout(_cancelNotifyTimeout);
    } catch (_) {
      // 静默：清不掉队列不影响"这次已取消"的结论。
    }
  }

  // ---- 探活 / 能力探测 --------------------------------------------------------

  /// 两段式健康检查（照 `ImageGenHealth` 的口径）：
  /// ①先**免鉴权**打 `GET /system_stats` 测可达（把"没启动/没连网"与"密钥错"分开）；
  /// ②只有对方要求鉴权时才再带 Bearer 打一次。
  ///
  /// **绝不抛异常**：设置页绿灯/红灯直接消费返回值。
  Future<MediaHealth> checkHealth(MediaBackend backend) async {
    final base = backend.effectiveBaseUrl;
    if (base.isEmpty) {
      return const MediaHealth(
        reachable: false,
        authorized: false,
        systemOk: false,
        errorKind: MediaGenErrorKind.notConfigured,
        message: '未配置服务地址。下一步：设置 → 媒体后端 → 服务地址'
            '（ComfyUI 默认 http://<内网IP>:8188）',
      );
    }
    if (!backend.enabled) {
      return MediaHealth(
        reachable: false,
        authorized: false,
        systemOk: false,
        errorKind: MediaGenErrorKind.notConfigured,
        message: '后端「${backend.name}」未启用。下一步：设置 → 媒体后端里勾选启用',
      );
    }
    final anonymous = await _systemStats(base, '');
    if (anonymous.error != null) {
      final ex = anonymous.error!;
      return MediaHealth(
        reachable: false,
        authorized: false,
        systemOk: false,
        errorKind: ex.kind,
        message: ex.kind == MediaGenErrorKind.timeout
            ? '服务无响应（${_healthTimeout.inSeconds}s 超时）。下一步：确认 ComfyUI 已启动；'
                '用 Tailscale 地址时先确认手机已连同尾网'
            : ex.message,
      );
    }
    final key = backend.apiKey.trim();
    if (anonymous.status == 200) {
      return _healthFromStats(anonymous, authorized: true);
    }
    if (anonymous.status == 401 || anonymous.status == 403) {
      if (key.isEmpty) {
        return MediaHealth(
          reachable: true,
          authorized: false,
          systemOk: false,
          errorKind: MediaGenErrorKind.unauthorized,
          message: '服务可达但要求鉴权，而本后端没填密钥（HTTP ${anonymous.status}）。'
              '下一步：设置 → 媒体后端 → 密钥',
        );
      }
      final authed = await _systemStats(base, key);
      if (authed.error != null) {
        return MediaHealth(
          reachable: false,
          authorized: false,
          systemOk: false,
          errorKind: authed.error!.kind,
          message: '带密钥探活失败：${authed.error!.message}',
        );
      }
      if (authed.status == 401 || authed.status == 403) {
        return MediaHealth(
          reachable: true,
          authorized: false,
          systemOk: false,
          errorKind: MediaGenErrorKind.unauthorized,
          message: '服务可达，但 API key 无效（HTTP ${authed.status}）。'
              '下一步：重新签发密钥，或清空它（自建 ComfyUI 通常不校验）',
        );
      }
      return _healthFromStats(authed, authorized: true);
    }
    return MediaHealth(
      reachable: true,
      authorized: key.isEmpty,
      systemOk: false,
      errorKind: MediaGenErrorKind.server,
      message: '服务可达，但 /system_stats 返回 HTTP ${anonymous.status}。'
          '下一步：核对 $base 是不是 ComfyUI 本体（默认 8188），'
          '别指向前端静态站或反向代理',
    );
  }

  MediaHealth _healthFromStats(_Stats stats, {required bool authorized}) {
    final ok = _systemOk(stats.body);
    final device = _primaryDevice(stats.body);
    return MediaHealth(
      reachable: true,
      authorized: authorized,
      systemOk: ok,
      errorKind: ok ? null : MediaGenErrorKind.server,
      // 结构化字段给面板直显；中文 message 照旧留着给人看。
      deviceName: device.$1,
      vramBytes: device.$2,
      version: _versionOf(stats.body),
      message: ok
          ? '已连接：${_statsSummary(stats.body)}'
          : '服务可达，但 /system_stats 没给出 system/devices 字段。'
              '下一步：确认它是 ComfyUI 本体（版本太老会被判为不健康）',
    );
  }

  /// 能力探测（面板"能力矩阵"的数据源）。同样**绝不抛** —— 一切折算成 [MediaProbe]。
  ///
  /// `/object_info` 整包在装了一两百个自定义节点的机器上是几十 MB 量级，
  /// 移动端**绝不该整取**：这里按 [kComfyuiOutputClasses] 逐个
  /// `GET /object_info/<类名>`（每个几百字节，404/空对象＝没这个节点），
  /// 模型名单再单取一个 `GET /object_info/CheckpointLoaderSimple`。
  Future<MediaProbe> probe(MediaBackend backend) async {
    final base = backend.effectiveBaseUrl;
    if (base.isEmpty || !backend.enabled) {
      return MediaProbe(ok: false, message: (await checkHealth(backend)).message);
    }
    final key = backend.apiKey.trim();
    final stats = await _systemStats(base, key);
    if (stats.error != null) {
      return MediaProbe(ok: false, message: stats.error!.message);
    }
    if (stats.status == 401 || stats.status == 403) {
      return MediaProbe(
        ok: false,
        message: '鉴权失败（HTTP ${stats.status}），无法探测能力。'
            '下一步：设置 → 媒体后端 → 密钥 重新填（自建 ComfyUI 可清空）',
      );
    }
    if (stats.status != 200) {
      return MediaProbe(
        ok: false,
        message: '/system_stats 返回 HTTP ${stats.status}。'
            '下一步：核对 $base 是不是 ComfyUI 本体（默认 8188）',
      );
    }
    final device = _primaryDevice(stats.body);
    final caps = <MediaCapability>{};
    final foundNodes = <String>[];
    final missing = <String>[];
    for (final entry in kComfyuiOutputClasses.entries) {
      var hit = false;
      for (final cls in entry.value) {
        if (await _objectInfoHas(base, key, cls)) {
          hit = true;
          foundNodes.add(cls);
        }
      }
      if (hit) {
        caps.add(mediaCapabilityOf(entry.key));
      } else {
        missing.add('${mediaKindLabel(entry.key)}（缺 ${entry.value.join('/')}）');
      }
    }
    final models = await _checkpoints(base, key);
    final customCount = _customNodeCount(stats.body);
    final sb = StringBuffer('已连接：${_statsSummary(stats.body)}');
    if (caps.isNotEmpty) {
      sb.write(' · 能力：'
          '${caps.map((c) => mediaKindLabel(mediaKindOfCapability(c))).join('、')}');
    }
    if (missing.isNotEmpty) sb.write(' · 不支持：${missing.join('、')}');
    if (customCount != null) sb.write(' · 自定义节点 $customCount 个');
    if (models.isNotEmpty) sb.write(' · checkpoint ${models.length} 个');
    if (caps.isEmpty) {
      sb.write('。下一步：服务端一个保存节点都没有——确认 ComfyUI 已加载完节点，'
          '视频能力通常要另装 VideoHelperSuite');
    }
    return MediaProbe(
      ok: true,
      capabilities: caps.toList(),
      models: models,
      // 只回传与产物有关的节点名：/object_info 全量上千项，进 UI 只会拖死面板。
      nodes: foundNodes,
      deviceName: device.$1,
      vramBytes: device.$2,
      version: _versionOf(stats.body),
      // 服务端没给 custom_nodes 字段就是 null（真机 0.46.0 就不给），面板显示"未知"，
      // 填 0 会被读成"一个自定义节点都没装"——那是假话。
      customNodeCount: customCount,
      message: sb.toString(),
    );
  }

  // ---- 请求小工具 ------------------------------------------------------------

  Map<String, dynamic> _authHeaders(String apiKey) {
    final key = apiKey.trim();
    return {if (key.isNotEmpty) 'Authorization': 'Bearer $key'};
  }

  Future<_Stats> _systemStats(String base, String apiKey) async {
    try {
      final resp = await _dio
          .get<dynamic>(
            '$base/system_stats',
            options: Options(
              headers: _authHeaders(apiKey),
              responseType: ResponseType.json,
              validateStatus: (_) => true,
              connectTimeout: const Duration(seconds: 6),
              sendTimeout: const Duration(seconds: 6),
              receiveTimeout: const Duration(seconds: 8),
            ),
          )
          .timeout(_healthTimeout);
      final data = resp.data;
      return _Stats(
        resp.statusCode ?? 0,
        data is Map ? Map<String, dynamic>.from(data) : null,
        null,
      );
    } catch (e) {
      return _Stats(0, null, _mapError(e, null));
    }
  }

  /// 业务健康判据：`system` 或 `devices` 至少给一个（极老/魔改版只给 devices
  /// 也算活着 —— 别把能出图的服务判死）。
  bool _systemOk(Map<String, dynamic>? body) {
    if (body == null) return false;
    final system = body['system'];
    final devices = body['devices'];
    if (system is Map && system.isNotEmpty) return true;
    return devices is List && devices.isNotEmpty;
  }

  /// ComfyUI 版本号（`system.comfyui_version`）。没有就 null，不编。
  String? _versionOf(Map<String, dynamic>? body) {
    final system = body?['system'];
    return system is Map ? _asText(system['comfyui_version']) : null;
  }

  String _statsSummary(Map<String, dynamic>? body) {
    if (body == null) return 'ComfyUI';
    final system = body['system'];
    final version = _versionOf(body);
    final os = system is Map ? _asText(system['os']) : null;
    final device = _primaryDevice(body);
    final deviceText = device.$1 == null
        ? null
        : (device.$2 > 0
            ? '${device.$1} ${(device.$2 / (1024 * 1024 * 1024)).toStringAsFixed(1)}G'
            : device.$1);
    return <String?>[
      version != null ? 'ComfyUI $version' : 'ComfyUI',
      os,
      deviceText,
    ].where((s) => s != null && s.isNotEmpty).join(' · ');
  }

  /// `(设备名, 显存字节)`。ComfyUI 的 devices[] 形如
  /// `{name: "cuda:0 NVIDIA GeForce RTX 4090 : cudaMallocAsync", vram_total: …}`。
  (String?, int) _primaryDevice(Map<String, dynamic>? body) {
    final devices = body?['devices'];
    if (devices is! List || devices.isEmpty) return (null, 0);
    final first = devices.first;
    if (first is! Map) return (null, 0);
    final raw = _asText(first['name']);
    String? name;
    if (raw != null && raw.isNotEmpty) {
      // "cuda:0 NVIDIA GeForce RTX 4090 : cudaMallocAsync" → "NVIDIA GeForce RTX 4090"
      final parts = raw
          .split(':')
          .map((s) => s.trim())
          .where((s) => s.isNotEmpty)
          .toList();
      var picked = parts.isEmpty
          ? raw
          : (parts.length > 2 && _isAllocTag(parts.last)
              ? parts[parts.length - 2]
              : parts.last);
      picked = picked.replaceFirst(RegExp(r'^\d+\s+'), ''); // 去掉 "0 " 设备序号
      name = picked.isEmpty ? raw : picked;
    }
    final vram =
        _asInt(first['vram_total']) ?? _asInt(first['torch_vram_total']) ?? 0;
    return (name, vram);
  }

  /// ComfyUI 把分配器后缀拼在设备名尾巴（`… : cudaMallocAsync`）——认出来才切得干净。
  bool _isAllocTag(String s) {
    final t = s.toLowerCase();
    return t == 'cudamallocasync' ||
        t == 'cudamalloc' ||
        t == 'cuda' ||
        t == 'cpu' ||
        t.contains('malloc');
  }

  /// `GET /object_info/<类名>`：200 且非空对象＝服务端有这个节点。
  Future<bool> _objectInfoHas(String base, String apiKey, String cls) async {
    try {
      final resp = await _dio
          .get<dynamic>(
            '$base/object_info/$cls',
            options: Options(
              headers: _authHeaders(apiKey),
              responseType: ResponseType.json,
              validateStatus: (_) => true,
              receiveTimeout: const Duration(seconds: 8),
            ),
          )
          .timeout(_objectInfoTimeout);
      if ((resp.statusCode ?? 0) != 200) return false;
      final data = resp.data;
      return data is Map && data.isNotEmpty;
    } catch (_) {
      return false;
    }
  }

  /// checkpoint 名单（`/object_info/CheckpointLoaderSimple` 的 ckpt_name 候选）。
  /// ComfyUI 的 widget 形状是 `[[名字…], {default: …}]`，两种形状都认。
  Future<List<String>> _checkpoints(String base, String apiKey) async {
    try {
      final resp = await _dio
          .get<dynamic>(
            '$base/object_info/CheckpointLoaderSimple',
            options: Options(
              headers: _authHeaders(apiKey),
              responseType: ResponseType.json,
              validateStatus: (_) => true,
              receiveTimeout: const Duration(seconds: 10),
            ),
          )
          .timeout(_objectInfoTimeout);
      if ((resp.statusCode ?? 0) != 200) return const [];
      var info = resp.data;
      if (info is Map && info.length == 1 && info.values.first is Map) {
        info = info.values.first; // 有的版本回 {类名: {…}}
      }
      if (info is! Map) return const [];
      final input = info['input'];
      if (input is! Map) return const [];
      final required = input['required'];
      if (required is! Map) return const [];
      final ckpt = required['ckpt_name'];
      if (ckpt is! List) return const [];
      final list = (ckpt.isNotEmpty && ckpt.first is List)
          ? ckpt.first as List
          : ckpt;
      return list.whereType<String>().where((s) => s.isNotEmpty).toList();
    } catch (_) {
      return const [];
    }
  }

  /// 自定义节点数：只有 `/system_stats` 带 [kComfyuiCustomNodesField] 时才报
  /// （不同改版给不给不一定）。拿不到返回 null —— 面板显示"未知"，不编一个数。
  int? _customNodeCount(Map<String, dynamic>? body) {
    final raw = body?[kComfyuiCustomNodesField];
    if (raw is Map) return raw.length;
    if (raw is List) return raw.length;
    return null;
  }

  // ---- 错误折算 --------------------------------------------------------------

  /// 统一入口：先判 token（取消竞态里 dio 可能回出非 cancel 类型的异常，
  /// 但用户按了停止就该是"已取消"），再走 DioException 分型。
  MediaGenException _mapError(Object e, CancelToken? token) {
    if (token != null && token.isCancelled) {
      return const MediaGenException(MediaGenErrorKind.cancelled, '已取消');
    }
    if (e is MediaGenException) return e;
    if (e is DioException) return _fromDio(e);
    if (e is TimeoutException) {
      return const MediaGenException(
          MediaGenErrorKind.timeout,
          '请求超时。下一步：确认 ComfyUI 在跑且手机能访问该地址'
              '（用 Tailscale 地址时先连同尾网）');
    }
    return MediaGenException(
        MediaGenErrorKind.unreachable,
        '网络异常：$e。下一步：确认 ComfyUI 已启动、手机能访问该地址'
        '（Tailscale 地址要先连同尾网）');
  }

  /// DioException 全枚举 → 带「下一步动作」的中文文案
  /// （与 `ImageGenService._fromDio` 同口径，语境换成 ComfyUI）。
  MediaGenException _fromDio(DioException e) {
    if (CancelToken.isCancel(e)) {
      return const MediaGenException(MediaGenErrorKind.cancelled, '已取消');
    }
    final code = e.response?.statusCode ?? 0;
    final where = e.requestOptions.uri.path;
    switch (e.type) {
      case DioExceptionType.connectionTimeout:
      case DioExceptionType.sendTimeout:
      case DioExceptionType.receiveTimeout:
      // dio 存量别名（等同 receiveTimeout，仍枚举在类型里）。
      case DioExceptionType.transformTimeout:
        return MediaGenException(
            MediaGenErrorKind.timeout,
            '请求超时（$where）。下一步：浏览器打开 ComfyUI 界面确认它没卡在加载权重；'
                '用 Tailscale 地址时先确认手机已连同尾网');
      case DioExceptionType.connectionError:
        return const MediaGenException(
            MediaGenErrorKind.unreachable,
            '连不上 ComfyUI。下一步：确认服务已启动（默认端口 8188）；用 Tailscale 地址时'
                '手机 Tailscale 需已连接同尾网，用局域网地址时需与电脑同网段'
                '且防火墙放行该端口');
      case DioExceptionType.badResponse:
        if (code == 401 || code == 403) {
          return MediaGenException(
              MediaGenErrorKind.unauthorized,
              '鉴权失败（HTTP $code · $where）。下一步：设置 → 媒体后端 → 密钥 重新填，'
                  '自建 ComfyUI 也可直接清空密钥');
        }
        if (code == 404) {
          return MediaGenException(
              MediaGenErrorKind.server,
              '接口不存在（HTTP 404 · $where）。下一步：核对服务地址是否指向 ComfyUI '
                  '本体（默认 http://<内网IP>:8188），别填成前端页或反向代理');
        }
        if (code == 429) {
          return MediaGenException(
              MediaGenErrorKind.serverBusy,
              'ComfyUI 正忙（HTTP 429）。下一步：等队列里的任务跑完再提交，或先按停止');
        }
        if (code == 502 || code == 503 || code == 504) {
          // 网关类 5xx 多是反向代理/服务正在重启（Tailscale serve 重启、ComfyUI
          // 还在加载权重时前置 nginx 直接 502）—— 属瞬态，工具层可以重试。
          return MediaGenException(
              MediaGenErrorKind.serverBusy,
              'ComfyUI 暂时不可用（HTTP $code · $where，通常是服务正在重启或还在'
                  '加载模型）。下一步：等十几秒重试；持续这样就去开 ComfyUI 控制台'
                  '看它是不是崩了或还在载权重');
        }
        if (code >= 500) {
          return MediaGenException(
              MediaGenErrorKind.server,
              'ComfyUI 服务端错误（HTTP $code · $where）。下一步：看 ComfyUI 控制台的'
                  '异常栈（多为节点内部异常，原样重试通常还是失败）');
        }
        return MediaGenException(
            MediaGenErrorKind.server,
            'ComfyUI 返回 HTTP $code（$where）。下一步：浏览器打开同一地址复现，'
                '或先在媒体面板跑一次「测试连接」');
      case DioExceptionType.cancel:
        return const MediaGenException(MediaGenErrorKind.cancelled, '已取消');
      case DioExceptionType.badCertificate:
        return const MediaGenException(
            MediaGenErrorKind.unreachable,
            '证书校验失败（自签 HTTPS）。下一步：内网可改用 http:// 明文，'
                '或把服务端证书装进手机信任链');
      case DioExceptionType.unknown:
        return MediaGenException(
            MediaGenErrorKind.unreachable,
            '网络错误：${e.message ?? e.error ?? '未知'}。下一步：检查手机网络与 '
                'Tailscale 连接状态，再跑一次「测试连接」');
    }
  }

  // ---- 落盘目录 --------------------------------------------------------------

  /// 视频像素预算（2026-12-02 用户："十几分钟太久了"）。
  ///
  /// 默认只对**视频**生效，取 [kVideoPixelBudgetDefault]（≈1.25MP）：实测 1216×832
  /// （1.01MP）要 967 秒、512×512 要 200 秒，像素量就是等待时间本身；默认值刚好**容纳**
  /// 967 秒那一档，所以不会误伤现有流程，只挡模型把上游海报尺寸（甚至更大）整张搬来的
  /// 疯狂请求。要彻底关掉传 [kVideoPixelBudgetUnlimited]（大显存机器）。
  /// 这是安全阀不是配置项：真正的配置入口在媒体面板（改工作流），不放 app 端控制面。
  int? _videoBudget(MediaKind kind) =>
      kind == MediaKind.video ? kVideoPixelBudgetDefault : null;

  /// 落盘目录：`<文档目录>/<kind>/YYYYMMDD/`（与 image_gen 的 `imagegen/YYYYMMDD`
  /// 同级同构；应用私有目录，用户取件走卡片上的「存下载」）。先只增不删。
  static Future<Directory> _dayDir(MediaKind kind) async {
    final override = docsDirOverride;
    final docs = override != null
        ? await override()
        : await getApplicationDocumentsDirectory();
    final now = DateTime.now();
    final mm = now.month.toString().padLeft(2, '0');
    final dd = now.day.toString().padLeft(2, '0');
    final dir =
        Directory(p.join(docs.path, mediaKindName(kind), '${now.year}$mm$dd'));
    if (!dir.existsSync()) await dir.create(recursive: true);
    return dir;
  }
}

/// `/view` 的一条产物（对应 outputs 里的一个 `{filename, subfolder, type}`）。
class _Artifact {
  final String filename;
  final String subfolder;
  final String type;
  const _Artifact(this.filename, this.subfolder, this.type);
}

/// `/system_stats` 的一次应答（`status == 0` 且 `error != null` = 网络层失败）。
class _Stats {
  final int status;
  final Map<String, dynamic>? body;
  final MediaGenException? error;
  const _Stats(this.status, this.body, this.error);
}

// ---------------------------------------------------------------------------
// 脏值容错（ComfyUI 与设置页存进来的值什么都有：读不出来就当没有，不抛）
// ---------------------------------------------------------------------------

int? _asInt(dynamic raw) {
  if (raw is int) return raw;
  if (raw is double) return raw.round();
  if (raw is String) return int.tryParse(raw.trim());
  return null;
}

double? _asDouble(dynamic raw) {
  if (raw is double) return raw;
  if (raw is num) return raw.toDouble();
  if (raw is String) return double.tryParse(raw.trim());
  return null;
}

String? _asText(dynamic raw) {
  if (raw is String) return raw;
  if (raw == null) return null;
  return '$raw';
}
