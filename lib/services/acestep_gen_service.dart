/// ACE-Step 音乐后端适配器（X-Theater 自部署的常驻生乐服务）。
///
/// 契约（实测于 geekpro `E:\Work\X-Theater\runtime\acestep\server.py`，2026-12-01）：
///   POST /music   {mood*, seconds*(15..600), seed?, tags?, lyrics?, instrumental?,
///                  caption?, bpm?, ref_audio?, src_audio?, cover_strength?}
///                → {id, seconds, file, url, bytes, gen_seconds, model_seconds,
///                   warmup_seconds, seed, vram_peak_mb, task_type, mood, cover_strength}
///   GET  /music/{id}/file → 音频字节（audio/wav，实测 pcm_f32le 48kHz 立体声）
///   GET  /health  → {service, version, handler_ready, lm_ready, gen_count,
///                    init_error, uptime_seconds, vram:{gpu,vram_*_mb…}}
///   POST /unload  → 释放显存。**属服务端策略，客户端永不调**（见下文撤除记录）
///
/// 为什么单独开一个物种而不是塞进 `generic`：generic 走的是 Unsloth 的
/// `/v1/audio/run` 形状，字段名与端点全不一致 —— 硬塞只会得到 422/404，
/// 用户看到的是"配了但不通"，而不是"这个后端类型选错了"。
///
/// 三条本机实测数据决定了这个文件的三个设计：
/// 1. **首次 68.1s（其中 `warmup_seconds=42.07` 是权重从 CPU 上卡），热态 20.3s**
///    → 客户端的职责是把这段时间**如实显示**（meta 里带 `serverTiming`），不是替服务端
///      决定什么时候热模型。预热/释放显存都属服务端策略，本文件不提供（详见下文
///      "显存/预热：不归本文件管"一段，那里记着撤掉按钮的原因）。
/// 2. 服务是**同步**的（一次 POST 直到出片才返回）→ `receiveTimeout` 必须按
///    `seconds` 放大，且**不许**再叠任务级 timeout 掐它（双层超时会互相掐）。
/// 3. 16G 单卡靠**常驻不卸载**才有可用速度（峰值实测 6857MB）→ 本文件对服务端的写
///    操作只有 `POST /music` 一个，绝不在生成后调 `/unload`；取消也只掐自己的 HTTP。
library;

import 'dart:async';
import 'dart:io';

import 'package:dio/dio.dart';
import 'package:path/path.dart' as p;
import 'package:path_provider/path_provider.dart';

import '../models/media_backend.dart';
import 'package:flutter/foundation.dart' show debugPrint, visibleForTesting;

/// ACE-Step 常驻服务的默认端口（server.py 里写死 8190）。
const int kAceStepDefaultPort = 8190;

/// ACE-Step 的 `seconds` 合法区间（服务端 `ge=15, le=600`，越界直接 422）。
const int kAceStepMinSeconds = 15;
const int kAceStepMaxSeconds = 600;

class AceStepGenService {
  AceStepGenService({
    Dio? dio,
  }) : _dio = dio ??
            Dio(BaseOptions(
              connectTimeout: const Duration(seconds: 10),
              // 同步出片接口：这里不设 receiveTimeout，交给 _generate 按秒数放大。
              headers: {'Content-Type': 'application/json'},
            ));

  static final AceStepGenService instance = AceStepGenService();

  final Dio _dio;

  /// 测试注入：覆盖产物落盘根目录（真机走 path_provider）。
  @visibleForTesting
  static Future<Directory> Function()? docsDirOverride;

  CancelToken? _activeToken;

  bool get hasActive => _activeToken != null;

  /// 掐掉在飞请求。**不**通知服务端 unload —— 半成品留在服务侧，用户重试更快。
  void cancelActive() {
    _activeToken?.cancel('用户取消生乐');
    _activeToken = null;
  }

  // ------------------------------------------------------------------ 健康

  /// **绝不抛异常**：设置页红绿灯直接消费返回值。
  Future<MediaHealth> checkHealth(MediaBackend backend) async {
    final base = backend.effectiveBaseUrl;
    if (base.isEmpty) {
      return const MediaHealth(
        reachable: false,
        authorized: false,
        systemOk: false,
        message: '未填服务地址。下一步：填 ACE-Step 常驻服务地址，例如 '
            'http://<内网IP>:8190（跨网走 Tailscale 地址）',
        errorKind: MediaGenErrorKind.notConfigured,
      );
    }
    Response<dynamic> resp;
    try {
      resp = await _dio
          .get<dynamic>(
            '$base/health',
            options: Options(
              headers: _authHeaders(backend.apiKey),
              validateStatus: (_) => true,
              receiveTimeout: const Duration(seconds: 10),
            ),
          )
          .timeout(const Duration(seconds: 12));
    } catch (e) {
      final kind = _classify(e);
      return MediaHealth(
        reachable: kind != MediaGenErrorKind.unreachable,
        authorized: kind != MediaGenErrorKind.unauthorized,
        systemOk: false,
        message: '连不上 ACE-Step 服务（$base/health）。下一步：确认 '
            'E:\\Work\\X-Theater\\runtime\\acestep 的常驻服务在跑（'
            'server.py，默认端口 8190）',
        errorKind: kind,
      );
    }
    final code = resp.statusCode ?? 0;
    if (code == 401 || code == 403) {
      return MediaHealth(
        reachable: true,
        authorized: false,
        systemOk: false,
        message: '服务要求鉴权（HTTP $code）。下一步：在该后端填 API Key',
        errorKind: MediaGenErrorKind.unauthorized,
      );
    }
    if (code != 200) {
      return MediaHealth(
        reachable: true,
        authorized: true,
        systemOk: false,
        message: '服务异常（HTTP $code）。下一步：看服务器 server.err.log',
        errorKind: MediaGenErrorKind.server,
      );
    }
    final m = resp.data is Map ? resp.data as Map : const {};
    final vram = m['vram'] is Map ? m['vram'] as Map : const {};
    final initErr = (m['init_error'] ?? '').toString();
    final ready = m['handler_ready'] == true;
    final totalMb = (vram['vram_total_mb'] as num?)?.toDouble() ?? 0;
    final allocMb = (vram['vram_allocated_mb'] as num?)?.toDouble() ?? 0;
    final gpu = (vram['gpu'] ?? '').toString();
    final note = initErr.isNotEmpty
        ? '模型初始化失败：$initErr。下一步：看 server.log 的 traceback'
        : ready
            ? '已连接：ACE-Step ${m['version'] ?? ''} · 模型常驻显存 '
                '${allocMb.toStringAsFixed(0)}MB'
            : '已连接：ACE-Step ${m['version'] ?? ''} · 模型**尚未上卡**'
                '（首次生成要多等约 40 秒上卡）。预热归服务端，客户端不代劳 —— '
                '直接发 /乐 即可，慢的那段会在卡片上如实标出';
    return MediaHealth(
      reachable: true,
      authorized: true,
      systemOk: initErr.isEmpty && code == 200,
      message: gpu.isEmpty
          ? note
          : '$note · $gpu ${(totalMb / 1024).toStringAsFixed(1)}G',
      deviceName: gpu.isEmpty ? null : gpu,
      vramBytes: (totalMb * 1024 * 1024).toInt(),
      version: m['version']?.toString(),
    );
  }

  /// 能力探测：这个引擎只会音乐，**不许**因为"看起来是 AI 服务"就报图/视频能力。
  Future<MediaProbe> probe(MediaBackend backend) async {
    final h = await checkHealth(backend);
    if (!h.reachable) {
      return MediaProbe(
        ok: false,
        capabilities: const [],
        message: h.message,
      );
    }
    return MediaProbe(
      ok: true,
      capabilities: const [MediaCapability.music],
      models: const ['acestep-v15-turbo', 'acestep-5Hz-lm-1.7B', 'Qwen3-Embedding-0.6B'],
      deviceName: h.deviceName,
      vramBytes: h.vramBytes,
      message: 'ACE-Step 只出音乐；图片/视频请挂 ComfyUI 后端',
    );
  }

  // ---------------------------------------------------------- 显存/预热：不归本文件管
  //
  // 这里曾经有 warmup()（发一发 15 秒暖机请求）与 unload()（POST /unload），配套面板
  // 两个按钮。2026-12-01 全部撤除，理由是职责而不是省事：
  //   · **预热**本来就是服务端的职责 —— ACE-Step 自己记录 `warmup_seconds` 并随应答
  //     回传，客户端要做的只是把这段时间**如实显示**给用户（见 _generate 的 meta），
  //     而不是替它决定什么时候热；客户端自造暖机请求只是往共享队列里塞一条假作业。
  //   · **释放显存**是**跨用户**的破坏性动作：这台 16G 单卡可能正被别人出片，一点
  //     /unload 就把人家常驻的权重踢下卡，下一个人白等约 40 秒上卡。这类动作只能由
  //     服务端的策略（看门狗/管理员/显存水位）决定，不能放在任何一台客户端上。
  // 所以本文件对服务端的写操作**只有一个**：POST /music。/health 是只读探测，可留。

  // ------------------------------------------------------------------ 生成

  Future<MediaGenResult> generate({
    required MediaBackend backend,
    required MediaWorkflow workflow,
    required MediaKind kind,
    required MediaGenArgs args,
  }) async {
    final base = backend.effectiveBaseUrl;

    // ---- 配置闸：一条请求都不发 ----
    if (base.isEmpty) {
      throw MediaGenException(
          MediaGenErrorKind.notConfigured,
          '后端「${backend.name}」未填服务地址。下一步：设置 → 媒体后端 → 服务地址，'
              '填 ACE-Step 常驻服务（默认 http://<内网IP>:8190）');
    }
    if (!backend.enabled) {
      throw MediaGenException(MediaGenErrorKind.notConfigured,
          '后端「${backend.name}」未启用。下一步：在媒体后端面板勾选启用');
    }
    if (backend.kind != MediaBackendKind.acestep) {
      throw MediaGenException(
          MediaGenErrorKind.notConfigured,
          '后端「${backend.name}」类型是 ${mediaBackendKindName(backend.kind)}，'
              '不该由 ACE-Step 适配器执行。下一步：检查该后端的「类型」');
    }
    if (kind != MediaKind.music) {
      throw MediaGenException(
          MediaGenErrorKind.workflow,
          'ACE-Step 只能出音乐（收到 ${mediaKindLabel(kind)}）。'
          '下一步：图片/视频换挂 ComfyUI 后端，或用 workflow 参数点名一条 '
          'comfyui 的配方');
    }
    if (workflow.backendId != backend.id) {
      throw MediaGenException(
          MediaGenErrorKind.workflow,
          '工作流「${workflow.name}」属于后端 ${workflow.backendId}，与提交的后端 '
              '${backend.id}（${backend.name}）不符。下一步：换一条挂在该后端下的配方');
    }
    if (args.prompt.trim().isEmpty) {
      throw MediaGenException(MediaGenErrorKind.workflow,
          '缺少曲风/情绪描述（mood 必填）。下一步：`/乐 温暖治愈的深夜学习` 这样给一句话');
    }

    // ---- 参数折算（**夹取**而不是甩锅：422 对用户是天书）----
    final preset = <String, dynamic>{
      ...backend.defaults,
      // 配方的音乐档预设（面板「预设 JSON」里键写 music 即生效）。
      ...workflow.presets['music'] ?? const <String, dynamic>{},
    };
    int clampSeconds(double? v, {required int dflt}) {
      final raw = (v ?? (preset['seconds'] as num?)?.toDouble() ?? dflt.toDouble())
          .round();
      if (raw < kAceStepMinSeconds || raw > kAceStepMaxSeconds) {
        debugPrint('[Media] acestep seconds 夹取 $raw → '
            '${raw.clamp(kAceStepMinSeconds, kAceStepMaxSeconds)}（服务端限 15..600）');
      }
      return raw.clamp(kAceStepMinSeconds, kAceStepMaxSeconds);
    }

    final seconds = clampSeconds(args.durationSec, dflt: 30);
    final body = <String, dynamic>{
      // mood 是必填的"情绪/场景"，caption 是自然语言主描述：用户只说了一句时，
      // 两个都喂同一句最稳（服务端缺省 caption 时也回落到 mood）。
      'mood': args.prompt.trim(),
      'caption': args.prompt.trim(),
      'seconds': seconds,
      'instrumental': (args.lyrics ?? '').trim().isEmpty,
    };
    final tags = (preset['tags'] ?? '').toString();
    if (tags.isNotEmpty) body['tags'] = tags;
    if ((args.lyrics ?? '').trim().isNotEmpty) body['lyrics'] = args.lyrics!.trim();
    if (args.seed != null) body['seed'] = args.seed;
    final bpm = (preset['bpm'] as num?)?.toInt();
    if (bpm != null) {
      if (bpm < 30 || bpm > 300) {
        debugPrint('[Media] acestep bpm 越界 $bpm，已忽略（服务端限 30..300）');
      } else {
        body['bpm'] = bpm;
      }
    }

    final token = CancelToken();
    _activeToken = token;
    final t0 = DateTime.now();
    try {
      args.onProgress?.call(0.05, 1.0);
      Response<dynamic> resp;
      try {
        resp = await _dio
            .post<dynamic>(
              '$base/music',
              data: body,
              options: Options(
                headers: _authHeaders(backend.apiKey),
                validateStatus: (_) => true,
                // 同步接口按时长给预算：15s 曲子实测 20~68s，600s 曲子要分钟级。
                receiveTimeout: _budgetFor(seconds),
              ),
              cancelToken: token,
            )
            .timeout(_budgetFor(seconds));
      } on TimeoutException {
        throw MediaGenException(
            MediaGenErrorKind.timeout,
            '生乐超时（目标 ${seconds}s，预算 ${_budgetFor(seconds).inSeconds}s）。'
            '下一步：稍后再发一次（服务端可能正在上卡/排别人的队）；持续超时去服务器看 '
            'server.log 是否卡在加载 —— 显存与预热是服务端侧要查的事');
      } catch (e) {
        throw _mapError(e, token);
      }

      final code = resp.statusCode ?? 0;
      if (code == 422) {
        // FastAPI 会把校验错误原样吐回来（实测：`seconds 应 ≥15`），照抄给用户最省事。
        throw MediaGenException(MediaGenErrorKind.workflow,
            '参数被服务拒绝：${_brief(resp.data)}。下一步：把时长调到 15~600 秒之间');
      }
      if (code == 401 || code == 403) {
        throw MediaGenException(MediaGenErrorKind.unauthorized,
            '服务要求鉴权（HTTP $code）。下一步：在该后端填 API Key（若服务配了 ACE_REF_KEY）');
      }
      if (code >= 500) {
        throw MediaGenException(
            MediaGenErrorKind.server,
            'ACE-Step 服务内部错误（HTTP $code）：${_brief(resp.data)}。'
            '下一步：看服务器 server.err.log。显存不足要在**服务端**侧解（让位策略、'
            '缩规模、错开队列）—— 客户端不提供释放显存，那会影响同一台机器上的其他人');
      }
      if (code != 200) {
        throw MediaGenException(MediaGenErrorKind.server,
            '生乐失败（HTTP $code）：${_brief(resp.data)}');
      }
      final m = resp.data is Map ? resp.data as Map : const {};
      final id = (m['id'] ?? '').toString();
      final urlPath = (m['url'] ?? '').toString();
      if (id.isEmpty || urlPath.isEmpty) {
        throw MediaGenException(MediaGenErrorKind.decode,
            '服务没回产物位置（响应键：${m.keys.join(',')}）。'
            '下一步：确认服务端是 server.py 的 /music 契约（含 id/url 字段）');
      }
      args.onProgress?.call(0.8, 1.0);

      // ---- 取件 ----
      final dir = await _dayDir();
      final serverFile = (m['file'] ?? '').toString();
      final ext = (() {
        final e = p.extension(serverFile).toLowerCase();
        return (e.isEmpty || e.length > 5) ? '.wav' : e;
      })();
      final dest = p.join(
          dir.path, 'acestep_${DateTime.now().millisecondsSinceEpoch}_$id$ext');
      Response<dynamic> file;
      try {
        file = await _dio
            .get<dynamic>(
              '$base$urlPath',
              options: Options(
                headers: _authHeaders(backend.apiKey),
                responseType: ResponseType.bytes,
                validateStatus: (_) => true,
                receiveTimeout: const Duration(seconds: 180),
              ),
              cancelToken: token,
            )
            .timeout(const Duration(seconds: 190));
      } on TimeoutException {
        throw MediaGenException(MediaGenErrorKind.timeout,
            '取回音频超时。下一步：文件已在服务端 ${serverFile.isEmpty ? 'out 目录' : serverFile}，'
                '可先从服务器取用；手机侧确认 Tailscale 没掉线');
      } catch (e) {
        throw _mapError(e, token);
      }
      if ((file.statusCode ?? 0) != 200) {
        throw MediaGenException(
            MediaGenErrorKind.decode,
            '取回音频失败（HTTP ${file.statusCode}）。下一步：确认服务端 out 目录里 '
                '${p.basename(serverFile)} 还在');
      }
      final bytes = (file.data is List) ? (file.data as List).cast<int>() : const <int>[];
      if (bytes.isEmpty) {
        throw MediaGenException(MediaGenErrorKind.decode,
            '服务回了 0 字节的音频。下一步：重跑一次；持续如此请看 server.log');
      }
      await File(dest).writeAsBytes(bytes, flush: true);
      args.onProgress?.call(1.0, 1.0);

      final ms = DateTime.now().difference(t0).inMilliseconds;
      final warnings = <String>[];
      if ((args.negative ?? '').trim().isNotEmpty) {
        // ACE-Step 没有 negative 通道，静默丢掉等于骗用户"过滤词生效了"。
        warnings.add('该后端无「负向提示词」通道，negative 未生效');
      }
      if (args.count != null && args.count! > 1) {
        warnings.add('该后端一次只出 1 条，count 未生效');
      }
      if (args.width != null || args.height != null || args.fps != null) {
        warnings.add('尺寸/帧率对音乐无意义，已忽略');
      }

      debugPrint('[Media] acestep generate ok: ${seconds}s 音频 ${(ms / 1000).toStringAsFixed(1)}s '
          'warmup_seconds=${m['warmup_seconds']} model_seconds=${m['model_seconds']} '
          'peak=${m['vram_peak_mb']}MB -> $dest');

      return MediaGenResult(
        paths: [dest],
        kind: MediaKind.music,
        backendId: backend.id,
        workflowId: workflow.id,
        seed: (m['seed'] as num?)?.toInt() ?? args.seed,
        durationSec: (m['seconds'] as num?)?.toDouble() ?? seconds.toDouble(),
        ms: ms,
        model: 'ACE-Step 1.5',
        meta: {
          'endpoint': '/music',
          // 实际发出去的语义参数：绑定/夹取出错时唯一看得见的地方（照 ComfyUI 的
          // `applied` 纪律 —— 参数没生效必须让用户看见，不许静默）。
          'applied': {
            'mood': body['mood'],
            'seconds': seconds,
            if (body.containsKey('tags')) 'tags': body['tags'],
            if (body.containsKey('lyrics')) 'lyrics': body['lyrics'],
            if (body.containsKey('bpm')) 'bpm': body['bpm'],
            'instrumental': body['instrumental'],
          },
          'serverTiming': {
            'gen_seconds': m['gen_seconds'],
            'model_seconds': m['model_seconds'],
            'warmup_seconds': m['warmup_seconds'],
          },
          'vramPeakMb': m['vram_peak_mb'],
          'taskType': m['task_type'],
          'responseKeys': m.keys.toList(),
          'serverFile': serverFile,
        },
        warnings: warnings,
      );
    } finally {
      if (_activeToken == token) _activeToken = null;
    }
  }

  // ---------------------------------------------------------------- 内部件

  /// 同步出片接口的预算：目标时长的 6 倍再加 120 秒兜冷启动（实测 15s 曲子冷 68s、
  /// 热 20s；留足加载与显存换页的余量，但仍**不是无限等**）。
  Duration _budgetFor(int seconds) =>
      Duration(seconds: (seconds * 6 + 180).clamp(300, 2400));

  Map<String, String> _authHeaders(String? key) =>
      (key == null || key.isEmpty) ? const {} : {'Authorization': 'Bearer $key'};

  String _brief(dynamic data) {
    final s = data is String ? data : '$data';
    return s.length > 300 ? '${s.substring(0, 300)}…' : s;
  }

  MediaGenErrorKind _classify(Object e) {
    if (e is DioException) {
      switch (e.type) {
        case DioExceptionType.connectionTimeout:
        case DioExceptionType.sendTimeout:
        case DioExceptionType.receiveTimeout:
        case DioExceptionType.connectionError:
          return MediaGenErrorKind.unreachable;
        case DioExceptionType.cancel:
          return MediaGenErrorKind.cancelled;
        case DioExceptionType.badResponse:
          final c = e.response?.statusCode ?? 0;
          if (c == 401 || c == 403) return MediaGenErrorKind.unauthorized;
          if (c == 429 || c == 503) return MediaGenErrorKind.serverBusy;
          return MediaGenErrorKind.server;
        default:
          return MediaGenErrorKind.server;
      }
    }
    if (e is TimeoutException) return MediaGenErrorKind.timeout;
    return MediaGenErrorKind.server;
  }

  MediaGenException _mapError(Object e, CancelToken token) {
    if (e is MediaGenException) return e;
    if (token.isCancelled) {
      return const MediaGenException(
          MediaGenErrorKind.cancelled, '生乐已取消（服务端半成品保留，重试更快）');
    }
    final kind = _classify(e);
    final msg = switch (kind) {
      MediaGenErrorKind.unreachable =>
        '连不上 ACE-Step 服务。下一步：确认服务器 server.py 在跑、地址端口（默认 8190）'
            '与 Tailscale/局域网没掉线',
      MediaGenErrorKind.unauthorized => '服务要求鉴权。下一步：在该后端填 API Key',
      MediaGenErrorKind.serverBusy => '服务忙（排队/占用）。下一步：稍等半分钟再发',
      MediaGenErrorKind.timeout =>
          '生乐超时。下一步：稍后再发一次；若每条都超时，那是服务端显存/排队问题，'
          '需在服务器侧处理',
      _ => '请求异常：$e',
    };
    return MediaGenException(kind, msg);
  }

  /// 产物落当天目录，与 ComfyUI/Unsloth 同一棵树（卡片与"存下载/另存"只认一处）。
  Future<Directory> _dayDir() async {
    final override = docsDirOverride;
    final docs = override != null
        ? await override()
        : await getApplicationDocumentsDirectory();
    final now = DateTime.now();
    final stamp = '${now.year}-'
        '${now.month.toString().padLeft(2, '0')}-'
        '${now.day.toString().padLeft(2, '0')}';
    final dir = Directory(p.join(docs.path, 'media', 'music', stamp));
    await dir.create(recursive: true);
    return dir;
  }
}
