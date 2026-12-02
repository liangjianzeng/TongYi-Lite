import 'dart:async';
import 'dart:io';

import 'package:flutter/material.dart';
import 'package:video_player/video_player.dart';

import '../services/device_files_service.dart';

/// 视频产物在 app 内播放：气泡里内联小播放器 + 点击全屏。
///
/// 为什么以前不能播（2026-12-01 用户问"视频为何不能直接 app 里预览播放？"）：
/// 音频早就用 `audioplayers` 在应用内播放（见 agent_workflow.dart 的 `_sharedPlayer`），
/// 视频分支却只有一枚 `用系统播放器打开` 按钮 —— `DeviceFilesService.openFile`
/// 把 mp4 甩给外部播放器。于是"图能看、乐能听、视只能跳出去"；再加上视频一单要跑
/// 十几分钟，卡片长时间不动 + 没有可播的东西，用户只能理解成"没生成"。
///
/// 三条设计约束：
///  1. **控制器只在卡片自己这一条路径上创建**，且"点击播放时才 init" —— 会话里可能
///     有多张视频卡，构造即 init 会在滚动列表里同时拉起 N 个解码器。
///  2. **任何失败都退回系统播放器**，而不是给用户一个转圈的死控件：video_player
///     原生插件没就绪、编码不支持、文件被清理，都显示原因 + 「用系统播放器打开」。
///  3. 只读本地文件路径（`MediaGenResult.paths` 落下来的设备绝对路径），不走网络，
///     因此不需要网络权限、也不受后端是否在线影响。
const double kVideoInlineControlsMinWidth = 36;

/// 解码器初始化预算。`VideoPlayerController.initialize()` 是等原生侧回调，
/// **可能永远不返回**（插件未就绪、解码器卡死、文件被别的进程占着）；不加这个
/// 预算，卡片会永远停在转圈 —— widget test 用挂起的 MethodChannel 一戳就现形。
/// 超预算一律按"播放失败"处理：说明原因 + 退回系统播放器。
const Duration kVideoInitBudget = Duration(seconds: 8);

/// 全屏播放（黑色遮罩，与 [showImagePreview] 同一套观感）。
Future<void> showVideoPreview(BuildContext context, String path) async {
  if (path.isEmpty) return;
  await showDialog<void>(
    context: context,
    barrierColor: Colors.black.withValues(alpha: 0.92),
    builder: (_) => _VideoFullscreen(path: path),
  );
}

/// 气泡内的内联播放器：画面 + 播放/暂停 + 进度条 + 时间 + 全屏。
class VideoInlinePlayer extends StatefulWidget {
  const VideoInlinePlayer({
    super.key,
    required this.path,
    this.compact = false,
  });

  final String path;

  /// 紧凑模式：只给播放条，不显示画面（用于卡片已经放了封面/信息的场合）。
  final bool compact;

  @override
  State<VideoInlinePlayer> createState() => _VideoInlinePlayerState();
}

class _VideoInlinePlayerState extends State<VideoInlinePlayer> {
  VideoPlayerController? _c;
  bool _ready = false;
  bool _playing = false;
  bool _failed = false;
  bool _starting = false;
  String? _error;
  // VideoPlayerController 是 ValueNotifier：`addListener` 返回 void，不能当订阅存。
  // 进度/时间都由 ValueListenableBuilder 自己刷，这个监听**只**用来"播完把按钮
  // 从暂停复位回播放"，且必须存住同一个函数引用才能在 dispose 里摘掉。
  VoidCallback? _onTick;

  /// "点了但还没画面"。判据里带 _starting 而不是只看 _c：控制器赋值发生在异步体里，
  /// 只看 _c 会让按钮在起播期间停在播放三角上，用户以为没点到（真机上是十几秒的空等）。
  bool get _busyStarting =>
      (_starting || (_c != null && !_ready)) && !_failed && !_playing;

  @override
  void didUpdateWidget(covariant VideoInlinePlayer oldWidget) {
    super.didUpdateWidget(oldWidget);
    // 换文件（重生成出新产物）必须整体重置：留着上一次的 _failed，新片子会被
    // 旧的"应用内播放失败"文案盖住 —— 调用方虽然用了 ValueKey 兜住，但组件不该
    // 依赖调用方记得加 key。
    if (oldWidget.path != widget.path) _reset();
  }

  void _reset() {
    final c = _c, h = _onTick;
    if (c != null && h != null) c.removeListener(h);
    _onTick = null;
    c?.dispose();
    setState(() {
      _c = null;
      _ready = false;
      _playing = false;
      _starting = false;
      _failed = false;
      _error = null;
    });
  }

  Future<void> _toggle() async {
    var c = _c;
    if (_busyStarting) return; // 连点不重复起播
    setState(() => _starting = true);
    try {
      if (c == null) {
        c = VideoPlayerController.file(
          // 本地文件；不给网络地址，避免误走 HTTP 通道。
          _asFile(widget.path),
        );
        _c = c;
        await c.initialize().timeout(kVideoInitBudget);
        if (!mounted) return;
        setState(() => _ready = true);
        _listen(c);
      }
      if (c.value.isPlaying) {
        await c.pause();
        if (mounted) setState(() => _playing = false);
      } else {
        // 播完后再点，从头放（与音乐卡的行为一致）。
        if (c.value.position >= c.value.duration && c.value.duration > Duration.zero) {
          await c.seekTo(Duration.zero);
        }
        await c.play();
        if (mounted) setState(() => _playing = true);
      }
    } catch (e) {
      // 初始化失败多半是原生插件/编码问题：留一条能自证的路，再退回系统播放器。
      if (!mounted) return;
      setState(() {
        _failed = true;
        _error = '$e';
      });
      // dispose() 是同步 void（video_player 2.9.2），不能 await / catchError。
      _c?.dispose();
      if (mounted) setState(() => _c = null);
    } finally {
      // 沙漏必须灭：超时/异常路径上留着它，按钮就永久停在"正在起播"上骗人。
      if (mounted) setState(() => _starting = false);
    }
  }

  void _listen(VideoPlayerController c) {
    // 先摘掉上一个（防重复挂接：_toggle 失败重试会再走一次这里）。
    final old = _onTick;
    if (old != null) c.removeListener(old);
    void tick() {
      if (!mounted) return;
      // 播完自动收起"播放中"态，省得按钮停在暂停图标上骗人。
      final done = c.value.duration > Duration.zero &&
          c.value.position >= c.value.duration &&
          !c.value.isPlaying;
      if (_playing && done) setState(() => _playing = false);
    }

    _onTick = tick;
    c.addListener(tick);
  }

  Future<void> _seek(double v) async {
    final c = _c;
    if (c == null || !c.value.isInitialized) return;
    final total = c.value.duration.inMilliseconds;
    if (total <= 0) return;
    await c.seekTo(Duration(
        milliseconds: (v * total).round().clamp(0, total)));
  }

  @override
  void dispose() {
    final c = _c, h = _onTick;
    if (c != null && h != null) c.removeListener(h);
    _onTick = null;
    c?.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final c = _c;
    if (_failed) {
      return Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(
            '应用内播放失败：${_error ?? '未知原因'}（可先用系统播放器打开）',
            style: TextStyle(fontSize: 10.5, height: 1.25, color: Colors.orange.shade800),
          ),
          _SystemFallback(path: widget.path),
        ],
      );
    }
    final showFrame =
        c != null && _ready && c.value.isInitialized && !widget.compact;
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        if (showFrame)
          GestureDetector(
            onTap: () => showVideoPreview(context, widget.path),
            child: ClipRRect(
              borderRadius: BorderRadius.circular(6),
              child: AspectRatio(
                aspectRatio: c.value.aspectRatio == 0 ? 16 / 9 : c.value.aspectRatio,
                child: VideoPlayer(c),
              ),
            ),
          ),
        if (showFrame) const SizedBox(height: 4),
        Row(
          children: [
            IconButton(
              onPressed: _busyStarting ? null : _toggle,
              visualDensity: VisualDensity.compact,
              constraints: const BoxConstraints(
                  minWidth: kVideoInlineControlsMinWidth,
                  minHeight: kVideoInlineControlsMinWidth),
              icon: Icon(_busyStarting
                  ? Icons.hourglass_top
                  : (_playing ? Icons.pause : Icons.play_arrow), size: 22),
              tooltip: _playing ? '暂停' : '播放',
            ),
            Expanded(
              child: _ready && c != null && c.value.duration > Duration.zero
                  ? ValueListenableBuilder<VideoPlayerValue>(
                      valueListenable: c,
                      builder: (_, v, __) => Slider(
                        min: 0,
                        max: v.duration.inMilliseconds.toDouble(),
                        value: v.position.inMilliseconds
                            .clamp(0, v.duration.inMilliseconds)
                            .toDouble(),
                        onChanged: _seek,
                      ),
                    )
                  : const LinearProgressIndicator(minHeight: 4),
            ),
            const SizedBox(width: 6),
            Text(
              c != null && _ready
                  ? '${_fmt(c.value.position)}/${_fmt(c.value.duration)}'
                  : '--:--/--:--',
              style: TextStyle(fontSize: 10.5, color: Colors.grey.shade600),
            ),
            IconButton(
              onPressed: () => showVideoPreview(context, widget.path),
              visualDensity: VisualDensity.compact,
              constraints: const BoxConstraints(
                  minWidth: kVideoInlineControlsMinWidth,
                  minHeight: kVideoInlineControlsMinWidth),
              icon: const Icon(Icons.fullscreen, size: 20),
              tooltip: '全屏',
            ),
          ],
        ),
      ],
    );
  }
}

/// 兜底：把文件交给系统播放器（原视频卡唯一的那枚按钮，保留）。
class _SystemFallback extends StatelessWidget {
  const _SystemFallback({required this.path});

  final String path;

  @override
  Widget build(BuildContext context) {
    return Align(
      alignment: Alignment.centerLeft,
      child: TextButton.icon(
        onPressed: () async {
          try {
            await DeviceFilesService.instance.openFile(path);
          } catch (e) {
            if (context.mounted) {
              ScaffoldMessenger.of(context).showSnackBar(
                  SnackBar(content: Text('打开失败：$e（可先存下载再打开）')));
            }
          }
        },
        icon: const Icon(Icons.play_circle_outline, size: 16),
        label: const Text('用系统播放器打开', style: TextStyle(fontSize: 11)),
      ),
    );
  }
}

class _VideoFullscreen extends StatefulWidget {
  const _VideoFullscreen({required this.path});

  final String path;

  @override
  State<_VideoFullscreen> createState() => _VideoFullscreenState();
}

class _VideoFullscreenState extends State<_VideoFullscreen> {
  VideoPlayerController? _c;
  bool _failed = false;
  String? _error;
  bool _controlsVisible = true;
  Timer? _hideTimer;

  @override
  void initState() {
    super.initState();
    _start();
  }

  Future<void> _start() async {
    try {
      final c = VideoPlayerController.file(_asFile(widget.path));
      await c.initialize().timeout(kVideoInitBudget);
      await c.play();
      if (!mounted) {
        await c.dispose();
        return;
      }
      setState(() => _c = c);
      _autoHide();
    } catch (e) {
      if (!mounted) return;
      setState(() {
        _failed = true;
        _error = '$e';
      });
    }
  }

  void _autoHide() {
    _hideTimer?.cancel();
    setState(() => _controlsVisible = true);
    _hideTimer = Timer(const Duration(seconds: 3), () {
      if (mounted) setState(() => _controlsVisible = false);
    });
  }

  @override
  void dispose() {
    _hideTimer?.cancel();
    _c?.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final c = _c;
    return Material(
      color: Colors.black,
      child: SafeArea(
        child: Column(
          children: [
            Row(
              children: [
                IconButton(
                  onPressed: () => Navigator.of(context).pop(),
                  icon: const Icon(Icons.close, color: Colors.white),
                  tooltip: '关闭',
                ),
                const Spacer(),
                if (_c != null)
                  Text(_fmt(_c!.value.position),
                      style: const TextStyle(color: Colors.white70)),
                const SizedBox(width: 12),
              ],
            ),
            Expanded(
              child: Center(
                child: _failed
                    ? Padding(
                        padding: const EdgeInsets.all(24),
                        child: Column(
                          mainAxisAlignment: MainAxisAlignment.center,
                          children: [
                            Text('无法播放：${_error ?? '未知原因'}',
                                textAlign: TextAlign.center,
                                style: const TextStyle(color: Colors.white)),
                            const SizedBox(height: 12),
                            _SystemFallback(path: widget.path),
                          ],
                        ),
                      )
                    : (c == null || !c.value.isInitialized
                        ? const CircularProgressIndicator(color: Colors.white54)
                        : GestureDetector(
                            onTap: _autoHide,
                            child: AspectRatio(
                              aspectRatio: c.value.aspectRatio == 0
                                  ? 16 / 9
                                  : c.value.aspectRatio,
                              child: VideoPlayer(c),
                            ),
                          )),
              ),
            ),
            if (_c != null && _controlsVisible)
              Padding(
                padding: const EdgeInsets.fromLTRB(12, 0, 12, 12),
                child: Row(
                  children: [
                    ValueListenableBuilder<VideoPlayerValue>(
                      valueListenable: _c!,
                      builder: (_, v, __) => IconButton(
                        onPressed: () async {
                          if (v.isPlaying) {
                            await _c!.pause();
                          } else {
                            await _c!.play();
                          }
                          _autoHide();
                        },
                        icon: Icon(v.isPlaying ? Icons.pause : Icons.play_arrow,
                            color: Colors.white),
                      ),
                    ),
                    Expanded(
                      child: ValueListenableBuilder<VideoPlayerValue>(
                        valueListenable: _c!,
                        builder: (_, v, __) => Slider(
                          min: 0,
                          max: v.duration.inMilliseconds.toDouble(),
                          value: v.position.inMilliseconds
                              .clamp(0, v.duration.inMilliseconds)
                              .toDouble(),
                          onChanged: (x) async {
                            final total = v.duration.inMilliseconds;
                            if (total <= 0) return;
                            await _c!.seekTo(Duration(
                                milliseconds:
                                    (x * total).round().clamp(0, total)));
                            _autoHide();
                          },
                        ),
                      ),
                    ),
                    Text(_fmt(_c!.value.duration),
                        style: const TextStyle(color: Colors.white70)),
                  ],
                ),
              ),
          ],
        ),
      ),
    );
  }
}

/// `MediaGenResult.paths` 落下来的是设备绝对路径；个别历史消息里可能带 `file://`
/// 前缀，这里统一剥掉，免得 FileVideoPlayer 拿 "file:///…" 当文件名报文件不存在。
File _asFile(String path) {
  var p = path.trim();
  if (p.startsWith('file://')) p = p.substring('file://'.length);
  return File(p);
}

String _fmt(Duration d) {
  final m = d.inMinutes.remainder(60).toString().padLeft(2, '0');
  final s = d.inSeconds.remainder(60).toString().padLeft(2, '0');
  return '$m:$s';
}
