// 视频应用内预览（2026-12-01 用户问"视频为何不能直接 app 里预览播放？"）。
//
// 钉四件事：
//  1. 卡片默认路径上**不该有原生调用** —— 会话里可能有多张视频卡，构造即 init 会
//     在滚动列表里同时拉起 N 个解码器；所以未播放时只渲染占位与按钮。
//  2. 播放失败必须**退回系统播放器**并说明原因，不能留一个转圈的死控件。
//  3. 全屏有明确出口，且解码器不返回时同样要兜底（不许无限转圈）。
//  4. 换文件（重生成出新产物）后按钮回到可播态，不带着上一次的错误文案。
//
// video_player 的原生插件在 widget test 里必然失败或挂起，这正好用来验 2/3 条。

import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:tongyi_lite/widgets/video_preview.dart';
import 'package:video_player_platform_interface/video_player_platform_interface.dart';

/// 让解码器**真的挂起**：`create()` 永不返回 ⇒ `initialize()` 永不 resolve。
///
/// 为什么非要桩这个：widget test 里没桩平台时 `initialize()` 是**立刻抛**
/// MissingPluginException，超时分支一次都没被执行过 —— 我拿"删掉 timeout"做变异
/// 验证时测试照样全绿，就是被这个假绿骗的（2026-12-01）。真机上"插件已就绪但解码器
/// 卡住"正是挂起形态，所以必须构造出来测。
class _HangingPlatform extends VideoPlayerPlatform {
  /// 起播次数。去重这种"UI 上看不出来"的行为只能这样测：第一版我断言"只有一条
  /// 失败文案"，结果删掉去重判断测试照样全绿（文案由 _failed 渲染，永远只有一条），
  /// 属于典型花瓶断言（2026-12-01 自查）。
  int createCalls = 0;

  @override
  Future<void> init() async {}

  @override
  Future<int?> create(DataSource dataSource) {
    createCalls++;
    return Completer<int?>().future; // 永不完成＝解码器卡住
  }

  @override
  Stream<VideoEvent> videoEventsFor(int playerId) => const Stream<VideoEvent>.empty();

  @override
  Future<void> dispose(int playerId) async {}

  @override
  Future<void> play(int playerId) async {}
}

Widget _host(Widget child) => MaterialApp(
      home: Scaffold(body: SingleChildScrollView(child: child)),
    );

/// 初始化可能"立即抛"（MissingPluginException）也可能"永不返回"（MethodChannel 挂起），
/// 两种都要推进到预算之外再断言，所以统一用这个。
Future<void> _pastBudget(WidgetTester tester) =>
    tester.pump(kVideoInitBudget + const Duration(milliseconds: 200));

void main() {
  testWidgets('未播放时不触发原生解码：只有播放/全屏按钮与时间占位', (tester) async {
    await tester.pumpWidget(_host(const VideoInlinePlayer(path: '/sdcard/x.mp4')));
    await tester.pump();

    expect(find.byIcon(Icons.play_arrow), findsOneWidget);
    expect(find.byIcon(Icons.fullscreen), findsOneWidget);
    expect(find.text('--:--/--:--'), findsOneWidget,
        reason: '没 init 成功前不许显示 00:00 冒充已就绪');
  });

  testWidgets('播放失败要退回系统播放器并说明原因（不许留转圈死控件）', (tester) async {
    await tester.pumpWidget(
        _host(const VideoInlinePlayer(path: '/sdcard/不存在的片子.mp4')));
    await tester.pump();

    await tester.tap(find.byIcon(Icons.play_arrow));
    await _pastBudget(tester);

    expect(find.textContaining('应用内播放失败'), findsOneWidget,
        reason: '失败必须说出来，不能只把按钮变灰');
    expect(find.text('用系统播放器打开'), findsOneWidget,
        reason: '必须留下能走通的那条路（组件自带兜底，不靠调用方补）');
  });

  testWidgets('全屏有出口，且解码器不返回时也能退回系统播放器', (tester) async {
    await tester.pumpWidget(_host(const VideoInlinePlayer(path: '/sdcard/x.mp4')));
    await tester.pump();

    await tester.tap(find.byIcon(Icons.fullscreen));
    await tester.pump(); // 打开对话框

    expect(find.byTooltip('关闭'), findsOneWidget, reason: '全屏必须有明确的出口');
    // 不能永远停在"加载中"：预算用完后要给出原因 + 能走通的路。
    await _pastBudget(tester);
    // 全屏是 showDialog，背景那张卡片还在树里（它自己也会显示失败文案），
    // 所以这里的断言必须限定在对话框范围内，否则测的是背景而不是全屏。
    // 全屏的 builder 直接返回 Material（树里没有 Dialog 类型），所以用"与关闭
    // 按钮同一子树"来限定范围 —— 背景那张卡片自己也在显示失败文案，不限定就会
    // 把背景的当成全屏的（第一版就被这样骗过一次）。
    final surface = find.ancestor(
        of: find.byTooltip('关闭'), matching: find.byType(Material));
    expect(surface, findsWidgets);
    expect(find.descendant(of: surface, matching: find.textContaining('无法播放')),
        findsOneWidget,
        reason: '解码器不返回时必须按失败处理，不许无限转圈');
    expect(find.descendant(of: surface, matching: find.text('用系统播放器打开')),
        findsOneWidget);

    await tester.tap(find.byTooltip('关闭'));
    // 退场动画没跑完时 Tooltip 仍在树里，只 pump 一帧会误判"没关掉"。
    await tester.pump(const Duration(milliseconds: 400));
    await tester.pump(const Duration(milliseconds: 400));
    expect(find.byTooltip('关闭'), findsNothing);
  });

  // ---- 挂起形态（真机上"插件在但解码器卡住"）：超时预算必须兜住 ----

  testWidgets('解码器挂起时内联播放在预算内退回系统播放器（不许永远转圈）',
      (tester) async {
    final original = VideoPlayerPlatform.instance;
    final platform = _HangingPlatform();
    VideoPlayerPlatform.instance = platform;
    addTearDown(() => VideoPlayerPlatform.instance = original);

    await tester.pumpWidget(_host(const VideoInlinePlayer(path: '/sdcard/stuck.mp4')));
    await tester.pump();
    await tester.tap(find.byIcon(Icons.play_arrow));
    await tester.pump(); // 进入"正在起播"，此时按钮应是沙漏而不是播放

    expect(find.byIcon(Icons.hourglass_top), findsOneWidget,
        reason: '初始化中要有明确状态，不能看起来像没反应');
    // 预算之内：还在等（证明我们测的确实是挂起，而不是立刻失败）。
    await tester.pump(kVideoInitBudget - const Duration(seconds: 1));
    expect(find.textContaining('应用内播放失败'), findsNothing,
        reason: '预算未到就报失败＝太急，正常慢启动会被误杀');
    // 超出预算：必须按失败处理并给出能走通的路。
    await tester.pump(const Duration(seconds: 2));
    expect(find.textContaining('应用内播放失败'), findsOneWidget);
    expect(find.text('用系统播放器打开'), findsOneWidget);
    expect(platform.createCalls, 1,
        reason: '必须确认真的走到原生 create——否则"失败"可能是根本没起播的假绿');
  });

  testWidgets('解码器挂起时全屏也不许无限转圈，要退回系统播放器', (tester) async {
    final original = VideoPlayerPlatform.instance;
    final platform = _HangingPlatform();
    VideoPlayerPlatform.instance = platform;
    addTearDown(() => VideoPlayerPlatform.instance = original);

    await tester.pumpWidget(_host(const VideoInlinePlayer(path: '/sdcard/stuck.mp4')));
    await tester.pump();
    await tester.tap(find.byIcon(Icons.fullscreen));
    await tester.pump();

    final surface = find.ancestor(
        of: find.byTooltip('关闭'), matching: find.byType(Material));
    await tester.pump(kVideoInitBudget + const Duration(seconds: 1));
    expect(find.descendant(of: surface, matching: find.textContaining('无法播放')),
        findsOneWidget,
        reason: '这一条才是超时预算的真正判据（删掉 timeout 它就红）');
    expect(find.descendant(of: surface, matching: find.text('用系统播放器打开')),
        findsOneWidget);
    expect(platform.createCalls, greaterThanOrEqualTo(1),
        reason: '同上：全屏这条也要证明确实起了原生解码器');
  });

  // 说明：这条测到的其实是**禁用态**挡住了二次调用（起播中 onPressed=null，回调
  // 根本不触发）；组件里那行 `if (_busyStarting) return` 是第二层保险，删掉它本测试
  // 照样绿 —— 变异验证过，别把它当被覆盖的行为。真正被覆盖的是"不许排第二个解码器"。
  testWidgets('起播期间连点不重复起播（不排第二个解码器）',
      (tester) async {
    final original = VideoPlayerPlatform.instance;
    final platform = _HangingPlatform();
    VideoPlayerPlatform.instance = platform;
    addTearDown(() => VideoPlayerPlatform.instance = original);

    await tester.pumpWidget(_host(const VideoInlinePlayer(path: '/sdcard/stuck.mp4')));
    await tester.pump();
    // 第一次点击后按钮就换成沙漏（禁用态），所以这里点的是"同一枚 IconButton"，
    // 并容忍禁用态命中（warnIfMissed=false）—— 要验的正是禁用/去重是否生效。
    final playBtn = find.byType(IconButton).first;
    await tester.tap(playBtn);
    await tester.pump();
    for (var i = 0; i < 3; i++) {
      await tester.tap(playBtn, warnIfMissed: false);
      await tester.pump();
    }
    await tester.pump(kVideoInitBudget + const Duration(seconds: 1));
    expect(platform.createCalls, 1,
        reason: '连点若各起一次 initialize，会静默排多个解码器（UI 上看不出来，只能数调用）');
  });

  testWidgets('同一张卡换文件（重生成的新产物）时不复用旧控制器', (tester) async {
    await tester.pumpWidget(_host(const VideoInlinePlayer(path: '/sdcard/a.mp4')));
    await tester.pump();
    await tester.tap(find.byIcon(Icons.play_arrow));
    await _pastBudget(tester);
    expect(find.textContaining('应用内播放失败'), findsOneWidget);

    // 换路径 ⇒ 调用方用 ValueKey('vid:$path') 强制重建（见 agent_workflow 的
    // _playbackRow）；这里验重建后不带着上一次的失败文案。
    await tester.pumpWidget(_host(const VideoInlinePlayer(path: '/sdcard/b.mp4')));
    await tester.pump();
    expect(find.textContaining('应用内播放失败'), findsNothing,
        reason: '复用同一实例会把旧错误留在新产物上');
    expect(find.byIcon(Icons.play_arrow), findsOneWidget);
  });
}
