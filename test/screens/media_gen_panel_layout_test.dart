// 媒体后端面板的排版回归钉子（2026-12-02 重排）。
//
// 触发这次重排的是真机截图上的三类毛病，本文件逐条钉住，别改回去：
//   ① 标题重复：后端名与物种各写一遍 → `ComfyUI · ComfyUI`、`ACE-Step · ACE-Step`；
//   ② 废话常驻：口令说明书 / 批量装机 / 旧通道状态三段灰字长期占半屏；
//   ③ 尾部三个 IconButton 把地址挤成三行（"http://100.100." / "140.75:8188"）。
// 面板本身此前没有任何测试，编译不过、Tooltip 传空串这类事只能等真机发现。
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import 'package:tongyi_lite/models/media_backend.dart';
import 'package:tongyi_lite/providers/settings_provider.dart';
import 'package:tongyi_lite/screens/settings_screen.dart';
import 'package:tongyi_lite/services/settings_service.dart';

/// 假服务：load 直接给配方、save 空转。
/// 不用真 SettingsService 有两个原因：① 它 `getApplicationDocumentsDirectory()`
/// 在测试环境没有平台实现；② `SettingsNotifier` 会跑两次 `_load()`（构造里一次、
/// `_loadedFuture` 一次），后完成的那次会把测试刚写进 state 的数据盖回出厂值——
/// 用 upsert 播种的上一版就是这么静默变成"列表是空的"。
class _StubService extends SettingsService {
  _StubService(this.initial);
  final InferenceSettings initial;

  @override
  Future<InferenceSettings> load() async => initial;

  @override
  Future<void> save(InferenceSettings settings) async {}
}

/// 与真机截图同形：名字里已经写了物种、地址是内网 IP:端口、能力勾全。
const _backends = [
  MediaBackend(
    id: 'b_comfy',
    name: 'ComfyUI',
    kind: MediaBackendKind.comfyui,
    baseUrl: 'http://192.0.2.11:8188',
    capabilities: [
      MediaCapability.image,
      MediaCapability.music,
      MediaCapability.video,
    ],
  ),
  MediaBackend(
    id: 'b_ace',
    name: 'ACE-Step',
    kind: MediaBackendKind.acestep,
    baseUrl: 'http://192.0.2.11:8190',
    capabilities: [MediaCapability.music],
    enabled: false,
  ),
];

const _workflows = [
  MediaWorkflow(
    id: 'w_img',
    name: '出图',
    backendId: 'b_comfy',
    kind: MediaKind.image,
    isDefault: true,
    presets: {'steps': 4},
  ),
];

/// 被停用的配方（默认标记仍占着，用来钉"停用 ≠ 取消默认，但星标不许亮"）。
const _workflowOff = MediaWorkflow(
  id: 'w_off',
  name: '假后端出图',
  backendId: 'b_comfy',
  kind: MediaKind.image,
  isDefault: true,
  enabled: false,
);

Future<void> _pump(WidgetTester tester, {InferenceSettings? settings}) async {
  // 窄一点、高一点：贴近 rail 面板的真实宽度，也让底部「说明」条目进入布局。
  tester.view.physicalSize = const Size(1080, 2400);
  tester.view.devicePixelRatio = 3;
  addTearDown(tester.view.reset);

  final container = ProviderContainer(overrides: [
    settingsProvider.overrideWith(
      (ref) => SettingsNotifier(_StubService(settings ??
          const InferenceSettings(
              mediaBackends: _backends, mediaWorkflows: _workflows))),
    ),
  ]);
  addTearDown(container.dispose);

  await tester.pumpWidget(UncontrolledProviderScope(
    container: container,
    child: const MaterialApp(home: Scaffold(body: MediaGenSettingsBody())),
  ));
  await tester.pump(); // 等假 load() 落地（state 在首帧之后才非出厂值）
  await tester.pump();
}

/// 面板里所有纯文本 Text（本面板不用 RichText，取 .data 足够）。
List<String> _texts(WidgetTester tester) =>
    tester.widgetList<Text>(find.byType(Text)).map((t) => t.data ?? '').toList();

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  testWidgets('标题不重复物种：名字里写了就不再加后缀', (tester) async {
    await _pump(tester);

    expect(find.text('ComfyUI'), findsOneWidget,
        reason: '后端名与物种各写一遍就是截图里的 "ComfyUI · ComfyUI"');
    expect(find.text('ACE-Step'), findsOneWidget);
    expect(_texts(tester).any((s) => s.contains('ComfyUI · ComfyUI')), isFalse);
  });

  testWidgets('摘要收进一行：地址去掉 scheme，能力用单字标签', (tester) async {
    await _pump(tester);

    final texts = _texts(tester);
    expect(texts.any((s) => s.contains('http://')), isFalse,
        reason: 'scheme 是地址折成三行的元凶之一');
    expect(
        texts.any((s) =>
            s.contains('192.0.2.11:8188') &&
            s.contains('图/乐/视') &&
            !s.contains('\n')),
        isTrue,
        reason: '地址、能力、探测时间必须同属一条摘要');
    expect(texts.any((s) => s.startsWith('已停用')), isTrue,
        reason: '停用状态用文字说清楚，不靠图标猜');
  });

  testWidgets('尾部只留一个溢出菜单，动作都收在里面', (tester) async {
    await _pump(tester);

    expect(find.byIcon(Icons.more_vert), findsNWidgets(3),
        reason: '两条后端 + 一条配方，每台/每条各一个 ⋮');
    expect(find.byIcon(Icons.wifi_tethering), findsNothing,
        reason: '探测不再常驻尾部，否则标题被挤到屏幕外');
    expect(find.byIcon(Icons.edit_outlined), findsNothing);

    await tester.tap(find.byIcon(Icons.more_vert).first);
    await tester.pumpAndSettle();
    expect(find.text('测试连接并探测能力'), findsOneWidget);
    expect(find.text('复制地址'), findsOneWidget);
  });

  testWidgets('说明文字默认收起，展开才出现', (tester) async {
    await _pump(tester);

    expect(find.textContaining('tongyilite_media_config.json'), findsNothing);
    expect(find.textContaining('/图 柴犬'), findsNothing);

    await tester.tap(find.textContaining('说明 ·'));
    await tester.pumpAndSettle();
    expect(find.textContaining('tongyilite_media_config.json'), findsOneWidget);
    expect(find.textContaining('/图 柴犬'), findsOneWidget);
  });

  testWidgets('默认配方用星标图标表示，不再重复写「默认」二字', (tester) async {
    await _pump(tester);

    expect(find.textContaining('默认'), findsNothing,
        reason: '标题里的 "★默认" 与尾部星标是同一件事的两处表达');
    expect(find.byIcon(Icons.star), findsOneWidget);
  });

  testWidgets('段落头自带新增，列表下方不再挂整行按钮', (tester) async {
    await _pump(tester);

    expect(find.text('新增'), findsNWidgets(2));
    expect(find.text('新增后端'), findsNothing);
    expect(find.text('新增工作流'), findsNothing);
  });

  testWidgets('后端为空时给出可执行的空态，且不给新增工作流的入口', (tester) async {
    await _pump(tester,
        settings: const InferenceSettings(mediaBackends: [], mediaWorkflows: []));

    expect(find.textContaining('还没有后端'), findsOneWidget);
    expect(find.textContaining('还没有工作流'), findsOneWidget);
    expect(find.text('新增'), findsOneWidget,
        reason: '没有后端时工作流建不起来，第二颗按钮不该亮着让人点了没反应');
  });

  testWidgets('停用的配方：压暗 + 摘要写「已停用」+ 星标不亮，⋮ 里给"启用这条"', (tester) async {
    // 只用那台启用的后端，否则 ACE-Step 的「已停用」会让下面第一条断言白过。
    await _pump(tester,
        settings: const InferenceSettings(
            mediaBackends: [MediaBackend(
              id: 'b_comfy',
              name: 'ComfyUI',
              kind: MediaBackendKind.comfyui,
              baseUrl: 'http://192.0.2.11:8188',
              capabilities: [MediaCapability.image],
            )],
            mediaWorkflows: [_workflowOff]));

    expect(_texts(tester).any((s) => s.startsWith('已停用')), isTrue,
        reason: '与后端同规矩：停用状态用文字说清楚，不许只靠颜色猜');
    expect(find.byIcon(Icons.star), findsNothing,
        reason: '星标的意思是"会被自动选中"，与停用互斥 —— 停用的默认配方不该亮星');
    expect(find.byIcon(Icons.toggle_off_outlined), findsNothing,
        reason: '开关收在 ⋮ 里，不占尾部宽度（尾部三个按钮就是地址折三行的元凶）');

    await tester.tap(find.byIcon(Icons.more_vert).last);
    await tester.pumpAndSettle();
    expect(find.text('启用这条'), findsOneWidget);
    expect(find.text('停用这条'), findsNothing);
  });
}
