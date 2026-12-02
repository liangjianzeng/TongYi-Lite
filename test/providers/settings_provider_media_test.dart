// 媒体后端/工作流开关在 SettingsNotifier 上的行为钉子。
//
// 这里只验三件"服务层与面板都替不了"的事：
//  ① 开关**真的落盘**（`enabled` 少写一个 toJson 键，表现是重启后停用的配方集体
//     复活，用户在面板里关掉的假后端第二天又来抢活）；
//  ② 翻开关不许碰到别的字段（节点图丢了用户是补不回来的）；
//  ③ "设为该介质的默认"顺带启用，而"停一条默认"保留默认标记 —— 一推一拉两条
//     规则都有人钉，否则下次"顺手优化"会把它们抹平。
//
// 用真 SettingsService + 临时目录（不用假服务）：只有真落盘才测得到那个键写没写进去。
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:path/path.dart' as p;
import 'package:path_provider_platform_interface/path_provider_platform_interface.dart';

import 'package:tongyi_lite/models/media_backend.dart';
import 'package:tongyi_lite/providers/settings_provider.dart';
import 'package:tongyi_lite/services/settings_service.dart';

class _TestPathProvider extends PathProviderPlatform {
  _TestPathProvider(this.root);
  final String root;

  @override
  Future<String?> getExternalStoragePath() async =>
      p.join(root, 'Android', 'data', 'com.dgxspark.tongyilite', 'files');

  @override
  Future<String?> getApplicationDocumentsPath() async =>
      p.join(root, 'documents');
}

/// 等防抖窗口（notifier 里是 400ms）到期，让内存里的改动真正写进那份 JSON 文件。
/// 不等就 new 第二个 notifier，读到的是上一版文件 —— 那是测试自己造的坑，
/// 不是被测代码的坑（真正的落盘丢失由 [SettingsNotifier] 的三个 flush 兜底负责）。
Future<void> _flushed() => Future<void>.delayed(const Duration(milliseconds: 600));

MediaBackend _backend() => const MediaBackend(
      id: 'b1',
      name: 'ComfyUI',
      kind: MediaBackendKind.comfyui,
      baseUrl: 'http://192.0.2.11:8188',
      capabilities: [MediaCapability.image],
    );

MediaWorkflow _wf(String id, {bool isDefault = false, bool enabled = true}) =>
    MediaWorkflow(
      id: id,
      name: '$id 配方',
      backendId: 'b1',
      kind: MediaKind.image,
      isDefault: isDefault,
      enabled: enabled,
      workflowJson: const {
        '4': {'class_type': 'CLIPTextEncode', 'inputs': {'text': 'x'}}
      },
      argBindings: const {
        'prompt': [
          ['4', 'text']
        ]
      },
      presets: const {'steps': 8},
      outputNodeIds: const ['9'],
    );

Future<SettingsNotifier> _seeded(List<MediaWorkflow> workflows,
    {MediaBackend? backend}) async {
  final n = SettingsNotifier(SettingsService());
  await n.ensureLoaded(); // 首帧加载落定再写，否则写入会被加载盖回出厂值
  await n.upsertMediaBackend(backend ?? _backend());
  for (final w in workflows) {
    await n.upsertMediaWorkflow(w);
  }
  return n;
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  late Directory root;
  late PathProviderPlatform original;

  setUp(() async {
    root = await Directory.systemTemp.createTemp('tyl_provider_media_');
    Directory(p.join(root.path, 'documents')).createSync(recursive: true);
    original = PathProviderPlatform.instance;
    PathProviderPlatform.instance = _TestPathProvider(root.path);
  });

  tearDown(() async {
    PathProviderPlatform.instance = original;
    if (await root.exists()) await root.delete(recursive: true);
  });

  test('停用一条配方：状态立刻生效，且**重启后还是停用**', () async {
    final n = await _seeded([_wf('w1'), _wf('w2')]);
    await n.setMediaWorkflowEnabled('w1', false);
    expect(n.state.mediaWorkflows.firstWhere((w) => w.id == 'w1').enabled, isFalse);
    await _flushed(); // 让防抖窗口到期，改动真正写进文件
    n.dispose();

    // 新进程 = 新 notifier 读同一份落盘文件。这一句就是"toJson 有没有写 enabled"。
    final reopened = SettingsNotifier(SettingsService());
    await reopened.ensureLoaded();
    final back = reopened.state.mediaWorkflows.firstWhere((w) => w.id == 'w1');
    expect(back.enabled, isFalse,
        reason: '落盘缺 enabled 键 → 重启后停用的配方集体复活，假后端又来抢活');
    expect(back.workflowJson, isNotNull, reason: '重启也不该把节点图弄丢');
    reopened.dispose();
  });

  test('翻开关只翻开关：节点图、绑定、预设、产物节点、名字一个字都不动', () async {
    final origin = _wf('w1');
    final n = await _seeded([origin]);
    await n.setMediaWorkflowEnabled('w1', false);
    final after = n.state.mediaWorkflows.firstWhere((w) => w.id == 'w1');
    expect(after.enabled, isFalse);
    expect(after.workflowJson, origin.workflowJson);
    expect(after.argBindings, origin.argBindings);
    expect(after.presets, origin.presets);
    expect(after.outputNodeIds, origin.outputNodeIds);
    expect(after.name, origin.name);
    n.dispose();
  });

  test('重复设同一状态直接早退（不重复写盘），值依旧正确', () async {
    final n = await _seeded([_wf('w1', enabled: false)]);
    await n.setMediaWorkflowEnabled('w1', true);
    expect(n.state.mediaWorkflows.firstWhere((w) => w.id == 'w1').enabled, isTrue);
    await n.setMediaWorkflowEnabled('w1', true); // 幂等
    await n.setMediaWorkflowEnabled('w1', false);
    expect(n.state.mediaWorkflows.firstWhere((w) => w.id == 'w1').enabled, isFalse);
    await n.setMediaWorkflowEnabled('不存在的 id', true); // 打不中也不炸
    n.dispose();
  });

  test('设为该介质的默认 = 同时启用它，并把同介质旧默认让位', () async {
    final n = await _seeded([
      _wf('w_old', isDefault: true),
      _wf('w_new', enabled: false),
    ]);
    await n.setDefaultMediaWorkflow('w_new');
    MediaWorkflow pick(String id) =>
        n.state.mediaWorkflows.firstWhere((w) => w.id == id);
    expect(pick('w_new').isDefault, isTrue);
    expect(pick('w_new').enabled, isTrue,
        reason: '点"设为默认"要的就是"以后靠它跑"，一条关着的默认谁的活都抢不到');
    expect(pick('w_old').isDefault, isFalse, reason: '同介质默认唯一');
    n.dispose();
  });

  test('停用一条默认配方：默认标记保留（临时让位，开回来还是默认）', () async {
    final n = await _seeded([_wf('w_star', isDefault: true)]);
    await n.setMediaWorkflowEnabled('w_star', false);
    final off = n.state.mediaWorkflows.firstWhere((w) => w.id == 'w_star');
    expect(off.enabled, isFalse);
    expect(off.isDefault, isTrue,
        reason: '停用是"今天别用它"，不是"取消它的默认身份"；调度器只看启用的池子，'
            '留着默认标记才能让真配方顶上，回头开回来立刻复位');
    n.dispose();
  });

  test('新建一条勾了「设为默认」的配方：存完它真的还是默认（自 demote 回归）', () async {
    // upsert 里"清同介质旧默认"的循环原本按 `j != i` 排除自己，而新增时 i == -1、
    // 条目落在列表末尾 ⇒ 条件对自己也成立 ⇒ 新建即默认的那条被自己抹成普通配方。
    // 表现：对话框里勾了"设为该介质的默认"保存，跑的还是旧那条；装机文件带 default
    // 的配方同理中招。这条断言就是那段循环的钉子。
    final n = await _seeded([_wf('w_star', isDefault: true)]);
    expect(n.state.mediaWorkflows.single.isDefault, isTrue,
        reason: '新增的默认不许被自己 demote');

    await n.upsertMediaWorkflow(_wf('w_second', isDefault: true));
    expect(n.state.mediaWorkflows.firstWhere((w) => w.id == 'w_second').isDefault,
        isTrue,
        reason: '后来者设默认，该它当默认');
    expect(n.state.mediaWorkflows.firstWhere((w) => w.id == 'w_star').isDefault,
        isFalse,
        reason: '同介质默认唯一，旧那条要让位');
    n.dispose();
  });

  test('后端那条开关同一条路：停用后重启仍停用', () async {
    final n = await _seeded([_wf('w1')]);
    await n.upsertMediaBackend(_backend().copyWith(enabled: false));
    expect(n.state.mediaBackends.single.enabled, isFalse);
    await _flushed();
    n.dispose();

    final reopened = SettingsNotifier(SettingsService());
    await reopened.ensureLoaded();
    expect(reopened.state.mediaBackends.single.enabled, isFalse);
    reopened.dispose();
  });
}
