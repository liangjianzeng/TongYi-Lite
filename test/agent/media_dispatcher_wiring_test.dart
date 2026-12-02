// 媒体调度器「配置来源接线」的回归钉子（真机复验抓出来的 P0）。
//
// 症状：普通聊天模式发 `/图 一只柴犬`，回一句"还没有配置任何媒体后端"——可设置里
// 明明有后端、面板里也看得见地址。根因是 `MediaDispatcher.settingsLoader` **只在
// `_buildAgentRegistry()` 里接线**，而那条函数只有智能体模式才会跑；普通聊天压根
// 不经过它，于是 loader 恒为 null，resolve() 拿到空快照。
//
// 这个文件只钉一句话：**不碰智能体模式，调度器也必须能解析出后端**。
// （之前它"只在开了智能体时才好使"，恰好证明单测从没覆盖过普通聊天这条路。）
import 'package:flutter_test/flutter_test.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import 'package:tongyi_lite/providers/chat_provider.dart';
import 'package:tongyi_lite/providers/shared_providers.dart';
import 'package:tongyi_lite/providers/settings_provider.dart';
import 'package:tongyi_lite/services/inference_service.dart';
import 'package:tongyi_lite/services/media_dispatcher.dart';
import 'package:tongyi_lite/services/settings_service.dart';

/// 纯 Dart 测试环境里 `MethodChannel.receiveBroadcastStream()` 会抛，而
/// InferenceService 是单例、构造时就要订阅 EventChannel —— 先吞掉首抛，
/// 让它把 `_initialized` 置上，后续取用不再碰平台通道。
InferenceService _inertInference() {
  try {
    InferenceService();
  } catch (_) {}
  return InferenceService();
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  test('构造 ChatNotifier（普通聊天）即完成调度器接线，不依赖智能体模式', () async {
    // 每条测试都从零开始：instance 是进程级单例，上一轮的接线会串到这一轮
    MediaDispatcher.instance.settingsLoader = null;

    final container = ProviderContainer(overrides: [
      inferenceServiceProvider.overrideWithValue(_inertInference()),
      settingsProvider.overrideWith((ref) => SettingsNotifier(SettingsService())),
    ]);
    addTearDown(container.dispose);

    // 只创建 notifier —— **不调任何智能体相关的函数**
    container.read(chatNotifierProvider.notifier);

    expect(MediaDispatcher.instance.settingsLoader, isNotNull,
        reason: '普通聊天模式下也必须已接线，否则 /图 永远报"还没有配置任何媒体后端"');

    // 接线不是"挂了个假的"：它必须真能读到后端与配方
    final n = container.read(settingsProvider.notifier);
    await n.ensureLoaded();
    await n.upsertMediaBackend(const MediaBackend(
      id: 'b_probe',
      name: 'Comfy',
      kind: MediaBackendKind.comfyui,
      baseUrl: 'http://10.0.0.9:8188',
      capabilities: [MediaCapability.image],
    ));
    await n.upsertMediaWorkflow(MediaWorkflow(
      id: 'wf_probe',
      name: '出图',
      backendId: 'b_probe',
      kind: MediaKind.image,
      isDefault: true,
      workflowJson: const {
        '9': {'class_type': 'SaveImage', 'inputs': {'images': []}},
      },
    ));

    final snap = await MediaDispatcher.instance.settingsLoader!();
    expect(snap.backends.map((e) => e.id), contains('b_probe'));
    expect(snap.workflows.map((e) => e.id), contains('wf_probe'));

    final r = await MediaDispatcher.instance.resolve(kind: MediaKind.image);
    expect(r.ok, isTrue, reason: r.error);
    expect(r.backend?.id, 'b_probe');
    expect(r.workflow?.id, 'wf_probe');
  });

  test('调度器读到的是**现读**配置：改设置不必重启就生效', () async {
    final container = ProviderContainer(overrides: [
      inferenceServiceProvider.overrideWithValue(_inertInference()),
      settingsProvider.overrideWith((ref) => SettingsNotifier(SettingsService())),
    ]);
    addTearDown(container.dispose);
    final n = container.read(chatNotifierProvider.notifier);
    await container.read(settingsProvider.notifier).ensureLoaded();

    await (container.read(settingsProvider.notifier))
        .upsertMediaBackend(const MediaBackend(
      id: 'b_live',
      name: 'Comfy',
      kind: MediaBackendKind.comfyui,
      baseUrl: 'http://a:8188',
      capabilities: [MediaCapability.image],
    ));
    var snap = await MediaDispatcher.instance.settingsLoader!();
    expect(snap.backends.firstWhere((e) => e.id == 'b_live').baseUrl, 'http://a:8188');

    await (container.read(settingsProvider.notifier))
        .upsertMediaBackend(const MediaBackend(
      id: 'b_live',
      name: 'Comfy',
      kind: MediaBackendKind.comfyui,
      baseUrl: 'http://b:8188',
      capabilities: [MediaCapability.image],
    ));
    snap = await MediaDispatcher.instance.settingsLoader!();
    expect(snap.backends.firstWhere((e) => e.id == 'b_live').baseUrl, 'http://b:8188',
        reason: '闭包里必须现读 settingsProvider，快照会把用户改的地址冻住');
    // 不手写 n.dispose()：container.dispose（addTearDown）已经负责，重复 dispose
    // 会被 state_notifier 判成"用了已释放的 notifier"。
    expect(n, isNotNull);
  });
}
