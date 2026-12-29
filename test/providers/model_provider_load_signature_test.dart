// 加载形态签名 + NPU verified 门 + 结构化失败码消费 的回归钉子
// （2026-12-25 静态审查 问题1/4/5 的 Dart 侧修复）。
//
// 钉住三件事：
//  1. **签名早退**：同 settings 二次 loadModel 必须零原生调用；改 backend/gl/
//     ctx/smartMoe 任一 → 不早退、且**先真卸载**（unload 事件在第二次 load
//     之前）；改热项 enableThinking → 仍早退（热项不得被拉进"需重载"集合）。
//  2. **verified 门**：catalog npu 推估点（verified=false）不参与预钳——
//     gl/ctx 原样下发，日志出现「推估」；实测点则钳到前沿并写「实测」。
//  3. **失败码归类**：getLastLoadInfo 的 OOM_PRE 不触发墙回退（报内存文案）、
//     FASTRPC_WALL 触发降档重试、null（旧 native）回退关键字启发（行为与
//     修复前一致）。
//
// mock 姿势：InferenceService 是私有构造单例不可子类化，全部方法走
// MethodChannel('com.dgxspark.tongyilite/inference') → 用 mock handler 记账；
// catalog 走 rootBundle → mock 'flutter/assets' 喂测试目录；path_provider 用
// _TestPathProvider 顶到系统临时目录（与 test/services/model_storage_delete_test
// 同一套写法）。
import 'dart:convert';
import 'dart:io';

import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:path/path.dart' as p;
import 'package:path_provider_platform_interface/path_provider_platform_interface.dart';

import 'package:tongyi_lite/models/model_catalog.dart';
import 'package:tongyi_lite/providers/model_provider.dart';
import 'package:tongyi_lite/providers/settings_provider.dart'
    show settingsServiceProvider;
import 'package:tongyi_lite/providers/shared_providers.dart';
import 'package:tongyi_lite/services/inference_service.dart';
import 'package:tongyi_lite/services/measure_cmd.dart'
    show measureBackendOverride;
import 'package:tongyi_lite/services/settings_service.dart';

const _inferenceChannelName = 'com.dgxspark.tongyilite/inference';
const _catalogAsset = 'assets/models_catalog.json';

/// 测试目录：plain（无 npu）、npu 实测（verified 两点前沿）、npu 推估（单点未实测）。
const _catalogJson = '''
{"models":[
  {"id":"sig-plain","name":"签名测试 Plain (Q4_K_M)","type":"text","sizeGB":1.0,
   "mirrors":[{"url":"https://example.invalid/sig-plain.gguf","source":"test"}]},
  {"id":"sig-npu-ver","name":"NPU 实测点","type":"text","sizeGB":1.0,
   "mirrors":[{"url":"https://example.invalid/ver.gguf","source":"test"}],
   "npu":{"points":[[8,1024],[16,4096]],"verified":true,"ledger":"TEST-001"}},
  {"id":"sig-npu-est","name":"NPU 推估点","type":"text","sizeGB":1.0,
   "mirrors":[{"url":"https://example.invalid/est.gguf","source":"test"}],
   "npu":{"points":[[8,1024]],"verified":false,"ledger":"TEST-002"}}
]}''';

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

/// 纯 Dart 测试环境里 EventChannel.receiveBroadcastStream 首订阅会抛，
/// InferenceService 单例构造即订阅 —— 吞首抛（同 media_dispatcher_wiring_test）。
InferenceService _inertInference() {
  try {
    InferenceService();
  } catch (_) {}
  return InferenceService();
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  late Directory root;
  late PathProviderPlatform originalPathProvider;

  // ---- 原生通道账本 ----
  final loadCalls = <Map<Object?, Object?>?>[]; // 每发 loadModel 的参数
  final events = <String>[]; // 'load' / 'unload' 时序
  int unloadCalls = 0;
  final loadResults = <bool>[]; // 按序消费；耗尽后默认 true
  String? lastLoadInfoJson; // getLastLoadInfo 应答；null = 旧 native 未实现
  void Function(InferenceService service)? onNativeLoad; // 可推原生日志

  void resetNative({List<bool>? results, String? loadInfo}) {
    loadCalls.clear();
    events.clear();
    unloadCalls = 0;
    loadResults
      ..clear()
      ..addAll(results ?? const []);
    lastLoadInfoJson = loadInfo;
    onNativeLoad = null;
  }

  // ---- settings 文件（loadModel 每次现读，与真机一致）----
  Map<String, Object?> settingsMap = {};
  Future<void> writeSettings([Map<String, Object?> patch = const {}]) async {
    settingsMap = {...settingsMap, ...patch};
    final f = File(p.join(root.path, 'documents', 'inference_settings.json'));
    await f.create(recursive: true);
    await f.writeAsString(jsonEncode(settingsMap));
  }

  /// 基准配置：GPU 开、gl=30、ctx=4096、auto 后端。gl/ctx 刻意远离测试
  /// 前沿（8/1024、16/4096），钳没钳一眼可辨。
  Future<void> resetSettings() async {
    settingsMap = {};
    await writeSettings({
      'enableGpu': true,
      'gpuLayers': 30,
      'contextSize': 4096,
      'gpuBackend': 'auto',
      'smartMoeEnabled': true,
      'enableThinking': false,
      'enableMtpFeature': false,
      'enableDsparkFeature': false,
      'kvCacheType': 'q4_0',
      'flashAttn': false,
      'oomGuardEnabled': true,
    });
  }

  ProviderContainer newContainer() => ProviderContainer(overrides: [
        inferenceServiceProvider.overrideWithValue(_inertInference()),
        settingsServiceProvider.overrideWithValue(SettingsService()),
      ]);

  setUp(() async {
    resetNative();
    await resetSettings();
    // InferenceService 单例跨测试存活，每次重新接线记账。
    final messenger =
        TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
    messenger.setMockMethodCallHandler(
      const MethodChannel(_inferenceChannelName),
      (call) async {
        switch (call.method) {
          case 'loadModel':
            loadCalls.add(call.arguments as Map<Object?, Object?>?);
            events.add('load');
            onNativeLoad?.call(_inertInference());
            return loadResults.isNotEmpty ? loadResults.removeAt(0) : true;
          case 'unloadModel':
            unloadCalls++;
            events.add('unload');
            return null;
          case 'getLastLoadInfo':
            return lastLoadInfoJson;
          default:
            return null;
        }
      },
    );
  });

  tearDown(() {
    TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
        .setMockMethodCallHandler(
            const MethodChannel(_inferenceChannelName), null);
  });

  setUpAll(() async {
    root = await Directory.systemTemp.createTemp('tyl_sig_test_');
    originalPathProvider = PathProviderPlatform.instance;
    PathProviderPlatform.instance = _TestPathProvider(root.path);
    // 外部卷根推导 = root（Android/data/<pkg>/files 上溯 4 级）→
    // 主模型目录 root/TongYiLite/models。
    final models = Directory(p.join(root.path, 'TongYiLite', 'models'));
    await models.create(recursive: true);
    for (final id in ['sig-plain', 'sig-npu-ver', 'sig-npu-est']) {
      await File(p.join(models.path, '$id.gguf')).writeAsString('x');
    }
    // catalog：mock 'flutter/assets'，喂测试目录（不依赖真 catalog）。
    TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
        .setMockMessageHandler('flutter/assets', (ByteData? message) async {
      final key = utf8.decode(message!.buffer.asUint8List());
      if (key != _catalogAsset) return null;
      return ByteData.view(Uint8List.fromList(utf8.encode(_catalogJson)).buffer);
    });
    await ModelCatalog.reload();
  });

  tearDownAll(() async {
    TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
        .setMockMessageHandler('flutter/assets', null);
    PathProviderPlatform.instance = originalPathProvider;
    if (await root.exists()) await root.delete(recursive: true);
  });

  group('加载形态签名（问题1）', () {
    test('同 settings 二次 loadModel：早退，零原生调用', () async {
      final container = newContainer();
      addTearDown(container.dispose);
      final m = container.read(modelManagerProvider.notifier);

      expect(await m.loadModel('sig-plain'), isTrue);
      expect(loadCalls.length, 1);
      expect(m.state.loadSignature, isNotNull,
          reason: '加载成功必须落形态签名');

      expect(await m.loadModel('sig-plain'), isTrue);
      expect(loadCalls.length, 1, reason: '同 settings 必须早退，不得再打原生');
      expect(unloadCalls, 0);
    });

    test('改 backend/gl/ctx/smartMoe 任一 → 不早退且先卸载再重载', () async {
      // (说明, 补丁) —— 每项都是"重载才生效"项，必须被签名逮住。
      const changes = <(String, Map<String, Object?>)>[
        ('改后端 auto→hexagon', {'gpuBackend': 'hexagon'}),
        ('改卸载层数 30→28', {'gpuLayers': 28}),
        ('改上下文 4096→8192', {'contextSize': 8192}),
        ('关智能 MoE', {'smartMoeEnabled': false}),
      ];
      for (final (label, patch) in changes) {
        final container = newContainer();
        addTearDown(container.dispose);
        final m = container.read(modelManagerProvider.notifier);

        expect(await m.loadModel('sig-plain'), isTrue, reason: label);
        resetNative(); // 清账本，但已加载状态保留在 m（同进程真机语义）
        await writeSettings(patch);

        expect(await m.loadModel('sig-plain'), isTrue, reason: label);
        expect(loadCalls.length, 1, reason: '$label：签名漂移必须重新下发');
        expect(events, ['unload', 'load'],
            reason: '$label：重载语义 = 先真卸载（unload 事件在 load 之前）');
      }
    });

    test('改热项 enableThinking → 仍早退（热项不得进需重载集合）', () async {
      final container = newContainer();
      addTearDown(container.dispose);
      final m = container.read(modelManagerProvider.notifier);

      expect(await m.loadModel('sig-plain'), isTrue);
      resetNative();
      await writeSettings({'enableThinking': true});

      expect(await m.loadModel('sig-plain'), isTrue);
      expect(loadCalls.isEmpty, isTrue,
          reason: 'enableThinking 是"无需重载"热项（inference_engine.dart 口径），'
              '被拉进签名 = 每次切思考模式白烧一发完整加载');
      expect(unloadCalls, 0);
    });

    // [L329案 2026-12-29] K90 烟测判例：测量通道带 backend=opencl 实载，
    // ensureModelLoaded 算期望签名却只拿设置 auto → 每轮假漂移重载 ~18s
    // （藏在 send_ms，load_ms 只计 load#1，TTFT 被虚抬）。修复 = backend
    // 覆盖入全局槽、_expectedLoadSignature 消费（与 gl/ctx 槽同模式）。
    test('measureBackendOverride 全局参与签名：测量口假漂移消解（L329案）',
        () async {
      final container = newContainer();
      addTearDown(container.dispose);
      final m = container.read(modelManagerProvider.notifier);

      // 模拟测量口 load#1：带 backend=opencl 覆盖加载，签名落机 be=opencl。
      expect(await m.loadModel('sig-plain', gpuBackendOverride: 'opencl'),
          isTrue);
      expect(m.state.loadSignature, startsWith('be=opencl|'));

      // 修复前行为钉子：全局槽空 → 期望签名只有设置 auto → 假漂移。
      expect(await m.expectedSignatureForCurrentSettings('sig-plain'),
          startsWith('be=auto|'),
          reason: '全局槽未写时签名必须仍跟随设置（旧行为逐字节不变）');

      // 全局槽写入后：期望签名 = 实载签名 → ensureModelLoaded 短路成立。
      measureBackendOverride = 'opencl';
      addTearDown(() => measureBackendOverride = null);
      expect(await m.expectedSignatureForCurrentSettings('sig-plain'),
          m.state.loadSignature,
          reason: '期望==在机 → chat 短路跳过重载（每轮省 ~18s）');

      // 重置语义：下一轮命令缺 backend 字段 → null → 跟随设置。
      measureBackendOverride = null;
      expect(await m.expectedSignatureForCurrentSettings('sig-plain'),
          startsWith('be=auto|'),
          reason: '无跨轮残留：全局槽必须可被 null 重置回设置口径');
    });
  });

  group('NPU verified 门（问题4）', () {
    test('verified=false：预钳不生效，gl/ctx 原样下发，日志含「推估」', () async {
      final container = newContainer();
      addTearDown(container.dispose);
      final m = container.read(modelManagerProvider.notifier);

      await writeSettings({'gpuBackend': 'hexagon'});
      expect(await m.loadModel('sig-npu-est'), isTrue);

      final args = loadCalls.single!;
      expect(args['gpuLayers'], 30, reason: '推估点（8/1024）不得参与预钳');
      expect(args['nCtx'], 4096);
      expect(m.loadingLogs.any((l) => l.contains('推估')), isTrue,
          reason: '日志必须说清"没钳 + 为什么"，修复前这里谎称「预钳制到实测工作点」');
    });

    test('verified=true：钳到前沿，日志写「实测工作点（组合本身已实测）」', () async {
      final container = newContainer();
      addTearDown(container.dispose);
      final m = container.read(modelManagerProvider.notifier);

      await writeSettings({'gpuBackend': 'hexagon'});
      expect(await m.loadModel('sig-npu-ver'), isTrue);

      final args = loadCalls.single!;
      // 前沿 [[8,1024],[16,4096]]：无点覆盖 ctx=4096 之上 → 取 ctx 最大点
      // (16,4096)，gl 90>16 钳到 16、ctx 保持 4096。
      expect(args['gpuLayers'], 16);
      expect(args['nCtx'], 4096);
      expect(
          m.loadingLogs.any((l) =>
              l.contains('预钳制到实测工作点') && l.contains('组合本身已实测')),
          isTrue);
    });
  });

  group('结构化失败码消费（问题5）', () {
    Future<ModelManagerNotifier> loadFailed(
        {required List<bool> results, String? loadInfo}) async {
      final container = newContainer();
      addTearDown(container.dispose);
      final m = container.read(modelManagerProvider.notifier);
      await writeSettings({'gpuBackend': 'hexagon'});
      resetNative(results: results, loadInfo: loadInfo);
      final ok = await m.loadModel('sig-plain');
      expect(ok, isFalse);
      return m;
    }

    test('OOM_PRE：不触发墙回退，报内存文案（oom-guard 口径，非 fastrpc）',
        () async {
      final m = await loadFailed(
        results: [false, false],
        loadInfo: '{"backend":"hexagon","gpuLayers":14,"reason":"OOM_PRE"}',
      );
      expect(loadCalls.length, 1,
          reason: 'OOM 拒载不降级重试——守卫在救整机，绕开它重试等于拆安全带');
      final err = m.state.errorMessage ?? '';
      expect(err, contains('内存不足'));
      expect(err, contains('已拒绝加载以防整机死机'));
      expect(err, isNot(contains('fastrpc')),
          reason: 'OOM 与墙文案彻底分开：这是旧实现 contains(\'内存\') 一刀切的误标点');
    });

    test('FASTRPC_WALL：触发墙回退（第二发降 gl/ctx）', () async {
      final container = newContainer();
      addTearDown(container.dispose);
      final m = container.read(modelManagerProvider.notifier);
      await writeSettings({'gpuBackend': 'hexagon'});
      resetNative(
        results: [false, true],
        loadInfo: '{"backend":"hexagon","gpuLayers":14,"reason":"FASTRPC_WALL"}',
      );

      expect(await m.loadModel('sig-plain'), isTrue);
      expect(loadCalls.length, 2, reason: '墙命中必须重试一次');
      // sig-plain 无 catalog npu → 账本硬编码表：层数减半、ctx ≤2048。
      expect(loadCalls[1]!['gpuLayers'], 15);
      expect(loadCalls[1]!['nCtx'], 2048);
      expect(m.loadingLogs.any((l) => l.contains('NPU 墙命中')), isTrue);
    });

    test('getLastLoadInfo=null（旧 native）：回退关键字启发，行为不劣化',
        () async {
      final m = await loadFailed(
        results: [false, false],
        loadInfo: null,
      );
      // 旧行为钉子：hexagon 首败即尝试墙回退（不看原因）→ 第二发存在。
      expect(loadCalls.length, 2);
      expect(loadCalls[1]!['gpuLayers'], 15);
      // 文案：无结构化码时维持「latestLog 含内存 + hexagon → fastrpc 文案」。
      // 原生日志没推过"内存"字样 → 默认通用文案；推一条含「内存」的原生日志再看归类。
      expect(m.state.errorMessage, isNotNull);

      // 再钉关键字启发本体：原生推「内存不足」日志 → hexagon 判 fastrpc 文案。
      final container = newContainer();
      addTearDown(container.dispose);
      final m2 = container.read(modelManagerProvider.notifier);
      await writeSettings({'gpuBackend': 'hexagon'});
      resetNative(
        results: [false, false],
        loadInfo: null,
      );
      onNativeLoad = (svc) => svc.onLoadingLog?.call('内存不足，加载失败');
      expect(await m2.loadModel('sig-plain'), isFalse);
      expect(m2.state.errorMessage, contains('fastrpc'),
          reason: '通道不可用时关键字启发必须原样工作（回归保护）');
    });

    test('HTP_UNAVAILABLE：不降档重试，日志+文案说清已回落 CPU', () async {
      final m = await loadFailed(
        results: [false, false],
        loadInfo:
            '{"backend":"hexagon","gpuLayers":14,"reason":"HTP_UNAVAILABLE"}',
      );
      expect(loadCalls.length, 1, reason: 'HTP 缺席不是墙，降档重试毫无意义');
      expect(m.loadingLogs.any((l) => l.contains('已回落 CPU')), isTrue);
      expect(m.state.errorMessage, contains('CPU'));
    });
  });
}
