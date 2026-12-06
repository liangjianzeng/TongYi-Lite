// 装机预配（Download/tongyilite_media_config.json）的行为钉子。
//
// 这文件存在的意义不只是"功能有测试"，而是钉死三条**会被真实事故教育过**的规矩：
//  ① 同一份文件只应用一次 —— 否则用户在面板里手改的地址会被装机文件反复盖回，
//     表现为"设置怎么改都不生效"（这条最有价值，也最容易被"再加个字段"顺手破坏）；
//  ② 后端已存在时只覆盖连接字段，**不动 capabilities** —— 装机文件无权替用户扩
//     后端能力，扩了模型就会去调一台根本出不了活的机器；
//  ③ 坏文件不炸启动 —— 预配是锦上添花，JSON 写错顶多没配上。
import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:path/path.dart' as p;
import 'package:path_provider_platform_interface/path_provider_platform_interface.dart';

import 'package:tongyi_lite/models/api_model.dart';
import 'package:tongyi_lite/models/media_backend.dart';
import 'package:tongyi_lite/providers/settings_provider.dart';
import 'package:tongyi_lite/services/media_provisioning.dart';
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

/// 往"公共 Download"里放一份预配文件。测试环境的 Download = 临时根目录，
/// 因为 MediaProvisioning 只认 `/storage/emulated/0/Download`，真机外跑不到，
/// 所以这里用 [MediaProvisioning.downloadRootOverrideForTest] 把根目录换掉。
Future<void> putConfig(Directory root, Object? json) async {
  // root 参数就是 Download 根本身（MediaProvisioning 会自己找 TongYi-Lite/ 子目录）
  final dir = Directory(p.join(root.path, 'TongYi-Lite'))
    ..createSync(recursive: true);
  File(p.join(dir.path, MediaProvisioning.fileName))
      .writeAsStringSync(json is String ? json : jsonEncode(json));
}

Map<String, dynamic> _cfg({
  String url = 'http://192.168.1.211:8188',
  bool probe = false,
  bool withWorkflow = true,
}) =>
    {
      'mediaEnabled': true,
      'probeOnApply': probe,
      'backends': [
        {
          'id': kComfyuiDefaultBackendId,
          'name': 'ComfyUI（geekpro）',
          'kind': 'comfyui',
          'baseUrl': url,
          'enabled': true,
          'capabilities': ['image', 'music', 'video'],
        }
      ],
      if (withWorkflow)
        'workflows': [
          {
            'id': 'wf_minimax_image',
            'name': 'MiniMax H3 出图',
            'backendId': kComfyuiDefaultBackendId,
            'kind': 'image',
            'isDefault': true,
            'workflowJson': {
              '4': {'class_type': 'CLIPTextEncode', 'inputs': {'text': ''}},
              '7': {'class_type': 'KSampler', 'inputs': {'seed': 0}},
            },
            'argBindings': {
              'prompt': [
                ['4', 'text']
              ],
              'seed': [
                ['7', 'seed']
              ],
            },
            'outputNodeIds': ['7'],
            'builtin': true, // 装机带进来的必须是可删的用户配方，不许冒充内置
          }
        ],
    };

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  late Directory root;
  late PathProviderPlatform originalPathProvider;
  late Directory downloadRoot;

  setUp(() async {
    root = await Directory.systemTemp.createTemp('tyl_provision_');
    originalPathProvider = PathProviderPlatform.instance;
    PathProviderPlatform.instance = _TestPathProvider(root.path);
    downloadRoot = Directory(p.join(root.path, 'Download'))
      ..createSync(recursive: true);
    // 设置文件落在 getApplicationDocumentsDirectory() 下；目录不存在时
    // save() 会 PathNotFoundException，而 notifier 只 debugPrint 不抛 ——
    // 于是"指纹没记账"这种关键回归会**静默假绿**，必须把目录建出来。
    Directory(p.join(root.path, 'documents')).createSync(recursive: true);
    MediaProvisioning.downloadRootOverrideForTest = downloadRoot.path;
  });

  tearDown(() async {
    MediaProvisioning.downloadRootOverrideForTest = null;
    PathProviderPlatform.instance = originalPathProvider;
    if (await root.exists()) await root.delete(recursive: true);
  });

  Future<SettingsNotifier> notifier() async =>
      SettingsNotifier(SettingsService());

  test('没有预配文件时安静返回，且不留指纹', () async {
    final n = await notifier();
    final r = await MediaProvisioning.applyOnce(n, readSettings: () => n.state);
    expect(r, 'no-file');
    expect(n.state.mediaProvisionDigest, isNull);
    n.dispose();
  });

  test('一份正常配置：后端落库、配方落库且被压成用户可删配方', () async {
    await putConfig(downloadRoot, _cfg());
    final n = await notifier();
    final r = await MediaProvisioning.applyOnce(n, readSettings: () => n.state);

    expect(r, startsWith('applied'));
    final b = n.state.mediaBackends.firstWhere((e) => e.id == kComfyuiDefaultBackendId);
    expect(b.baseUrl, 'http://192.168.1.211:8188');
    expect(b.kind, MediaBackendKind.comfyui);
    expect(b.capabilities, containsAll([MediaCapability.image, MediaCapability.music]));
    expect(n.state.mediaEnabled, isTrue);

    final wf = n.state.mediaWorkflows.firstWhere((e) => e.id == 'wf_minimax_image');
    expect(wf.builtin, isFalse, reason: '装机配方必须可删，不能冒充出厂内置');
    expect(wf.argBindings['prompt'], [
      ['4', 'text']
    ]);
    expect(wf.outputNodeIds, ['7']);
    expect(wf.kind, MediaKind.image);
    n.dispose();
  });

  test('同一份文件不重复应用：用户手改的地址不能被装机文件盖回去', () async {
    await putConfig(downloadRoot, _cfg());
    final n = await notifier();
    await n.ensureLoaded();
    await MediaProvisioning.applyOnce(n, readSettings: () => n.state);
    await n.flushForTest(); // 指纹也要落盘，否则"重启"后当然会再应用一次

    // 用户在面板里把地址改成自己的机器（真实使用里最常见的一步）
    final userEdited = n.state.mediaBackends
        .firstWhere((e) => e.id == kComfyuiDefaultBackendId)
        .copyWith(baseUrl: 'http://10.0.0.9:8188');
    await n.upsertMediaBackend(userEdited);
    await n.flushForTest(); // 等防抖写盘，否则"重启"读到的是旧文件（假绿）
    n.dispose();

    // 重启一次：同一份装机文件还在 Download 里
    // （SettingsService 是单例，两个 notifier 同时在世会互相覆盖写盘 ——
    //   这正是不 dispose 就 new 第二个的真实坑，测试里必须先关掉前一个。）
    final n2 = await notifier();
    await n2.ensureLoaded(); // 必须真从磁盘读回：notifier 构造时 state 是默认值
    final r2 = await MediaProvisioning.applyOnce(n2, readSettings: () => n2.state);
    expect(r2, startsWith('skipped'));
    expect(
        n2.state.mediaBackends
            .firstWhere((e) => e.id == kComfyuiDefaultBackendId)
            .baseUrl,
        'http://10.0.0.9:8188',
        reason: '指纹已记账，装机文件必须靠边站');
    n2.dispose();
  });

  test('改了内容的文件会被当成新配置再次应用（指纹按内容算）', () async {
    await putConfig(downloadRoot, _cfg(url: 'http://1.1.1.1:8188'));
    final n = await notifier();
    await MediaProvisioning.applyOnce(n, readSettings: () => n.state);

    await putConfig(downloadRoot, _cfg(url: 'http://2.2.2.2:8188'));
    final r = await MediaProvisioning.applyOnce(n, readSettings: () => n.state);
    expect(r, startsWith('applied'));
    expect(
        n.state.mediaBackends
            .firstWhere((e) => e.id == kComfyuiDefaultBackendId)
            .baseUrl,
        'http://2.2.2.2:8188');
    n.dispose();
  });

  test('命中已有后端只更新连接字段，绝不扩用户勾过的能力', () async {
    final n = await notifier();
    // 用户自己配的后端：只勾了出图（这台机器确实只能出图）
    await n.upsertMediaBackend(const MediaBackend(
      id: kComfyuiDefaultBackendId,
      name: '我的 ComfyUI',
      kind: MediaBackendKind.comfyui,
      baseUrl: 'http://old:8188',
      capabilities: [MediaCapability.image],
    ));

    await putConfig(downloadRoot, _cfg()); // 装机文件写着三种能力都有
    await MediaProvisioning.applyOnce(n, readSettings: () => n.state);

    final b = n.state.mediaBackends.firstWhere((e) => e.id == kComfyuiDefaultBackendId);
    expect(b.baseUrl, 'http://192.168.1.211:8188', reason: '连接字段以装机文件为准');
    expect(b.name, '我的 ComfyUI', reason: '名字是用户起的，装机文件不抢');
    expect(b.capabilities, [MediaCapability.image],
        reason: '能力是用户的判断，不能被装机文件扩权（扩了就会去调出不了活的后端）');
    n.dispose();
  });

  test('openMediaPanel 指令：置位后被消费即清，不会每次启动都弹面板', () async {
    await putConfig(downloadRoot, {'openMediaPanel': true});
    final n = await notifier();
    await n.ensureLoaded();
    final r = await MediaProvisioning.applyOnce(n, readSettings: () => n.state);
    expect(r, contains('openMediaPanel'));
    expect(n.state.openMediaPanelOnStart, isTrue);

    // 首页消费一次 → 必须自动清零（否则面板每次启动都盖住聊天，比不弹更糟）
    expect(await n.takeOpenMediaPanelRequest(), isTrue);
    expect(n.state.openMediaPanelOnStart, isFalse);
    expect(await n.takeOpenMediaPanelRequest(), isFalse);
    n.dispose();
  });

  test('sendOnStart 指令会记账（首页消费一次即清，见 chat_provider 侧）', () async {
    await putConfig(downloadRoot, {'sendOnStart': '/图 一只柴犬 --size 1024x1024 --seed 7'});
    final n = await notifier();
    await n.ensureLoaded();
    final r = await MediaProvisioning.applyOnce(n, readSettings: () => n.state);
    expect(r, contains('sendOnStart'));
    expect(n.state.pendingStartupMessage, '/图 一只柴犬 --size 1024x1024 --seed 7');
    n.dispose();
  });

  // ---- 装机带图（远程验"上传图→模型看图"）---------------------------------
  // 存在的理由：MIUI 相册在无障碍树里是空 content-desc、输入法吃掉 Enter，
  // 人点都难点准。这三条钉的是"能不能不靠手点把图送进 _sendMessage"。
  test('sendOnStartImage：文件真实存在才置位', () async {
    final png = File(p.join(root.path, 'camel.png'))
      ..writeAsBytesSync([0x89, 0x50, 0x4E, 0x47]);
    await putConfig(downloadRoot, {
      'sendOnStart': '图里有什么？',
      'sendOnStartImage': png.path,
    });
    final n = await notifier();
    await n.ensureLoaded();
    final r = await MediaProvisioning.applyOnce(n, readSettings: () => n.state);
    expect(r, contains('sendOnStartImage="${png.path}"'));
    expect(n.state.pendingStartupImage, png.path);
    n.dispose();
  });

  test('sendOnStartImage：路径不存在**不许**置位（否则用户收到空图气泡）',
      () async {
    await putConfig(downloadRoot, {
      'sendOnStart': '图里有什么？',
      'sendOnStartImage': '${root.path}/does_not_exist.png',
    });
    final n = await notifier();
    await n.ensureLoaded();
    final r = await MediaProvisioning.applyOnce(n, readSettings: () => n.state);
    expect(n.state.pendingStartupImage, isNull,
        reason: '不存在的路径塞进待发表，比不塞更糟');
    expect(r, contains('跳过(文件不存在'), reason: '跳过必须如实写进结论，不许静默');
    n.dispose();
  });

  test('sendOnStartImage：消费即清（重复启动不会反复附同一张图）', () async {
    final png = File(p.join(root.path, 'one.png'))..writeAsBytesSync([0x89]);
    await putConfig(downloadRoot, {'sendOnStartImage': png.path});
    final n = await notifier();
    await n.ensureLoaded();
    await MediaProvisioning.applyOnce(n, readSettings: () => n.state);
    expect(await n.takePendingStartupImage(), png.path);
    expect(await n.takePendingStartupImage(), isNull);
    expect(n.state.pendingStartupImage, isNull);
    n.dispose();
  });

  // ---- API 接入（云模型）预配 -------------------------------------------------
  // 这四条钉的是"能不能不靠手点就把对话切到云模型"，以及切路由这件事**必须可见**：
  // 激活是用户级决定，装机文件能做，但必须在日志结论里写出来，不许悄悄改。
  Map<String, dynamic> _api(Object? id, String url, String model,
          {bool? activate, String? name, bool? visionCapable}) =>
      {
        'id': id,
        'name': name ?? 'qwen38-fp4',
        'baseUrl': url,
        'apiKey': '',
        'model': model,
        if (activate != null) 'activate': activate,
        // 不传就**整个键都不写** —— 这正是真机上那个坑的形状（见下面两条测试）。
        if (visionCapable != null) 'visionCapable': visionCapable,
      };

  test('apiModel 预配：落库并按 activate 激活（日志必须如实报激活了谁）', () async {
    await putConfig(downloadRoot, {
      'apiModel': [
        _api('m_local', 'http://10.0.0.9:9999/v1', 'other', activate: false),
        _api('m_api', 'http://127.0.0.1:8090/v1', 'qwen38-fp4', activate: true),
      ],
    });
    final n = await notifier();
    await n.ensureLoaded();
    final r = await MediaProvisioning.applyOnce(n, readSettings: () => n.state);
    expect(r, contains('apiModel×2'));
    expect(r, contains('激活=m_api'), reason: '改了路由必须在结论里说，不能静默');
    final m = n.state.apiModels.firstWhere((e) => e.id == 'm_api');
    expect(m.baseUrl, 'http://127.0.0.1:8090/v1');
    expect(m.model, 'qwen38-fp4');
    expect(n.state.activeApiModelId, 'm_api');
    expect(n.state.activeApiModel()?.id, 'm_api', reason: '路由判据就是这个 getter');
    // 关键：智能体那一层也必须一起钉过去。只激活 API 模型 = 半截配置，
    // 智能体会跟随"本地优先"回到端侧 4B（真机卡十几分钟不出字就是这么来的）。
    expect(n.state.agentModelSource, 'api');
    expect(n.state.agentModelId, 'm_api');
    expect(r, contains('智能体'));
    n.dispose();
  });

  test('没写 activate 就不许动路由：本地优先不能被装机文件悄悄换掉', () async {
    await putConfig(downloadRoot, {
      'apiModel': [_api('m_api', 'http://127.0.0.1:8090/v1', 'qwen38-fp4')]
    });
    final n = await notifier();
    await n.ensureLoaded();
    final r = await MediaProvisioning.applyOnce(n, readSettings: () => n.state);
    expect(r, contains('未激活'));
    expect(r, isNot(contains('激活=')));
    expect(n.state.apiModels.any((e) => e.id == 'm_api'), isTrue);
    expect(n.state.agentModelSource, isNull,
        reason: '没授权激活就不许把智能体也拐到 API 上');
    expect(n.state.activeApiModelId, isNull,
        reason: '配了≠启用；启用是用户级开关，装机文件无权替他决定用云模型');
    n.dispose();
  });

  test('命中已有 API 模型只覆盖连接字段，显示名归用户', () async {
    final n = await notifier();
    await n.ensureLoaded();
    await n.addApiModel(const ApiModelConfig(
      id: 'm_api',
      name: '我自己起的名字',
      baseUrl: 'http://旧地址:1234/v1',
      apiKey: '旧密钥',
      model: '旧模型',
    ));
    await putConfig(downloadRoot, {
      'apiModel': [_api('m_api', 'http://127.0.0.1:8090/v1', 'qwen38-fp4',
          name: '装机给的名字', activate: true)]
    });
    final r = await MediaProvisioning.applyOnce(n, readSettings: () => n.state);
    expect(r, contains('apiModel×1'));
    final m = n.state.apiModels.firstWhere((e) => e.id == 'm_api');
    expect(m.baseUrl, 'http://127.0.0.1:8090/v1', reason: '连接字段该被装机文件更新');
    expect(m.model, 'qwen38-fp4');
    expect(m.name, '我自己起的名字', reason: '显示名是用户改过的，不能被装机文件夺回');
    n.dispose();
  });

  test('apiModel 没写 model 键 → 用户已填的模型名不被夺走', () async {
    final n = await notifier();
    await n.ensureLoaded();
    await n.addApiModel(const ApiModelConfig(
      id: 'm_api',
      name: 'n',
      baseUrl: 'http://旧地址:1/v1',
      apiKey: '',
      model: '旧模型',
    ));
    await putConfig(downloadRoot, {
      'apiModel': [
        {
          'id': 'm_api',
          'name': '装机给的名字',
          'baseUrl': 'http://127.0.0.1:8090/v1',
          'apiKey': '',
          // 故意不写 model 键：连接地址更新，模型名归用户。
          'activate': true
        }
      ]
    });
    final r = await MediaProvisioning.applyOnce(n, readSettings: () => n.state);
    expect(r, contains('apiModel×1'));
    final m = n.state.apiModels.firstWhere((e) => e.id == 'm_api');
    expect(m.baseUrl, 'http://127.0.0.1:8090/v1');
    expect(m.model, '旧模型', reason: '没写 model 键就不许把用户已填的名字抹成空');
    n.dispose();
  });

  test('model 显式空串 = 跟随端点，不按坏条目跳过', () async {
    await putConfig(downloadRoot, {
      'apiModel': [
        {
          'id': 'm_api',
          'name': '跟随端点',
          'baseUrl': 'http://127.0.0.1:8090/v1',
          'apiKey': '',
          'model': '',
          'activate': true
        }
      ]
    });
    final n = await notifier();
    await n.ensureLoaded();
    final r = await MediaProvisioning.applyOnce(n, readSettings: () => n.state);
    expect(r, isNot(contains('跳过')), reason: '空串是"跟随端点"的显式声明，不是坏条目');
    expect(r, contains('激活=m_api'));
    final m = n.state.apiModels.firstWhere((e) => e.id == 'm_api');
    expect(m.model, '');
    n.dispose();
  });

  test('apiModel 写坏只跳过该条，不炸启动也不影响其它配置', () async {
    await putConfig(downloadRoot, {
      'apiModel': [
        {'id': 'bad'}, // 缺 baseUrl/model
        _api('m_api', 'http://127.0.0.1:8090/v1', 'qwen38-fp4', activate: true),
      ],
      'mediaEnabled': true,
    });
    final n = await notifier();
    await n.ensureLoaded();
    final r = await MediaProvisioning.applyOnce(n, readSettings: () => n.state);
    expect(r, contains('apiModel(跳过'), reason: '坏条目要点名跳过，不是整批丢弃');
    expect(r, contains('apiModel×1'));
    expect(n.state.mediaEnabled, isTrue, reason: '一条坏 API 不该连累别的字段');
    expect(n.state.activeApiModelId, 'm_api');
    n.dispose();
  });

  test('智能体总闸：agentEnabled 显式给出就照配', () async {
    await putConfig(downloadRoot, {'agentEnabled': false, 'mediaEnabled': true});
    final n = await notifier();
    await n.ensureLoaded();
    final r = await MediaProvisioning.applyOnce(n, readSettings: () => n.state);
    expect(r, contains('agentEnabled=false'));
    expect(n.state.agentEnabled, isFalse);
    n.dispose();
  });

  test('指定了智能体用云模型，就必须把总闸一起打开（否则模型只会用文本演工具）', () async {
    final n = await notifier();
    await n.ensureLoaded();
    await n.setAgentEnabled(false); // 复现真机现场：闸被关了，请求全走普通聊天
    expect(n.state.agentEnabled, isFalse);
    await putConfig(downloadRoot, {
      'apiModel': [_api('m_api', 'http://127.0.0.1:8090/v1', 'qwen38-fp4',
          activate: true)]
    });
    final r = await MediaProvisioning.applyOnce(n, readSettings: () => n.state);
    expect(n.state.agentEnabled, isTrue,
        reason: '配了"智能体用哪个模型"却不开闸 = 配了个不执行的开关');
    expect(r, contains('代开智能体总闸'), reason: '代开用户级开关必须在结论里认账');
    n.dispose();
  });

  test('没让激活 API 模型时不许擅开智能体总闸', () async {
    final n = await notifier();
    await n.ensureLoaded();
    await n.setAgentEnabled(false);
    await putConfig(downloadRoot, {
      'apiModel': [_api('m_api', 'http://127.0.0.1:8090/v1', 'qwen38-fp4')]
    });
    await MediaProvisioning.applyOnce(n, readSettings: () => n.state);
    expect(n.state.agentEnabled, isFalse, reason: '无关的预配字段不该动用户的智能体开关');
    n.dispose();
  });

  test('坏 JSON / 坏结构只返回结论，不抛异常（预配不能把 App 打不开）', () async {
    final n = await notifier();
    await putConfig(downloadRoot, '{"backends": [ 这不是 json');
    final r = await MediaProvisioning.applyOnce(n, readSettings: () => n.state);
    expect(r, startsWith('bad-json'));
    expect(n.state.mediaProvisionDigest, isNull, reason: '没配上就不记账，留着下次重试');

    await putConfig(downloadRoot, '[]'); // 顶层不是对象
    final r2 = await MediaProvisioning.applyOnce(n, readSettings: () => n.state);
    expect(r2, startsWith('bad-format'));
    n.dispose();
  });

  // 视觉声明（visionCapable）—— 真机踩过的坑：装机文件不写这个键，`fromJson`
  // 默认 false，于是能看图的端点被当成不能看图，用户只看到一句
  // 「当前模型不支持视觉」，而真源只是这里少写一行（api_model.dart：
  // 无法可靠自动探测，由用户声明）。两条一起钉："声明了必须落地"、
  // "没声明不许把用户已开的关掉"。
  test('apiModel 显式声明 visionCapable:true 要落库（上传图不再被剥）',
      () async {
    await putConfig(downloadRoot, {
      'apiModel': [
        _api('m_vis', 'http://127.0.0.1:8090/v1', 'qwen38-fp4',
            activate: true, visionCapable: true),
      ],
    });
    final n = await notifier();
    await n.ensureLoaded();
    await MediaProvisioning.applyOnce(n, readSettings: () => n.state);
    expect(n.state.apiModels.firstWhere((e) => e.id == 'm_vis').visionCapable,
        isTrue);
    n.dispose();
  });

  test('apiModel 漏写 visionCapable **不许**把用户已开的视觉关掉（回滚=倒退）',
      () async {
    final n = await notifier();
    await n.ensureLoaded();
    // 用户先在设置页勾过「支持视觉（图片理解）」。
    // 必须构造**真** ApiModelConfig：早先这里塞了个 Map 再 `as dynamic` 绕开
    // 编译期检查，前提根本没成立（跑起来才炸 not a subtype）。
    await n.addApiModel(ApiModelConfig.fromJson(
        _api('m_keep', 'http://127.0.0.1:8090/v1', 'qwen38-fp4',
            visionCapable: true)));
    expect(n.state.apiModels.firstWhere((e) => e.id == 'm_keep').visionCapable,
        isTrue,
        reason: '前提不成立的话这条测试就是假的（addApiModel 没存住该字段）');
    // 再推一份没写 visionCapable 的新配置（换了 baseUrl 这种正常改动）。
    await putConfig(downloadRoot, {
      'apiModel': [
        _api('m_keep', 'http://127.0.0.1:8091/v1', 'qwen38-fp4'),
      ],
    });
    await MediaProvisioning.applyOnce(n, readSettings: () => n.state);
    final m = n.state.apiModels.firstWhere((e) => e.id == 'm_keep');
    expect(m.baseUrl, 'http://127.0.0.1:8091/v1', reason: '连接字段照更新');
    expect(m.visionCapable, isTrue,
        reason: '未声明的字段不是"要求关掉"，静默回滚用户的选择等于倒退');
    n.dispose();
  });

  test('只带工作流不带后端也能配（配方引用已存在的出厂后端）', () async {
    final n = await notifier();
    // 先有出厂播种的 comfyui_default
    await n.upsertMediaBackend(const MediaBackend(
      id: kComfyuiDefaultBackendId,
      name: 'ComfyUI（本机 GPU）',
      kind: MediaBackendKind.comfyui,
      baseUrl: 'http://x:8188',
      capabilities: [MediaCapability.image],
    ));
    await putConfig(downloadRoot, {'workflows': _cfg(withWorkflow: true)['workflows']});
    final r = await MediaProvisioning.applyOnce(n, readSettings: () => n.state);
    expect(r, contains('backends=0'));
    expect(r, contains('workflows=1'));
    expect(n.state.mediaWorkflows.any((e) => e.id == 'wf_minimax_image'), isTrue);
    n.dispose();
  });

  // =========================================================================
  // 僵尸条目清理（真机复验抓出来的坑）
  //
  // 现象：装机文件从"音乐走 ComfyUI"换成"音乐走 ACE-Step"之后，logcat 里仍是
  //   [Media] slash 音乐 认领：backend=comfyui_default workflow=wf_fake_music
  // 面板上看不到任何异常 —— 因为预配只 upsert、从不删，旧条目还活着，而且
  // **带节点图的旧配方比新配方"更像能提交"**，于是把请求劫持回了老服务。
  // 这不是"列表多一行"的观感问题，是路由错到另一个机器的功能故障。
  // =========================================================================
  group('僵尸条目清理与物种纠正', () {
    Map<String, dynamic> archCfg({
      required List<Map<String, dynamic>> backends,
      required List<Map<String, dynamic>> workflows,
    }) =>
        {
          'mediaEnabled': true,
          'probeOnApply': false,
          'backends': backends,
          'workflows': workflows,
        };

    Map<String, dynamic> oldMusicOnComfy() => archCfg(
          backends: [
            {
              'id': 'comfy_old',
              'name': 'ComfyUI（旧）',
              'kind': 'comfyui',
              'baseUrl': 'http://10.0.0.1:8188',
              'enabled': true,
              'capabilities': ['image', 'music', 'video'],
            }
          ],
          workflows: [
            {
              'id': 'wf_fake_music',
              'name': '配乐（假后端·带节点图）',
              'backendId': 'comfy_old',
              'kind': 'music',
              'isDefault': true,
              'workflowJson': {
                '1': {'class_type': 'EmptyLatentAudio', 'inputs': {'seconds': 30}}
              },
            }
          ],
        );

    Map<String, dynamic> newMusicOnAce() => archCfg(
          backends: [
            {
              'id': 'ace1',
              'name': 'ACE-Step',
              'kind': 'acestep',
              'baseUrl': 'http://10.0.0.9:8190',
              'enabled': true,
              'capabilities': ['music'],
            }
          ],
          workflows: [
            {
              'id': 'wf_ace_music',
              'name': 'ACE-Step 配乐',
              'backendId': 'ace1',
              'kind': 'music',
              'isDefault': true,
            }
          ],
        );

    test('换装机文件后，上一份预配建的条目被删除（不删=劫持路由）', () async {
      await putConfig(downloadRoot, oldMusicOnComfy());
      final n = await notifier();
      expect(await MediaProvisioning.applyOnce(n, readSettings: () => n.state),
          startsWith('applied'));
      expect(n.state.mediaBackends.map((b) => b.id), contains('comfy_old'));
      expect(n.state.mediaProvisionedIds, containsAll(['comfy_old', 'wf_fake_music']));

      // 换成"音乐走 ACE-Step"的架构
      await putConfig(downloadRoot, newMusicOnAce());
      final r = await MediaProvisioning.applyOnce(n, readSettings: () => n.state);
      expect(r, startsWith('applied'));
      expect(r, contains('tidy='), reason: '日志要如实报清删了几条，否则用户不知道配置变了');
      expect(n.state.mediaBackends.map((b) => b.id), isNot(contains('comfy_old')),
          reason: '上一份预配建的后端，本次文件没声明 → 必须删');
      expect(n.state.mediaWorkflows.map((w) => w.id), isNot(contains('wf_fake_music')),
          reason: '僵尸配方是路由错乱的根源');
      expect(n.state.mediaWorkflows.map((w) => w.id), contains('wf_ace_music'));
      expect(n.state.mediaProvisionedIds, containsAll(['ace1', 'wf_ace_music']));
      n.dispose();
    });

    test('只删自己建过的：用户在面板手配的后端不受装机文件增删影响', () async {
      final n = await notifier();
      // 用户手配一台（不经预配，故不在所有权账上）
      await n.upsertMediaBackend(const MediaBackend(
        id: 'mine',
        name: '我自己配的',
        kind: MediaBackendKind.comfyui,
        baseUrl: 'http://10.0.0.5:8188',
        capabilities: [MediaCapability.image],
      ));
      await putConfig(downloadRoot, newMusicOnAce());
      expect(await MediaProvisioning.applyOnce(n, readSettings: () => n.state),
          startsWith('applied'));
      expect(n.state.mediaBackends.map((b) => b.id), contains('mine'),
          reason: '装机文件无权删用户手配的东西');
      n.dispose();
    });

    test('kind 由装机文件说了算：物种是"这个地址是什么服务"的连接事实', () async {
      final n = await notifier();
      // 早期版本把 kind 当用户偏好冻住：地址改了物种没改 → 请求全打错端点
      await n.upsertMediaBackend(const MediaBackend(
        id: 'ace1',
        name: 'ACE-Step（配错过）',
        kind: MediaBackendKind.comfyui,
        baseUrl: 'http://10.0.0.8:8188',
        capabilities: [MediaCapability.music],
      ));
      await putConfig(downloadRoot, newMusicOnAce());
      expect(await MediaProvisioning.applyOnce(n, readSettings: () => n.state),
          startsWith('applied'));
      final b = n.state.mediaBackends.firstWhere((e) => e.id == 'ace1');
      expect(b.kind, MediaBackendKind.acestep);
      expect(b.baseUrl, 'http://10.0.0.9:8190');
      expect(b.name, 'ACE-Step（配错过）', reason: '名字仍是用户的，装机文件不许抢');
      n.dispose();
    });

    test('物种裁剪也作用在预配落库后的状态上（ACE-Step 留不住图片能力）', () async {
      final n = await notifier();
      await putConfig(downloadRoot, archCfg(
        backends: [
          {
            'id': 'ace_bad',
            'name': 'ACE-Step（勾满）',
            'kind': 'acestep',
            'baseUrl': 'http://10.0.0.9:8190',
            'enabled': true,
            'capabilities': ['image', 'music', 'video'], // 用户手滑勾满
          }
        ],
        workflows: [],
      ));
      expect(await MediaProvisioning.applyOnce(n, readSettings: () => n.state),
          startsWith('applied'));
      expect(
          n.state.mediaBackends.firstWhere((e) => e.id == 'ace_bad').capabilities,
          [MediaCapability.music]);
      n.dispose();
    });
  });
}
