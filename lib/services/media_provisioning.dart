// 媒体后端「装机预配」（provisioning）。
//
// 干什么：开机首次启动时，从公共 Download 目录读一份 `tongyilite_media_config.json`，
// 把里面的后端连接信息与具名工作流（配方）落到设置里。
//
// 为什么要有它：
//  1. **装机/批量部署**：给一批测试机或渠道机预置同一台 ComfyUI 地址与同一套配方，
//     不必逐台手点设置面板（面板要填地址、要贴 JSON、要选落点，纯手工十分钟起步）。
//  2. **无头验收**：连不上 UI、不能注入点击的机器（MIUI 侧边栏吃掉左缘触摸、
//     没开「USB 调试（安全设置）」时连 input 都被拒），只要 `adb push` 一个 json
//     再重启 App，就能从 `[Media]` 日志确认「配置进了设置 + 手机到 ComfyUI 的
//     真网络路径通不通」，不必靠肉眼点坐标。
//
// 安全边界（这是**真功能**不是调试后门，所以刻意收紧）：
//  * 只接受两个固定文件名与固定目录（Download/TongYi-Lite 优先，Download 兜底），
//    不读任意路径、不接受外部传入路径参数。
//  * 每个文件**只应用一次**：SHA1 记进设置（[SettingsNotifier.markMediaProvisionApplied]），
//    重启不重复覆盖。否则用户在面板里手改的地址会在下次启动被装机文件盖回去 ——
//    那是"设置不生效"的经典成因。
//  * 后端按 id 命中已存在的条目时，**只覆盖连接字段**（baseUrl/apiKey/enabled），
//    不动用户勾过的 capabilities —— 能力是用户对"这台能出什么"的判断，
//    不能被装机文件悄悄扩权（扩了模型就会去调出不了活的后端）。
//  * 解析失败只记日志、不影响启动：预配是锦上添花，绝不能把 App 打不开。
import 'dart:convert';
import 'dart:io';

import 'package:flutter/foundation.dart';

import '../models/api_model.dart';
import '../models/media_backend.dart';
import '../providers/settings_provider.dart';
import 'settings_service.dart';
import 'acestep_gen_service.dart';
import 'comfyui_gen_service.dart';
import 'unsloth_gen_service.dart';

class MediaProvisioning {
  MediaProvisioning._();

  static const fileName = 'tongyilite_media_config.json';
  static const _dirName = 'TongYi-Lite';

  /// **仅供测试**：换掉 Download 根目录（纯 Dart 测试环境里没有
  /// `/storage/emulated/0`，不换就只能对着空气测）。
  @visibleForTesting
  static String? downloadRootOverrideForTest;

  /// 找候选文件：优先 `Download/TongYi-Lite/`，兜底 `Download/`。
  /// 用公共 Download 而不是应用私有目录，是为了 `adb push` 无需 root
  /// （release 包不可 run-as、设备无 su、SELinux Enforcing）。
  static File? _locate() {
    final ext = Directory(downloadRootOverrideForTest ??
        '/storage/emulated/0/Download');
    for (final p in [
      '${ext.path}/$_dirName/$fileName',
      '${ext.path}/$fileName',
    ]) {
      final f = File(p);
      try {
        if (f.existsSync()) return f;
      } catch (_) {}
    }
    return null;
  }

  /// 应用预配文件（若存在且未应用过）。返回一句话结论，供日志与后续 UI 复用。
  ///
  /// [notifier] 由调用方（首页启动路径）传入 —— 写设置只有 SettingsNotifier
  /// 一个写者，这里绝不直写磁盘（否则与它的防抖全量写互相覆盖，丢更新）。
  /// [readSettings] 同样由调用方给（`() => ref.read(settingsProvider)`）：
  /// `state` 是 StateNotifier 的 protected/visibleForTesting 成员，外部直接读
  /// 是绕过封装，analyzer 也会拦。
  static Future<String> applyOnce(SettingsNotifier notifier,
      {required InferenceSettings Function() readSettings}) async {
    final file = _locate();
    if (file == null) return 'no-file';
    final String raw;
    try {
      raw = await file.readAsString();
    } catch (e) {
      return 'read-failed: $e';
    }
    final digest = _sha1(raw);
    if (readSettings().mediaProvisionDigest == digest) {
      return 'skipped(already-applied $digest)';
    }

    final Map<String, dynamic> json;
    try {
      final decoded = jsonDecode(raw);
      if (decoded is! Map<String, dynamic>) {
        return 'bad-format: 顶层必须是对象';
      }
      json = decoded;
    } catch (e) {
      debugPrint('[Media] provision JSON 解析失败: $e');
      return 'bad-json: $e';
    }

    final buf = StringBuffer('applied');
    try {
      // 1) 总开关（可选）：装机常希望"开箱即用"，但也允许预配直接关掉媒体能力。
      final enabled = json['mediaEnabled'];
      if (enabled is bool) {
        await notifier.setMediaEnabled(enabled);
        buf.write(' mediaEnabled=$enabled');
      }

      // 1.5) QA/装机直达：请求本次启动直接打开媒体面板（见字段注释）。
      if (json['openMediaPanel'] == true) {
        await notifier.requestOpenMediaPanel(true);
        buf.write(' openMediaPanel');
      }

      // 1.6) 装机引导：首次启动替用户发一句话（真实用途——渠道机首启引导用户
      //      跑通一次；这里也是远程验生成链路的把手，免得被 MIUI 输入法咬）。
      final greeting = json['sendOnStart'];
      if (greeting is String && greeting.trim().isNotEmpty) {
        await notifier.setPendingStartupMessage(greeting.trim());
        buf.write(' sendOnStart="${greeting.trim()}"');
      }

      // 1.62) 装机带图：与 sendOnStart 同一个把手，只是这次替用户"附上图"。
      //   存在的理由（见 pendingStartupImage 注释）：MIUI 相册面板在无障碍树里是
      //   空 content-desc，人点都难点准，"上传图问模型"这条链路此前只能靠肉眼。
      //   **路径必须真实存在才置位** —— 塞一个不存在的路径进去，用户看到的会是
      //   一个空图气泡或者一条莫名其妙的失败，比不塞更糟；校验失败要在日志里
      //   如实说，不许静默吞掉。
      final startImg = json['sendOnStartImage'];
      if (startImg is String && startImg.trim().isNotEmpty) {
        final path = startImg.trim();
        final exists = File(path).existsSync();
        if (exists) {
          await notifier.setPendingStartupImage(path);
          buf.write(' sendOnStartImage="$path"');
        } else {
          buf.write(' sendOnStartImage=跳过(文件不存在:$path)');
        }
      }

      // 1.65) 智能体模式总开关。**这是"有没有 agent"的总闸**：关掉时 [sendMessage]
      //   直接走普通聊天，工具注册表根本不参与，模型只能对着提示词里的 `[可用工具]`
      //   说明**用文本演**一个工具调用（真机实测：回复就是一段
      //   `{"tool":"generate_image","prompt":"…"}`，一个字都没执行）。
      //   验收"智能体能力"之前必须先确认这一项，否则测的是聊天，不是 agent。
      final agentOn = json['agentEnabled'];
      if (agentOn is bool) {
        await notifier.setAgentEnabled(agentOn);
        buf.write(' agentEnabled=$agentOn');
      }

      // 1.7) API 接入（云模型）预配：同一份装机文件也能把"对话用哪个 API 模型"落好。
      //   为什么放这儿而不是只靠设置面板：面板里"启用 API 接入"那个开关在真机上
      //   几乎点不动（Flutter 自绘 Switch 在 uiautomator 里是匿名节点，只能靠截图
      //   目测坐标，K40 为此耗掉十几轮），而本文件的存在理由（见头注释"无头验收"）
      //   恰恰就是绕开手点。边界与后端预配同规：每个文件只应用一次（digest 去重），
      //   按 id 命中时只覆盖连接字段、保留用户改过的显示名；**激活**是用户级开关，
      //   所以在这里做就必须在日志里如实写出来，不许静默改路由。
      final apiModels = (json['apiModel'] as List?) ?? const [];
      var nApi = 0;
      String? activated;
      for (final e in apiModels.whereType<Map<String, dynamic>>()) {
        final ApiModelConfig incoming;
        try {
          incoming = ApiModelConfig.fromJson(e);
        } catch (err) {
          buf.write(' apiModel(跳过:${e['id'] ?? '?'}:$err)');
          continue;
        }
        // model 允许留空 = 跟随端点（与设置面板同语义）；id/baseUrl 仍必填。
        if (incoming.id.isEmpty || incoming.baseUrl.isEmpty) {
          buf.write(' apiModel(跳过:缺id/baseUrl)');
          continue;
        }
        // 用 readSettings() 而不是直读 notifier.state：后者是 visibleForTesting/protected，
        // 在本文件里也是既有惯例（指纹判定就走 readSettings）。
        final existing = readSettings().apiModels.where((m) => m.id == incoming.id);
        if (existing.isEmpty) {
          await notifier.addApiModel(incoming);
        } else {
          // 只覆盖连接字段：显示名归用户，装机文件不夺。
          //
          // **可选能力位必须"写了才覆盖"**（与上面后端合并"能力保持用户勾选"同
          // 一条语义）。直接拿 `incoming.xxx` 覆盖是坑：`ApiModelConfig.fromJson`
          // 对缺失的 `visionCapable` 取默认 false，于是**一份没写这个键的装机
          // 文件会把用户在设置页勾过的「支持视觉」静默关掉** —— 表现就是
          // 上传图只弹「当前模型不支持视觉」，而原因只是这份新配置少写一行。
          // `thinkingEffort` / `thinkingFamily` 同病（未写 → 抹成 null，
          // 思考强度被重置回默认），一并按 containsKey 处理。
          final old = existing.first;
          await notifier.updateApiModel(ApiModelConfig(
            id: old.id,
            name: old.name.isEmpty ? incoming.name : old.name,
            baseUrl: incoming.baseUrl,
            apiKey: incoming.apiKey,
            // model 同可选能力位：写了才覆盖（空串=显式声明"跟随端点"也照写）；
            // 没写则保留用户已填的名字，装机文件不夺。
            model: e.containsKey('model') ? incoming.model : old.model,
            temperature:
                e.containsKey('temperature') ? incoming.temperature : old.temperature,
            maxTokens:
                e.containsKey('maxTokens') ? incoming.maxTokens : old.maxTokens,
            visionCapable: e.containsKey('visionCapable')
                ? incoming.visionCapable
                : old.visionCapable,
            contextWindow:
                e.containsKey('contextWindow') ? incoming.contextWindow : old.contextWindow,
            thinkingEffort: e.containsKey('thinkingEffort')
                ? incoming.thinkingEffort
                : old.thinkingEffort,
            thinkingFamily: e.containsKey('thinkingFamily')
                ? incoming.thinkingFamily
                : old.thinkingFamily,
          ));
        }
        nApi++;
        // activate=true 的那条成为当前模型（等同面板里打开"启用 API 接入"）。
        if (e['activate'] == true) activated = incoming.id;
      }
      if (activated != null) {
        await notifier.setActiveApiModel(activated);
        // 光激活 API 模型**不等于智能体用它**：智能体另有 agentModelSource 这一层，
        // 留 null 时跟随默认路由 = "本地优先"（[resolveGenerationRoutePlan]），
        // 本地模型只要还加载着，激活了 API 也照样把请求打给端侧 4B —— 真机表现是
        // 一条自然语言请求卡十几分钟不出字（0.5 tok/s 在 prefill 49 条历史）。
        // 装机文件既然替用户开了 API，就必须把这层一起钉到 'api'，否则配了个半截。
        await notifier.setAgentModel('api', activated);
        // 指定了"智能体用哪个模型"却开着智能体总闸，等于配了个不执行的开关：
        // 模型只会用文本演工具调用。既然这份文件表达了"用云模型跑智能体"的意图，
        // 就把闸一起打开，并在日志里说明是**本文件代开**的，不静默。
        final gateOpened = !readSettings().agentEnabled;
        if (gateOpened) await notifier.setAgentEnabled(true);
        buf.write(' apiModel×$nApi **激活=$activated（对话+智能体均走 API）**'
            '${gateOpened ? ' [代开智能体总闸]' : ''}');
      } else if (nApi > 0) {
        buf.write(' apiModel×$nApi(未激活，路由仍本地优先)');
      }

      // 2) 后端：按 id upsert；已存在只覆盖连接字段。
      final backends = (json['backends'] as List?) ?? const [];
      final declaredIds = <String>[
        for (final e in backends.whereType<Map<String, dynamic>>())
          if ((e['id'] as String?)?.isNotEmpty ?? false) e['id'] as String,
      ];
      var nBackends = 0;
      for (final e in backends.whereType<Map<String, dynamic>>()) {
        final incoming = MediaBackend.fromJson(e);
        if (incoming.id.isEmpty || incoming.name.isEmpty) continue;
        final existing = readSettings()
            .mediaBackends
            .where((b) => b.id == incoming.id)
            .firstOrNull;
        final merged = existing == null
            ? incoming
            : existing.copyWith(
                // 名字**不覆盖**：条目是用户起的、按 id 认人的，装机文件抢名字
                // 只会让用户在列表里认不出自己那台（地址才是装机该管的连接信息）。
                //
                // kind **要覆盖**：物种描述的是"这个地址到底是什么服务"，属连接事实
                // —— 早期版本误把它当用户偏好冻住，结果地址改成 ACE-Step 而物种还
                // 是 comfyui，请求全打错端点，用户看到的是"配了但死活不通"。
                kind: incoming.kind,
                baseUrl: incoming.baseUrl,
                apiKey: incoming.apiKey,
                enabled: incoming.enabled,
              );
        final dropped = stripImpossibleCapabilities(merged.kind, merged.capabilities);
        if (dropped.isNotEmpty) {
          debugPrint('[Media] provision ${merged.id}: 物种 ${merged.kind.name} '
              '不可能产出 ${dropped.map((c) => c.name).toList()}，已从能力里裁掉'
              '（用户勾选保留其余项）');
        }
        await notifier.upsertMediaBackend(merged);
        nBackends++;
        debugPrint('[Media] provision backend ${merged.id} '
            'kind=${merged.kind.name} url="${merged.baseUrl}" '
            'caps=${merged.capabilities.map((c) => c.name).toList()} '
            '(${existing == null ? "新增" : "只更新连接字段，能力保持用户勾选"})');
      }
      buf.write(' backends=$nBackends');

      // 3) 具名工作流（配方）。builtin 一律压成 false：装机带进来的配方用户要能删。
      final workflows = (json['workflows'] as List?) ?? const [];
      var nWorkflows = 0;
      for (final e in workflows.whereType<Map<String, dynamic>>()) {
        final wf = MediaWorkflow.fromJson({...e, 'builtin': false});
        if (wf.id.isEmpty || wf.name.isEmpty || wf.backendId.isEmpty) continue;
        declaredIds.add(wf.id);
        await notifier.upsertMediaWorkflow(wf);
        nWorkflows++;
        debugPrint('[Media] provision workflow ${wf.id} name="${wf.name}" '
            'kind=${wf.kind.name} backend=${wf.backendId} '
            'nodes=${wf.workflowJson?.length ?? 0} '
            'slots=${wf.argBindings.keys.toList()}');
      }
      buf.write(' workflows=$nWorkflows');

      // 2.5) **清理僵尸配方**（真机复验抓出来的坑）：上一份装机文件建过、这次文件里
      // 没有的条目一律删掉。不删的后果不是"列表多一行"那么无害 —— 旧条目往往更
      // "像能提交"（带节点图），resolve() 会选中它，表现为"音乐请求被发去 ComfyUI"。
      // 只删自己建过的（按上次记账），用户在面板手配的东西永不被动。
      final owned = readSettings().mediaProvisionedIds.toSet();
      var nTidy = 0;
      for (final id in owned.difference(declaredIds.toSet())) {
        if (readSettings().mediaBackends.any((b) => b.id == id)) {
          await notifier.removeMediaBackend(id);
          nTidy++;
          debugPrint('[Media] provision tidy: 删除上次预配的后端 $id（本次文件未声明）');
        }
        if (readSettings().mediaWorkflows.any((w) => w.id == id)) {
          await notifier.removeMediaWorkflow(id);
          nTidy++;
          debugPrint('[Media] provision tidy: 删除上次预配的配方 $id（本次文件未声明）');
        }
      }
      if (nTidy > 0) buf.write(' tidy=$nTidy');
      // 记账本次建了哪些（同步落盘，见 recordMediaProvisionedIds 注释）。
      await notifier.recordMediaProvisionedIds(declaredIds);
    } catch (e) {
      // 已经写进去的部分不回滚（upsert 幂等，重推一份对的即可），但**不记账**，
      // 让下一次启动还能重试 —— 记账了反而永远卡在"半份配置"。
      debugPrint('[Media] provision 应用中断: $e');
      return 'partial-failed: $e';
    }

    // 4) 可选：预配完立刻探一次，把"手机到后端的真网络路径"结论打进日志。
    //    这一步是验收最想要的：它证明 baseUrl 不只是存进去了，而是真能打通。
    if (json['probeOnApply'] == true) {
      for (final b in readSettings().mediaBackends.where((b) => b.enabled)) {
        try {
          // 按物种路由探测器：拿 ComfyUI 的 /system_stats 去探 ACE-Step 只会得到
          // "404，别指向前端静态站"这种**误导**结论（真机复验时就把 ACE-Step 探成了
          // 看起来坏了的 ComfyUI）。
          final (health, probe) = switch (b.kind) {
            MediaBackendKind.acestep => (
                await AceStepGenService.instance.checkHealth(b),
                await AceStepGenService.instance.probe(b),
              ),
            MediaBackendKind.unsloth || MediaBackendKind.generic => (
                await UnslothGenService.instance.checkHealth(b),
                await UnslothGenService.instance.probe(b),
              ),
            MediaBackendKind.comfyui => (
                await ComfyuiGenService.instance.checkHealth(b),
                await ComfyuiGenService.instance.probe(b),
              ),
          };
          debugPrint('[Media] provision probe ${b.id} '
              'url=${b.effectiveBaseUrl} reachable=${health.reachable} '
              'authorized=${health.authorized} device=${health.deviceName} '
              'vramMB=${(health.vramBytes / 1048576).round()} '
              'version=${health.version ?? probe.version} '
              'customNodes=${probe.customNodeCount} msg=${health.message}');
        } catch (e) {
          debugPrint('[Media] provision probe ${b.id} threw: $e');
        }
      }
    }

    await notifier.markMediaProvisionApplied(digest);
    debugPrint('[Media] provision done digest=$digest file=${file.path}');
    return '$buf digest=$digest';
  }

  /// 短摘要（SHA1 前 12 位）当"这份文件已应用"的凭证。
  static String _sha1(String s) {
    final bytes = const Utf8Encoder().convert(s);
    // crypto 包不在依赖里，为一个去重标记引包不值；FNV-1a 128bit 双轮足够
    // 区分"同一台机器上的两份不同配置"（碰撞概率对这里的应用场景无关紧要）。
    int fnv(List<int> data, int seed) {
      var h = seed;
      for (final b in data) {
        h = (h ^ b) & 0xFFFFFFFFFFFFFFFF;
        h = (h * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF;
      }
      return h;
    }

    final a = fnv(bytes, 0xcbf29ce484222325);
    final b = fnv(bytes.reversed.toList(), 0x9e3779b97f4a7c15);
    return (a.toRadixString(16).padLeft(16, '0') +
            b.toRadixString(16).padLeft(16, '0'))
        .substring(0, 12);
  }
}
