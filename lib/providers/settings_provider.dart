import 'dart:async';

import 'package:flutter/foundation.dart'
    show debugPrint, visibleForTesting;
import 'package:flutter/widgets.dart' show AppLifecycleListener;
import 'package:flutter_riverpod/flutter_riverpod.dart';
import '../agent/mcp/mcp_client.dart' show McpServerConfig;
import '../agent/dev/ssh/secret_store.dart'
    show deleteSshSecrets, migrateSshSecrets, saveSshSecrets;

import '../agent/adb/adb_targets.dart';
import '../agent/dev/ssh/ssh_credentials.dart' show SshConfig;
import '../agent/web_search/web_search_provider.dart';
import '../models/agent_persona.dart';
import '../models/api_model.dart';
import '../models/media_backend.dart';
import '../services/image_gen_service.dart' show kImageGenSizes;
import '../services/settings_service.dart';

/// 持有推理引擎设置（GPU 开??/ 卸载层数），并在变更时持久化到本地文件??
class SettingsNotifier extends StateNotifier<InferenceSettings> {
  final SettingsService _service;

  /// 落盘防抖窗口（健康度整改）：全仓 107 个 setter 此前每次全量
  /// jsonEncode + writeAsString + rename，拖滑块每帧落盘是 I/O 放大。
  /// 窗口内的多次变更合并为最后一次全量写；窗口内 state 已在内存生效，
  /// UI 无感知。窗口未到期时的兜底见 [_flushNow] 的三个触发时机。
  static const _persistDebounceWindow = Duration(milliseconds: 400);

  Timer? _persistTimer;

  /// 防抖窗口内已有未落盘的改动（避免空转 flush）。
  bool _dirty = false;

  /// **首帧加载竞态闸（P0）**：构造里 `_load()` 不 await，state 在加载完成前
  /// 仍是 `const InferenceSettings()` 出厂值。开机引导期任何一次 setter 都会
  /// 把「出厂值 + 这一处改动」整份盖回磁盘，用户的全部设置被抹掉。
  /// 所有会落盘的入口必须先 `await _loadedFuture`（公开口径见 [ensureLoaded]）。
  late final Future<void> _loadedFuture = _load();

  /// 等待首帧设置加载完成。
  ///
  /// 供**启动引导**（自动加载默认模型等）与**绕过 notifier 的历史读法**使用：
  /// 在 `ref.read(settingsProvider)` 之前先 await 它，否则读到的是出厂值。
  /// 可重复调用、可并发等待，幂等。
  Future<void> ensureLoaded() => _loadedFuture;

  /// 兜底 2 的生命周期监听（退后台立即 flush）；纯单测环境无 binding 时为 null。
  AppLifecycleListener? _lifecycle;

  SettingsNotifier(this._service) : super(const InferenceSettings()) {
    // 只触发**一次**加载：这里访问 `late final _loadedFuture` 就是启动它，之后的
    // mutator 与 [ensureLoaded] 等到的是同一个 future。
    // 以前这行写的是 `_load()`，于是构造一次、`_loadedFuture` 再触发一次 —— 两份
    // 加载并赛跑，谁的 `await` 后落地谁盖 state。后果有两层：① 测试里"先写后读"
    // 会被后完成的那次 load 抹回出厂值（媒体面板的 widget 测试就是这么变成空列表的）；
    // ② 加载里带一次 `migrateSshSecrets` 的**写副作用**，双跑等于并发搬密钥。
    unawaited(_loadedFuture);
    _attachLifecycleFlush();
  }

  /// 退后台兜底：pause/inactive 时窗口未到期的改动立即落盘——用户切走 App
  /// 后进程随时可能被杀，靠 400ms 窗口等不到下一次落盘。
  /// AppLifecycleListener 构造需要 WidgetsBinding，单测环境没有则静默跳过。
  void _attachLifecycleFlush() {
    try {
      _lifecycle = AppLifecycleListener(
        onPause: () => unawaited(_flushNow()),
        onInactive: () => unawaited(_flushNow()),
      );
    } catch (_) {
      _lifecycle = null;
    }
  }

  Future<void> _load() async {
    final loaded = await _service.load();
    // P2-D3：SSH 密钥迁移安全存储——settings JSON 里的明文密钥一次性搬走
    // （幂等；安全存储不可用时保留明文，连接不中断）。
    var finalSettings = loaded;
    try {
      final migrated = await migrateSshSecrets(loaded.sshConfigs);
      if (migrated != null) {
        finalSettings = loaded.copyWith(sshConfigs: migrated);
      }
    } on Exception catch (_) {}
    if (mounted) state = finalSettings;
    // 自举一行摘要（release 也在）：真机无头验收（息屏/无法注入事件的 MIUI 机器）
    // 唯一能确认"设置读到了什么、播种有没有生效"的抓手——不然只能靠肉眼开面板。
    debugPrint('[Settings] loaded: mediaEnabled=${finalSettings.mediaEnabled} '
        'imageGen=${finalSettings.imageGenEnabled} '
        'backends=${finalSettings.mediaBackends.length}'
        '(seeded=${finalSettings.mediaBackendsSeeded}) '
        'workflows=${finalSettings.mediaWorkflows.length} '
        'agent=${finalSettings.agentEnabled}');
  }

  /// 当前生效设置的显式读取入口。
  ///
  /// Riverpod 的正规读法是 `ref.read(settingsProvider)`；但在**不能安全持有
  /// ref 的回调**里（如离焦保存监听、dispose 前的落盘兜底），捕获的 notifier
  /// 是唯一入口，而 `notifier.state` 对外是 protected（越权访问）。这里提供
  /// 公开 getter 作为合法读口，语义与 provider state 完全一致（内存即时值）。
  InferenceSettings get snapshot => state;

  /// 全局 UI 缩放（0.85–1.30）：main.dart 以 devicePixelRatio 乘数应用。
  Future<void> setUiScale(double value) async {
    final clamped = value.clamp(0.85, 1.30);
    state = state.copyWith(uiScale: clamped);
    await _persist();
  }

  Future<void> setEnableGpu(bool value) async {
    state = state.copyWith(enableGpu: value);
    await _persist();
  }

  Future<void> setGpuLayers(int value) async {
    // 防御性夹紧，避免越界值进入原生层??
    final clamped = value.clamp(0, 999);
    state = state.copyWith(gpuLayers: clamped);
    await _persist();
  }

  /// 设置 GPU 后端??cpu' / 'vulkan' / 'opencl' / 'auto'）??
  Future<void> setGpuBackend(String value) async {
    // [M1-FIX-003 2026-12-24] M1 R1 修订2 漏改补完：'hexagon' 入白名单。
    // 此前 UI 点 NPU 分段钮被这里静默拒掉（return 不落盘不回弹提示），
    // D1 测量腿走 measure_cmd 直覆写绕过 notifier 才幸免——「设置里 NPU
    // 根本没法选择」即此。与 inference_engine.dart NPU 段（2d1c3e10）配套。
    const allowed = {'cpu', 'vulkan', 'opencl', 'auto', 'hexagon'};
    if (!allowed.contains(value)) return;
    state = state.copyWith(gpuBackend: value);
    await _persist();
  }

  /// 设置上下文大小（KV 缓存窗口）。上??65536，下??1??
  Future<void> setContextSize(int value) async {
    // 防御性夹紧，避免越界值进入原生层??
    final clamped = value.clamp(1, 65536);
    state = state.copyWith(contextSize: clamped);
    await _persist();
  }

  /// 设置是否允许 Qwen3 思考模式。默认关闭（直接作答）??
  Future<void> setEnableThinking(bool value) async {
    state = state.copyWith(enableThinking: value);
    await _persist();
  }

  /// 设置某个模型是否启用 MTP（多 token 预测）加速。按模型 id 独立开关，
  /// 互不影响——仅对带 NextN 头的模型生效，用户可在模型列表逐个开启??
  Future<void> setEnableMtp(String modelId, bool value) async {
    final updated = Map<String, bool>.from(state.mtpEnabledByModel);
    updated[modelId] = value;
    state = state.copyWith(mtpEnabledByModel: updated);
    await _persist();
  }

  /// 设置全局 MTP 功能总开关（默认关闭）。关闭时模型卡片不显示各模型 MTP
  /// 开关，加载模型也强制不启用；开启后模型卡片显示支持 MTP 模型的开关，
  /// 用户可逐个配置??
  Future<void> setEnableMtpFeature(bool value) async {
    state = state.copyWith(enableMtpFeature: value);
    await _persist();
  }

  /// 设置某个模型是否启用 dspark 投机加速。按模型 id 独立开关，互不影响
  /// ——仅对目录声明了草稿头（dspark config）且文件已下载完整的模型生效??
  Future<void> setEnableDspark(String modelId, bool value) async {
    final updated = Map<String, bool>.from(state.dsparkEnabledByModel);
    updated[modelId] = value;
    state = state.copyWith(dsparkEnabledByModel: updated);
    await _persist();
  }

  /// 设置全局 dspark 功能总开关（默认关闭）。关闭时模型卡片不显示各模型
  /// dspark 开关，加载模型也强制不启用；开启后模型卡片显示声明了草稿头
  /// 模型的 dspark 开关，用户可逐个配置。
  Future<void> setEnableDsparkFeature(bool value) async {
    state = state.copyWith(enableDsparkFeature: value);
    await _persist();
  }

  /// 记住模型族的量化档位选择（familyId → 选中的 variant modelId），即时
  /// 落盘。下次进入模型管理页无需再选；目录热更新撤档后由
  /// resolveSelectedVariant 自动回落最小档。
  Future<void> setQuantChoice(String familyId, String variantId) async {
    if (familyId.isEmpty || variantId.isEmpty) return;
    final updated = Map<String, String>.from(state.quantChoiceByFamily);
    updated[familyId] = variantId;
    state = state.copyWith(quantChoiceByFamily: updated);
    await _persist();
  }

  /// 设置 split-MoE 热专家 bank 手动覆写（8–64）。传 null = 恢复内存自适应
  /// 自动分档。modelId 用 '*' 表示应用到所有智能 MoE 模型（设置页全局滑条）。
  Future<void> setMoeBankOverride(String modelId, int? bank) async {
    final updated = Map<String, int>.from(state.moeBankOverrideByModel);
    if (bank == null) {
      updated.remove(modelId);
    } else {
      updated[modelId] = bank.clamp(8, 64);
    }
    state = state.copyWith(moeBankOverrideByModel: updated);
    await _persist();
  }

  /// 设置某个视觉模型是否加载 mmproj 视觉塔（2026-10-15，方案 P4）。
  /// 切换需重新加载模型生效（视觉塔在 load 时建立）；关闭省 ~0.9GB 内存，
  /// 释放的预算会回到自动 bank / KV。未配置的模型回退全局 autoLoadMmproj。
  Future<void> setVisionEnabled(String modelId, bool value) async {
    final updated = Map<String, bool>.from(state.visionEnabledByModel);
    updated[modelId] = value;
    state = state.copyWith(visionEnabledByModel: updated);
    await _persist();
  }

  /// 设置「默认加载」模型。传 null 表示取消默认??
  /// 持久化到 inference_settings.json（与 MTP 等其他设置同一文件），
  /// 退??App 不会丢失；启动自动加载逻辑按此 id 加载模型??
  Future<void> setDefaultModel(String? modelId) async {
    if (state.defaultModelId == modelId) return;
    // ??null 表示取消默认：必须显式置 clearDefaultModel=true??
    // 否则 copyWith 里的 `defaultModelId ?? this.defaultModelId` 会吞??null??
    // 导致一旦选过就再也无法反选（旧值被保留）??
    state = state.copyWith(
        defaultModelId: modelId, clearDefaultModel: modelId == null);
    await _persist();
  }

  // ---------------------------------------------------------------
  // 媒体后端（图/乐/视频）：后端对象 + 具名工作流
  // ---------------------------------------------------------------

  /// 置位「本次启动替用户发一句话」（预配请求）。
  Future<void> setPendingStartupMessage(String? text) async {
    await _loadedFuture;
    if (state.pendingStartupMessage == text) return;
    state = state.copyWith(
        pendingStartupMessage: text,
        clearPendingStartupMessage: text == null);
    await _persist();
  }

  /// 消费「本次启动发一句话」：读到就清（**同步落盘**），保证只发一次。
  /// 不清的话每次重启都会重发同一条消息，往会话里灌重复内容。
  Future<String?> takePendingStartupMessage() async {
    await _loadedFuture;
    final t = state.pendingStartupMessage;
    if (t == null || t.isEmpty) return null;
    state = state.copyWith(clearPendingStartupMessage: true);
    await _persist();
    await _flushNow();
    return t;
  }

  /// 置位「本次启动带一张图发送」（预配请求）。
  Future<void> setPendingStartupImage(String? path) async {
    await _loadedFuture;
    if (state.pendingStartupImage == path) return;
    state = state.copyWith(
        pendingStartupImage: path, clearPendingStartupImage: path == null);
    await _persist();
  }

  /// 消费「本次启动带图」：读到就清（**同步落盘**），保证只发一次。
  Future<String?> takePendingStartupImage() async {
    await _loadedFuture;
    final p = state.pendingStartupImage;
    if (p == null || p.isEmpty) return null;
    state = state.copyWith(clearPendingStartupImage: true);
    await _persist();
    await _flushNow();
    return p;
  }

  /// 置位「本次启动打开媒体面板」（预配请求）。
  Future<void> requestOpenMediaPanel(bool value) async {
    await _loadedFuture;
    if (state.openMediaPanelOnStart == value) return;
    state = state.copyWith(openMediaPanelOnStart: value);
    await _persist();
  }

  /// 消费「本次启动打开媒体面板」：读到 true 就顺手清掉，保证只生效一次。
  /// 不清的话面板会在每次启动都弹出来盖住聊天，比不弹更糟。
  Future<bool> takeOpenMediaPanelRequest() async {
    await _loadedFuture;
    if (!state.openMediaPanelOnStart) return false;
    state = state.copyWith(openMediaPanelOnStart: false);
    await _persist();
    await _flushNow();
    return true;
  }

  /// 记「装机预配文件已应用」（见 services/media_provisioning.dart）。
  ///
  /// **必须同步落盘、不能只进防抖窗口**：这条记录是"这份装机文件我已经吃过"的
  /// 唯一凭证。若还留在 400ms 内存窗口里，进程被杀 / 立刻重启就丢了，下一次启动
  /// 会把装机文件里的地址重新盖到用户手改的值上 —— 正是"设置改不动"的成因。
  Future<void> markMediaProvisionApplied(String digest) async {
    await _loadedFuture;
    if (state.mediaProvisionDigest == digest) return;
    state = state.copyWith(mediaProvisionDigest: digest);
    await _persist();
    await _flushNow();
  }

  /// 记"这份装机文件建过哪些条目"（见 `InferenceSettings.mediaProvisionedIds`）。
  ///
  /// 与 [markMediaProvisionApplied] 同样**必须同步落盘**：这条账丢了，下次换装机文件
  /// 就不知道该清哪些僵尸配方，表现为"换了架构但请求还发给老服务"。
  Future<void> recordMediaProvisionedIds(List<String> ids) async {
    await _loadedFuture;
    state = state.copyWith(mediaProvisionedIds: List<String>.unmodifiable(ids));
    await _persist();
    await _flushNow();
  }

  /// 新增/更新后端（按 id upsert，对齐 upsertSshConfig 惯例）。
  ///
  /// 入口校验：id 与 name 必须非空（name 会进工具 description 给模型看，
  /// 空名会让模型面对"用哪个后端"时无从判断）。
  Future<void> upsertMediaBackend(MediaBackend backend) async {
    await _loadedFuture;
    if (backend.id.isEmpty || backend.name.trim().isEmpty) return;
    final cleaned = backend.copyWith(name: backend.name.trim());
    final list = List<MediaBackend>.of(state.mediaBackends);
    final i = list.indexWhere((b) => b.id == cleaned.id);
    if (i >= 0) {
      list[i] = cleaned;
    } else {
      list.add(cleaned);
    }
    state = state.copyWith(mediaBackends: list);
    await _persist();
  }

  /// 删除后端，**连带删掉引用它的工作流**（悬空引用的工作流永远解析失败，
  /// 留着只会在面板里显示一条打不开的条目）。
  Future<void> removeMediaBackend(String id) async {
    await _loadedFuture;
    if (id.isEmpty) return;
    final backends =
        state.mediaBackends.where((b) => b.id != id).toList();
    if (backends.length == state.mediaBackends.length) return;
    final workflows =
        state.mediaWorkflows.where((w) => w.backendId != id).toList();
    state = state.copyWith(
        mediaBackends: backends, mediaWorkflows: workflows);
    await _persist();
  }

  /// 记录一次能力探测结果（面板显示"上次探测 · …"，并把探测到的能力交用户确认）。
  Future<void> recordMediaProbe(String id,
      {required List<MediaCapability> capabilities, String? note}) async {
    await _loadedFuture;
    final list = List<MediaBackend>.of(state.mediaBackends);
    final i = list.indexWhere((b) => b.id == id);
    if (i < 0) return;
    list[i] = list[i].copyWith(
      capabilities: capabilities,
      lastProbeAt: DateTime.now(),
      lastProbeNote: note,
      clearProbe: capabilities.isEmpty && note == null,
    );
    state = state.copyWith(mediaBackends: list);
    await _persist();
  }

  /// 新增/更新工作流；同介质的 default 唯一（新设 default 会清掉旧的）。
  Future<void> upsertMediaWorkflow(MediaWorkflow workflow) async {
    await _loadedFuture;
    if (workflow.id.isEmpty ||
        workflow.name.trim().isEmpty ||
        workflow.backendId.isEmpty) {
      return;
    }
    final list = List<MediaWorkflow>.of(state.mediaWorkflows);
    final i = list.indexWhere((w) => w.id == workflow.id);
    if (i >= 0) {
      list[i] = workflow;
    } else {
      list.add(workflow);
    }
    if (workflow.isDefault) {
      // 清掉同介质的旧默认。`i` 是"同 id 那条"的下标，新增时为 -1、条目其实落在
      // 列表末尾 —— 以前直接用 `j != i` 判定，`i == -1` 时条件对**自己**也成立，
      // 于是"新建一条勾了'设为默认'的配方"会被自己把自己 demote 掉（装机预配带
      // default 的配方同样中招），表现为"存完它并不是默认、跑的还是旧那条"。
      final self = i >= 0 ? i : list.length - 1;
      for (var j = 0; j < list.length; j++) {
        if (j != self &&
            list[j].kind == workflow.kind &&
            list[j].isDefault) {
          list[j] = list[j].copyWith(isDefault: false);
        }
      }
    }
    state = state.copyWith(mediaWorkflows: list);
    await _persist();
  }

  Future<void> removeMediaWorkflow(String id) async {
    await _loadedFuture;
    if (id.isEmpty) return;
    final list = state.mediaWorkflows.where((w) => w.id != id).toList();
    if (list.length == state.mediaWorkflows.length) return;
    state = state.copyWith(mediaWorkflows: list);
    await _persist();
  }

  /// 把某工作流设为其介质的唯一默认。
  ///
  /// 顺手把它**启用**：点"设为该介质的默认"的人要的就是"以后就靠它跑"，
  /// 一条同时被停用的默认配方是自相矛盾的状态（调度器只认启用的，它会谁的活都
  /// 抢不到，用户看到的就是"设了默认怎么没反应"）。要停用请先在 ⋮ 里关，别设默认。
  Future<void> setDefaultMediaWorkflow(String id) async {
    await _loadedFuture;
    final target =
        state.mediaWorkflows.where((w) => w.id == id).toList();
    if (target.isEmpty) return;
    final list = <MediaWorkflow>[];
    for (final w in state.mediaWorkflows) {
      if (w.id == id) {
        list.add(w.copyWith(isDefault: true, enabled: true));
      } else if (w.kind == target.first.kind && w.isDefault) {
        list.add(w.copyWith(isDefault: false));
      } else {
        list.add(w);
      }
    }
    state = state.copyWith(mediaWorkflows: list);
    await _persist();
  }

  /// 单条工作流的启用/停用（**默认启用**，见 [MediaWorkflow.enabled]）。
  ///
  /// 与后端那条 `enabled` 对称：关掉 = 不参与选型与口令认领，配置原样留着。
  /// 这是"临时绕开一条烂配方"的正确姿势，删除是错的（节点图 10 万字符，删了要重贴）。
  Future<void> setMediaWorkflowEnabled(String id, bool enabled) async {
    await _loadedFuture;
    final list = List<MediaWorkflow>.of(state.mediaWorkflows);
    final i = list.indexWhere((w) => w.id == id);
    if (i < 0) return;
    if (list[i].enabled == enabled) return; // 无变化不写盘（省一次 SharedPreferences）
    list[i] = list[i].copyWith(enabled: enabled);
    state = state.copyWith(mediaWorkflows: list);
    await _persist();
  }

  /// 媒体生成总开关（三个工具的注册门控 + 左栏图标可见性）。
  Future<void> setMediaEnabled(bool value) async {
    state = state.copyWith(mediaEnabled: value);
    await _persist();
  }

  // ---------------------------------------------------------------
  // OpenAI 兼容远程模型（API 接入??
  // ---------------------------------------------------------------

  /// 新增一??API 模型配置??
  Future<void> addApiModel(ApiModelConfig config) async {
    state = state.copyWith(
      apiModels: [...state.apiModels, config],
    );
    await _persist();
  }

  /// 更新一个已??API 模型配置（按 id 定位；不存在则忽略）??
  Future<void> updateApiModel(ApiModelConfig config) async {
    state = state.copyWith(
      apiModels: [
        for (final m in state.apiModels)
          if (m.id == config.id) config else m,
      ],
    );
    await _persist();
  }

  /// 删除一??API 模型配置；若删除的是当前激活模型，自动停用 API??
  Future<void> deleteApiModel(String id) async {
    final removedActive = state.activeApiModelId == id;
    state = state.copyWith(
      apiModels: state.apiModels.where((m) => m.id != id).toList(),
      activeApiModelId: removedActive ? null : state.activeApiModelId,
      clearActiveApiModel: removedActive,
    );
    await _persist();
  }

  /// 激??停用某个 API 模型。传 null 表示停用（不启用 API 接入）??
  /// 路由策略：本地模型优先，仅当本地不可用时才走激活的 API??
  Future<void> setActiveApiModel(String? modelId) async {
    // 校验：仅允许激活列表内存在??id（或 null 停用）??
    if (modelId != null && !state.apiModels.any((m) => m.id == modelId)) {
      return;
    }
    if (state.activeApiModelId == modelId) return;
    state = state.copyWith(
        activeApiModelId: modelId, clearActiveApiModel: modelId == null);
    await _persist();
  }

  // ---------------------------------------------------------------
  // 智能体（Agent??
  // ---------------------------------------------------------------

  /// 智能体模式总开关??
  Future<void> setAgentEnabled(bool value) async {
    state = state.copyWith(agentEnabled: value);
    await _persist();
  }

  /// 是否启用新智能体模式（Phase 0 重写的事件源 ReactLoopAgent）；
  /// 关闭则回退??runAgent 逻辑（可回退开关）??
  Future<void> setUseNewAgentMode(bool value) async {
    state = state.copyWith(useNewAgentMode: value);
    await _persist();
  }

  /// 指定/取消智能体驱动模型??
  /// - source='local' ??[modelId] 为本地模型目??id??
  /// - source='api' ??[modelId] ??API 模型配置 id??
  /// - ??(null, null) 表示取消指定，跟随默认路由（本地优先，API 兜底）??
  Future<void> setAgentModel(String? source, String? modelId) async {
    if (source == null && modelId == null) {
      // 取消指定：必须显??clearAgentModel=true，否??copyWith 吞掉 null??
      if (state.agentModelId == null) return;
      state = state.copyWith(clearAgentModel: true);
      await _persist();
      return;
    }
    if (source != 'local' && source != 'api') return;
    if (modelId == null || modelId.isEmpty) return;
    // API 模型必须存在于配置列表内，否则拒绝??
    if (source == 'api' && !state.apiModels.any((m) => m.id == modelId)) {
      return;
    }
    if (state.agentModelSource == source && state.agentModelId == modelId) {
      return;
    }
    state = state.copyWith(agentModelSource: source, agentModelId: modelId);
    await _persist();
  }

  /// 智能体模式上下文长度（n_ctx）。夹紧到 1~65536??
  Future<void> setAgentNctx(int value) async {
    final clamped = value.clamp(1, 65536);
    state = state.copyWith(agentNctx: clamped);
    await _persist();
  }

  // ---- 智能体人格（Persona：标准 + 自定义，见 AgentPersona）----

  /// 激活某个人格。仅允许标准人格 id 或列表内存在的自定义 id；
  /// 无效 id 忽略（保持当前激活不变）。
  Future<void> setActivePersona(String personaId) async {
    final valid = personaId == kStandardPersonaId ||
        state.agentPersonas.any((p) => p.id == personaId);
    if (!valid || state.activePersonaId == personaId) return;
    state = state.copyWith(activePersonaId: personaId);
    await _persist();
  }

  /// 新增或更新自定义人格（按 [persona.id] 定位；不存在则追加）。
  Future<void> upsertPersona(AgentPersona persona) async {
    if (persona.id.isEmpty || persona.name.trim().isEmpty) return;
    final trimmed = persona.copyWith(
      name: persona.name.trim(),
      prompt: persona.prompt.trim(),
    );
    final exists = state.agentPersonas.any((p) => p.id == persona.id);
    state = state.copyWith(
      agentPersonas: exists
          ? [
              for (final p in state.agentPersonas)
                if (p.id == persona.id) trimmed else p,
            ]
          : [...state.agentPersonas, trimmed],
    );
    await _persist();
  }

  /// 删除自定义人格；删除的是当前激活人格时回落标准人格。
  Future<void> deletePersona(String personaId) async {
    if (personaId == kStandardPersonaId) return;
    if (!state.agentPersonas.any((p) => p.id == personaId)) return;
    final wasActive = state.activePersonaId == personaId;
    state = state.copyWith(
      agentPersonas:
          state.agentPersonas.where((p) => p.id != personaId).toList(),
      activePersonaId: wasActive ? kStandardPersonaId : null,
    );
    await _persist();
  }

  // ---- 开发模式（Dev Agent）----

  /// 开发模式总开关。开启 = 注册 Dev 工具组 + 注入 DevContext；
  /// 关闭 = 现有行为零回归。
  Future<void> setDevModeEnabled(bool value) async {
    state = state.copyWith(devModeEnabled: value);
    await _persist();
  }

  /// 切换激活工作区 id（持久化到设置；DevSessionController 同步切换）。
  Future<void> setDevWorkspaceId(String value) async {
    if (value.isEmpty) return;
    state = state.copyWith(devWorkspaceId: value);
    await _persist();
  }

  /// 保存/覆盖一条 SSH 配置（按 id 匹配；id 为空则追加）。
  ///
  /// 私钥/登录密码**不落 settings JSON**：先写进安全存储（saveSshSecrets），
  /// state/磁盘只留空槽位；连接前由 resolveSshSecrets 回填。
  /// 安全存储不可用时 fail-open（保留明文，连接照旧可用）。
  Future<void> upsertSshConfig(SshConfig config) async {
    var stored = config;
    try {
      stored = await saveSshSecrets(config);
    } on Exception catch (_) {}
    var list = [...state.sshConfigs];
    final index = list.indexWhere((c) => c.id.isNotEmpty && c.id == config.id);
    if (index >= 0) {
      list[index] = stored;
    } else {
      list.add(stored);
    }
    state = state.copyWith(sshConfigs: list);
    await _persist();
  }

  /// 删除一条 SSH 配置（按 id）；同步清掉安全存储里的凭据。
  Future<void> removeSshConfig(String id) async {
    if (id.isEmpty) return;
    state = state.copyWith(
        sshConfigs: state.sshConfigs.where((c) => c.id != id).toList());
    await _persist();
    await deleteSshSecrets(id);
  }

  // ---------------------------------------------------------------- ADB 远程控制

  /// ADB 远程控制总开关。
  ///
  /// 用户定案：**放行只看这个开关，不做逐次审批**，所以这里不弹确认框；
  /// 边界由"只能连白名单里的目标机 + 命令黑名单"承担（见 adb_tool.dart）。
  Future<void> setAdbEnabled(bool value) async {
    state = state.copyWith(adbEnabled: value);
    await _persist();
  }

  /// 保存/覆盖一台 ADB 目标机（按 id 匹配，id 为空则追加）。
  ///
  /// 同一 ip:port 只留一条：手滑重复添加会让"默认目标机"（取第一条）变得不可预期。
  Future<void> upsertAdbTarget(AdbTarget target) async {
    var list = [...state.adbTargets];
    final byId = list.indexWhere((t) => t.id.isNotEmpty && t.id == target.id);
    if (byId >= 0) {
      list[byId] = target;
    } else {
      final dup = list.indexWhere((t) => t.serial == target.serial);
      if (dup >= 0) {
        list[dup] = target.copyWith(id: list[dup].id);
      } else {
        list.add(target.id.isEmpty
            ? target.copyWith(id: 'adb-${DateTime.now().millisecondsSinceEpoch}')
            : target);
      }
    }
    state = state.copyWith(adbTargets: list);
    await _persist();
  }

  /// 删除一台 ADB 目标机（只删配置；授权密钥是全局一把，保留）。
  Future<void> removeAdbTarget(String id) async {
    if (id.isEmpty) return;
    state = state.copyWith(
        adbTargets: state.adbTargets.where((t) => t.id != id).toList());
    await _persist();
  }

  /// 清除全部 ADB 目标机（同样保留密钥；密钥重置在设置页单独做）。
  Future<void> clearAdbTargets() async {
    state = state.copyWith(adbTargets: const []);
    await _persist();
  }

  /// 清除全部 SSH 配置（含安全存储里的凭据）。
  Future<void> clearSshConfig() async {
    final ids = state.sshConfigs.map((c) => c.id).toList();
    state = state.copyWith(clearSshConfig: true);
    await _persist();
    for (final id in ids) {
      await deleteSshSecrets(id);
    }
  }

  /// 危险命令策略：'deny'（黑名单直接拒绝）/ 'ask'（转用户审批）。
  Future<void> setDangerousCommandPolicy(String value) async {
    const allowed = {'deny', 'ask'};
    if (!allowed.contains(value)) return;
    state = state.copyWith(dangerousCommandPolicy: value);
    await _persist();
  }

  /// 工具循环轮次上限（1~100，与引擎 AgentConfig assert 对齐；复杂任务可到 100）。
  Future<void> setAgentMaxRounds(int value) async {
    final clamped = value.clamp(1, 100);
    state = state.copyWith(agentMaxRounds: clamped);
    await _persist();
  }

  /// web_search ÿ?غϵ??????ޣ?1~10??DSH max_uses ???壩??
  Future<void> setAgentMaxSearchesPerTurn(int value) async {
    final clamped = value.clamp(1, 10);
    state = state.copyWith(agentMaxSearchesPerTurn: clamped);
    await _persist();
  }

  /// 并发会话槽位（1~4）：同时允许执行回合的会话数量。
  Future<void> setAgentMaxConcurrentTurns(int value) async {
    final clamped = value.clamp(1, 4);
    state = state.copyWith(agentMaxConcurrentTurns: clamped);
    await _persist();
  }

  /// API 档主动压缩预算（token 估算，4096~200000，默认 32768）。
  Future<void> setAgentApiContextBudget(int value) async {
    final clamped = value.clamp(4096, 200000);
    state = state.copyWith(agentApiContextBudget: clamped);
    await _persist();
  }

  /// 每轮生成 token 预算??28~16384??6k 上限按需配置）??
  Future<void> setAgentTokensPerRound(int value) async {
    final clamped = value.clamp(128, 16384);
    state = state.copyWith(agentTokensPerRound: clamped);
    await _persist();
  }

  /// 单工具执行超时（毫秒??s~120s）??
  Future<void> setAgentToolTimeoutMs(int value) async {
    final clamped = value.clamp(1000, 120000);
    state = state.copyWith(agentToolTimeoutMs: clamped);
    await _persist();
  }

  /// 并行工具调用开关??
  Future<void> setAgentAllowParallelTools(bool value) async {
    state = state.copyWith(agentAllowParallelTools: value);
    await _persist();
  }

  /// 并行工具并发上限??~8；运行期再按模型能力夹紧）??
  Future<void> setAgentMaxParallel(int value) async {
    final clamped = value.clamp(2, 8);
    state = state.copyWith(agentMaxParallel: clamped);
    await _persist();
  }

  /// 智能体生成温度（0~2）??
  Future<void> setAgentTemperature(double value) async {
    state = state.copyWith(agentTemperature: value.clamp(0.0, 2.0));
    await _persist();
  }

  // ---- API 档智能体参数（双场景档分流；local 档用上面的平铺 setter）----

  /// API 档轮次上限（1~100，与引擎 AgentConfig assert 对齐）。
  Future<void> setAgentApiMaxRounds(int value) async {
    state = state.copyWith(agentApiMaxRounds: value.clamp(1, 100));
    await _persist();
  }

  /// API 档每步生成预算（1024~32768）。
  Future<void> setAgentApiTokensPerRound(int value) async {
    state = state.copyWith(agentApiTokensPerRound: value.clamp(1024, 32768));
    await _persist();
  }

  /// API 档温度（0~2）。
  Future<void> setAgentApiTemperature(double value) async {
    state = state.copyWith(agentApiTemperature: value.clamp(0.0, 2.0));
    await _persist();
  }

  /// API 档单工具超时（1s~120s）。
  Future<void> setAgentApiToolTimeoutMs(int value) async {
    state = state.copyWith(agentApiToolTimeoutMs: value.clamp(1000, 120000));
    await _persist();
  }

  /// API 档并行工具开关。
  Future<void> setAgentApiAllowParallelTools(bool value) async {
    state = state.copyWith(agentApiAllowParallelTools: value);
    await _persist();
  }

  /// API 档并行上限（2~8）。
  Future<void> setAgentApiMaxParallel(int value) async {
    state = state.copyWith(agentApiMaxParallel: value.clamp(2, 8));
    await _persist();
  }

  /// 思考失控守卫阈值（1000~65536 字符；默认 6000）。
  Future<void> setAgentThinkingMaxChars(int value) async {
    state = state.copyWith(agentThinkingMaxChars: value.clamp(1000, 65536));
    await _persist();
  }

  /// 智能体工具决策步是否允许思考（默认关：端侧思考失控治理）。
  Future<void> setAgentThinkingOnToolSteps(bool value) async {
    state = state.copyWith(agentThinkingOnToolSteps: value);
    await _persist();
  }

  /// 对话区文字整体缩放（0.7~1.3，1.0 = 默认字号）。
  Future<void> setChatTextScale(double value) async {
    state = state.copyWith(chatTextScale: value.clamp(0.7, 1.3));
    await _persist();
  }

  /// composer 快捷图标白名单（更多 → 快捷设置；默认空 = 全关）。
  Future<void> setComposerQuickActions(List<String> ids) async {
    state = state.copyWith(composerQuickActions: ids);
    await _persist();
  }

  /// 自动压缩阈值（占用详情面板刻度条滑块，0.5–0.95）。
  Future<void> setAutoCompactThreshold(double value) async {
    state =
        state.copyWith(autoCompactThreshold: value.clamp(0.5, 0.95));
    await _persist();
  }

  /// 应用外观：system / light / dark（更多 → 外观）。
  Future<void> setThemeMode(String value) async {
    const known = {'system', 'light', 'dark'};
    if (!known.contains(value)) return;
    state = state.copyWith(themeMode: value);
    await _persist();
  }

  /// 开/关单个快捷图标。
  Future<void> toggleComposerQuickAction(String id, bool on) async {
    final cur = [...state.composerQuickActions];
    if (on) {
      if (!cur.contains(id)) cur.add(id);
    } else {
      cur.remove(id);
    }
    await setComposerQuickActions(cur);
  }

  /// 子代理工具注册开关??
  Future<void> setAgentSubagentEnabled(bool value) async {
    state = state.copyWith(agentSubagentEnabled: value);
    await _persist();
  }

  /// 子代理专用 API 模型（'' = 跟随主模型；仅 API 档生效）??
  Future<void> setAgentSubagentApiModelId(String value) async {
    state = state.copyWith(agentSubagentApiModelId: value);
    await _persist();
  }

  /// 压缩摘要专用 API 模型（'' = 跟随子代理模型；P1-B 按步模型路由）。
  Future<void> setAgentCompressionApiModelId(String value) async {
    state = state.copyWith(agentCompressionApiModelId: value);
    await _persist();
  }

  /// goal 无人值守续跑轮数上限（1~20）。
  Future<void> setAgentGoalMaxRounds(int value) async {
    state = state.copyWith(agentGoalMaxRounds: value.clamp(1, 20));
    await _persist();
  }

  /// 新增/更新 MCP server（按 id 覆盖；P2-B）。
  Future<void> upsertMcpServer(McpServerConfig server) async {
    final list = [...state.mcpServers];
    final idx = list.indexWhere((s) => s.id == server.id);
    if (idx >= 0) {
      list[idx] = server;
    } else {
      list.add(server);
    }
    state = state.copyWith(mcpServers: list);
    await _persist();
  }

  /// 删除 MCP server。
  Future<void> removeMcpServer(String id) async {
    final list = state.mcpServers.where((s) => s.id != id).toList();
    if (list.length == state.mcpServers.length) return;
    state = state.copyWith(mcpServers: list);
    await _persist();
  }

  /// 端侧 ASR：增强档 / 热词分类 / 自定义热词（语音设置卡）。
  Future<void> setAsrEnhancedMode(bool value) async {
    state = state.copyWith(asrEnhancedMode: value);
    await _persist();
  }

  Future<void> setAsrHotwordCategories(List<String> ids) async {
    state = state.copyWith(asrHotwordCategories: ids);
    await _persist();
  }

  Future<void> setAsrHotwordCustom(String words) async {
    state = state.copyWith(asrHotwordCustom: words);
    await _persist();
  }

  /// 保存某个热词分类的用户差量编辑（增词/删词；空表 = 清除该分类覆盖，
  /// 恢复内置词表）。
  Future<void> setAsrHotwordCategoryEdit(
      String catId, List<String> added, List<String> removed) async {
    final nextAdded = {...state.asrHotwordAdded};
    final nextRemoved = {...state.asrHotwordRemoved};
    if (added.isEmpty) {
      nextAdded.remove(catId);
    } else {
      nextAdded[catId] = added;
    }
    if (removed.isEmpty) {
      nextRemoved.remove(catId);
    } else {
      nextRemoved[catId] = removed;
    }
    state = state.copyWith(
        asrHotwordAdded: nextAdded, asrHotwordRemoved: nextRemoved);
    await _persist();
  }

  /// 置顶/取消置顶会话（P2 抽屉重构）。
  Future<void> togglePinnedConversation(String id) async {
    final list = [...state.pinnedConversationIds];
    if (!list.remove(id)) list.add(id);
    state = state.copyWith(pinnedConversationIds: list);
    await _persist();
  }

  /// Dev 工具逐组开关（P2-D1）。
  Future<void> setDevToolGroupEnabled(String group, bool value) async {
    state =
        state.copyWith(devToolToggles: {...state.devToolToggles, group: value});
    await _persist();
  }

  /// 上下文超限自动压缩开关??
  /// 智能体提示词档位（auto/compact/full）：auto = API 恒完整、本地按模型
  /// id/大小自动判精简档（2026-10-27 K90 真机定案，见 agent_tier.dart）。
  Future<void> setAgentPromptTierMode(String value) async {
    state = state.copyWith(
        agentPromptTierMode:
            const ['auto', 'compact', 'full'].contains(value) ? value : 'auto');
    await _persist();
  }

  Future<void> setAgentCompactEnabled(bool value) async {
    state = state.copyWith(agentCompactEnabled: value);
    await _persist();
  }

  /// 超长工具输出溢写开关??
  Future<void> setAgentSpillEnabled(bool value) async {
    state = state.copyWith(agentSpillEnabled: value);
    await _persist();
  }

  // ---- 语音播报（Edge TTS）----

  /// Edge TTS 总开关。
  Future<void> setEdgeTtsEnabled(bool value) async {
    state = state.copyWith(edgeTtsEnabled: value);
    await _persist();
  }

  /// 自动播报开关。
  Future<void> setEdgeTtsAutoSpeak(bool value) async {
    state = state.copyWith(edgeTtsAutoSpeak: value);
    await _persist();
  }

  /// 音色（ShortName）。
  Future<void> setEdgeTtsVoice(String value) async {
    state = state.copyWith(edgeTtsVoice: value);
    await _persist();
  }

  /// 语速（-50 ~ +100）。
  Future<void> setEdgeTtsRate(int value) async {
    state = state.copyWith(edgeTtsRate: value.clamp(-50, 100));
    await _persist();
  }

  /// 音调（-50 ~ +50 Hz）。
  Future<void> setEdgeTtsPitch(int value) async {
    state = state.copyWith(edgeTtsPitch: value.clamp(-50, 50));
    await _persist();
  }

  /// 音量（-50 ~ +50）。
  Future<void> setEdgeTtsVolume(int value) async {
    state = state.copyWith(edgeTtsVolume: value.clamp(-50, 50));
    await _persist();
  }

  /// 回合轨迹自动落盘开关（P0 轨迹导出）。
  Future<void> setAgentTraceExportEnabled(bool value) async {
    state = state.copyWith(agentTraceExportEnabled: value);
    await _persist();
  }

  // ---- 图像生成（局域网 Unsloth Studio，能力移植自汪柴 WangCai）----
  // 关闭时 generate_image 工具不注册（chat_provider 门禁读 imageGenEnabled）。

  /// 生图总开关。
  Future<void> setImageGenEnabled(bool value) async {
    state = state.copyWith(imageGenEnabled: value);
    await _persist();
  }

  /// 生图服务地址（如 `http://192.168.1.211:8888`；空 = 未配置）。
  Future<void> setImageGenBaseUrl(String value) async {
    state = state.copyWith(imageGenBaseUrl: value.trim());
    await _persist();
  }

  /// 生图模型名（服务端注册名）。
  Future<void> setImageGenModel(String value) async {
    state = state.copyWith(imageGenModel: value.trim());
    await _persist();
  }

  /// 默认出图尺寸档位（仅接受 kImageGenSizes 内的值）。
  Future<void> setImageGenDefaultSize(String value) async {
    if (!kImageGenSizes.contains(value)) return;
    state = state.copyWith(imageGenDefaultSize: value);
    await _persist();
  }

  /// 生图服务 API key（Bearer；空 = 无鉴权）。
  Future<void> setImageGenApiKey(String value) async {
    state = state.copyWith(imageGenApiKey: value.trim());
    await _persist();
  }

  /// 联网搜索工具总开关??
  Future<void> setWebSearchEnabled(bool value) async {
    state = state.copyWith(webSearchEnabled: value);
    await _persist();
    _reapplyWebSearchProvider();
  }

  // ---- 联网搜索（SearXNG）实例配??----
  // 每项保存后立即热更新 WebSearchSeam 里的 provider（配置未变则复用实例），
  // 改地址无需重启应用??

  /// SearXNG 实例地址，如 `http://192.168.1.20:8080`；空 = 未配置??
  Future<void> setWebSearchSearXngBaseUrl(String value) async {
    state = state.copyWith(webSearchSearXngBaseUrl: value.trim());
    await _persist();
    _reapplyWebSearchProvider();
  }

  /// SearXNG API key（私有实例才需要；??= 无密钥）??
  Future<void> setWebSearchSearXngApiKey(String value) async {
    state = state.copyWith(
        webSearchSearXngApiKey: value.trim().isEmpty ? null : value.trim());
    await _persist();
    _reapplyWebSearchProvider();
  }

  /// 引擎白名单（逗号分隔，如 `bing,sogou`）；??= 由实例决定全部引擎??
  /// 实例上存在不可达引擎时，只填可达引擎可把搜索从二十秒级降到秒级??
  Future<void> setWebSearchSearXngEngines(String value) async {
    state = state.copyWith(
        webSearchSearXngEngines: value.trim().isEmpty ? null : value.trim());
    await _persist();
    _reapplyWebSearchProvider();
  }

  /// 端侧直连引擎总开关（打开时优先级最高，忽略 SearXNG 地址）。
  Future<void> setWebSearchDirectEnabled(bool value) async {
    state = state.copyWith(webSearchDirectEnabled: value);
    await _persist();
    _reapplyWebSearchProvider();
  }

  /// 直连引擎开关（SearXNG 地址为空时生效）。
  Future<void> setWebSearchDirectEngineEnabled(
      String engineId, bool enabled) async {
    final current = List<String>.of(state.webSearchDirectEngines);
    if (enabled) {
      if (!current.contains(engineId)) current.add(engineId);
    } else {
      current.remove(engineId);
    }
    state = state.copyWith(webSearchDirectEngines: current);
    await _persist();
    _reapplyWebSearchProvider();
  }

  /// 低风险引擎每 10 分钟窗口请求预算（1~20）。
  Future<void> setWebSearchDirectLowRiskPerWindow(int value) async {
    state = state.copyWith(webSearchDirectLowRiskPerWindow: value.clamp(1, 20));
    await _persist();
    _reapplyWebSearchProvider();
  }

  /// 高风险引擎每 10 分钟窗口请求预算（1~6）。
  Future<void> setWebSearchDirectHighRiskPerWindow(int value) async {
    state = state.copyWith(webSearchDirectHighRiskPerWindow: value.clamp(1, 6));
    await _persist();
    _reapplyWebSearchProvider();
  }

  /// 搜索语言（如 `zh-CN`）；??= 不指定??
  Future<void> setWebSearchSearXngLanguage(String value) async {
    state = state.copyWith(
        webSearchSearXngLanguage: value.trim().isEmpty ? null : value.trim());
    await _persist();
    _reapplyWebSearchProvider();
  }

  /// 单次搜索最多返回条数（1~20）??
  Future<void> setWebSearchSearXngMaxResults(int value) async {
    state = state.copyWith(webSearchSearXngMaxResults: value.clamp(1, 20));
    await _persist();
    _reapplyWebSearchProvider();
  }

  /// 单次搜索超时（毫秒，3s~120s）??
  Future<void> setWebSearchSearXngTimeoutMs(int value) async {
    state =
        state.copyWith(webSearchSearXngTimeoutMs: value.clamp(3000, 120000));
    await _persist();
    _reapplyWebSearchProvider();
  }

  /// 按当前设置重建联网搜??provider（内容未变时复用现有实例，不会打断连接池）??
  /// 内部按 `webSearchDirectEnabled` 总开关分流：打开=端侧直连（最高优先级），
  /// 关闭=SearXNG（或未配置诊断）。
  void _reapplyWebSearchProvider() {
    try {
      applySearXNGProviderFromSettings(state);
    } catch (_) {
      // 热更新失败不影响设置本身的保存：下一轮对话构建注册表时会再试一次??
    }
  }

  /// shell 执行工具开关??
  Future<void> setAgentShellEnabled(bool value) async {
    state = state.copyWith(agentShellEnabled: value);
    await _persist();
  }

  /// python_exec 工具开关??
  Future<void> setAgentPythonEnabled(bool value) async {
    state = state.copyWith(agentPythonEnabled: value);
    await _persist();
  }

  /// 沙箱完整文件访问授权（danger-full-access 前置）??
  Future<void> setAgentFullFileAccess(bool value) async {
    state = state.copyWith(agentFullFileAccess: value);
    await _persist();
  }

  /// 长期记忆开关（默认关闭：跨会话记忆可能积累偶发错误）??
  Future<void> setAgentMemoryEnabled(bool value) async {
    state = state.copyWith(agentMemoryEnabled: value);
    await _persist();
  }

  /// 是否默认加载视觉投影器（mmproj）??
  Future<void> setAutoLoadMmproj(bool value) async {
    state = state.copyWith(autoLoadMmproj: value);
    await _persist();
  }

  /// GPU/CPU 占用率监控呈现开关??
  Future<void> setShowResourceMonitor(bool value) async {
    state = state.copyWith(showResourceMonitor: value);
    await _persist();
  }

  /// OOM 内存守卫总开关。关闭 = 加载前不再拒绝超大模型（有整机死机风险）。
  Future<void> setOomGuardEnabled(bool value) async {
    state = state.copyWith(oomGuardEnabled: value);
    await _persist();
  }

  /// KV 缓存精度：'q4_0'（默认）/ 'q8_0' / 'f16'（K 不量化）。FA 关时 V 恒 F16、
  /// FA 开时 V 跟随 K 格式（见 model_provider 注释与原生 type_v 映射）。重新加载模型后生效。
  Future<void> setKvCacheType(String value) async {
    // UI(设置→推理引擎→KV 精度)、持久化(settings_service)、原生(setKvCacheType
    // "f16"->GGML_TYPE_F16) 三处均支持 f16，此处不得再把 f16 夹回 q4_0，
    // 否则点 F16 立刻弹回 Q4（历史 bug）。
    final v = (value == 'q8_0' || value == 'f16') ? value : 'q4_0';
    if (v == state.kvCacheType) return;
    state = state.copyWith(kvCacheType: v);
    await _persist();
  }

  /// [dspark 2026-10-14] P1: flash attention 开关。默认关。重新加载模型后生效。
  Future<void> setFlashAttn(bool value) async {
    if (value == state.flashAttn) return;
    state = state.copyWith(flashAttn: value);
    await _persist();
  }

  /// GPU 推理时限制刷新率（防闪纹）。关 = 推理期间不干预屏幕刷新率。
  Future<void> setInferenceLimitRefreshRate(bool value) async {
    state = state.copyWith(inferenceLimitRefreshRate: value);
    await _persist();
  }

  /// prefill 宽度 n_ubatch。0 = 自动（统一 512，split-MoE 按 bank 自动收敛）；
  /// 32~512 = 拆小（GPU fault 缓解等场景）。改后重新加载模型生效。
  /// 2026-10-16 起对任意后端生效（CPU 档 ubatch=16 强制已证伪废除）。
  Future<void> setGpuNUbatch(int value) async {
    state = state.copyWith(gpuNUbatch: value < 32 ? 0 : value.clamp(32, 512));
    await _persist();
  }

  /// Vulkan 禁用 subgroup（GGML_VK_NO_SUBGROUP）。重启 app 后生效。
  Future<void> setVkNoSubgroup(bool value) async {
    state = state.copyWith(vkNoSubgroup: value);
    await _persist();
  }

  /// 智能 MoE 加载（超大 MoE 统一架构）。改后重新加载模型生效。
  Future<void> setSmartMoeEnabled(bool value) async {
    state = state.copyWith(smartMoeEnabled: value);
    await _persist();
  }

  /// OOM 预检余量（MB??~4096）。加载前 MemAvailable 扣除该余量后与模型体??
  /// 比较；调小更容易放过极限大模型，调大更保守??
  Future<void> setOomPreHeadroomMb(int value) async {
    state = state.copyWith(oomPreHeadroomMb: value.clamp(0, 4096));
    await _persist();
  }

  /// OOM 加载后余量（MB??~4096）。KV cache / 图计算缓冲预??=
  /// MemAvailable - 该余量；调小??KV 更大空间，调大更保守??
  Future<void> setOomPostHeadroomMb(int value) async {
    state = state.copyWith(oomPostHeadroomMb: value.clamp(0, 4096));
    await _persist();
  }

  /// 占用率采样周期（秒，0~30?? = 仅推理时采样）??
  Future<void> setResourceSampleIntervalSec(int value) async {
    final clamped = value.clamp(0, 30);
    state = state.copyWith(resourceSampleIntervalSec: clamped);
    await _persist();
  }

  Future<void> _persist() async {
    // **先等首帧加载**（P0 竞态闸）：否则开机引导期的写入会把出厂值盖回磁盘。
    await _loadedFuture;
    // 防抖合并写：窗口内每次 setter 只刷新计时器，最终落一次最新 state。
    // 签名保持 async Future：107 个调用点的 `await _persist()` 语义不变
    // （内存 state 已生效，调用方无需感知磁盘时序）。
    _dirty = true;
    _persistTimer?.cancel();
    _persistTimer = Timer(_persistDebounceWindow, () => unawaited(_flushNow()));
  }

  /// **仅供测试**：等防抖窗口里的写真正落盘。
  /// 没有它，测试里"改完设置 → 重建 notifier 读回"必然读到旧文件（400ms 窗口
  /// 还没到），于是断言对着空气跑；`dispose()` 也救不了——StateNotifier 先
  /// mounted=false，兜底 flush 会被 `if (!mounted) return` 直接吃掉。
  @visibleForTesting
  Future<void> flushForTest() => _flushNow();

  /// 立即落盘（防抖到期 / 退后台兜底 / dispose 兜底 共用）。
  /// 并发去重：同一窗口内多次触发只有第一笔真正写盘。
  Future<void> _flushNow() async {
    if (!mounted) return;
    _persistTimer?.cancel();
    _persistTimer = null;
    if (!_dirty) return;
    _dirty = false;
    try {
      await _service.save(state);
    } catch (e) {
      // 持久化失败不应阻塞 UI 交互；内存状态已更新??
      // 记录日志便于定位（此前完全静默，失败时用户无感知）??
      debugPrint('[Settings] persist failed: $e');
    }
  }

  @override
  void dispose() {
    // 兜底 1：notifier 销毁时窗口未到期的改动立即落盘（fire-and-forget，
    // dispose 不能 await；读 state 必须在 super.dispose() 之前）。
    _persistTimer?.cancel();
    _persistTimer = null;
    if (_dirty) {
      _dirty = false;
      unawaited(_service.save(state).catchError((Object e) {
        debugPrint('[Settings] persist failed on dispose: $e');
      }));
    }
    _lifecycle?.dispose();
    super.dispose();
  }
}

final settingsServiceProvider =
    Provider<SettingsService>((ref) => SettingsService());

final settingsProvider =
    StateNotifierProvider<SettingsNotifier, InferenceSettings>((ref) {
  final service = ref.watch(settingsServiceProvider);
  return SettingsNotifier(service);
});
