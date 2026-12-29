// ============================================================
// MeasureCmdProbe — 免点击「测量命令口」（仅 debug 构建，性能取证用）
//
// 通道（决策档 §12.17）：宿主机 `adb push` 一个命令文件到外部目录
//   /storage/emulated/0/TongYiLite/measure_cmd.json
// 本挂件挂在 providers 之下，每 2 秒看一眼该文件；读到就执行
// 「加载模型 + 发一条 prompt」，全程不碰屏幕，结果写同目录
//   measure_ack.json
// 该目录 App 本来就在读写（模型清单 / vk_flags.conf），无需新权限。
//
// 判读方式：
//   * ack 里 tCmdSeen / tLoadDone / tSendReturn 三个毫秒时间戳
//     ⇒ load_ms = tLoadDone − tCmdSeen（加载耗时），
//       send_ms = tSendReturn − tLoadDone（发消息到返回的整回合耗时）；
//   * logcat 里一行 ASCII：`adb logcat | grep '\[measure\] ack'`
//     ⇒ `[measure] ack tag=run01 ok=true load_ms=8123 send_ms=15032`；
//   * 命令文件处理完即删（成功/失败都删），重启 App 不会重放旧命令；
//     开跑前先把上一次的 ack 删掉，宿主机只需轮询「ack 出现」。
//
// 静默约定：文件不存在时**一行日志都不打**（2s 一轮会把 logcat 淹掉），
// 真读到命令才打 `[measure] ...`。整条链路包 try/catch，任何异常只打
// `[measure] 失败: $e`，绝不让 App 崩。
//
// release 零行为变化：`kDebugMode` 是编译期常量，为假时不建 Timer、
// 不碰文件系统、build 直接返回空挂件；main.dart 的插入点同样短路。
// ============================================================

import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:flutter/foundation.dart' show debugPrint, kDebugMode;
import 'package:flutter/widgets.dart' show BuildContext, SizedBox, Widget;
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../providers/index.dart'
    show
        chatNotifierProvider,
        conversationsProvider,
        currentConversationIdProvider,
        inferenceServiceProvider,
        modelManagerProvider;
// settingsProvider 在 settings_provider.dart 定义、index.dart 未 re-export（上轮
// 判例：只加 show 不加 import = 静默 invisible，编译才炸）——直接具名导入。
import '../providers/settings_provider.dart' show settingsProvider;

/// 命令 / 回执目录：与模型清单、vk_flags.conf 同一外部目录（App 已有读写权限）。
const String kMeasureDir = '/storage/emulated/0/TongYiLite';

/// 宿主机写入的命令文件：
/// `{"modelId":"<catalog id>","prompt":"<文本>","tag":"<标识>","timeoutMs":600000,
///   "backend":"auto|opencl|cpu|gpu|hexagon","nonce":"<随机串>"}`
/// [backend] 可选（G1 回归闸 2026-11-29）：本次加载的后端覆盖，只影响本条命令
/// 的加载，不读写用户设置。`gpu` 是 `auto` 的别名（产品默认 GPU 路）；
/// `hexagon` 是 M1 NPU 腿（2026-12-23，需 GGML_HEXAGON=ON 的构建；后端不可用
/// 时 JNI 回落 CPU 并在 ack/日志明示）。给定
/// backend 时先卸载当前模型再加载（loadModel 同模型短路会绕过后端切换）。
/// [nonce] 可选（同日抗重放闸）：App 原样回填 ack；宿主机只认 nonce 匹配的 ack——
/// sdcardfs 对 adb push 与 App 读是两个缓存视图，残留同名 tag 文件会被 App
/// 回放（2026-11-29 K40 判例），nonce 是唯一可靠的「这 ack 属于我这条命令」判据。
///
/// [M1 D2 2026-12-28] D2 精度门字段（缺省全关 = 旧行为逐字节不变）：
///   "dumpKv":true   ⇒ 本发成功后把当前序列逐层 K/V（f32 反量化）dump 到
///                     $kMeasureDir/kv_dump/<tag>/（kv_<cache>_{k,v}.bin + meta.json），
///                     原生状态 JSON 入 ack.dumpKv。配 maxTokens=1 + temp=0 用。
///   "topK":N        ⇒ 另跑独立 prefill 通道，首 token logits top-N 入 ack.topK
///                     （裸 tokenize、无 chat 模板；此通道清 KV，随后自动
///                     resetContext 恢复干净状态）。
///   "kvCacheType"   ⇒ 'q4_0'|'q8_0'|'f16' 覆盖 KV 精度（D2 参照臂 = f16），
///                     走官方 setter 持久化 + 强制重载。
const String kMeasureCmdPath = '$kMeasureDir/measure_cmd.json';

/// App 写回的回执文件（字段见 [_writeAck]）。
const String kMeasureAckPath = '$kMeasureDir/measure_ack.json';

/// 轮询间隔：2 秒足够覆盖 adb push 的落地延迟，又不至于空转 IO。
const Duration _kPollInterval = Duration(seconds: 2);

/// 命令未给 timeoutMs 时的整条链路预算（加载 + 发送）。
const int _kDefaultTimeoutMs = 600000;

/// 命令文件连续多少轮「内容不变且解析失败」才判为坏文件（≈10 秒）。
/// adb push 是边写边落地的，半包解析必然失败——先静默等它写完。
const int _kBadJsonStreak = 5;

/// 等待 `ModelManagerNotifier._isBusy` 复位时的重试步长。
const Duration _kBusyRetryInterval = Duration(milliseconds: 200);

int _nowMs() => DateTime.now().millisecondsSinceEpoch;

/// [L290] 测量通道总闸：debug 常开；release 经 `--dart-define=TONGYI_MEASURE_CHANNEL=true`
/// 显式开（真判件专用——release 性能形态下收 measure_cmd 出 t/s，DEBUGGABLE 假说终审
/// 依赖此道）。出货 build 不带该钮＝编译期 false，与 kDebugMode 原闸逐字等效（tree-shake
/// 掉 Timer），零行为变化语义不破。
const bool measureChannelEnabled =
    kDebugMode || bool.fromEnvironment('TONGYI_MEASURE_CHANNEL');

/// 测量命令轮询挂件（无 UI）。只在 [kDebugMode] 下起表。
/// [测量口 2026-12-20 verify税山] contextSize 覆盖位：measure_cmd 解析写入，
/// model_provider 加载路由消费（null=跟随设置）。每轮命令重设，无跨轮残留。
int? measureContextSizeOverride;

/// [M1 r5 2026-12-23] gpuLayers 覆盖位：measure_cmd 解析写入，
/// model_provider 加载路由消费（null=跟随设置）。每轮命令重设，无跨轮残留。
/// NPU 足迹杠杆：4B 全卸 ≈4.0GiB 缓冲超 fastrpc_mmap 累计上限
/// （≈2.9-3.0GiB，M1-SETUP-003 H_cum）；降卸载层数权重缓冲随之缩小。
int? measureGpuLayersOverride;

/// [L329案 2026-12-29] backend 覆盖位：measure_cmd 解析写入，
/// model_provider `_expectedLoadSignature` 消费（null=跟随设置）。
/// 无此槽时：测量通道按 be=opencl 实载，而 chat_provider.ensureModelLoaded
/// 经 expectedSignatureForCurrentSettings 算期望签名只拿设置 gpuBackend=auto
/// → 每轮误判形态漂移 → sendMessage 内多一发卸载+重载（~18s/轮，藏在
/// send_ms 里；load_ms 只计 load#1，TTFT 被虚抬）。与上两槽同语义：
/// 每轮命令重设（无 backend 字段 → null），无跨轮残留。
String? measureBackendOverride;

class MeasureCmdProbe extends ConsumerStatefulWidget {
  const MeasureCmdProbe({super.key});

  @override
  ConsumerState<MeasureCmdProbe> createState() => _MeasureCmdProbeState();
}

class _MeasureCmdProbeState extends ConsumerState<MeasureCmdProbe> {
  Timer? _timer;

  /// 在途标志：含等待加载的整条链路。轮询命中它直接返回，绝不重入。
  bool _inFlight = false;

  /// 上一轮读到的坏 JSON 原文与连续次数（半包 / 坏文件的判据）。
  String? _lastBadRaw;
  int _badStreak = 0;

  @override
  void initState() {
    super.initState();
    // 非 Android / 闸关（出货 release 含 profile）：不建表——这条路径上没有任何 IO。
    if (!measureChannelEnabled || !Platform.isAndroid) return;
    _timer = Timer.periodic(_kPollInterval, (_) => _poll());
  }

  @override
  void dispose() {
    _timer?.cancel();
    _timer = null;
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => const SizedBox.shrink();

  Future<void> _poll() async {
    if (!mounted || _inFlight) return;
    final raw = await _readCmdRaw();
    if (raw == null) return; // 没有命令：静默，什么都不做

    Map<String, dynamic>? cmd;
    try {
      final decoded = jsonDecode(raw);
      cmd = decoded is Map<String, dynamic> ? decoded : null;
    } catch (_) {
      cmd = null;
    }
    if (cmd == null) {
      // 解析失败：先当「adb push 还在写」静默重试；内容连着多轮不变才判死，
      // 落一条失败 ack 并删除，免得一个坏文件被每 2 秒重放一次。
      if (raw == _lastBadRaw) {
        _badStreak++;
      } else {
        _lastBadRaw = raw;
        _badStreak = 1;
      }
      if (_badStreak < _kBadJsonStreak) return;
      _badStreak = 0;
      _lastBadRaw = null;
      final seen = _nowMs();
      debugPrint('[measure] 失败: 命令文件不是合法 JSON（$kMeasureCmdPath）');
      await _writeAck(
        tag: '',
        ok: false,
        modelId: '',
        promptChars: 0,
        tCmdSeen: seen,
        error: 'bad_json',
      );
      await _deleteCmd();
      return;
    }
    _badStreak = 0;
    _lastBadRaw = null;

    _inFlight = true;
    final tCmdSeen = _nowMs();
    final tag = (cmd['tag'] ?? '').toString();
    final nonce = (cmd['nonce'] ?? '').toString();
    final modelId = (cmd['modelId'] ?? '').toString();
    final prompt = (cmd['prompt'] ?? '').toString();
    // [测量口 2026-12-18] prefill 判据轮：maxTokens=1 截断生成 + ack 记 tFirstToken
    // （prefill ≈ tFirstToken - tLoadDone）。缺省/0 = 旧行为逐字节不变。
    final maxTokens = cmd['maxTokens'] is num
        ? (cmd['maxTokens'] as num).toInt()
        : int.tryParse('${cmd['maxTokens']} ?? 0') ?? 0;
    // [测量口 2026-12-19 R2'] newSession=true ⇒ 本发前新建会话再发送（判例：A/B 背靠背
    // 6 发打同一会话，故事答案逐发滚进历史，pos 4451+ 时单发 decode 超 320s ack 窗，
    // 且长上下文把 decode ms/字抬高——两臂都不公平。缺省=旧行为逐字节不变）。
    final newSession = cmd['newSession'] == true || '${cmd['newSession']}' == '1';
    // [测量口 2026-12-20 dspark 门 1/2] temp 覆盖：on-device 路硬编码 0.7（chat_provider
    // :1309），官方 accept 牌面是 greedy 口径——不设 0 无法逐 token 等值对拍。
    // 缺省 = 旧行为逐字节不变。
    final double? tempOverride = cmd['temp'] is num
        ? (cmd['temp'] as num).toDouble()
        : double.tryParse('${cmd['temp']}');
    final timeoutMs = cmd['timeoutMs'] is num
        ? (cmd['timeoutMs'] as num).toInt()
        : int.tryParse('${cmd['timeoutMs']}') ?? _kDefaultTimeoutMs;
    // backend 覆盖（G1 回归闸）：'gpu' 是 'auto' 的别名；空串/缺字段 = 跟随用户设置。
    final backendRaw = (cmd['backend'] ?? '').toString().trim().toLowerCase();
    final String? backendOverride = switch (backendRaw) {
      '' => null,
      'gpu' || 'auto' => 'auto',
      'opencl' => 'opencl',
      'vulkan' => 'vulkan',
      'cpu' => 'cpu',
      // [M1 R1 修订2 2026-12-23] hexagon 入闸——此前只改了本文件头部注释、漏改
      // 这个 switch，'hexagon' 会落 _ => 'invalid' 被 bad_backend 拒掉（D1 NPU 腿
      // 首跑前发现）。下游直通无白名单：model_provider:539 → inference_service:117
      // → JNI tongyilite_jni.cpp "hexagon" 分支（M1 R1 已加）。
      'hexagon' => 'hexagon',
      _ => 'invalid',
    };
    // [L329案 2026-12-29] 写入全局槽（_expectedLoadSignature 消费，槽注释见
    // 文件头）。无条件赋值 = 重置语义：本轮命令缺 backend 字段 → null → 跟随设置。
    measureBackendOverride = backendOverride;
    // [测量口 2026-12-20 dspark 点火] dspark='1'/'0' 显式覆盖双开关（全局总闸 +
    // 该模型卡片闸）并走官方 setter 持久化——与 UI 手拨逐字节同语义，model_provider
    // 的 draft 判定链（目录声明/文件完整/尺寸≥99%）原样生效。缺省 = 跟随用户设置，
    // 旧行为逐字节不变。
    final dsparkRaw = (cmd['dspark'] ?? '').toString().trim().toLowerCase();
    final bool dsparkOverride = dsparkRaw == '1' || dsparkRaw == 'true' ||
        dsparkRaw == '0' || dsparkRaw == 'false';
    if (dsparkRaw == '1' || dsparkRaw == 'true' || dsparkRaw == '0' || dsparkRaw == 'false') {
      final dsparkOn = dsparkRaw == '1' || dsparkRaw == 'true';
      final sp = ref.read(settingsProvider.notifier);
      // 判例（2026-12-20 冷启动覆盖被吞）：不先 ensureLoaded 就写，启动期异步
      // _load 完成时会把这份覆盖连新带旧一起 state= 整体盖掉（settings_provider:38
      // 首帧加载竞态闸对所有落盘入口强制，测量口独漏）。
      await sp.ensureLoaded();
      await sp.setEnableDsparkFeature(dsparkOn);
      if (modelId.isNotEmpty) await sp.setEnableDspark(modelId, dsparkOn);
      debugPrint('[measure] dspark override=$dsparkOn (model=$modelId)');
    }
    // [测量口 2026-12-20 全GPU加载] smartMoe='0'/'1' 显式覆盖「智能 MoE 加载」开关
    // （settings_provider.setSmartMoeEnabled，与 UI 手拨逐字节同语义）。关闭后
    // split-MoE 槽库停用、专家随整包 mmap 进 dense 全卸 GPU（in-place 整包含专家区，
    // 非 -les 剥离版，不会缺张量）。缺省=跟随用户设置，旧行为逐字节不变。
    final smartMoeRaw = (cmd['smartMoe'] ?? '').toString().trim().toLowerCase();
    final bool smartMoeOverride = smartMoeRaw == '1' || smartMoeRaw == 'true' ||
        smartMoeRaw == '0' || smartMoeRaw == 'false';
    if (smartMoeOverride) {
      final smartMoeOn = smartMoeRaw == '1' || smartMoeRaw == 'true';
      final sp = ref.read(settingsProvider.notifier);
      await sp.ensureLoaded();
      await sp.setSmartMoeEnabled(smartMoeOn);
      debugPrint('[measure] smartMoe override=$smartMoeOn');
    }
    // [测量口 2026-12-20 落盘竞态修复] setXxx 覆盖走 _persist() 防抖落盘（400ms
    // 窗口），await 即返回、磁盘未写；而 model_provider 加载路由经
    // settingsServiceProvider.load() 现读磁盘（无缓存）。窗口未到期 → load 读到
    // 旧磁盘值，覆盖改了内存 state 却对加载路由不生效（小米13 判例：磁盘旧值 true
    // → 智能 MoE 槽库没关、全卸没测成；K40 上轮"生效"是撞运气磁盘旧值恰为 false）。
    // 测量口语义要求「覆盖立即对加载生效」，这里强制把防抖窗口里的写刷到磁盘。
    // dspark/smartMoe 两路同病同修。
    // [测量口 2026-12-20 verify税山] contextSize=N 显式覆盖 nCtx（容量假说判据：
    // 12288 ctx 的 48 层 f16 KV cache 超 GPU 预算 → attention 整层被踹 CPU 岛、
    // verify 税 890ms；缩小后 FA 岛应随之消失）。消费点 = model_provider 加载路由。
    // 缺省 = 旧行为逐字节不变。
    final ctxParsed = int.tryParse((cmd['contextSize'] ?? '').toString().trim());
    final ctxOverride = ctxParsed != null && ctxParsed >= 512;
    measureContextSizeOverride = ctxOverride ? ctxParsed : null;
    if (ctxOverride) debugPrint('[measure] contextSize override=$ctxParsed');
    // [M1 r5 2026-12-23] gpuLayers=N 显式覆盖卸载层数（NPU 足迹杠杆：权重缓冲
    // 随层数缩；0=全 CPU）。消费点 = model_provider 加载路由。
    // 缺省 = 旧行为逐字节不变。
    final glParsed = int.tryParse((cmd['gpuLayers'] ?? '').toString().trim());
    final glOverride = glParsed != null && glParsed >= 0;
    measureGpuLayersOverride = glOverride ? glParsed : null;
    if (glOverride) debugPrint('[measure] gpuLayers override=$glParsed');
    // [M1 D2 2026-12-28] dumpKv/topK: D2 精度门测量口。dumpKv=true ⇒ 本发成功后
    // 把当前序列逐层 K/V（f32 反量化）+ meta.json dump 到 kMeasureDir/kv_dump/<tag>/；
    // topK=N ⇒ 另跑 nativeTopKFromPrompt，首 token logits top-N 入 ack。执行序：
    // send → dump → topK → resetContext（下一条命令的干净状态）。D2 对比命令配
    // maxTokens=1 + temp=0（两臂 KV = prompt cell + 首生成 token cell）。
    // 缺省 = 旧行为逐字节不变。
    final dumpKv = cmd['dumpKv'] == true || '${cmd['dumpKv']}' == '1';
    final topKParsed = int.tryParse((cmd['topK'] ?? '').toString().trim());
    final topK = (topKParsed != null && topKParsed > 0) ? topKParsed : 0;
    // kvCacheType 覆盖（'q4_0'|'q8_0'|'f16'）：D2 参照臂 = f16-KV。走官方 setter
    // 持久化（与 UI 手拨逐字节同语义），强制重载后生效。缺省 = 跟随用户设置。
    final kvRaw = (cmd['kvCacheType'] ?? '').toString().trim().toLowerCase();
    final kvOverride = kvRaw == 'q4_0' || kvRaw == 'q8_0' || kvRaw == 'f16';
    if (kvOverride) {
      final sp = ref.read(settingsProvider.notifier);
      await sp.ensureLoaded();
      await sp.setKvCacheType(kvRaw);
      debugPrint('[measure] kvCacheType override=$kvRaw');
    }
    if (dsparkOverride || smartMoeOverride || ctxOverride || kvOverride) {
      // flushForTest 标注 @visibleForTesting；测量口非测试代码，显式忽略该 lint。
      // ignore: invalid_use_of_visible_for_testing_member
      await ref.read(settingsProvider.notifier).flushForTest();
      debugPrint('[measure] settings flushed to disk (anti-debounce race fix)');
    }
    debugPrint('[measure] cmd tag=$tag nonce=$nonce model=$modelId '
        'promptChars=${prompt.length} timeoutMs=$timeoutMs '
        'backend=${backendOverride ?? '(settings)'} '
        'dumpKv=$dumpKv topK=$topK '
        'kvCacheType=${kvOverride ? kvRaw : '(settings)'}');
    // 命令读到手立即删文件（消费一次即失效）：不删的话，残留命令在本进程任何
    // 重启/下一轮都会被重放；也断掉「宿主机 push 新命令但 App 读到 sdcardfs
    // 陈旧缓存」时旧命令被二次消费的路（2026-11-29 K40 判例）。
    await _deleteCmd();
    // 先清掉上一轮回执：宿主机只轮询「ack 出现」即可确认是本条命令的结果。
    await _deleteAck();

    final budget = timeoutMs > 0 ? timeoutMs : _kDefaultTimeoutMs;
    final deadline = tCmdSeen + budget;
    var ok = false;
    String? error;
    String? responsePreview;
    int? tLoadDone;
    int? tSendReturn;
    int? tFirstToken; // [测量口] 首 token 到达时戳（prefill 判据）
    // [M1 D2 2026-12-28] D2 精度门测量产物（原生状态 JSON 字符串；null=未请求/失败）。
    String? dumpKvResult;
    String? topKResult;
    try {
      if (modelId.isEmpty) {
        error = 'missing_model_id';
      } else if (prompt.trim().isEmpty) {
        error = 'missing_prompt';
      } else if (backendOverride == 'invalid') {
        error = 'bad_backend';
      } else {
        // 1) 加载模型（同模型已加载时 loadModel 内部直接返回 true；
        //    带 backend 覆盖时先卸载强制走新后端，见脚本头注释）。
        final loaded =
            await _loadModel(modelId, deadline,
                backendOverride: backendOverride,
                forceReload: dsparkOverride || smartMoeOverride || ctxOverride || glOverride || kvOverride);
        if (loaded == null) {
          error = 'load_timeout';
        } else if (!loaded) {
          error = 'load_failed';
        } else {
          tLoadDone = _nowMs();
          // 2) 发消息：会话 id / notifier 的取法照抄 home_screen
          //    （_setCurrentConversation + chatNotifierProvider.notifier）。
          //    路由（本地 / API / 智能体）由当前设置决定，与 UI 手动发送一致。
          final conversationId = await _resolveConversationId(forceNew: newSession);
          if (conversationId.isEmpty) {
            error = 'no_conversation';
          } else {
            final remain = deadline - _nowMs();
            if (remain <= 0) {
              error = 'send_timeout';
            } else {
              try {
                final resp = await ref
                    .read(chatNotifierProvider.notifier)
                    .sendMessage(conversationId, prompt,
                        measureMaxTokens: maxTokens > 0 ? maxTokens : null,
                        measureTemp: tempOverride,
                        onFirstToken: () => tFirstToken ??= _nowMs())
                    .timeout(Duration(milliseconds: remain));
                tSendReturn = _nowMs();
                ok = true;
                // [dspark-optimize 2026-12-21 M-A] 响应文本入 ack：Phase A 对拍要
                // 设备 greedy 前缀 vs 宿主 golden（argmax 签名）。全量响应可达数 KB，
                // 截前 500 字符足够 32-token 判决窗；null 安全。
                responsePreview = resp.length > 500 ? resp.substring(0, 500) : resp;
                // [M1 D2 2026-12-28] D2 精度门测量：dump → topK → 恢复干净状态。
                // 顺序要紧：dump 读本发的 KV（prompt + 生成 cell）；topK 清 KV 重
                // prefill；resetContext 恢复引擎记账，下一条命令从干净状态起跑。
                // 失败只记账（结果留 null），绝不污染 ack 的 ok/error。
                if (dumpKv || topK > 0) {
                  try {
                    final svc = ref.read(inferenceServiceProvider);
                    if (dumpKv) {
                      final dumpDir =
                          '$kMeasureDir/kv_dump/${tag.isEmpty ? 'untagged' : tag}';
                      // 清掉同 tag 的旧 dump（层数/缓存构成可能跨命令不同）。
                      try {
                        final d = Directory(dumpDir);
                        if (d.existsSync()) d.deleteSync(recursive: true);
                      } catch (_) {}
                      dumpKvResult = await svc.dumpKvCache(dumpDir);
                      debugPrint('[measure] dumpKv -> $dumpKvResult');
                    }
                    if (topK > 0) {
                      topKResult = await svc.topKFromPrompt(prompt, topK: topK);
                      debugPrint('[measure] topK -> $topKResult');
                    }
                    await svc.resetContext();
                  } catch (e) {
                    debugPrint('[measure] dump/topK 失败: $e');
                  }
                }
              } on TimeoutException {
                // 原生回合无法从外部取消，超时的这一轮它会自己跑完；
                // 判读只认 ack：send_ms 记 -1、error=send_timeout。
                error = 'send_timeout';
              }
            }
          }
        }
      }
    } catch (e) {
      // 任何异常都只记账，绝不把 App 带崩。
      error = 'exception: $e';
      debugPrint('[measure] 失败: $e');
    } finally {
      await _writeAck(
        tag: tag,
        ok: ok,
        modelId: modelId,
        promptChars: prompt.length,
        tCmdSeen: tCmdSeen,
        tLoadDone: tLoadDone,
        tSendReturn: tSendReturn,
        tFirstToken: tFirstToken,
        error: error,
        backend: backendOverride,
        responsePreview: responsePreview,
        nonce: nonce,
        dumpKv: dumpKvResult,
        topK: topKResult,
      );
      // 兜底再删一次（读到手时已删，正常路径这里是 no-op）。
      await _deleteCmd();
      _inFlight = false;
    }
  }

  /// 读命令原文；文件不存在 / 读不到 / 空内容一律返回 null（静默）。
  Future<String?> _readCmdRaw() async {
    try {
      final file = File(kMeasureCmdPath);
      if (!file.existsSync()) return null;
      final raw = (await file.readAsString()).trim();
      return raw.isEmpty ? null : raw;
    } catch (_) {
      return null;
    }
  }

  /// 加载模型：true=成功，false=loadModel 判失败，null=超时（或挂件已销毁）。
  ///
  /// `loadModel` 在 `_isBusy`（如启动自动加载默认模型正在进行）时直接返回
  /// false —— 那是「别人正在加载」而不是本条命令失败，先等它复位再发起；
  /// 等待同样受整条链路的 deadline 约束。超时的加载无法从外部取消，它会
  /// 自己跑完，判读以 ack 的 error=load_timeout 为准。
  ///
  /// [backendOverride] 非空时先卸载当前模型再加载（loadModel 同模型短路会
  /// 绕过后端切换），后端只影响本次加载、不读写用户设置。
  Future<bool?> _loadModel(String modelId, int deadline,
      {String? backendOverride, bool forceReload = false}) async {
    if (!mounted) return null;
    final manager = ref.read(modelManagerProvider.notifier);
    while (manager.isBusy) {
      if (_nowMs() >= deadline || !mounted) return null;
      await Future<void>.delayed(_kBusyRetryInterval);
    }
    if ((backendOverride != null || forceReload) &&
        ref.read(modelManagerProvider).isLoaded) {
      debugPrint('[measure] backend=$backendOverride → 卸载当前模型强制重载');
      await manager.unloadModel();
    }
    final remain = deadline - _nowMs();
    if (remain <= 0 || !mounted) return null;
    try {
      return await manager
          .loadModel(modelId, gpuBackendOverride: backendOverride)
          .timeout(Duration(milliseconds: remain));
    } on TimeoutException {
      return null;
    }
  }

  /// 拿「当前会话」的 id，姿势与 home_screen 一致：provider 里有就用；
  /// 没有（还没进过首页 / 列表为空）就按 `_initConversation` 那套先
  /// ensureLoaded、空则建一条，再镜像进 [currentConversationIdProvider]
  /// （同 `_setCurrentConversation`，保持「哪一串是当前会话」只有一个真源）。
  Future<String> _resolveConversationId({bool forceNew = false}) async {
    if (!mounted) return '';
    if (!forceNew) {
      final existing = ref.read(currentConversationIdProvider);
      if (existing != null && existing.isNotEmpty) return existing;
    }

    final notifier = ref.read(conversationsProvider.notifier);
    await notifier.ensureLoaded();
    if (forceNew) {
      // [R2'] 每发钉死上下文=基线口径（无历史），列表头插即最新（见 create 惯用法）
      await notifier.create();
    }
    var conversations = ref.read(conversationsProvider);
    if (conversations.isEmpty) {
      await notifier.create();
      conversations = ref.read(conversationsProvider);
    }
    if (conversations.isEmpty) return '';
    final id = conversations.first.id;
    ref.read(currentConversationIdProvider.notifier).state = id;
    return id;
  }

  /// 写回执（先写 .tmp 再 rename，宿主机轮询不会读到半包）。
  /// [dumpKv]/[topK]：[M1 D2 2026-12-28] D2 精度门测量产物（原生状态 JSON 字符串，
  /// null = 未请求/失败）。
  Future<void> _writeAck({
    required String tag,
    required bool ok,
    required String modelId,
    required int promptChars,
    required int tCmdSeen,
    int? tLoadDone,
    int? tSendReturn,
    int? tFirstToken,
    String? error,
    String? backend,
    String? responsePreview,
    String nonce = '',
    String? dumpKv,
    String? topK,
  }) async {
    try {
      final dir = Directory(kMeasureDir);
      if (!dir.existsSync()) dir.createSync(recursive: true);
      final tmp = File('$kMeasureAckPath.tmp');
      await tmp.writeAsString(jsonEncode(<String, dynamic>{
        'tag': tag,
        'ok': ok,
        'modelId': modelId,
        'promptChars': promptChars,
        'tCmdSeen': tCmdSeen,
        'tLoadDone': tLoadDone,
        'tSendReturn': tSendReturn,
        'tFirstToken': tFirstToken,
        'error': error,
        'backend': backend,
        'responsePreview': responsePreview,
        'nonce': nonce,
        'dumpKv': dumpKv,
        'topK': topK,
      }));
      await tmp.rename(kMeasureAckPath);
      // 一行 ASCII，便于 `adb logcat | grep '[measure] ack'` 直接判读。
      final loadMs = tLoadDone == null ? -1 : tLoadDone - tCmdSeen;
      final sendMs = (tLoadDone == null || tSendReturn == null)
          ? -1
          : tSendReturn - tLoadDone;
      debugPrint('[measure] ack tag=$tag nonce=$nonce ok=$ok load_ms=$loadMs '
          'send_ms=$sendMs error=${error ?? 'none'}');
    } catch (e) {
      debugPrint('[measure] 失败: 回执写入失败 $e');
    }
  }

  Future<void> _deleteCmd() async {
    try {
      final file = File(kMeasureCmdPath);
      if (file.existsSync()) await file.delete();
    } catch (e) {
      debugPrint('[measure] 失败: 命令文件删除失败 $e');
    }
  }

  Future<void> _deleteAck() async {
    try {
      final file = File(kMeasureAckPath);
      if (file.existsSync()) await file.delete();
    } catch (_) {
      // 删不掉旧回执不影响测量本身，静默。
    }
  }
}
