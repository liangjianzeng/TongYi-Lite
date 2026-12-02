/// 媒体编排层：把「用哪个后端、跑哪张图、怎么取消」这件事收在一处。
///
/// 职责边界（刻意窄）：
/// - **只解析与分发**，不排队 —— 单飞队列在各自服务里（ComfyUI 单卡串行是物理事实，
///   Unsloth 同理），这里再排一层会变成双重排队，取消时序也就无从对齐；
/// - **只按介质取消**，不做全局停止 —— 停止键按下时用户要的是"别出这条片子"，
///   不是"把正在出的歌也掐了"；
/// - 解析失败**必须回一句人能照做的中文**，不许把 NotConfigured 之类的黑话丢给模型。
library;

import '../models/media_backend.dart';
import 'acestep_gen_service.dart';
import 'comfyui_gen_service.dart';
import 'unsloth_gen_service.dart';

export '../models/media_backend.dart'
    show
        MediaKind,
        MediaBackend,
        MediaWorkflow,
        MediaBackendKind,
        MediaCapability,
        MediaGenArgs,
        MediaGenResult,
        MediaGenException,
        MediaGenErrorKind,
        MediaHealth,
        MediaProbe,
        mediaKindLabel,
        mediaKindOfCapability,
        mediaCapabilityOf,
        mediaKindName,
        mediaKindFromName,
        mediaBackendKindFromName,
        mediaBackendKindName,
        ComfyuiWorkflowParseResult,
        ComfyuiFillResult,
        parseComfyuiWorkflow,
        detectComfyuiBindings,
        validateComfyuiBindings,
        kMediaArgSlots,
        kMediaIdPrefix,
        isMediaCardId,
        isMediaCardIdOf;

/// 设置快照（工具层用闭包注入，本文件不依赖 Riverpod/Provider，便于单测）。
class MediaSettingsSnapshot {
  final List<MediaBackend> backends;
  final List<MediaWorkflow> workflows;

  const MediaSettingsSnapshot({
    this.backends = const [],
    this.workflows = const [],
  });
}

/// 一次媒体任务的解析结果。
class MediaResolution {
  final MediaBackend? backend;
  final MediaWorkflow? workflow;

  /// 失败原因（含下一步动作）。非空即代表解析失败，**此时不发任何请求**。
  final String? error;

  const MediaResolution({this.backend, this.workflow, this.error});

  bool get ok => error == null && backend != null && workflow != null;
}

class MediaDispatcher {
  MediaDispatcher({
    ComfyuiGenService? comfyui,
    UnslothGenService? unsloth,
    AceStepGenService? acestep,
  })  : _comfyui = comfyui,
        _unsloth = unsloth,
        _acestep = acestep;

  static final MediaDispatcher instance = MediaDispatcher();

  /// 设置读取入口（由 chat_provider 在启动时接线；未接线时解析直接报未配置）。
  Future<MediaSettingsSnapshot> Function()? settingsLoader;

  ComfyuiGenService? _comfyui;
  UnslothGenService? _unsloth;
  AceStepGenService? _acestep;

  ComfyuiGenService get comfyui => _comfyui ??= ComfyuiGenService.instance;
  UnslothGenService get unsloth => _unsloth ??= UnslothGenService.instance;

  /// ACE-Step（音乐专用，常驻服务 + 预热）。
  AceStepGenService get acestep => _acestep ??= AceStepGenService.instance;

  /// 当前正在飞的介质（面板/左栏 badge 用；null = 空闲）。
  MediaKind? activeKind;

  bool get busy => activeKind != null;

  Future<MediaSettingsSnapshot> _settings() async {
    final loader = settingsLoader;
    if (loader == null) return const MediaSettingsSnapshot();
    try {
      return await loader();
    } catch (_) {
      return const MediaSettingsSnapshot();
    }
  }

  /// 解析「这次生成用哪个后端 + 哪个工作流」。
  ///
  /// 优先级（**不许静默回落**：用户显式指定的后端坏了就报错，悄悄换一台会产出
  /// 风格完全不同的东西，比失败更难排查）：
  /// 1. 显式 `backendId`（模型/面板指定）；
  /// 2. `workflowId` 指向的工作流所属后端；
  /// 3. 该介质的 **default 工作流**所属后端 —— 用户设为"该介质默认"的那条就是第一
  ///    优先，别的配方（哪怕节点图更完备）都不许抢；
  /// 4. 该介质下第一个 enabled + 已配置 + 声明支持的后端，**ComfyUI 优先**（主接入）。
  ///
  /// **停用的东西一律不进自动选型**（后端 [MediaBackend.enabled] 与工作流
  /// [MediaWorkflow.enabled] 同一条规矩）：用户关掉它，要的就是"别用它"。
  /// 但**显式点名**一个被停用的对象时必须明说"它被关了"并给出开回去的路径，
  /// 不能回一句"找不到" —— 后者会把人逼着去找一条根本没删的配方。
  Future<MediaResolution> resolve({
    required MediaKind kind,
    String? workflowId,
    String? backendId,
  }) async {
    final s = await _settings();
    final label = mediaKindLabel(kind);

    if (s.backends.isEmpty) {
      return const MediaResolution(
          error: '还没有配置任何媒体后端（左栏「媒体后端」图标 → 新增后端）');
    }

    // 该介质的全部配方 / 其中**启用**的那些：选型只在 usable 里做。
    final ofKind = s.workflows.where((w) => w.kind == kind).toList();
    final usable = ofKind.where((w) => w.enabled).toList();

    MediaWorkflow? wf;
    if (workflowId != null && workflowId.isNotEmpty) {
      final hit = _matchWorkflowRef(usable, workflowId, label);
      if (hit.error != null) return MediaResolution(error: hit.error);
      wf = hit.wf;
      if (wf == null) {
        // 没中 → 先看是不是"其实命中了，只是那条被停用了"。这条报错比"找不到"
        // 可执行得多：配方还在列表里，用户要的只是把它开回来。
        final off = _matchWorkflowRef(
            ofKind.where((w) => !w.enabled).toList(), workflowId, label);
        if (off.wf != null) {
          final alternatives = usable.map((w) => '「${w.name}」').join('、');
          return MediaResolution(
              error: '工作流「${off.wf!.name}」已被停用'
                  '（左栏「媒体后端」→ 工作流 → 该条右侧 ⋮ → 启用这条）'
                  '${alternatives.isEmpty ? '' : '，或改用：$alternatives'}');
        }
        // 歧义（同时像好几条停用的）照原样报歧义，别降级成"找不到"。
        if (off.error != null) return MediaResolution(error: off.error);
        final names = usable.map((w) => w.name).join('、');
        return MediaResolution(
            error: '找不到工作流「$workflowId」（$label 类可用：'
            '${names.isEmpty ? '无，去媒体后端面板新建' : names}）。'
            '注意要**原样照抄**上面引号里的完整名字，别自己截断或改写。');
      }
    } else {
      if (usable.isEmpty && ofKind.isNotEmpty) {
        return MediaResolution(
            error: '$label的 ${ofKind.length} 条工作流都被停用了'
                '（${ofKind.map((w) => '「${w.name}」').join('、')}）：'
                '左栏「媒体后端」→ 工作流 → 该条右侧 ⋮ → 启用这条');
      }
      // 自动选配方：**该介质的 default 排最前**（用户手工设的默认就是他要的那条），
      // 同档内**能提交的优先于空壳**。
      // 出厂播种的"出图/配乐/短片·默认"是**没有节点图的占位**（我们刻意不随包发
      // 模板 —— 没有一份能通用到别人机器上的图），它们同样标着 isDefault。若按
      // 列表顺序"第一条默认先赢"，用户好不容易贴好 JSON 的真配方会被空壳抢掉，
      // 表现为"配了半天还是提示没有节点图"。同档内保持原顺序（先到先得）。
      // 现在还有第二条出路：那条空壳默认可以被**停用**，停用的不进池子，真配方自然顶上。
      final defaults = usable.where((w) => w.isDefault).toList();
      final pool = defaults.isNotEmpty ? defaults : usable;

      // **专精后端优先**（用户定的架构：图+视频=ComfyUI，音乐=ACE-Step）。
      // 为什么必须显式表达这件事：配方自己不带物种，物种在它挂的后端上。用户把
      // 音乐从"ComfyUI 假后端"换成"X-Theater ACE-Step"之后，旧的 ComfyUI 音乐配方
      // 往往还留在设置里，而且**在物种上完全合法**（ComfyUI 本来就能出音乐）、还带
      // 节点图"更像能提交"、还排在前面 —— 于是它把音乐劫持回 ComfyUI（真机 logcat：
      // `backend=comfyui_default workflow=wf_fake_music`）。任何"看起来更完备"的
      // 通用引擎都不该抢走专精引擎的活：专精的曲风控制与常驻预热才是用户要的东西。
      // 注意这是**排序偏好**不是硬闸：没有专精后端时下面照旧全池兜底，绝不因此报"没配"。
      final specialists = s.backends
          .where((b) =>
              b.enabled &&
              b.supports(kind) &&
              (kind == MediaKind.music
                  ? b.kind == MediaBackendKind.acestep
                  : b.kind != MediaBackendKind.acestep))
          .toList()
        ..sort((a, b) => _kindRank(a.kind) - _kindRank(b.kind));
      final preferred = specialists.firstOrNull;

      final narrowed = preferred == null
          ? const <MediaWorkflow>[]
          : pool
              .where((w) => w.backendId == preferred.id || w.backendId == preferred.name)
              .toList();
      final ordered = narrowed.isNotEmpty ? narrowed : pool;
      wf = ordered.where(_submittable).firstOrNull ?? ordered.firstOrNull;
    }

    MediaBackend? backend;
    if (backendId != null && backendId.isNotEmpty) {
      for (final b in s.backends) {
        if (_sameRef(b.id, backendId) || _sameRef(b.name, backendId)) {
          backend = b;
          break;
        }
      }
      if (backend == null) {
        final names = s.backends.map((b) => b.name).join('、');
        return MediaResolution(
            error: '找不到后端「$backendId」（现有：'
                '${names.isEmpty ? '无' : names}；左栏「媒体后端」面板核对名称）');
      }
      if (!backend.enabled) {
        return MediaResolution(
            error: '后端「${backend.name}」已被停用'
                '（左栏「媒体后端」→ 该后端右侧 ⋮ → 启用这台）');
      }
      if (!backend.supports(kind)) {
        return MediaResolution(
            error: '后端「${backend.name}」没有声明支持$label'
                '（面板 → 该后端 → 能力，勾上 $label）');
      }
    } else {
      final candidates = <MediaBackend>[];
      if (wf != null) {
        // 配方点名了后端 → 它坏了**就报错**，不许悄悄换一台。这里曾经直接
        // `if (b.id == wf.backendId && b.enabled && b.supports(kind))`，结果是：
        // 用户把 ComfyUI 关掉，默认配方便无声切到 Unsloth，出的东西风格完全不同
        // 却一条错都不报——比失败更难排查（2026-11-30 单测抓出）。
        MediaBackend? pinned;
        for (final b in s.backends) {
          if (b.id == wf.backendId) pinned = b;
        }
        if (pinned != null) {
          if (!pinned.enabled) {
            return MediaResolution(
                error: '工作流「${wf.name}」绑定的后端「${pinned.name}」已被停用'
                    '（媒体后端面板 → 该后端右侧 ⋮ → 启用这台，或把该工作流的'
                    '「使用后端」改成别台）');
          }
          if (!pinned.supports(kind)) {
            return MediaResolution(
                error: '工作流「${wf.name}」绑定的后端「${pinned.name}」没有声明支持'
                    '$label（媒体后端面板 → 该后端 → 能力，勾上 $label，'
                    '或把该工作流改绑到支持$label的后端）');
          }
          candidates.add(pinned);
        }
      }
      if (candidates.isEmpty) {
        for (final b in s.backends) {
          if (b.enabled && b.supports(kind)) candidates.add(b);
        }
        // **主接入优先**：ComfyUI 排在 Unsloth/generic 前。
        candidates.sort((a, b) => _kindRank(a.kind) - _kindRank(b.kind));
      }
      if (candidates.isEmpty) {
        // "支持该介质的后端全被停用" 与 "根本没勾能力" 是两件事，得分开报：
        // 前者只需把开关打开，后者得去勾能力或新建后端。混成一句"没有后端支持"
        // 会让人去翻能力勾选，而真正的原因是他昨天把那台 ComfyUI 关了。
        final off = s.backends
            .where((b) => !b.enabled && b.supports(kind))
            .map((b) => '「${b.name}」')
            .join('、');
        if (off.isNotEmpty) {
          return MediaResolution(
              error: '支持$label的后端都被停用了（$off）：左栏「媒体后端」→'
                  ' 该后端右侧 ⋮ → 启用这台');
        }
        final declared = s.backends
            .where((b) => b.enabled)
            .map((b) => '${b.name}(${b.supports(kind) ? '支持' : '不支持'})')
            .join('、');
        return MediaResolution(
            error: '没有后端支持$label（现有：$declared）。'
                '在媒体后端面板给某台后端勾上$label 能力，或新增一个'
                '${mediaKindLabel(kind)}类后端');
      }
      backend = candidates.first;
    }

    if (backend.effectiveBaseUrl.isEmpty) {
      return MediaResolution(
          error: '后端「${backend.name}」还没填服务地址'
              '（左栏「媒体后端」→ 该后端 → 地址，ComfyUI 默认端口 $kComfyuiDefaultPortLabel）');
    }
    if (wf == null) {
      return MediaResolution(
          backend: backend,
          error: '还没有$label工作流（左栏「媒体后端」→ 工作流 → 新增 $label）');
    }
    return MediaResolution(backend: backend, workflow: wf);
  }

  /// 引用比对：模型/面板既可能给 **id** 也可能给**名字**（description 里列的是
  /// 名字，用户口头说的也是名字）。只认 id 会让"用 5060Ti 那台出图"这种话
  /// 永远报"找不到后端"——那不是智能体，那是逼用户去背 UUID。
  static bool _sameRef(String? a, String? b) {
    if (a == null || b == null) return false;
    final x = a.trim(), y = b.trim();
    if (x.isEmpty || y.isEmpty) return false;
    return x == y || x.toLowerCase() == y.toLowerCase();
  }

  /// 在 [pool]（**调用方已按介质与启用状态筛过**）里按 id 或名字找一条工作流。
  ///
  /// 返回 `(wf, error)`：命中唯一 ⇒ wf 非空；命中多条歧义 ⇒ error 非空；
  /// 一条没中 ⇒ 两者都空，由调用方决定是报"找不到"还是报"那条被停用了"。
  /// 从 resolve 里抽出来只为一件事：显式指定的引用要在**启用的**与**停用的**两个
  /// 池子里各跑一遍同一套规则，否则"被停用"会被误报成"找不到"。
  static ({MediaWorkflow? wf, String? error}) _matchWorkflowRef(
      List<MediaWorkflow> pool, String ref, String label) {
    for (final w in pool) {
      if (_sameRef(w.id, ref) || _sameRef(w.name, ref)) {
        return (wf: w, error: null); // 先命中先赢：同介质重名本就是配置问题，不猜
      }
    }
    final norm = _refNorm(ref);
    if (norm.length < _minFuzzyRef) return (wf: null, error: null);
    final hits = <MediaWorkflow>[];
    for (final w in pool) {
      final wn = _refNorm(w.name), wi = _refNorm(w.id);
      // 等值（排版差异）永远算；此外接受**前缀式截断**（丢掉整段括号补充语属于
      // 内容差异，归一化救不了，只有前缀能救）。代价是可能撞上多条，所以下面
      // hits.length>1 一律报歧义，且太短的输入直接不给进这一轮。
      if (wn == norm || wi == norm ||
          wn.startsWith(norm) || wi.startsWith(norm)) {
        hits.add(w);
      }
    }
    if (hits.length == 1) return (wf: hits.single, error: null);
    if (hits.length > 1) {
      return (
        wf: null,
        error: '工作流「$ref」在 $label 类里同时像 '
            '${hits.map((w) => '「${w.name}」').join('、')}，不敢替我挑。'
            '请从这些**完整名字**里原样抄一个回来重试：'
            '${hits.map((w) => w.name).join('、')}'
      );
    }
    return (wf: null, error: null);
  }

  /// 前缀宽容的最小长度：短于这个数（如模型只回传「MiniMax」）就当没写，
  /// 直接走"找不到/列名字"那条报错 —— 短前缀撞车的代价远大于帮到一次忙。
  static const int _minFuzzyRef = 4;

  /// 工作流引用的**排版归一化**（见 resolve 里的两轮匹配）：
  /// 抹掉空白与各种括号/分隔符，只留内容字符，并统一小写。
  /// 只放宽排版，不放宽内容 —— 调用方必须自己处理"命中多个"的歧义。
  static String _refNorm(String s) {
    const drop = [' ', '\t', '\n', '\r', '　', '(', ')', '（', '）', '[', ']',
      '【', '】', '［', '］', '，', ',', '、', '·', '.', '。', '-', '_', '/', ':', '：'];
    var out = s.toLowerCase();
    for (final c in drop) {
      out = out.replaceAll(c, '');
    }
    return out;
  }

/// 配方是否"真能提交"：ComfyUI 要节点图，Unsloth/generic 至少得有请求体预设。
/// 用来在自动选配方时把**空壳占位**排到后面（见 resolve 里的注释）。
bool _submittable(MediaWorkflow w) {
  final graph = w.workflowJson;
  if (graph != null && graph.isNotEmpty) return true;
  return w.presets.isNotEmpty;
}

  static int _kindRank(MediaBackendKind k) => switch (k) {
        MediaBackendKind.comfyui => 0, // 主接入
        MediaBackendKind.unsloth => 1, // 辅
        MediaBackendKind.acestep => 1,
        MediaBackendKind.generic => 2,
      };

  /// 该介质的任务超时（工具层据此声明 `ToolDefinition.timeout`，与服务端预算同源，
  /// 避免"工具 6 分钟掐了、服务端其实还在排队"的错位）。
  Future<Duration> jobTimeoutFor(MediaKind kind, {String? backendId}) async {
    final r = await resolve(kind: kind, backendId: backendId);
    final b = r.backend;
    if (b != null) return b.jobTimeoutFor(kind);
    return const MediaBackend(
            id: '', name: '', kind: MediaBackendKind.comfyui, baseUrl: '')
        .jobTimeoutFor(kind);
  }

  /// 按介质取消在飞任务（真取消：掐 HTTP + 尽力通知后端 /interrupt）。
  /// 返回是否确实有任务被取消，供上层决定是否显示"已取消"。
  bool cancelActiveForKind(MediaKind kind) {
    var hit = false;
    if (comfyui.hasActive) {
      comfyui.cancelActive();
      hit = true;
    }
    if (unsloth.hasActive) {
      unsloth.cancelActive();
      hit = true;
    }
    if (acestep.hasActive) {
      acestep.cancelActive();
      hit = true;
    }
    if (hit) activeKind = null;
    return hit;
  }

  void cancelAll() {
    comfyui.cancelActive();
    unsloth.cancelActive();
    acestep.cancelActive();
    activeKind = null;
  }

  /// 统一执行入口：置忙 → 按后端物种分发 → 复位。
  ///
  /// 超时由服务端/服务层各自把关（提交类 15s、整任务 `backend.jobTimeoutFor`），
  /// 这里**不再叠一层 timeout** —— 双层超时会互相掐，出现"工具超时了但任务还在排"。
  Future<MediaGenResult> run(
    MediaBackend backend,
    MediaWorkflow workflow,
    MediaKind kind,
    MediaGenArgs args,
  ) async {
    activeKind = kind;
    try {
      return switch (backend.kind) {
        MediaBackendKind.comfyui => await comfyui.generate(
            backend: backend, workflow: workflow, kind: kind, args: args),
        MediaBackendKind.unsloth || MediaBackendKind.generic =>
          await unsloth.generate(
              backend: backend, workflow: workflow, kind: kind, args: args),
        MediaBackendKind.acestep => await acestep.generate(
            backend: backend, workflow: workflow, kind: kind, args: args),
      };
    } finally {
      if (activeKind == kind) activeKind = null;
    }
  }

}

const String kComfyuiDefaultPortLabel = '8188';

/// 口令直出的解析结果（`/图 一只柴犬`、`/乐 30秒 lo-fi`、`/视 图生视频…`）。
///
/// 判据保守：**必须以 `/图`、`/乐`、`/视`（或英文 `/image`/`/music`/`/video`）
/// 开头且后跟空白或紧跟非空白内容**，句中出现这些字不算 —— 否则「/图片 是我
/// 上传的」这类输入会被误劫持（历史上斜杠命令误伤是回归测试的重点）。
class MediaSlashCommand {
  final MediaKind kind;
  final String prompt;

  /// 尾部附加参数串（`--seed 123 --size 1024x1024`），由工具层再解析。
  final String flags;

  const MediaSlashCommand(
      {required this.kind, required this.prompt, this.flags = ''});
}

const Map<String, MediaKind> _kSlashTokens = {
  '/图': MediaKind.image,
  '/图片': MediaKind.image,
  '/image': MediaKind.image,
  '/乐': MediaKind.music,
  '/音乐': MediaKind.music,
  '/music': MediaKind.music,
  '/视': MediaKind.video,
  '/视频': MediaKind.video,
  '/video': MediaKind.video,
};

MediaSlashCommand? parseMediaSlash(String? input) {
  if (input == null) return null;
  final s = input.trimLeft();
  if (s.isEmpty || !s.startsWith('/')) return null;
  // **长 token 先试**：Map 的插入序是 /图 → /图片，不排序的话 `/图片 一只柴犬`
  // 会先命中 `/图`，把「片」留在 prompt 开头（"片一只柴犬"）——用户第一眼就觉得
  // 提示词被吃了字。按长度降序遍历，让最长的那个先赢。
  final tokens = _kSlashTokens.entries.toList()
    ..sort((a, b) => b.key.length.compareTo(a.key.length));
  for (final e in tokens) {
    final token = e.key;
    if (!s.toLowerCase().startsWith(token)) continue;
    var rest = s.substring(token.length);
    // token 后必须遇空白或结束；若紧跟 ASCII 字母（如 `/imagegen`）说明不是本命令。
    if (rest.isNotEmpty) {
      final c = rest[0];
      if (RegExp(r'^[A-Za-z0-9_-]$').hasMatch(c)) continue;
      rest = rest.trim();
    }
    if (rest.isEmpty) return null; // 光杆 `/图` 不劫持，交给模型正常回答
    var prompt = rest;
    var flags = '';
    final m = RegExp(r'^(.*?)(\s+--\S.*)$').firstMatch(rest);
    if (m != null) {
      prompt = m.group(1)!.trim();
      flags = m.group(2)!.trim();
    }
    if (prompt.isEmpty) return null;
    return MediaSlashCommand(kind: e.value, prompt: prompt, flags: flags);
  }
  return null;
}
