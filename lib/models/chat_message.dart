import 'dart:convert';

enum MessageRole { user, assistant }

/// 消息类型（2026-10-25 对话区重构 P0）：过程痕迹从 content 字符串前缀
/// （🔧/💭/🔔…）升级为一等类型。**新消息一律写类型**；content 里的前缀串
/// 仅作旧版本渲染兼容保留。历史脏数据无 kind 列时由 [_inferLegacyKind]
/// 按前缀推断，推断不出 = text。
/// - stepText（UI 重构 A2/A3）：智能体回合**中间步**的可见文本快照
///  （每步推进时定格成独立行，不再被下一步流式覆写）。仅 UI 回看：
///  非 text 类型天然被模型上下文过滤排除（ChatNotifier 侧），不进模型
///  ——模型侧的中间步文本本就由 SessionLog 事件投影，SQLite 再入会重复。
enum MessageKind { text, toolActivity, thinking, notice, error, question, stepText }

MessageKind? _messageKindFromName(Object? name) {
  for (final k in MessageKind.values) {
    if (k.name == name) return k;
  }
  return null;
}

/// 旧前缀 → 类型推断（仅用于存量 DB 行；新代码不要再依赖前缀）。
/// 刻意**只映射旧过滤逻辑覆盖的前缀**（🔧/💭）：☑/📋/⚠️/🔔 等历史上按
/// 普通消息参与上下文/渲染，推断成特殊类型会静默改变行为——它们保持
/// text，由后续阶段逐步显式化。
MessageKind inferLegacyKind(String content) {
  if (content.startsWith('🔧TRACE')) return MessageKind.notice;
  if (content.startsWith('🔧')) return MessageKind.toolActivity;
  if (content.startsWith('💭')) return MessageKind.thinking;
  return MessageKind.text;
}

/// 工具活动单次调用的结构化数据（替代从 `🔧 name ✓summary` 字符串反解析）。
class ToolActivityData {
  /// 活动阶段：executing = 执行中（占位行）；done / failed = 终态。
  final String phase; // executing | done | failed
  final String name;

  /// 单行结果/参数摘要（UI 折叠行展示）。
  final String summary;

  /// 工具调用参数 JSON 原文（展开体 IN 段展示；null = 未捕获/旧数据）。
  final String? argsJson;

  /// 工具结果原文（展开体 OUT 段展示；截断策略由 UI 决定）。
  final String? resultText;
  final bool isError;

  /// 执行耗时（终态才有；null = 未知/旧数据）。
  final int? durationMs;

  const ToolActivityData({
    required this.phase,
    required this.name,
    this.summary = '',
    this.argsJson,
    this.resultText,
    this.isError = false,
    this.durationMs,
  });

  Map<String, dynamic> toMap() => {
        'phase': phase,
        'name': name,
        'summary': summary,
        'argsJson': argsJson,
        'resultText': resultText,
        'isError': isError,
        'durationMs': durationMs,
      };

  factory ToolActivityData.fromMap(Map<String, dynamic> map) =>
      ToolActivityData(
        phase: map['phase'] as String? ?? 'done',
        name: map['name'] as String? ?? '',
        summary: map['summary'] as String? ?? '',
        argsJson: map['argsJson'] as String?,
        resultText: map['resultText'] as String?,
        isError: map['isError'] as bool? ?? false,
        durationMs: (map['durationMs'] as num?)?.toInt(),
      );

  ToolActivityData copyWith({
    String? phase,
    String? summary,
    String? resultText,
    bool? isError,
    int? durationMs,
  }) =>
      ToolActivityData(
        phase: phase ?? this.phase,
        name: name,
        argsJson: argsJson ?? this.argsJson,
        summary: summary ?? this.summary,
        resultText: resultText ?? this.resultText,
        isError: isError ?? this.isError,
        durationMs: durationMs ?? this.durationMs,
      );
}

/// 解析消息 role：未知值（历史脏数据、将来新增的 role 如 system）回落为
/// user。此前多处用 `.first` 直接反序列化——一条脏消息就能让整个会话
/// 列表/消息读取抛 StateError 崩溃。
MessageRole messageRoleFromName(Object? name) {
  if (name == MessageRole.assistant.name) return MessageRole.assistant;
  return MessageRole.user;
}

/// 单次回复的性能统计（仅 assistant 消息有）。
class InferenceStats {
  final int firstTokenMs; // 首 token 延迟（发送到首个 token 的时间）
  final int totalMs;      // 总耗时
  final double tokPerSec; // 生成速率（token/秒）＝ 气泡上的 Decode 口径
  /// Prefill 吞吐（tok/s）＝ 本轮真正灌进 KV 的 prompt token / prefill 耗时。
  ///
  /// 为什么气泡上的「首Tok」换成它（2026-12-27 用户需求）：首 token 延迟把
  /// 「模型加载 + 排队 + prefill」混成一个数——端侧从 200ms 到 40s 都可能，
  /// 看的人只能判断"慢不慢"，判断不了"慢在哪一段"。prefill tok/s 与
  /// Decode tok/s 并排才读得出是**权重带宽不够**（decode 低）还是
  /// **算力/n_ubatch 不够**（prefill 低）。0 = 无原生 stats（API 路线、
  /// 旧数据、智能体多步回合无单步口径）→ 界面按约定省略，不编数字。
  final double prefillTokPerSec;
  final int visionMs;     // 视觉编码耗时（仅视觉回复 >0）
  final int audioMs;      // 听音时间（音频编码耗时，仅语音回复 >0）
  /// 本步实际走的推理路线（'local' = 端侧原生引擎，'api' = OpenAI 兼容后端）。
  ///
  /// 为什么要有这一项：统计条过去把两条路线的耗时**加在同一个「LLM」数**里
  /// （而 API 智能体路线压根不写 stats，于是那行永远只反映端侧）。真机上
  /// 就出现过"已经切到 5060Ti 自建 API、几秒出字，状态栏还挂着
  /// `LLM 24m51s · 首 token 平均 2m12s`"—— 那是**切云之前**本地小模型的累计，
  /// 看着像"还在跑本地"，害得人回头去查根本没发生的性能问题。
  /// null = 旧数据/未知路线（只计入合计，不进分路线展示）。
  final String? route;

  const InferenceStats({
    required this.firstTokenMs,
    required this.totalMs,
    required this.tokPerSec,
    this.prefillTokPerSec = 0,
    this.visionMs = 0,
    this.audioMs = 0,
    this.route,
  });

  Map<String, dynamic> toMap() => {
        'firstTokenMs': firstTokenMs,
        'totalMs': totalMs,
        'tokPerSec': tokPerSec,
        'prefillTokPerSec': prefillTokPerSec,
        'visionMs': visionMs,
        'audioMs': audioMs,
        if (route != null) 'route': route,
      };

  factory InferenceStats.fromMap(Map<String, dynamic> map) => InferenceStats(
        firstTokenMs: (map['firstTokenMs'] as num?)?.toInt() ?? 0,
        totalMs: (map['totalMs'] as num?)?.toInt() ?? 0,
        tokPerSec: (map['tokPerSec'] as num?)?.toDouble() ?? 0,
        prefillTokPerSec: (map['prefillTokPerSec'] as num?)?.toDouble() ?? 0,
        visionMs: (map['visionMs'] as num?)?.toInt() ?? 0,
        audioMs: (map['audioMs'] as num?)?.toInt() ?? 0,
        route: map['route'] as String?,
      );
}

class ChatMessage {
  final String id;
  final String conversationId;
  final MessageRole role;
  final String content;
  final String? imagePath;

  /// 多图（WP 多图上传，≤10；[imagePath] 恒等于首张，兼容旧链路）。
  /// **用户视图**：UI（输入区预览/气泡/大图）永远展示这里的原图。
  final List<String>? imagePaths;

  /// **模型视图**（长图切块/缩放后的路径序列；null = 与 [imagePaths] 相同）。
  /// 切块是后端为视觉模型准备的输入细节，用户不应看到碎片——只有发给
  /// 模型（本地 JNI / API buildMessages / 智能体 kick）时才消费本字段。
  final List<String>? visionPaths;

  /// 智能体附件文件名列表（≤5；本体在 documents/uploads/<convId>/）。
  final List<String>? attachments;
  final String? audioPath;
  final DateTime timestamp;
  final bool isStreaming;
  final InferenceStats? inferenceStats;

  /// 消息类型（过程痕迹一等化，见 [MessageKind]）。
  final MessageKind kind;

  /// 工具活动结构化数据（kind == toolActivity 时可空 = 旧数据，UI 走
  /// content 前缀兼容渲染）。
  final ToolActivityData? toolData;

  /// 媒体卡介质（`image` / `music` / `video`；null = 非媒体卡）。
  ///
  /// 与 id 前缀（`imggen_ / musgen_ / vidgen_`）**同源**：前缀是路由用的快判据，
  /// 本字段是渲染用的真值。两者都由写入方（chat_provider）从
  /// [MediaKind] 一并生成，读侧不许各自猜。
  final String? mediaKind;

  /// 媒体卡溯源（seed/size/duration/fps/model/backend/workflow/applied…）。
  ///
  /// **刻意不烤进 content**：content 只留一行给人看的溯源串，结构化字段给
  /// 卡片渲染与"参数没生效"排查用；重进会话仍然可见。
  final Map<String, dynamic>? mediaMeta;

  /// notice / error 的机器码（turnTrace / compacted / retry / …）。
  final String? noticeCode;

  ChatMessage({
    required this.id,
    required this.conversationId,
    required this.role,
    required this.content,
    this.imagePath,
    List<String>? imagePaths,
    List<String>? visionPaths,
    this.attachments,
    this.audioPath,
    DateTime? timestamp,
    this.isStreaming = false,
    this.inferenceStats,
    MessageKind? kind,
    this.toolData,
    this.noticeCode,
    this.mediaKind,
    this.mediaMeta,
  })  : kind = kind ??
            (toolData != null
                ? MessageKind.toolActivity
                : MessageKind.text),
        imagePaths = (imagePaths != null && imagePaths.isNotEmpty)
            ? imagePaths
            : (imagePath != null ? [imagePath] : null),
        visionPaths = (visionPaths != null && visionPaths.isNotEmpty)
            ? visionPaths
            : null,
        timestamp = timestamp ?? DateTime.now();

  /// 展示用类型规则：kind 列缺失的旧 DB 行在**读取层**（fromMap / storage
  /// 映射）按前缀推断后填充，运行期一律直接用 [kind]，不再做前缀兜底。
  static MessageKind resolveKind({
    required MessageKind? stored,
    required ToolActivityData? toolData,
    required String content,
  }) =>
      stored ??
      (toolData != null ? MessageKind.toolActivity : inferLegacyKind(content));

  /// 模型侧取图入口：有切块序列用切块，否则用原图。UI 展示禁用本 getter。
  List<String>? get modelImagePaths =>
      (visionPaths != null && visionPaths!.isNotEmpty) ? visionPaths : imagePaths;

  Map<String, dynamic> toMap() {
    return {
      'id': id,
      'conversationId': conversationId,
      'role': role.name,
      'content': content,
      'imagePath': imagePath,
      'imagePaths': imagePaths == null
          ? null
          : jsonEncode(imagePaths),
      'visionPaths': visionPaths == null
          ? null
          : jsonEncode(visionPaths),
      'attachments':
          attachments == null ? null : jsonEncode(attachments),
      'audioPath': audioPath,
      'timestamp': timestamp.millisecondsSinceEpoch,
      'isStreaming': isStreaming ? 1 : 0,
      'inferenceStats': inferenceStats?.toMap(),
      'kind': kind.name,
      'toolData': toolData == null ? null : jsonEncode(toolData!.toMap()),
      // 媒体卡：介质 + 结构化溯源（mediaMeta 单独一列 json，不塞 content）。
      'mediaKind': mediaKind,
      'mediaMeta': mediaMeta == null ? null : jsonEncode(mediaMeta),
      'noticeCode': noticeCode,
    };
  }

  factory ChatMessage.fromMap(Map<String, dynamic> map) {
    final stats = map['inferenceStats'];
    Map<String, dynamic>? _decodeMap(Object? raw) {
      if (raw == null) return null;
      if (raw is Map<String, dynamic>) return raw;
      if (raw is Map) return Map<String, dynamic>.from(raw);
      if (raw is! String || raw.isEmpty) return null;
      try {
        final d = jsonDecode(raw);
        return d is Map<String, dynamic>
            ? d
            : (d is Map ? Map<String, dynamic>.from(d) : null);
      } catch (_) {
        return null;
      }
    }

    List<String>? _decodeList(Object? raw) {
      if (raw is! String || raw.isEmpty) return null;
      try {
        final decoded = jsonDecode(raw);
        if (decoded is List && decoded.isNotEmpty) {
          return decoded.map((e) => '$e').toList();
        }
      } catch (_) {}
      return null;
    }

    return ChatMessage(
      id: map['id'] as String,
      conversationId: map['conversationId'] as String,
      role: messageRoleFromName(map['role']),
      content: map['content'] as String,
      imagePath: map['imagePath'] as String?,
      imagePaths: _decodeList(map['imagePaths']),
      visionPaths: _decodeList(map['visionPaths']),
      attachments: _decodeList(map['attachments']),
      audioPath: map['audioPath'] as String?,
      timestamp: DateTime.fromMillisecondsSinceEpoch(map['timestamp'] as int),
      isStreaming: (map['isStreaming'] as int?) == 1,
      mediaKind: map['mediaKind'] as String?,
      mediaMeta: _decodeMap(map['mediaMeta']),
      inferenceStats: stats is Map<String, dynamic> ? InferenceStats.fromMap(stats) : null,
      kind: resolveKind(
        stored: _messageKindFromName(map['kind']),
        toolData: _decodeToolData(map['toolData']),
        content: map['content'] as String? ?? '',
      ),
      toolData: _decodeToolData(map['toolData']),
      noticeCode: map['noticeCode'] as String?,
    );
  }

  static ToolActivityData? _decodeToolData(Object? raw) {
    if (raw is! String || raw.isEmpty) return null;
    try {
      final decoded = jsonDecode(raw);
      if (decoded is Map<String, dynamic>) return ToolActivityData.fromMap(decoded);
    } catch (_) {}
    return null;
  }

  ChatMessage copyWith({
    String? content,
    bool? isStreaming,
    InferenceStats? inferenceStats,
    List<String>? attachments,
    MessageKind? kind,
    ToolActivityData? toolData,
    String? noticeCode,
    String? mediaKind,
    Map<String, dynamic>? mediaMeta,
  }) {
    return ChatMessage(
      id: id,
      conversationId: conversationId,
      role: role,
      content: content ?? this.content,
      imagePath: imagePath,
      imagePaths: imagePaths,
      visionPaths: visionPaths,
      attachments: attachments ?? this.attachments,
      audioPath: audioPath,
      timestamp: timestamp,
      isStreaming: isStreaming ?? this.isStreaming,
      inferenceStats: inferenceStats ?? this.inferenceStats,
      kind: kind ?? this.kind,
      toolData: toolData ?? this.toolData,
      noticeCode: noticeCode ?? this.noticeCode,
      mediaKind: mediaKind ?? this.mediaKind,
      mediaMeta: mediaMeta ?? this.mediaMeta,
    );
  }
}
