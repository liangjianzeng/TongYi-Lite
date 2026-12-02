// 媒体消息（🎨 图 / 🎵 乐 / 🎬 视频）不变量的锚。
//
// 前身是 image_gen_invariant_test（能力移植自汪柴，只管 imggen_ 一种）。媒体化之后
// 三种介质共用同一条通道，所以这里把不变量从"生图"提升到"媒体族"：
// ① **不回灌模型**——SQLite → 会话日志导入与模型消息投影全程，图片键与 mediaMeta
//    只属于 user 事件；assistant 的媒体产物只是 UI 展示。mediaMeta 是这次新加的键，
//    漏了角色闸的后果是：把后端的内部溯源（节点 id、prompt_id、绝对路径）当对话
//    内容喂给 API 模型，白烧 token 还诱导模型模仿那段格式。
// ② **不占回答槽位**——回合分组把三种前缀的行都收进 TurnUnit.mediaCards，
//    回答位留给真回答（todo 卡 B4 同纪律）。
// ③ **前缀判据只有一个真源**——判据来自 kMediaIdPrefix，加第四种介质不必改渲染层。
import 'package:flutter_test/flutter_test.dart';

import 'package:tongyi_lite/agent/builtin_tools/builtin_tools.dart';
import 'package:tongyi_lite/agent/session/event.dart';
import 'package:tongyi_lite/agent/session/log.dart';
import 'package:tongyi_lite/agent/session/store.dart';
import 'package:tongyi_lite/models/chat_message.dart';
import 'package:tongyi_lite/models/media_backend.dart';
import 'package:tongyi_lite/services/image_gen_service.dart';
import 'package:tongyi_lite/widgets/agent_workflow.dart';

ChatMessage _imggenMessage({String id = 'imggen_conv1_1700000000000_7'}) =>
    ChatMessage(
      id: id,
      conversationId: 'conv1',
      role: MessageRole.assistant,
      content:
          '🎨 生图（qwen-image-2.1-turbo-Q5_K_M · 1024x1024 · seed 7）：赛博朋克柴犬',
      imagePath: '/data/gen/img-1_7_1.png',
      imagePaths: const [
        '/data/gen/img-1_7_1.png',
        '/data/gen/img-1_7_2.png',
      ],
      mediaKind: 'image',
      mediaMeta: const {
        'paths': ['/data/gen/img-1_7_1.png', '/data/gen/img-1_7_2.png'],
        'seed': 7,
        'backendId': 'comfyui_default',
      },
    );

/// 音乐/视频卡行：产物走 mediaMeta['paths']，**不挤占 imagePaths**
/// （imagePaths 是"用户视图"语义，混用会让媒体产物出现在用户上传图列表里）。
ChatMessage _mediaMessage(String prefix, String kind,
    {String id = '', bool isStreaming = false}) {
  final realId = id.isNotEmpty ? id : '$prefix${kind}_placeholder';
  return ChatMessage(
    id: realId,
    conversationId: 'conv1',
    role: MessageRole.assistant,
    content: isStreaming
        ? '$_emoji(kind) ${kind}生成中…'
        : '$_emoji(kind) 已生成（seed 3 · backendId comfyui_default）',
    isStreaming: isStreaming,
    mediaKind: kind,
    mediaMeta: isStreaming
        ? null
        : {
            'paths': <String>['/data/media/out.$kind'],
            'seed': 3,
            'backendId': 'comfyui_default',
          },
  );
}

String _emoji(String kind) => kind == 'music' ? '🎵' : '🎬';

void main() {
  group('不变量①：媒体消息不回灌模型输入', () {
    test('SQLite 导入：assistant 媒体事件不带 imagePath/imagePaths/mediaMeta', () {
      final store = JsonlSessionStore(baseDirOverride: '/tmp/tongyilite-test');
      final log = SessionLog.fromEvents([]);
      store.importMessagesInto(log, [
        ChatMessage(
          id: 'u1',
          conversationId: 'conv1',
          role: MessageRole.user,
          content: '给我配图',
          imagePath: '/data/in/a.png',
          imagePaths: const ['/data/in/a.png', '/data/in/b.png'],
        ),
        _imggenMessage(),
        _mediaMessage('musgen_', 'music', id: 'musgen_conv1_2'),
        _mediaMessage('vidgen_', 'video', id: 'vidgen_conv1_3'),
      ]);

      for (final e in log.rawEvents) {
        if (e.type == kEventAssistantMessage) {
          expect(e.data.containsKey('imagePath'), isFalse,
              reason: 'assistant 事件绝不带图片键（写入侧角色闸）');
          expect(e.data.containsKey('imagePaths'), isFalse);
          // 新键也要闸住：mediaMeta 里是后端内部溯源，喂给模型只有坏处。
          expect(e.data.containsKey('mediaMeta'), isFalse,
              reason: 'mediaMeta 是 UI 溯源，不是对话内容');
          expect(e.data.containsKey('audioPath'), isFalse,
              reason: '媒体产物不许冒充 TTS 语音路径进模型输入');
        }
        if (e.type == kEventUserMessage) {
          // 用户带图消息照常入事件（视觉输入不受影响）。
          expect(e.data['imagePaths'],
              ['/data/in/a.png', '/data/in/b.png']);
        }
      }
    });

    test('模型投影：deriveModelMessages 里 assistant 无媒体键、user 有', () {
      final store = JsonlSessionStore(baseDirOverride: '/tmp/tongyilite-test');
      final log = SessionLog.fromEvents([]);
      store.importMessagesInto(log, [
        ChatMessage(
          id: 'u1',
          conversationId: 'conv1',
          role: MessageRole.user,
          content: '画一张',
          imagePath: '/data/in/a.png',
        ),
        _imggenMessage(),
        _mediaMessage('musgen_', 'music', id: 'musgen_conv1_2'),
        ChatMessage(
          id: 'a1',
          conversationId: 'conv1',
          role: MessageRole.assistant,
          content: '画好了',
        ),
      ]);

      final model = log.deriveModelMessages();
      final users = model.where((m) => m['role'] == 'user');
      final assistants = model.where((m) => m['role'] == 'assistant');
      expect(users, isNotEmpty);
      expect(users.first['imagePath'], '/data/in/a.png');
      expect(assistants, isNotEmpty);
      for (final m in assistants) {
        expect(m.containsKey('imagePath'), isFalse);
        expect(m.containsKey('imagePaths'), isFalse);
        expect(m.containsKey('mediaMeta'), isFalse);
      }
    });
  });

  group('不变量②：回合分组把媒体行收进 mediaCards，不占回答位', () {
    test('user → 工具卡 → 生图卡 → 回答：各归其位', () {
      final units = groupMessages([
        ChatMessage(
          id: 'u1',
          conversationId: 'conv1',
          role: MessageRole.user,
          content: '画只柴犬',
        ),
        ChatMessage(
          id: 't1',
          conversationId: 'conv1',
          role: MessageRole.assistant,
          content: '🔧 generate_image ✓ 已生成',
          toolData: const ToolActivityData(
              phase: 'done', name: 'generate_image', summary: '已生成'),
        ),
        _imggenMessage(id: 'imggen_conv1_1'),
        ChatMessage(
          id: 'a1',
          conversationId: 'conv1',
          role: MessageRole.assistant,
          content: '柴犬画好了，还配了两张图',
        ),
      ]);
      expect(units, hasLength(2));
      expect(units.first, isA<UserUnit>());
      final turn = units.last as TurnUnit;
      expect(turn.tools, hasLength(1));
      expect(turn.mediaCards, hasLength(1));
      expect(turn.mediaCards.single.id, startsWith('imggen_'));
      expect(turn.mediaCards.single.imagePaths, hasLength(2));
      // 回答位是真回答，不是被时间戳更晚/更早的媒体行挤掉（B4 教训）。
      expect(turn.answer?.id, 'a1');
    });

    test('三种介质同回合齐发：三条都进 mediaCards，回答位仍是真回答', () {
      final units = groupMessages([
        ChatMessage(
          id: 'u1',
          conversationId: 'conv1',
          role: MessageRole.user,
          content: '图乐视各来一个',
        ),
        _imggenMessage(id: 'imggen_conv1_1'),
        _mediaMessage('musgen_', 'music', id: 'musgen_conv1_2'),
        _mediaMessage('vidgen_', 'video', id: 'vidgen_conv1_3'),
        ChatMessage(
          id: 'a1',
          conversationId: 'conv1',
          role: MessageRole.assistant,
          content: '三样都好了',
        ),
      ]);
      final turn = units.last as TurnUnit;
      expect(turn.mediaCards, hasLength(3));
      expect(turn.mediaCards.map((m) => m.id).toList(),
          containsAll(<String>['imggen_conv1_1', 'musgen_conv1_2', 'vidgen_conv1_3']));
      expect(turn.answer?.id, 'a1');
    });

    test('回合只有媒体行没有回答：answer 保持空，媒体行仍渲染不蒸发', () {
      final units = groupMessages([
        ChatMessage(
          id: 'u1',
          conversationId: 'conv1',
          role: MessageRole.user,
          content: '画只柴犬',
        ),
        _imggenMessage(id: 'imggen_conv1_1_1'),
        _mediaMessage('musgen_', 'music', id: 'musgen_conv1_2_2'),
      ]);
      final turn = units.last as TurnUnit;
      expect(turn.answer, isNull);
      expect(turn.mediaCards, hasLength(2));
    });

    test('`/图` 占位行（isStreaming、无图）也进 mediaCards，不占回答位', () {
      // chat_provider 生成期落的占位卡：id 同前缀 → 必须走卡片通道（渲染成进度态），
      // 绝不能被当回答挤占 answer。
      final units = groupMessages([
        ChatMessage(
          id: 'u1',
          conversationId: 'conv1',
          role: MessageRole.user,
          content: '/图 画只柴犬',
        ),
        ChatMessage(
          id: 'imggen_conv1_9',
          conversationId: 'conv1',
          role: MessageRole.assistant,
          content: '🎨 生成图片中… 画只柴犬',
          isStreaming: true,
        ),
      ]);
      final turn = units.last as TurnUnit;
      expect(turn.answer, isNull);
      expect(turn.mediaCards, hasLength(1));
      expect(turn.mediaCards.single.isStreaming, isTrue);
      expect(turn.mediaCards.single.imagePaths, isNull);
    });

    test('`/乐` `/视` 占位行同理（三种介质的进度态共用一条卡片通道）', () {
      final units = groupMessages([
        ChatMessage(
          id: 'u1',
          conversationId: 'conv1',
          role: MessageRole.user,
          content: '/视 推镜',
        ),
        _mediaMessage('musgen_', 'music', isStreaming: true),
        _mediaMessage('vidgen_', 'video', isStreaming: true),
      ]);
      final turn = units.last as TurnUnit;
      expect(turn.answer, isNull);
      expect(turn.mediaCards, hasLength(2));
      expect(turn.mediaCards.every((m) => m.isStreaming), isTrue);
    });

    test('旧行兼容：mediaKind 缺省时靠 id 前缀判介质（历史库不炸）', () {
      final units = groupMessages([
        ChatMessage(
          id: 'u1',
          conversationId: 'conv1',
          role: MessageRole.user,
          content: '以前的记录',
        ),
        ChatMessage(
          id: 'musgen_conv1_old',
          conversationId: 'conv1',
          role: MessageRole.assistant,
          content: '🎵 已生成',
          mediaMeta: const {'paths': ['/data/media/old.mp3']},
        ),
      ]);
      final turn = units.last as TurnUnit;
      expect(turn.mediaCards, hasLength(1), reason: '没有 mediaKind 列的旧行也要认出来');
      expect(turn.mediaCards.single.mediaKind, isNull);
    });
  });

  group('不变量③：前缀判据单真源', () {
    test('kMediaIdPrefix 三个前缀就是回合分组的判据（不许写死字面量）', () {
      for (final e in kMediaIdPrefix.entries) {
        final units = groupMessages([
          ChatMessage(
            id: 'u1',
            conversationId: 'conv1',
            role: MessageRole.user,
            content: 'x',
          ),
          ChatMessage(
            id: '${e.value}conv1_1',
            conversationId: 'conv1',
            role: MessageRole.assistant,
            content: '占位',
            isStreaming: true,
            mediaKind: mediaKindName(e.key),
          ),
        ]);
        final turn = units.last as TurnUnit;
        expect(turn.mediaCards, hasLength(1),
            reason: '${e.value} 前缀必须被分组收进 mediaCards');
        expect(turn.answer, isNull);
      }
    });

    test('非媒体前缀的 assistant 行不会被误收（普通回答照常是回答）', () {
      final units = groupMessages([
        ChatMessage(
          id: 'u1',
          conversationId: 'conv1',
          role: MessageRole.user,
          content: 'x',
        ),
        ChatMessage(
          id: 'img_gen_lookalike',
          conversationId: 'conv1',
          role: MessageRole.assistant,
          content: '我是回答',
        ),
      ]);
      final turn = units.last as TurnUnit;
      expect(turn.mediaCards, isEmpty);
      expect(turn.answer?.id, 'img_gen_lookalike');
    });
  });

  group('工具导出面', () {
    test('createGenerateImageTool 缺省不注册（门控已由 builtin 测覆盖，此处锚定导出面）', () {
      final tool = createGenerateImageTool(
          configLoader: () async =>
              const ImageGenConfig(enabled: false, baseUrl: ''));
      expect(tool.name, 'generate_image');
      expect(createBuiltinTools().map((t) => t.name),
          isNot(contains('generate_image')));
    });
  });
}
