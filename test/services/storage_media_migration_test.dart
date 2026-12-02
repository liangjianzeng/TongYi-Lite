// 媒体列（mediaKind / mediaMeta）的**真库**迁移与往返验证。
//
// 为什么单独一个文件：StorageService 是持有 `static Database?` 的单例，而 ffi 的
// 库文件路径按 cwd 共享——迁移测试必须**第一个**打开库（用旧 schema 建库），
// 否则同文件里先跑的测试已经把 v7 库建好了，迁移路径根本不会被触发，
// 测试会"绿着什么都没验"。所以这里整个文件只有迁移这一条故事线。
//
// 验三件事：
// ① 老库（无 mediaKind/mediaMeta 列）升级上来不崩，两列补齐（幂等：先查列再 ALTER）；
// ② 旧行读出来两个新字段为 null（不是崩溃、不是空串——空串会被下游当"有值"）；
// ③ 媒体行的 mediaKind / mediaMeta **写进去读得回来**，且 map 结构原样
//    （jsonEncode/jsonDecode 来回塌成 String 是这类 JSON 列的经典回归）。
import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:path/path.dart' as p;
import 'package:sqflite_common_ffi/sqflite_ffi.dart';

import 'package:tongyi_lite/models/chat_message.dart';
import 'package:tongyi_lite/services/storage_service.dart';

/// v6 及以前 messages 表的真实形状（**故意不含** mediaKind/mediaMeta）。
const _oldMessagesDdl = '''
CREATE TABLE messages (
  id TEXT PRIMARY KEY,
  conversationId TEXT NOT NULL,
  role TEXT NOT NULL,
  content TEXT NOT NULL,
  imagePath TEXT,
  imagePaths TEXT,
  visionPaths TEXT,
  attachments TEXT,
  audioPath TEXT,
  createdAt INTEGER NOT NULL,
  isStreaming INTEGER DEFAULT 0,
  inferenceStats TEXT,
  kind TEXT,
  toolData TEXT,
  noticeCode TEXT,
  FOREIGN KEY (conversationId) REFERENCES conversations(id) ON DELETE CASCADE
)
''';

void main() {
  setUpAll(() {
    sqfliteFfiInit();
    databaseFactory = databaseFactoryFfi;
  });

  test('老库升级补齐媒体两列，旧行与新媒体行都读得回来', () async {
    const conv = 'media-migration-conv';
    // **独占库文件**（见 StorageService.debugDatabaseNameForTest 注释）：本测试要
    // 删库重建，与邻居测试同名就会把人家正在用的库删掉。
    StorageService().debugDatabaseNameForTest = 'tongyilite_migration_probe.db';
    final path =
        p.join(await getDatabasesPath(), 'tongyilite_migration_probe.db');

    // ---- 0. 清场：单例库文件按 cwd 共享，别的测试可能已经把 v7 库建好了。
    // 不删干净的话 openDatabase(version: 6) 会**跳过 onCreate**，测试就变成
    // "对着已迁移好的库假装在验迁移"（正是本文件要避免的绿着什么都没验）。
    try {
      await deleteDatabase(path);
    } catch (_) {}
    for (final suffix in ['', '-journal', '-wal', '-shm']) {
      final f = File('$path$suffix');
      if (f.existsSync()) f.deleteSync();
    }

    // ---- 1. 造一个"上一版 App 留下的库"：version 6 + 无媒体列 ----
    final raw = await openDatabase(path, version: 6,
        onCreate: (db, v) async {
      await db.execute('''
        CREATE TABLE conversations (
          id TEXT PRIMARY KEY,
          title TEXT NOT NULL DEFAULT '新对话',
          modelId TEXT DEFAULT 'x',
          messageCount INTEGER DEFAULT 0,
          createdAt INTEGER NOT NULL,
          updatedAt INTEGER NOT NULL
        )
      ''');
      await db.execute(_oldMessagesDdl);
    });
    await raw.insert('messages', {
      'id': 'legacy_row',
      'conversationId': conv,
      'role': 'assistant',
      'content': '升级前的普通回答',
      'createdAt': DateTime(2026, 10, 1).millisecondsSinceEpoch,
      'isStreaming': 0,
    });
    var cols = (await raw.rawQuery('PRAGMA table_info(messages)'))
        .map((c) => c['name'] as String)
        .toSet();
    expect(cols.contains('mediaKind'), isFalse, reason: '造的旧库就该缺这列');
    expect(cols.contains('mediaMeta'), isFalse);
    await raw.close();

    // ---- 2. 用现在的 App 打开它：触发 _onUpgrade ----
    final storage = StorageService();
    final db = await storage.database;
    expect(await db.getVersion(), 7);

    cols = (await db.rawQuery('PRAGMA table_info(messages)'))
        .map((c) => c['name'] as String)
        .toSet();
    expect(cols, containsAll(<String>['mediaKind', 'mediaMeta']),
        reason: '迁移必须补齐两列，否则 saveMessage 直接崩');

    // ---- 3. 旧行读得回来，两个新字段是 null 而不是空串 ----
    final legacy = await storage.getMessages(conv);
    expect(legacy.map((m) => m.id), contains('legacy_row'));
    final old = legacy.firstWhere((m) => m.id == 'legacy_row');
    expect(old.mediaKind, isNull);
    expect(old.mediaMeta, isNull,
        reason: '空 Map 会让卡片侧误判"有溯源可显示"');

    // ---- 4. 媒体行往返：mediaKind + mediaMeta 结构原样 ----
    final base = DateTime(2026, 11, 30, 22);
    await storage.saveMessage(ChatMessage(
      id: 'musgen_${conv}_1',
      conversationId: conv,
      role: MessageRole.assistant,
      content: '🎵 生乐（30.0s）：lo-fi 暖音',
      mediaKind: 'music',
      mediaMeta: const {
        'paths': ['/data/media/lofi.mp3'],
        'seed': 12345,
        'duration': 30.0,
        'backendId': 'comfyui_default',
        'applied': {'prompt': ['7', 'text', 'lo-fi 暖音']},
      },
      timestamp: base,
    ));
    final back = await storage.getMessages(conv);
    final card = back.firstWhere((m) => m.id == 'musgen_${conv}_1');
    expect(card.mediaKind, 'music');
    expect(card.mediaMeta, isNotNull);
    expect(card.mediaMeta!['seed'], 12345, reason: 'int 不许塌成 "12345"');
    expect(card.mediaMeta!['duration'], 30.0);
    expect(card.mediaMeta!['paths'], isA<List>(), reason: 'List 不许塌成字符串');
    expect((card.mediaMeta!['paths'] as List).single, '/data/media/lofi.mp3');
    expect(card.mediaMeta!['applied'], isA<Map>(),
        reason: '照妖镜数据（applied）塌成字符串就白存了');
    expect(
        ((card.mediaMeta!['applied'] as Map)['prompt'] as List).join('.'),
        '7.text.lo-fi 暖音');

    // ---- 5. 幂等：再次打开不重复 ALTER（duplicate column 会把库打成不可用）----
    await storage.closeForTest();
    final again = StorageService();
    final db2 = await again.database;
    expect(await db2.getVersion(), 7);
    final again2 = await again.getMessages(conv);
    expect(again2.firstWhere((m) => m.id == 'musgen_${conv}_1').mediaKind,
        'music');
    // jsonEncode 往返的可读性 sanity（存的是 JSON 文本，不是 toString()）。
    final rowMap = (await db2.query('messages',
        columns: ['mediaMeta'], where: 'id = ?',
        whereArgs: ['musgen_${conv}_1'])).single;
    expect(() => jsonDecode(rowMap['mediaMeta'] as String), returnsNormally);
    await again.closeForTest();
  });
}
