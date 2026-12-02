// 底部输入框的三个口令快捷键（图/乐/视）契约测试（2026-12-01 用户：
// 「应该在底部消息框做好快捷输入图标，目前只有图」）。
//
// 这里刻意**不** pump 整个 home_screen（那棵树要 provider/DB/引擎），而是钉两件
// 真会漂移的事：
//   ① 按钮里写死的口令字面量，必须仍是解析器认得的口令；
//   ② 三个 builder 必须真的挂在输入框那一行里（写了 builder 忘记挂，是这类
//      "加了这个键怎么没出现"最典型的成因）。

import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:tongyi_lite/models/media_backend.dart';
import 'package:tongyi_lite/services/media_dispatcher.dart';

void main() {
  final src = File('lib/screens/home_screen.dart').readAsStringSync();

  /// 从源码里抠出某个常量的字面量（常量是 private，跨库拿不到，只能这样钉）。
  String literalOf(String name) {
    final m = RegExp("static const String $name = '([^']*)';").firstMatch(src);
    expect(m, isNotNull, reason: 'home_screen 里找不到常量 $name');
    return m!.group(1)!;
  }

  group('口令快捷键与解析器对齐', () {
    test('生图键的口令必须被 parseMediaSlash 认成 image', () {
      final p = literalOf('_imagePrefix');
      final c = parseMediaSlash('$p赛博朋克柴犬');
      expect(c?.kind, MediaKind.image, reason: '$p 已不被识别，按钮点了等于白发');
      expect(c?.prompt, '赛博朋克柴犬');
    });

    test('配乐键的口令必须被 parseMediaSlash 认成 music', () {
      final p = literalOf('_musicPrefix');
      final c = parseMediaSlash('$p慵懒爵士，钢琴');
      expect(c?.kind, MediaKind.music, reason: '$p 已不被识别，按钮点了等于白发');
      expect(c?.prompt, '慵懒爵士，钢琴');
    });

    test('短片键的口令必须被 parseMediaSlash 认成 video', () {
      final p = literalOf('_videoPrefix');
      final c = parseMediaSlash('$p镜头缓慢推近，雪花飘落');
      expect(c?.kind, MediaKind.video, reason: '$p 已不被识别，按钮点了等于白发');
      expect(c?.prompt, '镜头缓慢推近，雪花飘落');
    });

    test('三个口令互不相同（撞车会让两个键填出同一个模式）', () {
      final all = {
        literalOf('_imagePrefix').trim(),
        literalOf('_musicPrefix').trim(),
        literalOf('_videoPrefix').trim(),
      };
      expect(all.length, 3);
    });
  });

  group('快捷键必须真的挂进输入框那一行', () {
    test('图/乐/视三个 builder 都出现在占用环与 Spacer 之间的图标带里', () {
      // 只截图标带那一段再断言：整文件里出现名字不算挂上（可能挂在废弃分支）。
      // 锚点从 const Spacer() 改为 _buildSendKey —— 2026-12-02 中段换成横向滚动
      // 区后 Spacer 已不存在（Expanded 顶替了它的位置语义）。
      final m = RegExp(r'_buildContextUsageRing\(\),(.*?)_buildSendKey\(',
              dotAll: true)
          .firstMatch(src);
      expect(m, isNotNull, reason: '输入框图标带结构变了，测试跟着改');
      final band = m!.group(1)!;
      expect(band, contains('_buildImageKey()'));
      expect(band, contains('_buildMusicKey()'), reason: '配乐键写了没挂上');
      expect(band, contains('_buildVideoKey()'), reason: '短片键写了没挂上');
    });

    test('乐/视键按介质可用性收口（没配好就不出现，别给点了报错的按钮）', () {
      // 三个口令模式都得在输入 hint 里有说明书：快捷键把入口给了，hint 就是
      // 唯一告诉用户"尾部能带什么参数"的地方。
      expect(src, contains('_musicPrefix) || text.trim() =='));
      expect(src, contains('_videoPrefix) || text.trim() =='));
      // 收口条件必须是"有可用后端 + 该介质的工作流"，不是 mediaEnabled 一刀切。
      expect(src, contains('_mediaKindUsable(MediaKind.music)'));
      expect(src, contains('_mediaKindUsable(MediaKind.video)'));
    });
  });

  group('键位变长不得顶飞发送（2026-12-02 用户：开多一个快捷设置图标，'
      '发送按钮就被顶出屏外）', () {
    test('变长中段（快捷带+媒体键）必须在横向滚动区里', () {
      final m = RegExp(
              r'Expanded\(\s*child: SingleChildScrollView\(\s*'
              r'scrollDirection: Axis\.horizontal,\s*child: Row\(\s*'
              r'mainAxisSize: MainAxisSize\.min,\s*children: \[(.*?)\],',
              dotAll: true)
          .firstMatch(src);
      expect(m, isNotNull,
          reason: '中段是裸 Row 就会溢出顶飞发送键——必须 Expanded+横滚，'
              '这是本次修复的全部，删它前先读 2026-12-02 的修复注释');
      final scrollable = m!.group(1)!;
      for (final k in [
        '_buildQuickActions()',
        '_buildImageKey()',
        '_buildMusicKey()',
        '_buildVideoKey()',
      ]) {
        expect(scrollable, contains(k), reason: '$k 没进滚动区，它一多还是会挤爆');
      }
    });

    test('发送/麦克风钉在滚动区之外（溢出时牺牲的是可滚出的图标，不是发送）', () {
      final m = RegExp(
              r'Expanded\(\s*child: SingleChildScrollView\(\s*'
              r'scrollDirection: Axis\.horizontal.*?\),\s*\),\s*\),',
              dotAll: true)
          .firstMatch(src);
      expect(m, isNotNull);
      final after = src.substring(m!.end, m.end + 400);
      expect(after, contains('_buildMicKey()'), reason: '麦克风应钉在右侧');
      expect(after, contains('_buildSendKey('), reason: '发送键被滚进去了=白修');
      final scrollBody = src.substring(m.start, m.end);
      expect(scrollBody, isNot(contains('_buildSendKey(')));
    });

    test('快捷带内键与键之间有同源间距（不许肩并肩零间距）', () {
      final s = src.indexOf('Widget _buildQuickActions()');
      final e = src.indexOf('Widget _buildContextUsageRing()', s);
      expect(s, greaterThan(0));
      expect(e, greaterThan(s), reason: '函数顺序变了，切片失效');
      final body = src.substring(s, e);
      expect(body, contains('PluginInputIcon.gap'),
          reason: '快捷带键以前零间距肩并肩，与同排的图/乐/视键（有 gap）摆一起'
              '就是"间隔不一"——间距只允许 PluginInputIcon.gap 一种写法');
      expect(body, isNot(contains('SizedBox(width:')),
          reason: '禁止手写字面量间距（单真源纪律，同 plugin_input_icon_test）');
    });

    test('设置页入口：栏底齿轮已撤、更多页恰好一个（不得双开也不得清空）', () {
      final m = RegExp(r'bottomChildren: \[(.*?)\n      \],', dotAll: true)
              .firstMatch(src);
      expect(m, isNotNull, reason: '栏底结构变了，测试跟着改');
      final bottom = m!.group(1)!;
      expect(bottom, isNot(contains("panelKey: 'settings'")),
          reason: '栏底齿轮 2026-12-02 用户判为老 UI 撤下，别再放回来');
      expect(bottom, contains("panelKey: 'more'"),
          reason: '「更多」是设置页唯一通路上的门，删它=设置页孤岛');
      expect(src, contains("title: '设置'"),
          reason: '设置入口已搬进「更多 → 更多入口」；全 App 另一入口只在'
              '"模型加载失败弹窗"里，正常使用碰不到，两处皆空等于没有设置页');
    });
  });
}
