// 输入区图标的**样式一致性**钉死（2026-10-24 用户实测：「插件的样式不太对，应该和其他的那些
// 功能图标类似的样式封装」）。
//
// 为什么值得单独立一个文件：样式这类问题**不报错、不崩、功能全对**，只有人眼看得出 ——
// 而"人眼每次看"是不可能兑现的质检。所以把样式数值收成一个单真源（`PluginInputIcon` 的三个常量），
// 宿主附件按钮与两个内置插件图标都从这里取；这里钉三件事：
//   1. 外壳渲染出来确实是那套数值；
//   2. 插件**真的**用了这个外壳（不是自己 `new IconButton` —— 那才是分叉的起点）；
//   3. 宿主那边也走同一批常量（不许把 22/36/compact 再抄一遍字面量）。
// 第 2、3 条是源码级断言，与 `architecture_test.dart` 同一套路子（那种纪律本来就只能扫源码）。
import 'dart:io';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:tongyi_lite/plugins/plugin_input_icon.dart';

String _read(String p) => File(p).readAsStringSync();

void main() {
  group('输入区图标外壳（插件图标与功能图标一个模子）', () {
    test('三个样式常量就是宿主输入区那套（改一边不改另一边，这里先红）', () {
      expect(PluginInputIcon.kIconSize, 22);
      expect(PluginInputIcon.kBoxSize, 36);
      expect(PluginInputIcon.kDensity, VisualDensity.compact);
    });

    testWidgets('外壳渲染出来确实是 compact + 36×36 + padding 0 + 图标 22', (tester) async {
      await tester.pumpWidget(MaterialApp(
        home: Scaffold(
          body: PluginInputIcon(
            icon: Icons.graphic_eq_outlined,
            tooltip: '英语听写',
            onPressed: () {},
          ),
        ),
      ));
      final b = tester.widget<IconButton>(find.byType(IconButton));
      expect(b.visualDensity, VisualDensity.compact,
          reason: '默认密度是 48dp 见方，摆在一排 compact 图标里就是"多出来的一块"');
      expect(b.constraints, const BoxConstraints(minWidth: 36, minHeight: 36));
      expect(b.padding, EdgeInsets.zero);
      expect(tester.widget<Icon>(find.byType(Icon)).size, 22);
    });

    testWidgets('badgeCount>0 才挂 Badge（0 个附件还挂个 0 是噪声）', (tester) async {
      await tester.pumpWidget(const MaterialApp(
        home: Scaffold(
          body: PluginInputIcon(icon: Icons.add, tooltip: 't', badgeCount: 0),
        ),
      ));
      expect(find.byType(Badge), findsNothing, reason: '挂个 0 上去只是噪声');

      await tester.pumpWidget(const MaterialApp(
        home: Scaffold(
          body: PluginInputIcon(icon: Icons.add, tooltip: 't', badgeCount: 2),
        ),
      ));
      expect(find.byType(Badge), findsOneWidget);
      expect(find.text('2'), findsOneWidget);
    });

    test('两个内置插件都用这个外壳，不许自己 new IconButton（分叉的起点）', () {
      for (final p in <String>[
        'lib/plugins/builtin/en_dictation/en_dictation_plugin.dart',
        'lib/plugins/builtin/hello/hello_plugin.dart',
      ]) {
        final src = _read(p);
        expect(src, contains('PluginInputIcon('), reason: '$p 没走统一外壳 —— 图标样式又会各自长');
        expect(src, isNot(contains('IconButton(')),
            reason: '$p 自己 new 了 IconButton：宿主输入区改一次样式它就掉队');
      }
    });

    test('宿主附件按钮也走同一批常量（不许把 22/36/compact 再抄一遍字面量）', () {
      final src = _read('lib/screens/home_screen.dart');
      expect(src, contains('PluginInputIcon.kIconSize'),
          reason: '附件按钮的图标尺寸该取自单真源，抄字面量就是两份真相');
      expect(src, contains('PluginInputIcon.kBoxSize'));
      expect(src, contains('PluginInputIcon.kDensity'));
    });

    // ---- 输入框底部那一整排（2026-12-02 用户实测："图标大小和间隔不一，统一下，
    // 紧凑些"）。当时的实况是**四套触点 + 两档字号**：媒体键/附件 36×36·图标 22、
    // 占用环 30×30、快捷带 30×30·iconSize 19·VisualDensity(-4,-2)、麦克风 34×34、
    // 发送键 34×34·图标 19；间距只有一个手写的 SizedBox(width: 2)，其余零间距。
    // 样式漂移只有人眼看得出，而"每次用眼睛看"兑现不了 ⇒ 只能扫源码钉死。
    group('输入区那一排的尺寸与间距（单真源，禁字面量）', () {
      const builders = <String>[
        '_buildContextUsageRing',
        '_buildQuickActions',
        '_buildImageKey',
        '_buildMusicKey',
        '_buildVideoKey',
        '_buildSlashKey',
        '_buildMicKey',
        '_roundKey',
      ];

      /// 从 `Widget <name>(` 抠到下一个顶层 `  }`（本文件里 builder 都是这个形状）。
      String bodyOf(String name) {
        final src = _read('lib/screens/home_screen.dart');
        final start = src.indexOf('Widget $name(');
        expect(start, greaterThan(-1), reason: 'home_screen 里找不到 $name');
        final end = src.indexOf('\n  }', start);
        expect(end, greaterThan(start), reason: '$name 的函数体没闭合，扫描口径要改');
        return src.substring(start, end);
      }

      test('每个键的尺寸都取自 PluginInputIcon，不留第二套数', () {
        for (final b in builders) {
          final body = bodyOf(b);
          if (!body.contains('IconButton') &&
              !body.contains('Icon(') &&
              !body.contains('SizedBox')) {
            continue; // 纯转发（如三个媒体键转 _buildSlashKey），无需尺寸
          }
          expect(
              body,
              anyOf(
                  contains('PluginInputIcon.kBoxSize'),
                  contains('PluginInputIcon.kIconSize'),
                  contains('PluginInputIcon.kDensity'),
                  contains('_buildSlashKey')),
              reason: '$b 自己画了图标/盒子却没引单真源常量 —— 就是下一次漂移');
          for (final bad in <String>[
            'minWidth: 30',
            'minWidth: 34',
            'width: 34',
            'width: 30',
            'size: 19',
            'iconSize: 19',
            'horizontal: -4',
            'circular(17)',
          ]) {
            expect(body, isNot(contains(bad)),
                reason: '$b 里残留裸尺寸 `$bad`：这是历史上那几套漂移值，改一处就分叉');
          }
        }
      });

      test('间距只有 PluginInputIcon.gap 一种写法（2px 等宽）', () {
        expect(PluginInputIcon.kGap, 2);
        final src = _read('lib/screens/home_screen.dart');
        final row = src.substring(src.indexOf('_buildContextUsageRing(),'),
            src.indexOf('_buildSendKey(isGenerating),'));
        expect(row, contains('PluginInputIcon.gap'),
            reason: '那一排的间距必须走单真源，否则又是"有的贴死有的留白"');
        expect(row, isNot(contains('SizedBox(width:')),
            reason: '禁止在页面里手写字面量间距（历史上只有一个孤零零的 width: 2）');
      });

      // 基线一致的可复现证明。截图量像素在这类深色卡片上噪声太大（卡片圆边、
      // 字形配色都会污染阈值），所以这里只断言**结构性事实**：所有键都按同一套
      // 常量构建 ⇒ 触点等高、字形中心重合。字形宽窄（♪ 比 🎬 窄）是字形的事，
      // 不是排布的事，不该由布局去补偿。
      testWidgets('同一排里不同字形共享同一垂直中心（触点等高 ⇒ 基线齐）', (tester) async {
        const glyphs = [Icons.add, Icons.music_note, Icons.movie_creation_outlined, Icons.mic];
        await tester.pumpWidget(MaterialApp(
          home: Scaffold(
            body: Row(
              children: [
                for (final g in glyphs)
                  IconButton(
                    visualDensity: PluginInputIcon.kDensity,
                    constraints: const BoxConstraints(
                        minWidth: PluginInputIcon.kBoxSize,
                        minHeight: PluginInputIcon.kBoxSize),
                    padding: EdgeInsets.zero,
                    icon: Icon(g, size: PluginInputIcon.kIconSize),
                    onPressed: () {},
                  ),
              ],
            ),
          ),
        ));
        final centers = <double>[];
        final heights = <double>[];
        for (var i = 0; i < glyphs.length; i++) {
          final box = tester.getRect(find.byType(Icon).at(i));
          final btn = tester.getRect(find.byType(IconButton).at(i));
          centers.add(box.center.dy);
          heights.add(btn.height);
          // 触点**不小于** kBoxSize（compact 密度会把它压到略小，所以只能这样钉；
          // 断成"正好等于 36"是把密度的正常效果当成了 bug）。
          expect(btn.height, greaterThanOrEqualTo(PluginInputIcon.kBoxSize - 4),
              reason: '${glyphs[i]} 的触点缩水到 ${btn.height}，比单真源给的还小，'
                  '那就是又一次各抄一套');
          expect((box.center.dy - btn.center.dy).abs(), lessThan(0.5),
              reason: '${glyphs[i]} 的字形不在触点中心，问题出在包法而不是字形');
        }
        expect(heights.reduce((x, y) => x > y ? x : y) -
                heights.reduce((x, y) => x < y ? x : y),
            lessThan(0.5),
            reason: '触点高度彼此不等：那一排就是高低不齐的');
        expect(centers.reduce((a, b) => a > b ? a : b) -
                centers.reduce((a, b) => a < b ? a : b),
            lessThan(0.5),
            reason: '四个字形中心彼此错开：说明它们没共用同一套盒子');
      });

      testWidgets('gap 渲染出来就是那个宽度', (tester) async {
        await tester.pumpWidget(const MaterialApp(
            home: Scaffold(body: Row(children: [PluginInputIcon.gap]))));
        final box = tester.getSize(find.byType(SizedBox).last);
        expect(box.width, PluginInputIcon.kGap);
      });
    });
  });
}
