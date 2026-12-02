// 视频像素预算接进填值层的回归（2026-12-02 用户："十几分钟太久了"）。
//
// 纯函数那一层由 test/models/video_budget_test.dart 钉；这里只钉"接线"三件事：
//  1. 超预算时**写进节点的**是收档后的值（不是只警告不改图）；
//  2. `applied` 照出的也是收档后的真值（照妖镜不许照旧值 —— §23 的老规矩）；
//  3. 改过必须落到 `notes`，服务层再并进 warnings（模型/用户看得见）。
// 外加"没超预算绝不多嘴"，否则每次正常出片都挨一句废话。

import 'package:flutter_test/flutter_test.dart';
import 'package:tongyi_lite/models/media_backend.dart';

/// 一条最小 I2V 图：只有 width/height 两个可写槽（其余字段类型对齐真节点）。
Map<String, dynamic> _graph({required int width, required int height}) => {
      '6': {
        'class_type': 'MiniMaxH3ImageToVideo',
        'inputs': {'prompt': 'p', 'width': width, 'height': height, 'length': 124},
      },
      '9': {
        'class_type': 'CreateVideo',
        'inputs': {'images': ['8', 0], 'fps': 24.0},
      },
    };

const _bindings = <String, List<List<String>>>{
  'width': [
    ['6', 'width']
  ],
  'height': [
    ['6', 'height']
  ],
};

void main() {
  group('fillComfyuiWorkflow 视频预算', () {
    test('超预算：节点里写的是收档后的值，applied 也照新值', () {
      final r = fillComfyuiWorkflow(
        _graph(width: 1216, height: 832),
        _bindings,
        {'width': 1216, 'height': 832},
        videoPixelBudget: 400000,
      );
      expect(r.ok, isTrue, reason: r.error);
      final inputs =
          ((r.graph!['6'] as Map)['inputs'] as Map);
      expect(inputs['width'], lessThan(1216));
      expect(inputs['height'], lessThan(832));
      expect((inputs['width'] as int) % 16, 0);
      expect((inputs['height'] as int) % 16, 0);
      expect(inputs['width'] * inputs['height'], lessThanOrEqualTo(400000));
      // 照妖镜：回显给用户的必须是真写进去的那个数。
      expect(r.applied['width']![2], inputs['width'],
          reason: 'applied 若照旧值，卡片就会谎称 1216 生效了');
      expect(r.applied['height']![2], inputs['height']);
    });

    test('改过必须落到 notes（服务层据此并进 warnings）', () {
      final r = fillComfyuiWorkflow(
        _graph(width: 1216, height: 832),
        _bindings,
        {'width': 1216, 'height': 832},
        videoPixelBudget: 400000,
      );
      expect(r.notes, hasLength(1), reason: '成对收一次，不该宽一条高一条');
      expect(r.notes.single, contains('1216×832'));
      expect(r.notes.single, contains('${r.applied['width']![2]}×${r.applied['height']![2]}'),
          reason: '警告里的新值必须与实际写入值一致');
    });

    test('预算内不多嘴、不动手（正常出片不该挨一句废话）', () {
      final r = fillComfyuiWorkflow(
        _graph(width: 512, height: 512),
        _bindings,
        {'width': 512, 'height': 512},
        videoPixelBudget: kTestBudget,
      );
      expect(r.ok, isTrue, reason: r.error);
      expect(r.notes, isEmpty);
      final inputs = ((r.graph!['6'] as Map)['inputs'] as Map);
      expect(inputs['width'], 512);
      expect(inputs['height'], 512);
      expect(r.applied['width']![2], 512);
    });

    test('哨兵=不限时原样放行（大显存机器的出口）', () {
      final r = fillComfyuiWorkflow(
        _graph(width: 1216, height: 832),
        _bindings,
        {'width': 1216, 'height': 832},
        videoPixelBudget: 0,
      );
      expect(r.ok, isTrue, reason: r.error);
      expect(r.notes, isEmpty);
      final inputs = ((r.graph!['6'] as Map)['inputs'] as Map);
      expect(inputs['width'], 1216);
      expect(inputs['height'], 832);
    });

    test('不传预算＝行为与从前完全一致（老工作流不受影响）', () {
      final r = fillComfyuiWorkflow(
        _graph(width: 4096, height: 4096),
        _bindings,
        {'width': 4096, 'height': 4096},
      );
      expect(r.ok, isTrue, reason: r.error);
      expect(r.notes, isEmpty);
      final inputs = ((r.graph!['6'] as Map)['inputs'] as Map);
      expect(inputs['width'], 4096, reason: '没给预算就不该有隐形刹车');
    });

    test('模型写成 "1216" / 1216.0 也要能收（宽容取值，不是只认 int）', () {
      for (final w in ['1216', 1216.0]) {
        final r = fillComfyuiWorkflow(
          _graph(width: 1216, height: 832),
          _bindings,
          {'width': w, 'height': 832},
          videoPixelBudget: 400000,
        );
        expect(r.ok, isTrue, reason: '$w → ${r.error}');
        expect(((r.graph!['6'] as Map)['inputs'] as Map)['width'], lessThan(1216),
            reason: '$w 这种写法被漏掉就等于预算形同虚设');
      }
    });

    test('只绑了 width 没绑 height 时**不收缩**（宁可不刹车，也不压扁首帧）', () {
      final r = fillComfyuiWorkflow(
        _graph(width: 1216, height: 832),
        const {
          'width': [
            ['6', 'width']
          ]
        },
        {'width': 1216, 'height': 832},
        videoPixelBudget: 400000,
      );
      expect(r.ok, isTrue, reason: r.error);
      expect(r.notes, isEmpty, reason: '只收宽会把 1.46:1 压成方图，比慢更糟');
      expect(((r.graph!['6'] as Map)['inputs'] as Map)['width'], 1216);
    });
  });
}

/// 一个明显宽裕的预算（默认值本身会变，测试不绑它的数字）。
const int kTestBudget = 420000;
