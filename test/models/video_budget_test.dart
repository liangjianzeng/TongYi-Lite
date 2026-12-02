// 视频像素预算（2026-12-02 用户："十几分钟太久了"）。
// 钉的是"刹车会不会说话、会不会乱踩"：向下吸附、保持比例、改过必须出声。

import 'package:flutter_test/flutter_test.dart';
import 'package:tongyi_lite/models/video_budget.dart';

void main() {
  group('snapVideoSizeToBudget', () {
    test('默认预算（0.42MP，实测 768×512 那档）之内一律不动手', () {
      expect(snapVideoSizeToBudget(768, 512), isNull); // 393216 ≤ 420000
      expect(snapVideoSizeToBudget(512, 512), isNull);
      expect(snapVideoSizeToBudget(640, 640), isNull);
    });

    test('超预算才收，且**只向下**（绝不调大）', () {
      // 默认值 2026-12-02 按实测收到 0.42MP：海报原尺寸 1216×832 正是要拦的对象。
      final s = snapVideoSizeToBudget(1216, 832);
      expect(s, isNotNull, reason: '1.01MP 超默认 0.42MP —— 就是要拦"忠实复用上游尺寸"');
      expect(s!.width, lessThan(1216));
      // 反过来：预算内的尺寸绝不能被"好心调大"。
      expect(snapVideoSizeToBudget(256, 256), isNull, reason: '刹车不是画质增强');
      final t = snapVideoSizeToBudget(1216, 832, budget: 400000)!;
      expect(t.width * t.height, lessThanOrEqualTo(400000));
      expect(t.width, lessThan(1216), reason: '只能变小');
      expect(t.height, lessThan(832));
    });

    test('保持宽高比（1216×832 收到 40 万像素后仍≈1.46:1，不许压成方图）', () {
      final t = snapVideoSizeToBudget(1216, 832, budget: 400000)!;
      final want = 1216 / 832;
      expect(t.width / t.height, closeTo(want, 0.06),
          reason: '扩散模型不吃压扁的首帧，比例漂了就白跑');
      expect(t.width % 16, 0, reason: '宽对齐 16（latent 下采按 16 计，非对齐白跑一截）');
      expect(t.height % 16, 0, reason: '高对齐 16 —— 只取偶数不够，第一版给出过 384×262');
    });

    test('吸附到档位表而不是给出 733×502 这种怪尺寸', () {
      final t = snapVideoSizeToBudget(1216, 832, budget: 400000)!;
      expect(kVideoWidthTiers, contains(t.width),
          reason: '非对齐尺寸既慢又容易白跑一截');
    });

    test('极端长条不给 0 宽（3000×100 收到 10 万像素）', () {
      final t = snapVideoSizeToBudget(3000, 100, budget: 100000)!;
      expect(t.width, greaterThanOrEqualTo(2));
      expect(t.height, greaterThanOrEqualTo(2));
      expect(t.width * t.height, lessThanOrEqualTo(100000));
    });

    test('非法尺寸交回上层报错，这里不越权改写', () {
      expect(snapVideoSizeToBudget(0, 512), isNull);
      expect(snapVideoSizeToBudget(-100, -100), isNull);
    });

    test('告警必须带原值、新值和"为什么"（它是给模型照抄的 UI 文案）', () {
      final t = snapVideoSizeToBudget(1216, 832, budget: 400000)!;
      final d = t.describe();
      expect(d, contains('1216×832'), reason: '不说原值，模型以为它要的尺寸还在');
      expect(d, contains('${t.width}×${t.height}'), reason: '要说实际生效值');
      expect(d, contains('1011712'), reason: '要说**原**像素量，让人知道收掉了多少');
      expect(d, anyOf(contains('预算'), contains('16G')), reason: '要说为什么收');
      expect(d, contains('媒体面板'), reason: '要给出口：想不收缩该去哪儿调');
    });
  });
}
