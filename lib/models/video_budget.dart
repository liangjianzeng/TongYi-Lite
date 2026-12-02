// 视频像素预算（2026-12-02 用户："十几分钟太久了"）。
//
// 起因：模型把第 1 步海报的 **1216×832** 原样传给 MiniMaxH3ImageToVideo（`width/height`
// 是绑定槽，"忠实复用上游尺寸"在它看来很合理），而这在 16GB 的 5060 Ti 上要跑
// **967 秒**才出一段 5 秒片子；同图 512×512 只要 200 秒。像素量 3.87×，时间 4.8×。
//
// 与 §22.2 那个"5 秒被写成 5 帧"是同一类病：**绑定层只会搬值，不懂代价**。
// 所以这里补一个会说话的上限 —— 注意三件事：
//  1. 只做**向下**吸附到档位，绝不上调：预算是刹车，不是"帮你把画质拉满"。
//  2. 保持宽高比（按面积比缩放后取偶数），不出现 1216×832 → 512×512 那种压扁。
//  3. 改过必须出声：模型以为它要的 1216×832 生效了，卡片不说就等于骗它。

/// 视频一次任务的像素预算默认值 = **420000**，实测落在 768×512 这一档。
///
/// 这个数字是 2026-12-02 在 5060 Ti 16G 上跑出来的（同 seed / steps=4 / length=124）：
///
/// | 尺寸 | int8 | NVFP4 |
/// |---|---|---|
/// | 1216×832（1.01MP） | **812s**（首跑 967s） | **卡死**（1418s 连 execution_start 都没有） |
/// | 768×512（0.39MP） | **246s** | 251s |
/// | 64×64 | — | 17s |
///
/// 两点结论决定了默认值：
///  1. 提速的真杠杆是**像素**不是权重量化 —— 同尺寸下 NVFP4 与 int8 打平（246 vs 251，
///     噪声级），因为它省的是权重、而这活儿是激活受限；省下的 8.7GB 不省时间。
///  2. 0.4MP 这一档把等待从"一刻钟"压到"四分钟"，仍是能看清人脸的尺寸；
///     要更大就显式调预算或走 [kVideoPixelBudgetUnlimited]（大显存机器）。
const int kVideoPixelBudgetDefault = 420000;

/// 允许的尺寸档位（宽）。吸附时取"面积不超过预算的最大档"，避免 733×502 这种怪尺寸
/// —— 扩散模型的 latent 下采通常按 8/16 对齐，非对齐尺寸既慢又容易白跑一截。
/// 关掉像素预算的哨兵值（大显存机器 / 明知故犯时用），传给 `videoPixelBudget` 即不收缩。
const int kVideoPixelBudgetUnlimited = 0;

const List<int> kVideoWidthTiers = [256, 384, 512, 640, 768, 896, 1024, 1152, 1280];

/// 把请求的宽高收进预算内，返回吸附后的档位；没超预算就原样返回。
///
/// 返回 `null` 表示不需要改（在预算内）。输入非法（<=0）也返回 `null`，
/// 让上层的类型/范围校验去报错，这里不越权。
VideoBudgetSnap? snapVideoSizeToBudget(int width, int height,
    {int budget = kVideoPixelBudgetDefault}) {
  if (width <= 0 || height <= 0) return null;
  final px = width * height;
  if (px <= budget) return null;
  // 先按面积比等缩，再把宽吸附到不超过它的最大档位，高按原比例重算取偶。
  final scale = budget / px;
  final scaledW = width * scale;
  var tier = kVideoWidthTiers.first;
  for (final t in kVideoWidthTiers) {
    if (t <= scaledW) {
      tier = t;
    } else {
      break;
    }
  }
  // 极端长条（如 3000×100）等缩后宽小于最小档时，钳到最小档，别给出 0 宽。
  // 对齐到 16 的倍数（不是"随便取个偶数"）：MiniMax H3 的 latent 下采按 16 计，
  // 非对齐尺寸要么被服务端悄悄改、要么白跑一截。
  int align16(int v) => (v ~/ 16) * 16;
  var w = align16(tier);
  var h = align16((w * height / width).round());
  if (w < 16 || h < 16) {
    w = kVideoWidthTiers.first;
    h = kVideoWidthTiers.first;
  }
  return VideoBudgetSnap(
    width: w,
    height: h,
    requestedWidth: width,
    requestedHeight: height,
    requestedPixels: px,
  );
}

/// 一次预算吸附的结果（带着"请求值"，因为告警必须把原值说出来）。
class VideoBudgetSnap {
  const VideoBudgetSnap({
    required this.width,
    required this.height,
    required this.requestedWidth,
    required this.requestedHeight,
    required this.requestedPixels,
  });

  final int width;
  final int height;
  final int requestedWidth;
  final int requestedHeight;
  final int requestedPixels;

  int get pixels => width * height;

  /// 给模型/用户看的那句话。**它是 UI 文案**，被模型照抄，所以必须：
  /// 说清原值、新值、为什么、以及"想要原尺寸该怎么办"。
  String describe() =>
      '视频尺寸从 ${requestedWidth}×$requestedHeight（$requestedPixels 像素）收到 '
      '$width×$height（$pixels 像素）：16G 单卡上等待时间基本由像素量决定'
      '（5060 Ti 实测：768×512 ≈ 246 秒，1216×832 ≈ 812 秒，1216×832 用 NVFP4 会'
      '直接卡死）；权重量化省不了时间，省的是显存。要原尺寸就在媒体面板把该工作流的'
      '预算调大，或直接换一台大显存机器。';

  @override
  String toString() => describe();
}
