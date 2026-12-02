// 媒体调度器单测（全离线，一条真请求都不发）。
//
// 为什么值得单独钉死：resolve 是"这次生成到底用哪台后端、哪条配方"的唯一裁决点。
// 它一旦**静默回落**（用户点名 A 机器，A 坏了悄悄换 B），产出的东西风格完全不同
// 却没人报错——这是最难排查的一类 bug，比直接失败恶劣得多。所以每条回落路径
// 都必须在这里以"报错 + 中文下一步动作"的形式钉住。
//
// 另一组重点是口令判据（parseMediaSlash）：斜杠命令误伤过真实输入，历史回归
// 的重点就是"该劫持的劫持、不该劫持的一个都不许碰"。
import 'package:test/test.dart';
import 'package:tongyi_lite/services/media_dispatcher.dart';

MediaBackend backend(
  String id, {
  MediaBackendKind kind = MediaBackendKind.comfyui,
  bool enabled = true,
  String baseUrl = 'http://10.0.0.9:8188',
  List<MediaCapability> capabilities = const [
    MediaCapability.image,
    MediaCapability.music,
    MediaCapability.video,
  ],
}) =>
    MediaBackend(
      id: id,
      name: id,
      kind: kind,
      baseUrl: baseUrl,
      enabled: enabled,
      capabilities: capabilities,
    );

MediaWorkflow workflow(
  String id,
  MediaKind kind,
  String backendId, {
  bool isDefault = false,
  bool enabled = true,
  String name = '',
}) =>
    MediaWorkflow(
      id: id,
      name: name.isEmpty ? id : name,
      backendId: backendId,
      kind: kind,
      isDefault: isDefault,
      enabled: enabled,
    );

MediaDispatcher dispatcherWith(MediaSettingsSnapshot snap) =>
    MediaDispatcher()..settingsLoader = () async => snap;

void main() {
  // 自动选配方：**能提交的优先于出厂空壳**。
  // 出厂播种的三条「默认」配方是**没有节点图的占位**（我们刻意不随包发模板——没有
  // 一份能通用到别人机器上的图）。若按列表顺序"第一条默认先赢"，用户好不容易贴好
  // JSON 的真配方会被空壳抢掉，表现为"配了半天还是提示没有节点图"。
  test('占位空壳不得抢走用户配好的真配方（两条都标默认）', () async {
    final placeholder = workflow('seed_img', MediaKind.image, 'b1',
        isDefault: true, name: '出图 · 默认'); // 占位：无图无预设
    final real = MediaWorkflow(
      id: 'user_img',
      name: '我的出图',
      backendId: 'b1',
      kind: MediaKind.image,
      isDefault: true,
      workflowJson: const {
        '4': {'class_type': 'CLIPTextEncode', 'inputs': {'text': ''}},
      },
      argBindings: const {
        'prompt': [
          ['4', 'text']
        ]
      },
    );
    final d = dispatcherWith(MediaSettingsSnapshot(
      backends: [backend('b1', capabilities: const [MediaCapability.image])],
      workflows: [placeholder, real], // 占位**故意排在前面**，逼出排序偏好
    ));
    final r = await d.resolve(kind: MediaKind.image);
    expect(r.ok, isTrue);
    expect(r.workflow?.id, 'user_img',
        reason: '都标默认时必须选真能提交的那条');
  });

  test('只剩空壳时仍要选中它（过滤逻辑不许把唯一候选丢掉）', () async {
    final d = dispatcherWith(MediaSettingsSnapshot(
      backends: [backend('b1', capabilities: const [MediaCapability.image])],
      workflows: [workflow('seed_img', MediaKind.image, 'b1', isDefault: true)],
    ));
    final r = await d.resolve(kind: MediaKind.image);
    expect(r.workflow?.id, 'seed_img');
  });


  group('resolve：不许静默回落', () {
    test('一个后端都没有 → 报错并指出入口（左栏媒体后端）', () async {
      final d = dispatcherWith(const MediaSettingsSnapshot());
      final r = await d.resolve(kind: MediaKind.image);
      expect(r.ok, isFalse);
      expect(r.error, contains('还没有配置任何媒体后端'));
      expect(r.error, contains('媒体后端'));
    });

    test('settingsLoader 没接线 → 等同未配置，不抛异常', () async {
      final r = await MediaDispatcher().resolve(kind: MediaKind.image);
      expect(r.ok, isFalse);
      expect(r.error, contains('还没有配置任何媒体后端'));
    });

    test('settingsLoader 抛异常 → 兜底成未配置（绝不让口令崩在解析上）', () async {
      final d = MediaDispatcher()
        ..settingsLoader = () async => throw StateError('炸了');
      final r = await d.resolve(kind: MediaKind.image);
      expect(r.ok, isFalse);
      expect(r.error, contains('还没有配置任何媒体后端'));
    });

    test('显式点名的后端不存在 → 报错，绝不换一台顶上', () async {
      final d = dispatcherWith(MediaSettingsSnapshot(backends: [
        backend('a'),
      ], workflows: [
        workflow('wf', MediaKind.image, 'a'),
      ]));
      final r = await d.resolve(kind: MediaKind.image, backendId: 'ghost');
      expect(r.ok, isFalse);
      expect(r.error, contains('找不到后端'));
      expect(r.backend, isNull);
    });

    test('显式点名的后端被停用 → 报错并提示开开关，不回落可用后端', () async {
      final d = dispatcherWith(MediaSettingsSnapshot(backends: [
        backend('a', enabled: false),
        backend('b'),
      ], workflows: [
        workflow('wf', MediaKind.image, 'b'),
      ]));
      final r = await d.resolve(kind: MediaKind.image, backendId: 'a');
      expect(r.ok, isFalse);
      expect(r.error, contains('已被停用'));
      expect(r.backend, isNull, reason: '停用了还悄悄用 b 就是静默回落');
    });

    test('显式点名的后端没声明该介质能力 → 报错并给出勾选指引', () async {
      final d = dispatcherWith(MediaSettingsSnapshot(backends: [
        backend('a', capabilities: const [MediaCapability.image]),
      ], workflows: [
        workflow('wf', MediaKind.video, 'a'),
      ]));
      final r = await d.resolve(kind: MediaKind.video, backendId: 'a');
      expect(r.ok, isFalse);
      expect(r.error, contains('没有声明支持'));
      expect(r.error, contains('视频'));
    });

    test('选中的后端地址为空 → 报错并给出默认端口指引', () async {
      final d = dispatcherWith(MediaSettingsSnapshot(backends: [
        backend('a', baseUrl: ''),
      ], workflows: [
        workflow('wf', MediaKind.image, 'a'),
      ]));
      final r = await d.resolve(kind: MediaKind.image);
      expect(r.ok, isFalse);
      expect(r.error, contains('还没填服务地址'));
      expect(r.error, contains(kComfyuiDefaultPortLabel));
    });

    test('有后端但该介质没有工作流 → 后端可解析、工作流缺失要报错', () async {
      final d = dispatcherWith(MediaSettingsSnapshot(backends: [
        backend('a'),
      ]));
      final r = await d.resolve(kind: MediaKind.music);
      expect(r.ok, isFalse);
      expect(r.backend, isNotNull, reason: '后端信息要带回去供上层展示');
      expect(r.error, contains('还没有'));
      expect(r.error, contains('音乐'));
    });
  });

  group('resolve：选择次序', () {
    test('默认工作流优先，且只在同介质内挑', () async {
      final d = dispatcherWith(MediaSettingsSnapshot(backends: [
        backend('a'),
      ], workflows: [
        workflow('img_other', MediaKind.image, 'a'),
        workflow('img_default', MediaKind.image, 'a', isDefault: true),
        workflow('mus_default', MediaKind.music, 'a', isDefault: true),
      ]));
      final r = await d.resolve(kind: MediaKind.image);
      expect(r.ok, isTrue);
      expect(r.workflow!.id, 'img_default');
    });

    test('一条默认都没标 → 退到该介质第一条（不能挑到别的介质去）', () async {
      final d = dispatcherWith(MediaSettingsSnapshot(backends: [
        backend('a'),
      ], workflows: [
        workflow('mus1', MediaKind.music, 'a'),
        workflow('img1', MediaKind.image, 'a'),
        workflow('img2', MediaKind.image, 'a'),
      ]));
      final r = await d.resolve(kind: MediaKind.image);
      expect(r.ok, isTrue);
      expect(r.workflow!.id, 'img1');
    });

    test('workflowId 指名跨介质 → 报错并列出该介质可用配方', () async {
      final d = dispatcherWith(MediaSettingsSnapshot(backends: [
        backend('a'),
      ], workflows: [
        workflow('img1', MediaKind.image, 'a', name: '海报'),
        workflow('mus1', MediaKind.music, 'a'),
      ]));
      final r = await d.resolve(kind: MediaKind.image, workflowId: 'mus1');
      expect(r.ok, isFalse);
      expect(r.error, contains('找不到工作流'));
      expect(r.error, contains('海报'), reason: '得告诉用户有什么可选');
    });

    test('workflowId 指向的后端坏了 → 报错，不改用别的后端', () async {
      final d = dispatcherWith(MediaSettingsSnapshot(backends: [
        backend('a', enabled: false),
        backend('b'),
      ], workflows: [
        workflow('wf', MediaKind.image, 'a'),
      ]));
      final r = await d.resolve(kind: MediaKind.image, workflowId: 'wf');
      expect(r.ok, isFalse);
      expect(r.error, contains('已被停用'));
      expect(r.backend?.id, isNot('b'));
    });

    test('后端可按**名字**点名（模型看到的是名字，不该逼用户背 UUID）', () async {
      final d = dispatcherWith(MediaSettingsSnapshot(backends: [
        backend('cb_1'),
        backend('cb_2'),
      ], workflows: [
        workflow('wf', MediaKind.image, 'cb_1'),
      ]));
      final r = await d.resolve(kind: MediaKind.image, backendId: 'cb_2');
      expect(r.ok, isTrue);
      expect(r.backend!.id, 'cb_2');
      // 名字比对宽容大小写与首尾空格（模型常把"ComfyUI（本机 GPU）"写成小写）。
      final r2 = await d.resolve(kind: MediaKind.image, backendId: '  CB_2  ');
      expect(r2.backend!.id, 'cb_2');
    });

    test('工作流可按名字指名（"换张海报风格"要能落到具体配方）', () async {
      final d = dispatcherWith(MediaSettingsSnapshot(backends: [
        backend('a'),
      ], workflows: [
        workflow('wf1', MediaKind.image, 'a', name: '海报·竖版'),
        workflow('wf2', MediaKind.image, 'a', name: '头像·方图'),
      ]));
      final r = await d.resolve(kind: MediaKind.image, workflowId: '头像·方图');
      expect(r.ok, isTrue);
      expect(r.workflow!.id, 'wf2');
    });

    // 真机 K90（2026-12-01）实锤：模型照着工具 description 抄工作流名，抄成了
    // 「MiniMax H3 图生视频」（把括号补充说明整段丢了）。命名越像说明书（§22.4 靠
    // 命名引导选型），回传丢字的概率越高 —— 所以放宽"排版"、不放宽"内容"。
    test('模型抄漏括号补充说明仍能命中（唯一命中才宽容）', () async {
      final d = dispatcherWith(MediaSettingsSnapshot(backends: [
        backend('a'),
      ], workflows: [
        workflow('wf_i2v', MediaKind.video, 'a',
            name: 'MiniMax H3 图生视频（需入参图做首帧）'),
        workflow('wf_av', MediaKind.video, 'a',
            name: 'MiniMax H3 短片（纯文生视频·不吃入参图·自带音轨）'),
      ]));
      final r = await d.resolve(kind: MediaKind.video, workflowId: 'MiniMax H3 图生视频');
      expect(r.ok, isTrue, reason: r.error);
      expect(r.workflow!.id, 'wf_i2v');
      // 空格/全角括号差异同样不敏感
      final r2 = await d.resolve(
          kind: MediaKind.video, workflowId: 'MiniMax  H3 图生视频 (需入参图做首帧)');
      expect(r2.workflow!.id, 'wf_i2v', reason: r2.error);
    });

    test('宽容匹配只认唯一命中：像两条就报歧义，绝不替模型挑', () async {
      final d = dispatcherWith(MediaSettingsSnapshot(backends: [
        backend('a'),
      ], workflows: [
        workflow('wf_i2v', MediaKind.video, 'a',
            name: 'MiniMax H3 图生视频（需入参图做首帧）'),
        workflow('wf_av', MediaKind.video, 'a',
            name: 'MiniMax H3 短片（纯文生视频·不吃入参图·自带音轨）'),
      ]));
      // 「MiniMax H3」是两条的共同前缀 ⇒ 前缀宽容会同时撞上，必须拒绝而不是先赢。
      final r = await d.resolve(kind: MediaKind.video, workflowId: 'MiniMax H3');
      expect(r.ok, isFalse, reason: '共同前缀像两条，不能先命中先赢');
      expect(r.error, contains('不敢替我挑'));
      expect(r.error, contains('MiniMax H3 短片（纯文生视频·不吃入参图·自带音轨）'),
          reason: '要把完整名字吐回去，模型照抄就能自救');
      // 短到几乎必然撞车的输入（模型真会只回传「Mini」）也**不许猜**；
      // 此时"列出候选"比"找不到"更有用，所以两条都接受，但绝不能 resolve 成功。
      final r2 = await d.resolve(kind: MediaKind.video, workflowId: 'Mini');
      expect(r2.ok, isFalse, reason: '短前缀太容易撞车，不伺候');
      expect(r2.error, anyOf(contains('不敢替我挑'), contains('找不到工作流')));
    });

    test('完全对不上时报错要列出完整名字并提醒"原样照抄"', () async {
      final d = dispatcherWith(MediaSettingsSnapshot(backends: [
        backend('a'),
      ], workflows: [
        workflow('wf1', MediaKind.image, 'a', name: 'MiniMax H3 出图'),
      ]));
      final r = await d.resolve(kind: MediaKind.image, workflowId: '画一张');
      expect(r.error, contains('找不到工作流'));
      expect(r.error, contains('MiniMax H3 出图'));
      expect(r.error, contains('原样照抄'));
    });

    test('后端名写错 → 报错里列出现有名字（模型据此能改对再来一次）', () async {
      final d = dispatcherWith(MediaSettingsSnapshot(backends: [
        backend('5060Ti 工作站'),
      ], workflows: [
        workflow('wf', MediaKind.image, '5060Ti 工作站'),
      ]));
      final r = await d.resolve(kind: MediaKind.image, backendId: '5070Ti');
      expect(r.ok, isFalse);
      expect(r.error, contains('找不到后端'));
      expect(r.error, contains('5060Ti 工作站'), reason: '得把候选摆出来');
    });

    test('多后端可选时 ComfyUI 排在前（主接入优先）', () async {
      final d = dispatcherWith(MediaSettingsSnapshot(backends: [
        backend('u', kind: MediaBackendKind.unsloth),
        backend('g', kind: MediaBackendKind.generic),
        backend('c', kind: MediaBackendKind.comfyui),
      ], workflows: [
        workflow('wf', MediaKind.image, 'no-such-backend-so-fallback'),
      ]));
      final r = await d.resolve(kind: MediaKind.image);
      expect(r.ok, isTrue);
      expect(r.backend!.id, 'c');
    });

    test('只有不支持该介质的后端 → 报错文案点出每台的支持情况', () async {
      final d = dispatcherWith(MediaSettingsSnapshot(backends: [
        backend('c', capabilities: const [MediaCapability.image]),
      ]));
      final r = await d.resolve(kind: MediaKind.video);
      expect(r.ok, isFalse);
      expect(r.error, contains('没有后端支持'));
      expect(r.error, contains('不支持'));
    });
  });

  group('resolve：停用开关（后端与工作流同一条规矩）', () {
    // 「今天别用这条」的正确姿势是**关掉**，不是删掉：节点图动辄十几万字符，删了
    // 要重贴。停用必须同时做到两件事，缺一条功能就是残的：
    //  ① 自动选型彻底看不见它（含"它是默认"的情况 —— 默认只在启用的池子里称第一）；
    //  ② 显式点名它时报错要说"它被关了 + 去哪儿开回来"，绝不能说"找不到" ——
    //    后者会把人逼着去找一条根本没删的配方，然后以为自己把配置弄丢了。
    MediaWorkflow fillable(String id, String backendId,
            {MediaKind kind = MediaKind.image,
            bool isDefault = false,
            bool enabled = true,
            String? name}) =>
        MediaWorkflow(
          id: id,
          name: name ?? '$id 真配方',
          backendId: backendId,
          kind: kind,
          isDefault: isDefault,
          enabled: enabled,
          workflowJson: const {
            '4': {'class_type': 'CLIPTextEncode', 'inputs': {'text': ''}},
          },
          argBindings: const {
            'prompt': [
              ['4', 'text']
            ]
          },
        );

    test('停用的默认空壳让位，启用的真配方顶上（停用即让位，配置留着）', () async {
      final placeholder = workflow('seed_img', MediaKind.image, 'b1',
          isDefault: true, enabled: false, name: '出图 · 默认');
      final real = fillable('user_img', 'b1'); // 非默认，但能提交
      final d = dispatcherWith(MediaSettingsSnapshot(
        backends: [backend('b1', capabilities: const [MediaCapability.image])],
        workflows: [placeholder, real],
      ));
      final r = await d.resolve(kind: MediaKind.image);
      expect(r.ok, isTrue);
      expect(r.workflow?.id, 'user_img',
          reason: '把那条出厂空壳停用掉，就该轮到真配方 —— 这正是用户要的灵活');
    });

    test('都启用时，该介质的 default 是最高优先级（哪怕排在后面）', () async {
      final plain = fillable('plain', 'b1', name: '备选配方');
      final star = fillable('star', 'b1', isDefault: true, name: '我的默认出图');
      final d = dispatcherWith(MediaSettingsSnapshot(
        backends: [backend('b1', capabilities: const [MediaCapability.image])],
        workflows: [plain, star], // 默认故意排后面，逼它靠 isDefault 而不是靠顺序赢
      ));
      final r = await d.resolve(kind: MediaKind.image);
      expect(r.workflow?.id, 'star',
          reason: '用户点"设为该介质的默认"要的就是这条先跑，顺序不许抢');
    });

    test('该介质配方全被停用 → 点名它们并给出开回路径', () async {
      final d = dispatcherWith(MediaSettingsSnapshot(
        backends: [backend('b1', capabilities: const [MediaCapability.image])],
        workflows: [
          fillable('a', 'b1', name: '海报出图', enabled: false),
          fillable('b', 'b1', name: '证件照', enabled: false),
        ],
      ));
      final r = await d.resolve(kind: MediaKind.image);
      expect(r.ok, isFalse);
      expect(r.error, contains('都被停用了'));
      expect(r.error, allOf(contains('海报出图'), contains('证件照')),
          reason: '得说清是哪几条被关了，别让人去列表里逐条找');
      expect(r.error, contains('启用这条'));
    });

    test('显式点名一条停用的配方 → 报"已被停用"，不许报"找不到"', () async {
      final d = dispatcherWith(MediaSettingsSnapshot(
        backends: [backend('b1', capabilities: const [MediaCapability.image])],
        workflows: [
          fillable('off', 'b1', name: '我的海报', enabled: false),
          fillable('on', 'b1', name: '能用的那条'),
        ],
      ));
      final r = await d.resolve(kind: MediaKind.image, workflowId: '我的海报');
      expect(r.ok, isFalse);
      expect(r.error, contains('已被停用'));
      expect(r.error, isNot(contains('找不到')),
          reason: '配方还在面板里，报"找不到"等于说用户把配置弄丢了');
      expect(r.error, contains('启用这条'));
      expect(r.error, contains('能用的那条'), reason: '顺手给出可替代的启用项');
    });

    test('前缀截断命中停用的那条，同样报停用（两轮匹配对停用池同样生效）', () async {
      final d = dispatcherWith(MediaSettingsSnapshot(
        backends: [backend('b1', capabilities: const [MediaCapability.image])],
        workflows: [
          fillable('off', 'b1', name: 'MiniMax H3 图生视频（需入参图做首帧）',
              kind: MediaKind.video, enabled: false),
        ],
      ));
      final r = await d.resolve(
          kind: MediaKind.video, workflowId: 'MiniMax H3 图生视频');
      expect(r.error, contains('已被停用'), reason: '模型截断回传的引用也要落到"停用"这条路径');
    });

    test('停用池里撞上多条仍报歧义，不许降级成"停用第一条像的"', () async {
      final d = dispatcherWith(MediaSettingsSnapshot(
        backends: [backend('b1', capabilities: const [MediaCapability.image])],
        workflows: [
          fillable('off1', 'b1', name: 'MiniMax H3 短片（竖版）',
              kind: MediaKind.video, enabled: false),
          fillable('off2', 'b1', name: 'MiniMax H3 短片（横版）',
              kind: MediaKind.video, enabled: false),
        ],
      ));
      final r = await d.resolve(kind: MediaKind.video, workflowId: 'MiniMax H3 短片');
      expect(r.error, contains('同时像'), reason: '歧义必须继续让用户二选一，不许猜');
    });

    test('停用的配方连它指向的悬空后端都不该冒出来（等于不存在）', () async {
      final d = dispatcherWith(MediaSettingsSnapshot(
        backends: [backend('b1', capabilities: const [MediaCapability.image])],
        workflows: [
          workflow('ghost', MediaKind.image, '已删掉的后端',
              isDefault: true, enabled: false, name: '悬空默认'),
          fillable('live', 'b1', name: '正常配方'),
        ],
      ));
      final r = await d.resolve(kind: MediaKind.image);
      expect(r.ok, isTrue, reason: '停用的悬空条目不该把整条链路拖成报错');
      expect(r.workflow?.id, 'live');
    });

    test('支持该介质的后端全被停用 → 说"都被停用"并指向 ⋮，不许混成"没有后端支持"', () async {
      // 不挂配方来测这条：配方绑着那台停用后端时，**更具体的**"配方绑定的后端已被停用"
      // 会先冒出来（那条另有用例钉着）。这里要验的是"没有可自动挑的后端"这一路的文案。
      final d = dispatcherWith(MediaSettingsSnapshot(
        backends: [
          backend('b1', enabled: false, capabilities: const [MediaCapability.image]),
        ],
      ));
      final r = await d.resolve(kind: MediaKind.image);
      expect(r.error, contains('都被停用了'), reason: '勾能力是对的，只是开关被关了 —— 报错得分开');
      expect(r.error, isNot(contains('没有后端支持')),
          reason: '说"没有后端支持"会让人去翻能力勾选，真正的原因是他把 ComfyUI 关了');
      expect(r.error, contains('启用这台'));
    });

    test('显式点名停用的后端 → 报错指向 ⋮ 里的启用这台', () async {
      final d = dispatcherWith(MediaSettingsSnapshot(
        backends: [
          backend('b1', enabled: false, capabilities: const [MediaCapability.image]),
        ],
        workflows: [fillable('a', 'b1', name: '海报出图')],
      ));
      final r = await d.resolve(kind: MediaKind.image, backendId: 'b1');
      expect(r.error, contains('已被停用'));
      expect(r.error, contains('启用这台'));
    });
  });

  group('超时与忙碌状态', () {
    test('jobTimeoutFor 与被选中后端同源（工具层与服务层预算一致）', () async {
      final d = dispatcherWith(MediaSettingsSnapshot(backends: [
        backend('a'),
      ], workflows: [
        workflow('wf', MediaKind.video, 'a'),
      ]));
      expect(await d.jobTimeoutFor(MediaKind.video), const Duration(minutes: 20));
      expect(await d.jobTimeoutFor(MediaKind.image), const Duration(minutes: 5));
      expect(await d.jobTimeoutFor(MediaKind.music), const Duration(minutes: 10));
    });

    test('解析失败也要给超时（工具注册期不能因为没配后端就崩）', () async {
      final d = dispatcherWith(const MediaSettingsSnapshot());
      expect(await d.jobTimeoutFor(MediaKind.video), const Duration(minutes: 20));
    });

    test('cancelAll 复位 busy；cancelActiveForKind 有任务才返回 true', () async {
      final d = dispatcherWith(const MediaSettingsSnapshot());
      expect(d.busy, isFalse);
      expect(d.cancelActiveForKind(MediaKind.image), isFalse,
          reason: '没有在飞任务时不许谎报"已取消"');
      d.activeKind = MediaKind.video;
      expect(d.busy, isTrue);
      d.cancelAll();
      expect(d.activeKind, isNull);
      expect(d.busy, isFalse);
    });
  });

  group('parseMediaSlash：该劫持的劫持，不该劫持的一个不碰', () {
    test('/图 /乐 /视 与英文名都认', () {
      expect(parseMediaSlash('/图 一只柴犬')!.kind, MediaKind.image);
      expect(parseMediaSlash('/图片 一只柴犬')!.kind, MediaKind.image);
      expect(parseMediaSlash('/image a shiba')!.kind, MediaKind.image);
      expect(parseMediaSlash('/乐 暖音')!.kind, MediaKind.music);
      expect(parseMediaSlash('/music lofi')!.kind, MediaKind.music);
      expect(parseMediaSlash('/视 推镜')!.kind, MediaKind.video);
      expect(parseMediaSlash('/video zoom in')!.kind, MediaKind.video);
    });

    test('token 大小写混写也认（/IMAGE）', () {
      expect(parseMediaSlash('/IMAGE a cat')!.kind, MediaKind.image);
    });

    test('prompt 与 flags 分离，flags 原样留给工具层', () {
      final c = parseMediaSlash('/图 一只柴犬 --seed 7 --size 1024x1024')!;
      expect(c.prompt, '一只柴犬');
      expect(c.flags, '--seed 7 --size 1024x1024');
    });

    test('prompt 里出现 -- 但不是尾部参数串时不被腰斩', () {
      // `--` 前必须有空白才算参数串起点；紧贴文字的破折号属提示词内容。
      final c = parseMediaSlash('/图 赛博朋克--霓虹')!;
      expect(c.prompt, '赛博朋克--霓虹');
      expect(c.flags, '');
    });

    test('光杆口令不劫持（交回模型正常回答）', () {
      expect(parseMediaSlash('/图'), isNull);
      expect(parseMediaSlash('/图   '), isNull);
      expect(parseMediaSlash('/image'), isNull);
    });

    test('token 后紧跟 ASCII 的是别的命令，不是媒体口令', () {
      expect(parseMediaSlash('/imagegen me'), isNull);
      expect(parseMediaSlash('/images 一堆'), isNull,
          reason: '/image 后紧跟 g 说明是别的斜杠命令');
    });

    test('非 / 开头 / null / 空串一律放行', () {
      expect(parseMediaSlash('帮我画一只柴犬'), isNull);
      expect(parseMediaSlash('  '), isNull);
      expect(parseMediaSlash(null), isNull);
    });

    test('句中出现的 /图 不算命令（只认串首）', () {
      expect(parseMediaSlash('看看 /图 这张'), isNull);
    });

    test('前缀最长优先：/图片 不会被 /图 吃掉一个字', () {
      final c = parseMediaSlash('/图片 一只柴犬')!;
      expect(c.prompt, '一只柴犬', reason: '曾经会把「片」留在 prompt 开头');
    });
  });
}
