// 媒体契约单测（lib/models/media_backend.dart 是**唯一真源**，这里的用例就是
// 真源的验收标准）。
//
// 为什么这些必须钉在契约层而不是服务层：前缀路由（imggen_/musgen_/vidgen_）与
// 溯源串格式被存储、渲染、口令、工具四处同时消费；真源一改，四个消费方必须同步，
// 任何一处漏改都表现为"卡片渲染不出来 / 溯源串缺字段"这种诡异回归。服务层测试
// 只验各自的 HTTP/节点图行为，跨消费方的约定在这里验。
import 'package:test/test.dart';
import 'package:tongyi_lite/models/media_backend.dart';

void main() {
  group('介质名与前缀：单真源', () {
    test('name/label 往返一致（存储里存的是 name，不能靠 label 反解）', () {
      for (final k in MediaKind.values) {
        expect(mediaKindFromName(mediaKindName(k)), k);
        expect(mediaKindName(k).contains(' '), isFalse,
            reason: 'name 要能安全进 JSON 与 id');
      }
      expect(mediaKindFromName('nonsense'), isNull);
    });

    test('前缀表三条齐备且互不为前缀', () {
      expect(kMediaIdPrefix.length, MediaKind.values.length);
      final prefixes = kMediaIdPrefix.values.toList();
      for (final a in prefixes) {
        for (final b in prefixes) {
          if (a == b) continue;
          expect(a.startsWith(b), isFalse, reason: '$a 是 $b 的前缀会让路由二义');
        }
      }
      expect(kMediaIdPrefix[MediaKind.image], 'imggen_');
      expect(kMediaIdPrefix[MediaKind.music], 'musgen_');
      expect(kMediaIdPrefix[MediaKind.video], 'vidgen_');
    });

    test('isMediaCardId 只认三种前缀，普通消息与用户上传图不误判', () {
      expect(isMediaCardId('imggen_conv_1'), isTrue);
      expect(isMediaCardId('musgen_conv_1'), isTrue);
      expect(isMediaCardId('vidgen_conv_1'), isTrue);
      expect(isMediaCardId('imggen'), isFalse, reason: '缺下划线不算');
      expect(isMediaCardId('user_upload_1'), isFalse);
      expect(isMediaCardId(''), isFalse);
      expect(isMediaCardId('IMGGEN_1'), isFalse, reason: '大小写敏感，别自作聪明');
    });

 });

  group('后端对象：能力、超时、地址', () {
    MediaBackend mk(
      MediaBackendKind kind,
      List<MediaCapability> caps, {
      String baseUrl = 'http://h:8188/',
    }) =>
        MediaBackend(
            id: 'b',
            name: 'b',
            kind: kind,
            baseUrl: baseUrl,
            capabilities: caps);

    test('supports 由显式能力决定（没勾就不许被选中）', () {
      final b = mk(MediaBackendKind.comfyui, const [MediaCapability.image]);
      expect(b.supports(MediaKind.image), isTrue);
      expect(b.supports(MediaKind.music), isFalse);
      expect(b.supports(MediaKind.video), isFalse);
    });

    test('任务超时：图 5 分 / 乐 10 分 / 视 20 分（与工具声明同源）', () {
      final b = mk(MediaBackendKind.comfyui, const []);
      expect(b.jobTimeoutFor(MediaKind.image), const Duration(minutes: 5));
      expect(b.jobTimeoutFor(MediaKind.music), const Duration(minutes: 10));
      expect(b.jobTimeoutFor(MediaKind.video), const Duration(minutes: 20));
    });

    test('effectiveBaseUrl 去尾斜杠（拼 /prompt 会变成 //prompt 的服务不在少数）', () {
      expect(mk(MediaBackendKind.comfyui, const []).effectiveBaseUrl,
          'http://h:8188');
      expect(
          mk(MediaBackendKind.comfyui, const [],
                  baseUrl: 'http://h:8188///')
              .effectiveBaseUrl,
          'http://h:8188');
      expect(
          mk(MediaBackendKind.comfyui, const [], baseUrl: '   ')
              .effectiveBaseUrl,
          isEmpty);
    });
  });

  group('MediaGenArgs.toValues：null 不占位', () {
    test('未给的参数不出现在 values 里（否则会把节点刷成 null）', () {
      final v = const MediaGenArgs(prompt: 'a cat').toValues();
      expect(v['prompt'], 'a cat');
      for (final k in ['seed', 'width', 'height', 'steps', 'cfg', 'duration', 'fps', 'count', 'negative', 'lyrics']) {
        expect(v.containsKey(k), isFalse, reason: '$k 未给却进了 values');
      }
    });

    test('给了的参数类型原样（int 不漂成 String、duration 键名是 duration）', () {
      final v = const MediaGenArgs(
        prompt: 'x',
        seed: 7,
        width: 512,
        height: 768,
        steps: 4,
        cfg: 1.5,
        durationSec: 30,
        fps: 8,
        count: 2,
        negative: 'blurry',
        lyrics: 'la la',
      ).toValues();
      expect(v['seed'], 7);
      expect(v['seed'], isA<int>());
      expect(v['cfg'], 1.5);
      expect(v['cfg'], isA<double>());
      expect(v['duration'], 30);
      expect(v['fps'], 8);
      expect(v['count'], 2);
      expect(v['negative'], 'blurry');
      expect(v['lyrics'], 'la la');
    });
  });

  group('溯源串 traceLine：卡片的照妖镜', () {
    test('图片全字段按固定格式拼', () {
      const r = MediaGenResult(
        paths: ['/x.png'],
        kind: MediaKind.image,
        backendId: 'c',
        model: 'qwen-image',
        size: '1024x1024',
        seed: 123,
        ms: 12300,
      );
      expect(r.traceLine('一只柴犬'),
          '🎨 生图（qwen-image · 1024x1024 · seed 123 · 12.3s）：一只柴犬');
    });

    test('视频带 fps 与时长，音乐带时长', () {
      const v = MediaGenResult(
          paths: ['/x.mp4'],
          kind: MediaKind.video,
          backendId: 'c',
          durationSec: 4.0,
          fps: 8,
          ms: 200000);
      expect(v.traceLine('推镜'), contains('🎬 生视频'));
      expect(v.traceLine('推镜'), contains('4.0s'));
      expect(v.traceLine('推镜'), contains('8fps'));
      const m = MediaGenResult(
          paths: ['/x.mp3'],
          kind: MediaKind.music,
          backendId: 'c',
          durationSec: 30.5);
      expect(m.traceLine('暖音'), startsWith('🎵 生乐（30.5s）：暖音'));
    });

    test('什么溯源都没有 → 只剩头与提示词（不出现空括号）', () {
      const r = MediaGenResult(
          paths: ['/x.png'], kind: MediaKind.image, backendId: 'c');
      expect(r.traceLine('猫'), '🎨 生图：猫');
    });
  });

  group('错误分型：isTransient 决定"能不能再试一次"', () {
    test('瞬态类可重试一次', () {
      for (final k in [
        MediaGenErrorKind.unreachable,
        MediaGenErrorKind.timeout,
        MediaGenErrorKind.serverBusy,
      ]) {
        expect(MediaGenException(k, 'x').isTransient, isTrue, reason: '$k 应可重试');
      }
    });

    test('配置/权限/工作流/解码类不可重试（重试只是浪费 20 分钟）', () {
      for (final k in [
        MediaGenErrorKind.notConfigured,
        MediaGenErrorKind.unauthorized,
        MediaGenErrorKind.workflow,
        MediaGenErrorKind.decode,
        MediaGenErrorKind.cancelled,
      ]) {
        expect(MediaGenException(k, 'x').isTransient, isFalse, reason: '$k 不该重试');
      }
    });

    test('错误消息必须自带下一步（用户看得懂的中文指引）', () {
      final e = MediaGenException(MediaGenErrorKind.unauthorized, '401 未授权');
      expect(e.toString(), contains('401'));
      expect(e.message, isNotEmpty);
    });
  });

  group('ComfyUI 工作流：解析、发现、填值', () {
    test('UI 格式（带 nodes/links）必须报错并教用户怎么导 API 格式', () {
      final r = parseComfyuiWorkflow(
          '{"nodes":[{"id":1}],"links":[],"groups":[]}');
      expect(r.ok, isFalse);
      expect(r.error, isNotNull);
      expect(r.error, contains('API'));
    });

    test('空串 / 非法 JSON / 顶层不是对象 → 都是解析失败而不是崩', () {
      expect(parseComfyuiWorkflow('').ok, isFalse);
      expect(parseComfyuiWorkflow('{').ok, isFalse);
      expect(parseComfyuiWorkflow('[]').ok, isFalse);
      expect(parseComfyuiWorkflow('"x"').ok, isFalse);
    });

    test('API 格式解析成功且节点 id 保留为字符串键', () {
      final r = parseComfyuiWorkflow(
          '{"1":{"class_type":"CLIPTextEncode","inputs":{"text":"hi"}}}');
      expect(r.ok, isTrue);
      expect(r.graph!.keys, contains('1'));
      expect(r.graph!['1']['class_type'], 'CLIPTextEncode');
    });

    test('填值保留 JSON 类型：int 不能变 "1024"、bool 不能变 "true"', () {
      final r = parseComfyuiWorkflow(
          '{"3":{"class_type":"KSampler","inputs":{"seed":0,"steps":20,'
          '"denoise":1.0,"cycle":false}}}');
      final filled = fillComfyuiWorkflow(r.graph!, {
        'seed': [
          ['3', 'seed']
        ],
        'steps': [
          ['3', 'steps']
        ],
        'width': [
          ['3', 'denoise']
        ],
      }, {'seed': '123', 'steps': '4', 'width': 512});
      expect(filled.ok, isTrue, reason: filled.error ?? '');
      final inputs = filled.graph!['3']['inputs'] as Map;
      expect(inputs['seed'], 123);
      expect(inputs['seed'], isA<int>(), reason: 'ComfyUI 收到字符串会静默忽略');
      expect(inputs['steps'], 4);
      expect(inputs['steps'], isA<int>());
      expect(inputs['denoise'], 512);
      expect(inputs['cycle'], false, reason: '没绑定的节点输入不许被改');
      expect(filled.applied.keys, containsAll(<String>['seed', 'steps', 'width']));
      expect(filled.applied['seed']![2], 123,
          reason: '回显要带真值类型，字符串化就看不出类型有没有被降级');
    });

    test('未绑定的语义参数不许被写进任何节点（不瞎猜落点）', () {
      final r = parseComfyuiWorkflow(
          '{"3":{"class_type":"KSampler","inputs":{"seed":0}}}');
      final filled = fillComfyuiWorkflow(r.graph!, const {}, {'prompt': 'x'});
      expect(filled.ok, isTrue);
      expect(filled.applied, isEmpty);
      expect((filled.graph!['3']['inputs'] as Map).containsKey('prompt'), isFalse);
    });

    test('绑定指向不存在的节点/字段 → 当场报错，一个请求都不发', () {
      final r = parseComfyuiWorkflow(
          '{"3":{"class_type":"KSampler","inputs":{"seed":0}}}');
      final bad = fillComfyuiWorkflow(r.graph!, {
        'seed': [
          ['999', 'seed']
        ]
      }, const {'seed': 1});
      expect(bad.ok, isFalse);
      expect(bad.error, contains('999'));
      final bad2 = fillComfyuiWorkflow(r.graph!, {
        'seed': [
          ['3', 'nope']
        ]
      }, const {'seed': 1});
      expect(bad2.ok, isFalse);
      expect(bad2.error, contains('nope'));
    });

    test('detectComfyuiBindings 认出常见落点且不瞎认', () {
      final r = parseComfyuiWorkflow('{'
          '"1":{"class_type":"CLIPTextEncode","inputs":{"text":"p"}},'
          '"2":{"class_type":"CheckpointLoaderSimple","inputs":{"ckpt_name":"m"}},'
          '"3":{"class_type":"KSampler","inputs":{"seed":1,"steps":20,"cfg":3.5}},'
          '"4":{"class_type":"EmptyLatentImage","inputs":{"width":1024,"height":1024,"batch_size":1}}'
          '}');
      final b = detectComfyuiBindings(r.graph!);
      expect(b['prompt'], isNotNull);
      expect(b['prompt']!.first[0], '1');
      expect(b['seed'], isNotNull);
      expect(b['steps'], isNotNull);
      expect(b['width'], isNotNull);
      expect(b['height'], isNotNull);
      expect(b.containsKey('batch_size'), isFalse, reason: '语义槽位之外的不认');
      expect(validateComfyuiBindings(r.graph!, b), isEmpty);
    });
  });

  // ==========================================================================
  // 落点兜底 fallbackBindings -- 真机 2026-12-01
  //
  // AV 短片图的时长输入叫 length 而不是 duration; duration 槽没人勾时, 卡片对
  // 一个本可生效的参数报"不会生效". 图里有唯一落点, 该兜住.
  // ==========================================================================
  group('fillComfyuiWorkflow 的 fallbackBindings', () {
    // AV 短片图: 时长 = EmptyMiniMaxH3LatentAV.length, 帧率 = CreateVideo.fps.
    Map<String, dynamic> avGraph() => {
          '6': {
            'class_type': 'EmptyMiniMaxH3LatentAV',
            'inputs': {'width': 512, 'height': 512, 'length': 33}
          },
          '7': {
            'class_type': 'KSampler',
            'inputs': {'seed': 1, 'steps': 4, 'cfg': 5.0, 'sampler_name': 'euler'}
          },
          '9': {
            'class_type': 'CreateVideo',
            'inputs': {'images': ['8', 0], 'fps': 8.0}
          },
        };
    Map inputsOf(Map<String, dynamic> g, String id) =>
        (g[id]! as Map)['inputs'] as Map;

    test('未勾的槽位若图里唯一候选则写入并记进 autoBound', () {
      final detected = detectComfyuiBindings(avGraph());
      final r = fillComfyuiWorkflow(
        avGraph(),
        {
          // 装机配方 wf_minimax_av 的实际绑定就是没有 duration
          'seed': [
            ['7', 'seed']
          ],
          'width': [
            ['6', 'width']
          ],
        },
        {'seed': 11, 'width': 512, 'duration': 33, 'fps': 12},
        fallbackBindings: detected,
      );
      expect(r.ok, isTrue);
      expect(inputsOf(r.graph!, '9')['fps'], 12.0);
      expect(r.autoBound, contains('fps'));
      // 行为变更（2026-12-01）：本条旧断言写的是 `length == 33` +
      // `applied['duration'] == ['6','length',33]`，注释还写着"这才是 --duration
      // 的真意"——那是让"33 秒被写成 33 帧"这种 24 倍单位错误通过测试。
      // duration↔length 的正身断言移到 test/services/comfyui_duration_frames_trap_test.dart
      // （那里同时钉住"自动发现不许猜"与"显式绑定仍生效"两侧）。
      expect(inputsOf(r.graph!, '6')['length'], 33,
          reason: '帧数必须原地不动：模型传的是秒，这里要的是帧');
      expect(r.autoBound.contains('duration'), isFalse,
          reason: '单位有歧义的槽位不许自动兜（kDurationAmbiguousInputs）');
      expect(r.applied.containsKey('duration'), isFalse);
    });

    test('显式绑定永远优先于自动发现', () {
      final detected = detectComfyuiBindings(avGraph());
      final r = fillComfyuiWorkflow(
        avGraph(),
        {
          'duration': [
            ['6', 'length']
          ]
        },
        {'duration': 24},
        fallbackBindings: detected,
      );
      expect(inputsOf(r.graph!, '6')['length'], 24);
      expect(r.autoBound, isEmpty, reason: '用户自己勾的不算猜的, 不进 autoBound');
    });

    test('不传 fallbackBindings 时保持老行为: 未绑定的参数一个都不写', () {
      final r = fillComfyuiWorkflow(avGraph(), const {}, {'duration': 33, 'fps': 12});
      expect(r.ok, isTrue);
      expect(inputsOf(r.graph!, '6')['length'], 33,
          reason: '原值不许被改, 静默猜节点是图很怪但没报错的头号根因');
      expect(inputsOf(r.graph!, '9')['fps'], 8.0);
      expect(r.autoBound, isEmpty);
    });

    test('多候选一律不猜, 宁缺勿错', () {
      // 旧用例借 duration↔length 造歧义，而 duration→length 现已被守卫禁止
      // （单位歧义，见 kDurationAmbiguousInputs），detect 根本不会再给出两个候选。
      // 改用 cfg 的两个真候选名（cfg / guidance_scale）来测同一条"多候选不猜"，
      // 这才是本用例的本意。
      final g = avGraph();
      g['6b'] = {
        'class_type': 'SomeGuidanceNode',
        'inputs': {'guidance_scale': 2.0}
      };
      final detected = detectComfyuiBindings(g);
      expect((detected['cfg'] ?? const []).length, greaterThan(1),
          reason: 'cfg 与 guidance_scale 都是 cfg 槽的候选名，应当各命中一处');
      final r = fillComfyuiWorkflow(g, const {}, {'cfg': 7.0},
          fallbackBindings: detected);
      expect(inputsOf(r.graph!, '7')['cfg'], 5.0, reason: '两个候选都不许写');
      expect(inputsOf(r.graph!, '6b')['guidance_scale'], 2.0);
      expect(r.autoBound.contains('cfg'), isFalse);
    });

    test('连线落点不参与兜底, 不许把值覆盖到连线上', () {
      final g = avGraph();
      g['9'] = {
        // fps 已被连线, 写值会拆掉上游
        'class_type': 'CreateVideo',
        'inputs': {'images': ['8', 0], 'fps': ['11', 0]}
      };
      final detected = detectComfyuiBindings(g);
      expect(detected['fps'], isNull, reason: 'detect 本来就跳过连线');
      final r =
          fillComfyuiWorkflow(g, const {}, {'fps': 24}, fallbackBindings: detected);
      expect(inputsOf(r.graph!, '9')['fps'], <Object?>['11', 0]);
    });
  });

  group('工作流的启用开关（停用＝不参与选型，配置一个字都不动）', () {
    MediaWorkflow wf({bool? enabled}) => MediaWorkflow(
          id: 'w1',
          name: '海报出图',
          backendId: 'b1',
          kind: MediaKind.image,
          enabled: enabled ?? true,
          workflowJson: const {
            '4': {'class_type': 'CLIPTextEncode', 'inputs': {'text': 'x'}}
          },
          argBindings: const {
            'prompt': [
              ['4', 'text']
            ]
          },
          presets: const {'steps': 8},
          outputNodeIds: const ['9'],
        );

    test('新建即启用；**缺 enabled 键的老配置也必须启用**', () {
      expect(wf().enabled, isTrue);
      // 本字段之前落盘的用户配置里没有这个键。判成停用 = 升级把那台机器上所有
      // 配好的配方静默停掉，用户看到的是"我的配方集体消失"，比丢一个字段严重。
      final legacy = MediaWorkflow.fromJson(const {
        'id': 'w1',
        'name': '海报出图',
        'backendId': 'b1',
        'kind': 'image',
      });
      expect(legacy.enabled, isTrue,
          reason: '老配置缺键必须按启用解，绝不能默认停用');
    });

    test('toJson 必须带 enabled（缺这个键＝停用状态跨重启丢失，等于偷偷全量开回来）', () {
      final off = wf(enabled: false);
      expect(off.toJson().containsKey('enabled'), isTrue);
      expect(MediaWorkflow.fromJson(off.toJson()).enabled, isFalse);
      expect(MediaWorkflow.fromJson(wf().toJson()).enabled, isTrue);
    });

    test('copyWith 只翻开关：节点图、绑定、预设、产物节点全部原样留着', () {
      final on = wf();
      final off = on.copyWith(enabled: false);
      expect(off.enabled, isFalse);
      expect(off.workflowJson, on.workflowJson, reason: '停用不是删除，JSON 必须还在');
      expect(off.argBindings, on.argBindings);
      expect(off.presets, on.presets);
      expect(off.outputNodeIds, on.outputNodeIds);
      expect(off.isDefault, on.isDefault, reason: '停用不许顺手把默认标记抹掉（开回来还是默认）');
      expect(off.id, on.id, reason: 'id 变了会断掉引用与装机记账');
    });
  });
}
