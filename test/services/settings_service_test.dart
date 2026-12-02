import 'dart:convert';

import 'package:dartssh2/dartssh2.dart' show SSHKeyPair;
import 'package:flutter_test/flutter_test.dart';

import 'package:tongyi_lite/agent/dev/ssh/ssh_credentials.dart';
import 'package:tongyi_lite/services/image_gen_service.dart';
import 'package:tongyi_lite/models/media_backend.dart';
import 'package:tongyi_lite/services/settings_service.dart';

void main() {
  group('InferenceSettings 智能体配置默认值', () {
    test('默认值符合设计（智能体开启、循环 12 轮、nctx 8192）', () {
      const s = InferenceSettings();
      expect(s.agentEnabled, isTrue);
      expect(s.agentModelSource, isNull);
      expect(s.agentModelId, isNull);
      expect(s.agentNctx, 8192);
      expect(s.agentMaxRounds, 12);
      expect(s.agentTokensPerRound, 1024);
      expect(s.agentToolTimeoutMs, 15000);
      // B3 并行工具默认放开（读类并发、写类独占由 isConcurrencySafe 分批）。
      expect(s.agentAllowParallelTools, isTrue);
      expect(s.webSearchEnabled, isFalse);
      expect(s.agentShellEnabled, isTrue);
      expect(s.agentPythonEnabled, isTrue);
      expect(s.agentFullFileAccess, isFalse);
      // 长期记忆默认开启（2026-10-01 P1：自动注入【用户记忆】段）。
      expect(s.agentMemoryEnabled, isTrue);
      // 推理引擎扩展：投影器默认加载、监控默认开启、采样默认 1 秒（周期性，
      // 打开监控即可看到实时占比）。
      expect(s.autoLoadMmproj, isTrue);
      expect(s.showResourceMonitor, isTrue);
      expect(s.resourceSampleIntervalSec, 1);
      expect(s.agentToolsByModel, isEmpty);
      expect(s.agentByModel, isEmpty);
    });

    test('便捷读取：未配置工具/覆盖时返回空/空', () {
      const s = InferenceSettings();
      expect(s.agentToolsFor('any-model'), isEmpty);
      expect(s.agentConfigFor('any-model'), isNull);
    });
  });

  group('InferenceSettings 智能体配置持久化', () {
    test('toJson → fromJson 往返一致', () {
      const s = InferenceSettings(
        agentEnabled: false,
        agentModelSource: 'local',
        agentModelId: 'spark-x2.6-4b-q4_k_m',
        agentNctx: 16384,
        agentMaxRounds: 8,
        agentTokensPerRound: 768,
        agentToolTimeoutMs: 30000,
        agentAllowParallelTools: true,
        webSearchEnabled: true,
        agentShellEnabled: false,
        agentPythonEnabled: false,
        agentFullFileAccess: true,
        agentMemoryEnabled: true,
        autoLoadMmproj: false,
        showResourceMonitor: false,
        resourceSampleIntervalSec: 10,
        agentToolsByModel: {
          'spark-x2.6-4b-q4_k_m': ['get_time', 'calculator'],
        },
        agentByModel: {
          'spark-x2.6-4b-q4_k_m': {'maxRounds': 4, 'nctx': 32768},
        },
      );

      final restored = InferenceSettings.fromJson(s.toJson());
      expect(restored.agentEnabled, isFalse);
      expect(restored.agentModelSource, 'local');
      expect(restored.agentModelId, 'spark-x2.6-4b-q4_k_m');
      expect(restored.agentNctx, 16384);
      expect(restored.agentMaxRounds, 8);
      expect(restored.agentTokensPerRound, 768);
      expect(restored.agentToolTimeoutMs, 30000);
      expect(restored.agentAllowParallelTools, isTrue);
      expect(restored.webSearchEnabled, isTrue);
      expect(restored.agentShellEnabled, isFalse);
      expect(restored.agentPythonEnabled, isFalse);
      expect(restored.agentFullFileAccess, isTrue);
      expect(restored.agentMemoryEnabled, isTrue);
      expect(restored.autoLoadMmproj, isFalse);
      expect(restored.showResourceMonitor, isFalse);
      expect(restored.resourceSampleIntervalSec, 10);
      expect(restored.agentToolsFor('spark-x2.6-4b-q4_k_m'),
          ['get_time', 'calculator']);
      expect(restored.agentConfigFor('spark-x2.6-4b-q4_k_m'),
          {'maxRounds': 4, 'nctx': 32768});
    });

    test('GPU 推理防闪纹开关：默认开，往返一致（缺键兼容旧配置）', () {
      const s = InferenceSettings();
      expect(s.inferenceLimitRefreshRate, isTrue);
      final off = InferenceSettings.fromJson(
          {'inferenceLimitRefreshRate': false});
      expect(off.inferenceLimitRefreshRate, isFalse);
      expect(InferenceSettings.fromJson(off.toJson()).inferenceLimitRefreshRate,
          isFalse);
      // 旧配置无此键 → 默认开（行为与本次改动前一致）。
      expect(InferenceSettings.fromJson({}).inferenceLimitRefreshRate, isTrue);
    });

    test('GPU 稳定性调优：n_ubatch 默认 0（自动）/往返一致，vkNoSubgroup 默认关', () {
      const s = InferenceSettings();
      expect(s.gpuNUbatch, 0);
      expect(s.vkNoSubgroup, isFalse);
      final custom = InferenceSettings.fromJson(
          {'gpuNUbatch': 64, 'vkNoSubgroup': true});
      expect(custom.gpuNUbatch, 64);
      expect(custom.vkNoSubgroup, isTrue);
      final restored = InferenceSettings.fromJson(custom.toJson());
      expect(restored.gpuNUbatch, 64);
      expect(restored.vkNoSubgroup, isTrue);
      // 旧配置无此键 → 默认值（0=自动 / 关），行为与改动前一致。
      final legacy = InferenceSettings.fromJson({});
      expect(legacy.gpuNUbatch, 0);
      expect(legacy.vkNoSubgroup, isFalse);
    });

    test('并发会话槽位：默认 1，往返一致，解析夹紧 1~4', () {
      const s = InferenceSettings();
      expect(s.agentMaxConcurrentTurns, 1);
      final restored = InferenceSettings.fromJson(s.toJson());
      expect(restored.agentMaxConcurrentTurns, 1);

      final custom = InferenceSettings.fromJson(
          {'agentMaxConcurrentTurns': 3});
      expect(custom.agentMaxConcurrentTurns, 3);
      expect(InferenceSettings.fromJson(custom.toJson()).agentMaxConcurrentTurns,
          3);
      // 越界值夹紧（手改 JSON 防御）。
      expect(
          InferenceSettings.fromJson({'agentMaxConcurrentTurns': 99})
              .agentMaxConcurrentTurns,
          4);
      expect(
          InferenceSettings.fromJson({'agentMaxConcurrentTurns': 0})
              .agentMaxConcurrentTurns,
          1);
    });

    test('API 上下文压缩预算：默认 32768，往返一致，解析夹紧 4096~200000', () {
      const s = InferenceSettings();
      expect(s.agentApiContextBudget, 32768);
      final restored = InferenceSettings.fromJson(s.toJson());
      expect(restored.agentApiContextBudget, 32768);

      final custom = InferenceSettings.fromJson({'agentApiContextBudget': 65536});
      expect(custom.agentApiContextBudget, 65536);
      expect(InferenceSettings.fromJson(custom.toJson()).agentApiContextBudget,
          65536);
      // 越界值夹紧（手改 JSON 防御）。
      expect(
          InferenceSettings.fromJson({'agentApiContextBudget': 999999})
              .agentApiContextBudget,
          200000);
      expect(
          InferenceSettings.fromJson({'agentApiContextBudget': 1})
              .agentApiContextBudget,
          4096);
    });

    test('ASR 热词差量覆盖：JSON 往返一致 + 非法输入不崩', () {
      const s = InferenceSettings(
        asrHotwordAdded: {
          'daily': ['新词甲'],
          'apps': ['高德地图'],
        },
        asrHotwordRemoved: {
          'daily': ['确认'],
        },
      );
      final back = InferenceSettings.fromJson(s.toJson());
      expect(back.asrHotwordAdded['daily'], ['新词甲']);
      expect(back.asrHotwordAdded['apps'], ['高德地图']);
      expect(back.asrHotwordRemoved['daily'], ['确认']);
      // 非法/缺失输入 → 空表（向后兼容，不崩）。
      expect(InferenceSettings.fromJson({}).asrHotwordAdded, isEmpty);
      final bad = InferenceSettings.fromJson({
        'asrHotwordAdded': 'not-a-map',
        'asrHotwordRemoved': {'x': 'not-a-list'},
      });
      expect(bad.asrHotwordAdded, isEmpty);
      expect(bad.asrHotwordRemoved['x'], isEmpty);
    });

    test('Edge TTS：默认关/晓晓/0 偏移，往返一致，数值夹紧', () {      const s = InferenceSettings();
      expect(s.edgeTtsEnabled, isFalse);
      expect(s.edgeTtsAutoSpeak, isFalse);
      expect(s.edgeTtsVoice, 'zh-CN-XiaoxiaoNeural');
      expect(s.edgeTtsRate, 0);
      expect(s.edgeTtsPitch, 0);
      expect(s.edgeTtsVolume, 0);

      final restored = InferenceSettings.fromJson(s.toJson());
      expect(restored.edgeTtsVoice, 'zh-CN-XiaoxiaoNeural');

      final custom = InferenceSettings.fromJson({
        'edgeTtsEnabled': true,
        'edgeTtsAutoSpeak': true,
        'edgeTtsVoice': 'zh-CN-YunxiNeural',
        'edgeTtsRate': 30,
        'edgeTtsPitch': -10,
        'edgeTtsVolume': 20,
      });
      final back = InferenceSettings.fromJson(custom.toJson());
      expect(back.edgeTtsEnabled, isTrue);
      expect(back.edgeTtsAutoSpeak, isTrue);
      expect(back.edgeTtsVoice, 'zh-CN-YunxiNeural');
      expect(back.edgeTtsRate, 30);
      expect(back.edgeTtsPitch, -10);
      expect(back.edgeTtsVolume, 20);
      // 越界值夹紧（手改 JSON 防御）。
      final clamped = InferenceSettings.fromJson({
        'edgeTtsRate': 999,
        'edgeTtsPitch': -999,
        'edgeTtsVolume': 999,
      });
      expect(clamped.edgeTtsRate, 100);
      expect(clamped.edgeTtsPitch, -50);
      expect(clamped.edgeTtsVolume, 50);
    });

    test('旧配置（无 agent 字段）加载 → 默认值，向后兼容', () {
      final old = InferenceSettings.fromJson({
        'enableGpu': true,
        'contextSize': 4096,
        'gpuBackend': 'auto',
      });
      expect(old.agentEnabled, isTrue);
      expect(old.agentNctx, 8192);
      // 无字段 → 新默认（12 轮 / 1024 token）。
      expect(old.agentMaxRounds, 12);
      expect(old.agentTokensPerRound, 1024);
      expect(old.agentToolsByModel, isEmpty);
    });

    test('旧默认值存量迁移：5→12、512→1024；显式设置过的值不动', () {
      // 存量配置等于旧默认 → 一次性抬到新默认。
      final migrated = InferenceSettings.fromJson({
        'agentMaxRounds': 5,
        'agentTokensPerRound': 512,
      });
      expect(migrated.agentMaxRounds, 12);
      expect(migrated.agentTokensPerRound, 1024);
      // 用户显式设置过的非默认值保持不动。
      final kept = InferenceSettings.fromJson({
        'agentMaxRounds': 3,
        'agentTokensPerRound': 768,
      });
      expect(kept.agentMaxRounds, 3);
      expect(kept.agentTokensPerRound, 768);
    });

    test('agentToolsByModel 解析非法格式不崩', () {
      final restored = InferenceSettings.fromJson({
        'agentToolsByModel': 'bad',
        'agentByModel': 42,
      });
      expect(restored.agentToolsByModel, isEmpty);
      expect(restored.agentByModel, isEmpty);
    });

    test('copyWith 取消指定模型（clearAgentModel）', () {
      const s = InferenceSettings(
        agentModelSource: 'api',
        agentModelId: 'abc',
      );
      final cleared = s.copyWith(clearAgentModel: true);
      expect(cleared.agentModelSource, isNull);
      expect(cleared.agentModelId, isNull);
      // 不传则保留旧值。
      expect(s.copyWith().agentModelId, 'abc');
    });
  });

  group('InferenceSettings 智能体引擎 v0.2.1 新键', () {
    test('默认值：温度 0.7 / 并发 4 / 子代理·压缩·溢写默认开', () {
      const s = InferenceSettings();
      expect(s.agentTemperature, 0.7);
      expect(s.agentMaxParallel, 4);
      expect(s.agentSubagentEnabled, isTrue);
      expect(s.agentCompactEnabled, isTrue);
      expect(s.agentSpillEnabled, isTrue);
    });

    test('toJson → fromJson 往返一致', () {
      const s = InferenceSettings(
        agentTemperature: 0.3,
        agentMaxParallel: 6,
        agentSubagentEnabled: false,
        agentCompactEnabled: false,
        agentSpillEnabled: false,
      );
      final restored = InferenceSettings.fromJson(s.toJson());
      expect(restored.agentTemperature, 0.3);
      expect(restored.agentMaxParallel, 6);
      expect(restored.agentSubagentEnabled, isFalse);
      expect(restored.agentCompactEnabled, isFalse);
      expect(restored.agentSpillEnabled, isFalse);
    });

    test('旧配置无新键 → 取安全默认（向后兼容）', () {
      final old = InferenceSettings.fromJson({'agentMaxRounds': 3});
      expect(old.agentTemperature, 0.7);
      expect(old.agentMaxParallel, 4);
      expect(old.agentSubagentEnabled, isTrue);
      expect(old.agentCompactEnabled, isTrue);
      expect(old.agentSpillEnabled, isTrue);
    });
  });

  group('InferenceSettings 开发模式（Dev Agent）', () {
    test('默认关闭（零回归）', () {
      const s = InferenceSettings();
      expect(s.devModeEnabled, isFalse);
      expect(s.devWorkspaceId, 'default');
      expect(s.sshConfigs, isEmpty);
      expect(s.dangerousCommandPolicy, 'deny');
    });

    test('toJson → fromJson 往返一致（含多 SSH 配置）', () {
      final s = InferenceSettings(
        devModeEnabled: true,
        devWorkspaceId: 'ws_1',
        sshConfigs: [
          const SshConfig(
            id: 'termux',
            name: 'Termux',
            host: '127.0.0.1',
            port: 8022,
            username: 'u0_a123',
            authType: SshAuthType.key,
            privateKeyPem: '-----BEGIN OPENSSH PRIVATE KEY-----',
          ),
          const SshConfig(
            id: 'remote-pc',
            name: '远程电脑',
            host: '192.168.1.100',
            port: 22,
            username: 'me',
            authType: SshAuthType.password,
            password: 'pw',
          ),
        ],
        dangerousCommandPolicy: 'ask',
      );
      final restored = InferenceSettings.fromJson(s.toJson());
      expect(restored.devModeEnabled, isTrue);
      expect(restored.devWorkspaceId, 'ws_1');
      expect(restored.sshConfigs.length, 2);
      expect(restored.sshConfigFor('termux')!.host, '127.0.0.1');
      expect(restored.sshConfigFor('termux')!.port, 8022);
      expect(restored.sshConfigFor('termux')!.username, 'u0_a123');
      expect(restored.sshConfigFor('termux')!.privateKeyPem,
          contains('BEGIN OPENSSH'));
      expect(restored.sshConfigFor('remote-pc')!.password, 'pw');
      expect(restored.sshConfigFor('missing'), isNull);
      expect(restored.dangerousCommandPolicy, 'ask');
    });

    test('旧版单配置 sshConfig 自动迁移为列表首项（向后兼容）', () {
      final migrated = InferenceSettings.fromJson({
        'sshConfig': {
          'host': '127.0.0.1',
          'port': 8022,
          'username': 'u0_a1',
          'authType': 'key',
          'privateKeyPem': 'KEY',
        },
      });
      expect(migrated.sshConfigs.length, 1);
      expect(migrated.sshConfigs.first.host, '127.0.0.1');
      expect(migrated.sshConfigs.first.username, 'u0_a1');
      // 迁移必须补稳定 id（否则删除失效/编辑变追加——2026-10-01 真机定案）。
      expect(migrated.sshConfigs.first.id, isNotEmpty);
    });

    test('迁移补 id 幂等：补完持久化后再次加载 id 不变', () {
      final migrated = InferenceSettings.fromJson({
        'sshConfig': {
          'host': 'h', 'port': 22, 'username': 'u', 'authType': 'password',
          'password': 'p',
        },
      });
      final firstId = migrated.sshConfigs.first.id;
      expect(firstId, isNotEmpty);
      // 迁移后的配置已带 id → 持久化后二次加载不再重新分配。
      final second = InferenceSettings.fromJson(migrated.toJson());
      expect(second.sshConfigs.single.id, firstId);
      // 空 id 的旧列表条目同样补齐。
      final list = InferenceSettings.fromJson({
        'sshConfigs': [
          {'host': 'a', 'port': 22, 'username': 'u', 'authType': 'key',
           'privateKeyPem': 'K'},
          {'host': 'b', 'port': 8022, 'username': 'u', 'authType': 'key',
           'privateKeyPem': 'K'},
        ],
      });
      expect(list.sshConfigs.every((c) => c.id.isNotEmpty), isTrue);
      expect(list.sshConfigs[0].id, isNot(list.sshConfigs[1].id));
    });

    test('旧配置无 Dev 键 → 默认关闭（向后兼容）', () {
      final old = InferenceSettings.fromJson({'agentMaxRounds': 3});
      expect(old.devModeEnabled, isFalse);
      expect(old.sshConfigs, isEmpty);
    });

    test('copyWith：clearSshConfig 清空 / 不传保留', () {
      final s = InferenceSettings(
        sshConfigs: const [
          SshConfig(
              id: 'a', host: 'h', port: 22, username: 'u',
              authType: SshAuthType.password, password: 'p'),
        ],
      );
      final cleared = s.copyWith(clearSshConfig: true);
      expect(cleared.sshConfigs, isEmpty);
      expect(s.copyWith().sshConfigs.length, 1);
    });

    test('sshConfigFor：空 id / 找不到返回 null', () {
      const s = InferenceSettings();
      expect(s.sshConfigFor(null), isNull);
      expect(s.sshConfigFor(''), isNull);
      expect(s.sshConfigFor('nope'), isNull);
    });
  });

  group('SshKeyGen 自动生成 ed25519 密钥', () {
    test('生成 OpenSSH 私钥 + ssh-ed25519 公钥', () {
      final keys = SshKeyGen.generate();
      expect(keys, isNotNull);
      expect(keys!.privateKeyPem, startsWith('-----BEGIN OPENSSH PRIVATE KEY-----'));
      expect(keys.privateKeyPem, endsWith('-----END OPENSSH PRIVATE KEY-----\n'));
      expect(keys.publicKey, startsWith('ssh-ed25519 '));
      // 每次生成不同（随机种子）。
      final keys2 = SshKeyGen.generate();
      expect(keys2!.publicKey, isNot(keys.publicKey));
    });

    test('私钥可被 dartssh2 解析（SSHKeyPair.fromPem 往返）', () {
      final keys = SshKeyGen.generate();
      expect(keys, isNotNull);
      final pairs = SSHKeyPair.fromPem(keys!.privateKeyPem);
      expect(pairs, isNotEmpty);
    });

    test('公钥含 32 字节 ed25519（base64 解码校验）', () {
      final keys = SshKeyGen.generate();
      expect(keys, isNotNull);
      final parts = keys!.publicKey.split(' ');
      expect(parts.length, 2);
      expect(parts[0], 'ssh-ed25519');
      final decoded = base64Decode(parts[1]);
      // 规范 blob = string(type) + string(pub)：
      // 4 + 11（"ssh-ed25519"）+ 4 + 32（ed25519 公钥）= 51 字节。
      expect(decoded.length, 4 + 11 + 4 + 32);
      expect(utf8.decode(decoded.sublist(4, 4 + 11)), 'ssh-ed25519');
      expect(decoded.buffer.asByteData(15, 4).getUint32(0), 32);
    });
  });

  group('InferenceSettings 外观（themeMode）', () {
    test('默认跟随系统；合法值往返一致', () {
      expect(InferenceSettings().themeMode, 'system');
      for (final v in ['system', 'light', 'dark']) {
        final s = InferenceSettings(themeMode: v);
        final back = InferenceSettings.fromJson(s.toJson());
        expect(back.themeMode, v);
      }
    });

    test('非法值回落 system（白名单）', () {
      final back = InferenceSettings.fromJson(
          InferenceSettings(themeMode: 'night').toJson()
            ..['themeMode'] = 'night');
      expect(back.themeMode, 'system');
      expect(
        InferenceSettings.fromJson({'themeMode': 3}).themeMode,
        'system',
      );
    });

    test('copyWith：不传保留', () {
      final s = InferenceSettings(themeMode: 'dark');
      expect(s.copyWith().themeMode, 'dark');
      expect(s.copyWith(themeMode: 'light').themeMode, 'light');
    });
  });

  group('InferenceSettings 图像生成（能力移植自汪柴）', () {
    test('默认：不启用，但地址/模型/密钥预置自建 Tailscale serve（用户 2026-11-10'
        '定案：模型是服务端真实 id 而非目录，地址是远程 ts.net 而非局域网）', () {
      const s = InferenceSettings();
      expect(s.imageGenEnabled, isFalse);
      expect(s.imageGenBaseUrl, kImageGenDefaultBaseUrl);
      expect(s.imageGenBaseUrl, contains('ts.net'));
      expect(s.imageGenModel, kImageGenDefaultModel);
      // 出厂模型必须是 /v1/models 的 text-to-image id，不是目录路径。
      expect(s.imageGenModel, isNot(contains('/')));
      expect(s.imageGenModel, isNot(contains('\\')));
      expect(s.imageGenDefaultSize, '1024x1024');
      expect(s.imageGenApiKey, kImageGenDefaultApiKey);
    });

    test('toJson → fromJson 往返一致；旧配置缺键回落默认', () {
      final s = const InferenceSettings(
        imageGenEnabled: true,
        imageGenBaseUrl: 'http://192.168.1.211:8888/',
        imageGenModel: 'my/qwen-image',
        imageGenDefaultSize: '2048x2048',
        imageGenApiKey: 'sk-unsloth-test',
      );
      final back = InferenceSettings.fromJson(s.toJson());
      expect(back.imageGenEnabled, isTrue);
      expect(back.imageGenBaseUrl, 'http://192.168.1.211:8888/');
      expect(back.imageGenModel, 'my/qwen-image');
      expect(back.imageGenDefaultSize, '2048x2048');
      expect(back.imageGenApiKey, 'sk-unsloth-test');
      // 旧配置文件无这些键 → 全回落默认（默认关，行为与升级前一致）。
      const legacy = InferenceSettings();
      final old = InferenceSettings.fromJson({});
      expect(old.imageGenEnabled, legacy.imageGenEnabled);
      expect(old.imageGenBaseUrl, legacy.imageGenBaseUrl);
      expect(old.imageGenModel, legacy.imageGenModel);
      expect(old.imageGenDefaultSize, legacy.imageGenDefaultSize);
      expect(old.imageGenApiKey, legacy.imageGenApiKey);
    });

    test('imageGenConfig() 快照透传五字段', () {
      const s = InferenceSettings(
        imageGenEnabled: true,
        imageGenBaseUrl: 'http://10.0.0.9:8888',
        imageGenModel: 'm1',
        imageGenDefaultSize: '512x512',
        imageGenApiKey: 'k1',
      );
      final cfg = s.imageGenConfig();
      expect(cfg.enabled, isTrue);
      expect(cfg.effectiveBaseUrl, 'http://10.0.0.9:8888');
      expect(cfg.model, 'm1');
      expect(cfg.effectiveSize, '512x512');
      expect(cfg.apiKey, 'k1');
      expect(cfg.isConfigured, isTrue);
    });

    test('E:/Unsloth/models 目录旧值一次性迁移（2026-11-10 用户复验：目录不是模型名）', () {
      for (final legacy in ['E:/Unsloth/models', r'E:\Unsloth\models', 'D:/unsloth/models ']) {
        final s = InferenceSettings.fromJson({'imageGenModel': legacy});
        expect(s.imageGenModel, kImageGenDefaultModel,
            reason: '存量目录值「$legacy」必须换成服务端真实 id');
        expect(s.imageGenModel, isNot(contains('models')));
      }
      // 合法值原样保留：下拉选出的真实 id、HF 风格 repo id（带斜杠但不是盘符）。
      expect(
          InferenceSettings.fromJson(
                  {'imageGenModel': 'qwen-image-2.1-turbo-Q5_K_M'})
              .imageGenModel,
          'qwen-image-2.1-turbo-Q5_K_M');
      expect(InferenceSettings.fromJson({'imageGenModel': 'my-org/qwen-image'})
          .imageGenModel, 'my-org/qwen-image');
      // 迁移可持久化：落盘再读回仍是真实 id，不退回目录。
      final migrated =
          InferenceSettings.fromJson({'imageGenModel': r'E:\Unsloth\models'});
      expect(InferenceSettings.fromJson(migrated.toJson()).imageGenModel,
          kImageGenDefaultModel);
    });

    test('copyWith 单独改一项，其余保留', () {
      const s = InferenceSettings(imageGenEnabled: true, imageGenModel: 'm1');
      final next = s.copyWith(imageGenBaseUrl: 'http://x:8888');
      expect(next.imageGenEnabled, isTrue);
      expect(next.imageGenModel, 'm1');
      expect(next.imageGenBaseUrl, 'http://x:8888');
    });
  });
  group('InferenceSettings 媒体后端（图/乐/视频）种子与持久化', () {
    test('出厂种子：一条 ComfyUI（地址留空、三类能力全声明）+ 三条默认配方', () {
      final s = InferenceSettings.fromJson(<String, dynamic>{});
      expect(s.mediaEnabled, isTrue, reason: '总开关默认开（没配后端也不会误触发）');
      expect(s.mediaBackends, hasLength(1));
      final comfy = s.mediaBackends.single;
      expect(comfy.id, kComfyuiDefaultBackendId);
      expect(comfy.kind, MediaBackendKind.comfyui);
      expect(comfy.baseUrl, isEmpty,
          reason: '不猜地址：留空让面板提示、工具侧报 notConfigured');
      expect(comfy.isConfigured, isFalse);
      expect(comfy.capabilities, hasLength(3));
      expect(s.mediaWorkflows.map((w) => w.kind).toSet(), {
        MediaKind.image,
        MediaKind.music,
        MediaKind.video,
      });
      for (final k in MediaKind.values) {
        expect(s.mediaWorkflows.where((w) => w.kind == k && w.isDefault),
            hasLength(1),
            reason: '每种介质恰好一条默认配方');
      }
      expect(s.mediaWorkflows.every((w) => w.builtin), isTrue);
      expect(s.mediaBackendsSeeded, isTrue);
    });

    test('种子幂等：已有配置再读一遍不重复种、不改写用户改过的名字', () {
      final first = InferenceSettings.fromJson(<String, dynamic>{});
      final renamed = first.copyWith(
        mediaBackends: [
          first.mediaBackends.single.copyWith(name: '我的 5060Ti 工作站'),
        ],
      );
      final again = InferenceSettings.fromJson(renamed.toJson());
      expect(again.mediaBackends, hasLength(1), reason: '不许再种一条 ComfyUI');
      expect(again.mediaBackends.single.name, '我的 5060Ti 工作站');
      expect(again.mediaBackendsSeeded, isFalse,
          reason: '非首读不再报告"已播种"（面板据此决定要不要弹引导）');
      expect(again.mediaWorkflows, hasLength(3));
    });

    test('旧「图像生成」开启时迁移成 Unsloth 后端，并把出图配方挂到它', () {
      final s = InferenceSettings.fromJson(<String, dynamic>{
        'imageGenEnabled': true,
        'imageGenBaseUrl': 'https://geekpro.example.ts.net:8888/',
        'imageGenApiKey': 'sk-legacy',
        'imageGenModel': 'qwen-image-turbo',
        'imageGenDefaultSize': '768x1024',
      });
      expect(s.mediaBackends, hasLength(2));
      final legacy = s.mediaBackends
          .firstWhere((b) => b.id == kUnslothLegacyBackendId);
      expect(legacy.kind, MediaBackendKind.unsloth);
      expect(legacy.effectiveBaseUrl, 'https://geekpro.example.ts.net:8888');
      expect(legacy.apiKey, 'sk-legacy');
      expect(legacy.capabilities, [MediaCapability.image],
          reason: '旧通道只会出图，不许顺手扩成能配乐/出片');
      expect(legacy.isConfigured, isTrue);
      final imgWf =
          s.mediaWorkflows.firstWhere((w) => w.kind == MediaKind.image);
      expect(imgWf.backendId, kUnslothLegacyBackendId,
          reason: '升级后第一次 /图 必须照旧能出图（已配置的后端优先）');
      expect(imgWf.presets['model'], 'qwen-image-turbo');
      expect(imgWf.presets['size'], '768x1024');
      // 乐/视仍绑 ComfyUI：旧通道不支持，绑过去只会让用户拿到"未配置"错。
      expect(
          s.mediaWorkflows
              .firstWhere((w) => w.kind == MediaKind.video)
              .backendId,
          kComfyuiDefaultBackendId);
    });

    test('旧通道只开了开关但没填地址 → 不迁移（空后端是噪音不是功能）', () {
      final s = InferenceSettings.fromJson(<String, dynamic>{
        'imageGenEnabled': true,
        'imageGenBaseUrl': '   ',
      });
      expect(s.mediaBackends, hasLength(1));
      expect(s.mediaBackends.any((b) => b.id == kUnslothLegacyBackendId), isFalse);
    });

    test('mediaEnabled 往返：显式 false 不会被默认值 true 覆盖', () {
      final s = InferenceSettings.fromJson(<String, dynamic>{
        'mediaEnabled': false,
      });
      expect(s.mediaEnabled, isFalse);
      expect(InferenceSettings.fromJson(s.toJson()).mediaEnabled, isFalse);
      expect(s.copyWith(mediaEnabled: true).mediaEnabled, isTrue);
    });

    // 「没设默认就自动加载上次模型」这条回落已按用户要求整体删除（体验负分：
    // 没人能在界面关掉它，且任何一次加载成功都会自续记录，导致开屏偷偷加载大模型、
    // 主线程等原生 loadModel 期间整个 UI 点不动）。这里钉两件事，防它借尸还魂：
    // ① 设置面**不存在**任何可自动加载上次模型的字段；② 带这两个老键的历史配置
    //    仍能解析（升级不炸），且解析后 defaultModelId 为空 = 冷启动不加载。
    test('已删除的 autoLoadLastModel / lastLoadedModelId 不得复活', () {
      const d = InferenceSettings();
      expect(d.defaultModelId, isNull, reason: '出厂不该有任何自动加载目标');
      final legacy = InferenceSettings.fromJson(<String, dynamic>{
        'autoLoadLastModel': true, // 老用户机器上多半还写着 true
        'lastLoadedModelId': 'some-model-id', // 老记录还在
      });
      expect(legacy.defaultModelId, isNull,
          reason: '老键必须被忽略：不能因为它就恢复自动加载');
      final json = legacy.toJson();
      expect(json.containsKey('autoLoadLastModel'), isFalse,
          reason: '写盘也不能再带这具尸体（否则删一半留个假开关更糟）');
      expect(json.containsKey('lastLoadedModelId'), isFalse);
    });

    test('脏数据逐条过滤 + 补稳定 id（对齐 sshConfigs 的幂等口径）', () {
      final s = InferenceSettings.fromJson(<String, dynamic>{
        'mediaBackends': [
          'not-a-map',
          null,
          {'name': '缺 id 的后端', 'kind': 'generic', 'baseUrl': 'http://h:1'},
        ],
        'mediaWorkflows': [
          42,
          {
            'name': '缺 id 的配方',
            'backendId': 'x',
            'kind': 'image',
            'isDefault': true,
          },
          {
            'name': '第二条也标默认',
            'backendId': 'x',
            'kind': 'image',
            'isDefault': true,
          },
        ],
      });
      expect(s.mediaBackends, hasLength(1));
      expect(s.mediaBackends.single.id, isNotEmpty, reason: '空 id 必须补上');
      expect(s.mediaWorkflows, hasLength(2));
      expect(
        s.mediaWorkflows.where((w) => w.kind == MediaKind.image && w.isDefault),
        hasLength(1),
        reason: '同介质只留一条默认（否则 resolve 挑到哪条看运气）',
      );
    });

    test('toJson 落盘键齐全（缺一个键=下次启动配置蒸发）', () {
      final j = InferenceSettings.fromJson(<String, dynamic>{}).toJson();
      for (final k in ['mediaEnabled', 'mediaBackends', 'mediaWorkflows']) {
        expect(j.containsKey(k), isTrue, reason: '缺 $k');
      }
      expect(j['mediaBackends'], isA<List>());
      expect(j['mediaWorkflows'], isA<List>());
    });
  });
}
