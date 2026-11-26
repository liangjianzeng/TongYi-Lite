import 'dart:convert';
import 'dart:io';

import 'package:crypto/crypto.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:path/path.dart' as p;
import 'package:path_provider_platform_interface/path_provider_platform_interface.dart';
import 'package:tongyi_lite/models/model_info.dart';
import 'package:tongyi_lite/services/download_service.dart';
import 'package:tongyi_lite/services/model_storage_service.dart';

class _TestPathProvider extends PathProviderPlatform {
  _TestPathProvider(this.root);

  final String root;

  @override
  Future<String?> getExternalStoragePath() async => p.join(root, 'Android', 'data', 'com.dgxspark.tongyilite', 'files');

  @override
  Future<String?> getApplicationDocumentsPath() async => p.join(root, 'documents');
}

/// 模型删除的落盘清扫（2026-10-30 反馈「删除点了没反应，再进列表还在」）。
///
/// 两根因各由一处防线守着：
/// ① 旧 `deleteModel` 只删主目录，而「是否已缓存」是多目录判据 → 现在统一走
///    [ModelStorageService.deleteModelArtifacts] 的多目录清扫（真机侧验证）；
/// ② 旧删除清单只有 4 个后缀，**漏了 dspark 草稿头** `{id}.dspark.gguf` →
///    现在由 [ModelStorageService.modelArtifactFileNames] 一处定义，本文件钉住。
void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  late Directory root;
  late PathProviderPlatform originalPathProvider;

  setUp(() async {
    root = await Directory.systemTemp.createTemp('tyl_models_');
    originalPathProvider = PathProviderPlatform.instance;
    PathProviderPlatform.instance = _TestPathProvider(root.path);
  });
  tearDown(() async {
    PathProviderPlatform.instance = originalPathProvider;
    if (await root.exists()) await root.delete(recursive: true);
  });

  Future<void> put(String name, {String content = 'x'}) async {
    final f = File('${root.path}/$name');
    await f.create(recursive: true);
    await f.writeAsString(content);
  }

  group('模型产物删除清单', () {
    test('清单覆盖 主 gguf / mmproj / dspark 草稿头 与各自的 .tmp 残留', () {
      expect(
          ModelStorageService.modelArtifactFileNames('m1'),
          containsAll([
            'm1.gguf',
            'm1.gguf.tmp',
            'm1.mmproj',
            'm1.mmproj.tmp',
            'm1.dspark.gguf', // 旧删除清单漏掉的那一个
            'm1.dspark.gguf.tmp',
          ]));
      expect(ModelStorageService.modelExpertsDirName('m1'), 'm1.experts');
    });

    test('单目录清扫：本模型产物删净，别人与前缀相似的文件一个不碰', () async {
      final names = ModelStorageService.modelArtifactFileNames('m1');
      for (final n in names) {
        await put(n);
      }
      // 拆分 MoE 专家包目录（manifest + 分片）。
      final experts = Directory('${root.path}/m1.experts');
      await experts.create();
      await File('${experts.path}/manifest.json').writeAsString('{}');
      await File('${experts.path}/layer_000.bin').writeAsString('bin');
      // 必须幸存：前缀相似的另一个模型 / 别人的模型 / 无关文件。
      await put('m11.gguf');
      await put('m2.gguf');
      await put('README.md');

      final removed = await ModelStorageService.deleteArtifactsIn(root, 'm1');

      expect(removed.length, names.length + 1, reason: '6 个文件 + 1 个专家包目录');
      for (final n in names) {
        expect(File('${root.path}/$n').existsSync(), isFalse, reason: '$n 应已删除');
      }
      expect(experts.existsSync(), isFalse, reason: '专家包目录应整体删除');
      for (final keep in ['m11.gguf', 'm2.gguf', 'README.md']) {
        expect(File('${root.path}/$keep').existsSync(), isTrue, reason: '$keep 不该被误删');
      }
    });

    test('目录里没有该模型时返回空列表且不抛（幂等，可重复删）', () async {
      await put('other.gguf');
      expect(await ModelStorageService.deleteArtifactsIn(root, 'ghost'), isEmpty);
      // 第一次删掉它，第二次再删同一 id 只剩空列表 —— 不抛异常，UI 可安全重试。
      expect(await ModelStorageService.deleteArtifactsIn(root, 'other'), isNotEmpty);
      expect(await ModelStorageService.deleteArtifactsIn(root, 'other'), isEmpty);
    });
  });

  group('完整文件优先于残留 .tmp', () {
    const model = ModelConfig(
      id: 'cached',
      name: 'Cached',
      type: ModelType.text,
      mirrors: [],
      sizeBytes: 1,
      sizeMBDisplay: '1 B',
    );

    test('正式文件完整时判为已缓存并清理残留分片', () async {
      final modelsDir = p.join(root.path, 'TongYiLite', 'models');
      await put('TongYiLite/models/cached.gguf', content: 'complete');
      await put('TongYiLite/models/cached.gguf.tmp', content: 'partial');

      expect(await ModelStorageService().isFullyCached(model), isTrue);
      expect(File(p.join(modelsDir, 'cached.gguf.tmp')).existsSync(), isFalse);
      expect(File(p.join(modelsDir, 'cached.gguf')).readAsStringSync(), 'complete');
    });

    test('正式文件为空时不能借残留分片冒充已缓存', () async {
      await put('TongYiLite/models/cached.gguf', content: '');
      await put('TongYiLite/models/cached.gguf.tmp', content: 'partial');

      expect(await ModelStorageService().isFullyCached(model), isFalse);
      expect(File(p.join(root.path, 'TongYiLite/models/cached.gguf.tmp')).existsSync(), isTrue);
    });

    test('下载入口直接完成已有文件，不访问镜像且先报告校验态', () async {
      const id = 'already-complete';
      final bytes = utf8.encode('complete model');
      final modelsDir = p.join(root.path, 'TongYiLite', 'models');
      await File(p.join(modelsDir, '$id.gguf')).create(recursive: true);
      await File(p.join(modelsDir, '$id.gguf')).writeAsBytes(bytes);
      await File(p.join(modelsDir, '$id.gguf.tmp')).writeAsString('stale partial');
      final model = ModelConfig(
        id: id,
        name: 'Already complete',
        type: ModelType.text,
        mirrors: const [MirrorEntry('http://127.0.0.1:1/unreachable', 'test')],
        sizeBytes: bytes.length,
        sizeMBDisplay: '${bytes.length} B',
        sha256Hash: sha256.convert(bytes).toString(),
      );
      final states = <DownloadState>[];

      await DownloadService().download(
        model,
        onProgress: (task) => states.add(task.state),
      );

      expect(states, contains(DownloadState.verifying));
      expect(states.last, DownloadState.completed);
      expect(states, isNot(contains(DownloadState.failed)));
      expect(File(p.join(modelsDir, '$id.gguf.tmp')).existsSync(), isFalse);
      expect(File(p.join(modelsDir, '$id.gguf')).readAsBytesSync(), bytes);
    });
  });
}
