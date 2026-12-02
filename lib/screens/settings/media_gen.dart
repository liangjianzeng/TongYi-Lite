part of '../settings_screen.dart';

// =========================================================================
// 媒体后端面板（生图 / 生乐 / 生视频）—— 左栏 🎬 图标的主体页面。
//
// 三层解耦在这里全部可见（这是**故意**的，不是没做完）：
//   ① 后端对象：一台机器/一个服务 = 一条记录，可配多个（ComfyUI 为主接入）；
//   ② 工作流槽位：具名配方，绑到某个后端，ComfyUI 贴「Save (API Format)」JSON；
//   ③ 快捷动作：/图 /乐 /视 口令的可见说明书（模型侧走同名工具）。
//
// 纪律（照本仓既有做法）：
// - 表单先 trim 再判必填，id 用 Uuid 生成（照 _showApiModelDialog 的口径）；
// - 「测试连接」用**草稿值**打健康检查，不必先保存；
// - 所有网络结论**绝不抛异常**（服务层已折算成 MediaHealth.message 的中文结论）；
// - 能力勾选**不自动扩**：探测只"发现"，用户勾了才生效 —— 静默扩能力会让模型
//   调到没装的节点，端上看到的是一屏天书。
// =========================================================================

class MediaGenSettingsBody extends ConsumerWidget {
  const MediaGenSettingsBody();

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final settings = ref.watch(settingsProvider);
    final notifier = ref.read(settingsProvider.notifier);
    final backends = settings.mediaBackends;

    return ListView(
      padding: const EdgeInsets.fromLTRB(12, 8, 12, 24),
      children: [
        _buildToggleTitle(
          '启用媒体生成',
          settings.mediaEnabled,
          (v) => notifier.setMediaEnabled(v),
          subtitle: '图 / 音乐 / 视频。关闭后三个工具不注册、左栏图标隐藏，'
              '已生成的历史卡片仍可回看。',
        ),
        if (!settings.mediaEnabled)
          _hint('已关闭：下面配了也不会生效（模型看不见 generate_image/music/video）。'),

        _buildSectionHeader('后端（可配多台）', context),
        if (backends.isEmpty)
          _hint('还没有后端。ComfyUI 是主接入（节点图执行体），Unsloth 为辅。')
        else
          for (final b in backends) _backendRow(context, ref, b),
        Align(
          alignment: Alignment.centerLeft,
          child: TextButton.icon(
            onPressed: () => _showBackendDialog(context, ref, null),
            icon: const Icon(Icons.add, size: 18),
            label: const Text('新增后端'),
          ),
        ),

        _buildSectionHeader('工作流（具名配方）', context),
        if (settings.mediaWorkflows.isEmpty)
          _hint('还没有工作流。图片走 API 端点的后端可以不建；ComfyUI 必须建'
              '（贴节点图 JSON + 勾选参数落点）。')
        else
          for (final w in settings.mediaWorkflows) _workflowRow(context, ref, w, backends),
        Align(
          alignment: Alignment.centerLeft,
          child: TextButton.icon(
            onPressed: backends.isEmpty
                ? null
                : () => _showWorkflowDialog(context, ref, null, backends),
            icon: const Icon(Icons.add, size: 18),
            label: const Text('新增工作流'),
          ),
        ),

        // 装机预配入口的存在感：不写出来的话没人知道能批量下发（也正因为
        // 看不见，测试同学会以为只能手点，回头报"设置改不动"）。
        Padding(
          padding: const EdgeInsets.only(top: 4),
          child: Text(
            '批量装机：把 tongyilite_media_config.json 放到手机 '
            'Download/TongYi-Lite/ 下重启即可预置后端与配方（同一份只应用一次，'
            '不会覆盖你在这里手改的地址）。',
            style: TextStyle(fontSize: 11, color: Colors.grey.shade700, height: 1.4),
          ),
        ),

        _buildSectionHeader('聊天里直接说', context),
        _hint('口令直出，不占模型 token：\n'
            '  /图 赛博朋克柴犬 --size 1024x1024 --seed 7\n'
            '  /乐 30 秒 lo-fi 暖音 --duration 30\n'
            '  /视 镜头缓慢推近，雪花飘落 --duration 4 --fps 8\n'
            '可用旗标：--size WxH（仅图）--width --height --steps --seed '
            '--duration --fps --n（条数）；认不出的一律忽略不报错。\n'
            '媒体后端就绪时这三个口令都走这里；未就绪时 /图 自动回落旧的'
            '「API 接入 → 图像生成」通道。'),
        _hint('模型自己决定何时生成，靠三个同名工具 generate_image / '
            'generate_music / generate_video（智能体模式，需 API 模型支持函数调用）。'),

        _buildSectionHeader('旧「图像生成」设置', context),
        _hint(settings.imageGenEnabled
            ? '旧通道仍开启（${settings.imageGenBaseUrl} · ${settings.imageGenModel}）。'
                '媒体后端配好后可到「API 接入」页把它关掉，避免两条生图通道并存。'
            : '旧通道已关闭，生图完全由媒体后端接管。')
      ],
    );
  }

  // ---------------------------------------------------------------- 后端行

  Widget _backendRow(BuildContext context, WidgetRef ref, MediaBackend b) {
    final kindLabel = switch (b.kind) {
      MediaBackendKind.comfyui => 'ComfyUI',
      MediaBackendKind.unsloth => 'Unsloth',
      MediaBackendKind.generic => '通用',
      MediaBackendKind.acestep => 'ACE-Step',
    };
    final caps = b.capabilities.isEmpty
        ? '未声明能力'
        : b.capabilities.map((c) => mediaKindLabel(mediaKindOfCapability(c))).join('/');
    final state = !b.enabled
        ? '已停用'
        : (b.effectiveBaseUrl.isEmpty ? '未填地址' : '${b.effectiveBaseUrl}');
    return ListTile(
      contentPadding: EdgeInsets.zero,
      dense: true,
      leading: Icon(switch (b.kind) {
        MediaBackendKind.comfyui => Icons.account_tree_outlined,
        MediaBackendKind.unsloth => Icons.bolt_outlined,
        MediaBackendKind.generic => Icons.dns_outlined,
        MediaBackendKind.acestep => Icons.music_note_outlined,
      }),
      title: Text('${b.name}  ·  $kindLabel',
          style: const TextStyle(fontSize: 13, fontWeight: FontWeight.w600)),
      subtitle: Text('$state\n能力：$caps'
          '${b.lastProbeAt != null ? '\n上次探测 ${_probeAgo(b.lastProbeAt!)}${b.lastProbeNote != null ? ' · ${b.lastProbeNote}' : ''}' : ''}',
              style: const TextStyle(fontSize: 11, height: 1.35)),
      isThreeLine: b.lastProbeAt != null,
      trailing: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          IconButton(
            tooltip: '测试连接并探测能力',
            icon: const Icon(Icons.wifi_tethering, size: 18),
            onPressed: () => _probeBackend(context, ref, b),
          ),
          IconButton(
            tooltip: '编辑',
            icon: const Icon(Icons.edit_outlined, size: 18),
            onPressed: () => _showBackendDialog(context, ref, b),
          ),
          IconButton(
            tooltip: '删除（连带删掉引用它的工作流）',
            icon: const Icon(Icons.delete_outline, size: 18),
            onPressed: () => _confirmDeleteBackend(context, ref, b),
          ),
        ],
      ),
      onTap: () => _showBackendDialog(context, ref, b),
    );
  }

  // ------------------------------------------------------------- 工作流行

  Widget _workflowRow(
      BuildContext context, WidgetRef ref, MediaWorkflow w, List<MediaBackend> backends) {
    final backend = backends.where((b) => b.id == w.backendId).toList();
    final backendName = backend.isEmpty ? '⚠ 后端已删除' : backend.first.name;
    final bound = w.argBindings.isEmpty
        ? (w.workflowJson == null ? 'API 端点型（无节点图）' : '未绑定参数')
        : '绑定 ${w.argBindings.length} 个参数';
    return ListTile(
      contentPadding: EdgeInsets.zero,
      dense: true,
      leading: Icon(switch (w.kind) {
        MediaKind.image => Icons.image_outlined,
        MediaKind.music => Icons.music_note_outlined,
        MediaKind.video => Icons.videocam_outlined,
      }),
      title: Text(
          '${w.name}  ·  ${mediaKindLabel(w.kind)}'
          '${w.isDefault ? '  ★默认' : ''}',
          style: const TextStyle(fontSize: 13, fontWeight: FontWeight.w600)),
      subtitle: Text('$backendName · $bound'
          '${w.presets.isNotEmpty ? ' · 预设 ${w.presets.length} 项' : ''}',
              style: const TextStyle(fontSize: 11)),
      trailing: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          if (!w.isDefault)
            IconButton(
              tooltip: '设为该介质的默认',
              icon: const Icon(Icons.star_border, size: 18),
              onPressed: () => ref
                  .read(settingsProvider.notifier)
                  .setDefaultMediaWorkflow(w.id),
            ),
          IconButton(
            tooltip: '编辑',
            icon: const Icon(Icons.edit_outlined, size: 18),
            onPressed: () => _showWorkflowDialog(context, ref, w, backends),
          ),
          IconButton(
            tooltip: '删除',
            icon: const Icon(Icons.delete_outline, size: 18),
            onPressed: () async {
              await ref.read(settingsProvider.notifier).removeMediaWorkflow(w.id);
              if (context.mounted) {
                ScaffoldMessenger.of(context)
                    .showSnackBar(SnackBar(content: Text('已删除工作流「${w.name}」')));
              }
            },
          ),
        ],
      ),
      onTap: () => _showWorkflowDialog(context, ref, w, backends),
    );
  }

  Widget _hint(String text) => Padding(
        padding: const EdgeInsets.fromLTRB(2, 2, 2, 6),
        child: Text(text,
            style: TextStyle(fontSize: 11.5, height: 1.45, color: Colors.grey.shade700)),
      );

  static String _probeAgo(DateTime t) {
    final d = DateTime.now().difference(t);
    if (d.inMinutes < 1) return '刚刚';
    if (d.inMinutes < 60) return '${d.inMinutes} 分钟前';
    if (d.inHours < 24) return '${d.inHours} 小时前';
    return '${d.inDays} 天前';
  }

  // ------------------------------------------------------------- 探测/测试

  Future<void> _probeBackend(
      BuildContext context, WidgetRef ref, MediaBackend backend) async {
    final messenger = ScaffoldMessenger.of(context);
    if (backend.effectiveBaseUrl.isEmpty) {
      messenger.showSnackBar(const SnackBar(content: Text('先填服务地址再测')));
      return;
    }
    messenger.showSnackBar(const SnackBar(content: Text('正在探测后端…')));
    MediaHealth health;
    MediaProbe probe;
    try {
      if (backend.kind == MediaBackendKind.comfyui) {
        final svc = ComfyuiGenService.instance;
        health = await svc.checkHealth(backend);
        probe = await svc.probe(backend);
      } else if (backend.kind == MediaBackendKind.acestep) {
        final svc = AceStepGenService.instance;
        health = await svc.checkHealth(backend);
        probe = await svc.probe(backend);
      } else {
        final svc = UnslothGenService.instance;
        health = await svc.checkHealth(backend);
        probe = await svc.probe(backend);
      }
    } catch (e) {
      debugPrint('[Media] probe threw for ${backend.id}: $e');
      messenger.showSnackBar(SnackBar(content: Text('探测异常：$e')));
      return;
    }
    debugPrint('[Media] probe ${backend.id} url=${backend.effectiveBaseUrl} '
        'reachable=${health.reachable} authorized=${health.authorized} '
        'device=${health.deviceName} '
        'vramMB=${(health.vramBytes / 1048576).round()} '
        'version=${health.version ?? probe.version} '
        'customNodes=${probe.customNodeCount} msg=${health.message}');
    // 探测只"报告"能力，用户勾了才生效 —— 这里仅记录结论，不改 capabilities。
    await ref.read(settingsProvider.notifier).recordMediaProbe(
          backend.id,
          capabilities: backend.capabilities,
          note: '${health.healthy ? '可达' : '不通'} · ${probe.message}',
        );
    final caps = probe.capabilities
        .map((c) => mediaKindLabel(mediaKindOfCapability(c)))
        .join('/');
    messenger.showSnackBar(SnackBar(
      content: Text('${health.healthy ? '✅' : '⚠️'} ${health.message}\n'
          '发现能力：${caps.isEmpty ? '（无）' : caps}'
          '${probe.models.isNotEmpty ? '\n模型 ${probe.models.length} 个：${probe.models.take(3).join('、')}' : ''}'
          '${probe.deviceName != null ? '\n${probe.deviceName} · ${(probe.vramBytes / (1 << 30)).toStringAsFixed(1)}GB' : ''}'),
    ));
  }

  Future<void> _confirmDeleteBackend(
      BuildContext context, WidgetRef ref, MediaBackend backend) async {
    final n = ref
        .read(settingsProvider)
        .mediaWorkflows
        .where((w) => w.backendId == backend.id)
        .length;
    final ok = await showDialog<bool>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: Text('删除后端「${backend.name}」？'),
        content: Text(n == 0
            ? '该后端没有被工作流引用，删除即移除配置。'
            : '有 $n 条工作流引用它，会一并删除（产物文件不受影响）。'),
        actions: [
          TextButton(onPressed: () => Navigator.pop(ctx, false), child: const Text('取消')),
          TextButton(
              onPressed: () => Navigator.pop(ctx, true), child: const Text('删除')),
        ],
      ),
    );
    if (ok != true) return;
    await ref.read(settingsProvider.notifier).removeMediaBackend(backend.id);
  }

  // --------------------------------------------------------------- 后端对话框

  Future<void> _showBackendDialog(
      BuildContext context, WidgetRef ref, MediaBackend? existing) async {
    final saved = await showDialog<bool>(
      context: context,
      builder: (_) => _BackendDialog(existing: existing),
    );
    if (saved != true) return;
  }

  // ------------------------------------------------------------ 工作流对话框

  Future<void> _showWorkflowDialog(BuildContext context, WidgetRef ref,
      MediaWorkflow? existing, List<MediaBackend> backends) async {
    await showDialog<bool>(
      context: context,
      builder: (_) => _WorkflowDialog(existing: existing, backends: backends),
    );
  }
}

// ---------------------------------------------------------------------------
// 后端对话框
// ---------------------------------------------------------------------------

class _BackendDialog extends ConsumerStatefulWidget {
  final MediaBackend? existing;
  const _BackendDialog({this.existing});

  @override
  ConsumerState<_BackendDialog> createState() => _BackendDialogState();
}

class _BackendDialogState extends ConsumerState<_BackendDialog> {
  /// 灰字说明（与媒体面板那份同款；那是另一个 State 的方法，跨类用不到，
  /// 所以这里也得有一份 —— 别再试图"复用"成另一个 State 的方法）。
  Widget _hint(String text) => Padding(
        padding: const EdgeInsets.fromLTRB(2, 2, 2, 6),
        child: Text(text,
            style: TextStyle(fontSize: 11.5, height: 1.45, color: Colors.grey.shade700)),
      );

  late final TextEditingController _name;
  late final TextEditingController _baseUrl;
  late final TextEditingController _apiKey;
  late final TextEditingController _imageModel;
  late final TextEditingController _musicModel;
  late final TextEditingController _videoModel;
  late MediaBackendKind _kind;
  late bool _enabled;
  late Set<MediaCapability> _caps;
  String _testResult = '';
  bool _testing = false;

  @override
  void initState() {
    super.initState();
    final e = widget.existing;
    _name = TextEditingController(text: e?.name ?? '');
    _baseUrl = TextEditingController(text: e?.baseUrl ?? '');
    _apiKey = TextEditingController(text: e?.apiKey ?? '');
    _imageModel = TextEditingController(text: '${e?.defaults['image.model'] ?? ''}');
    _musicModel = TextEditingController(text: '${e?.defaults['music.model'] ?? ''}');
    _videoModel = TextEditingController(text: '${e?.defaults['video.model'] ?? ''}');
    _kind = e?.kind ?? MediaBackendKind.comfyui;
    _enabled = e?.enabled ?? true;
    _caps = Set.of(e?.capabilities ?? const [MediaCapability.image]);
  }

  @override
  void dispose() {
    _name.dispose();
    _baseUrl.dispose();
    _apiKey.dispose();
    _imageModel.dispose();
    _musicModel.dispose();
    _videoModel.dispose();
    super.dispose();
  }

  MediaBackend _build() {
    final defaults = <String, dynamic>{
      if (_imageModel.text.trim().isNotEmpty) 'image.model': _imageModel.text.trim(),
      if (_musicModel.text.trim().isNotEmpty) 'music.model': _musicModel.text.trim(),
      if (_videoModel.text.trim().isNotEmpty) 'video.model': _videoModel.text.trim(),
    };
    return MediaBackend(
      id: widget.existing?.id ?? const Uuid().v4(),
      name: _name.text.trim(),
      kind: _kind,
      baseUrl: _baseUrl.text.trim(),
      apiKey: _apiKey.text.trim(),
      enabled: _enabled,
      capabilities: MediaCapability.values
          .where((c) => _caps.contains(c))
          .toList(),
      defaults: defaults,
    );
  }

  Future<void> _test() async {
    final draft = _build();
    if (draft.effectiveBaseUrl.isEmpty) {
      setState(() => _testResult = '先填服务地址');
      return;
    }
    setState(() {
      _testing = true;
      _testResult = '正在连接…';
    });
    try {
      final (health, probe) = switch (draft.kind) {
        MediaBackendKind.comfyui => (
            await ComfyuiGenService.instance.checkHealth(draft),
            await ComfyuiGenService.instance.probe(draft),
          ),
        MediaBackendKind.acestep => (
            await AceStepGenService.instance.checkHealth(draft),
            await AceStepGenService.instance.probe(draft),
          ),
        _ => (
            await UnslothGenService.instance.checkHealth(draft),
            await UnslothGenService.instance.probe(draft),
          ),
      };
      if (!mounted) return;
      final caps = probe.capabilities
          .map((c) => mediaKindLabel(mediaKindOfCapability(c)))
          .join('/');
      setState(() => _testResult =
          '${health.message}\n发现能力：${caps.isEmpty ? '（无）' : caps}'
          '${probe.nodes.isNotEmpty ? ' · 关键节点 ${probe.nodes.length} 个' : ''}'
          '${probe.models.isNotEmpty ? ' · 模型 ${probe.models.length} 个' : ''}');
    } catch (e) {
      if (!mounted) return;
      setState(() => _testResult = '探测异常：$e');
    } finally {
      if (mounted) setState(() => _testing = false);
    }
  }

  String get _kindHint => switch (_kind) {
        MediaBackendKind.comfyui =>
          'ComfyUI（主接入）：填 WebUI 的地址，默认端口 8188，例如 '
              'http://192.168.1.20:8188 或 https://机器.tailnet.ts.net:8188。'
              '工作流需要贴「Save (API Format)」JSON。',
        MediaBackendKind.unsloth =>
          'Unsloth Studio（辅）：/v1/images/generations 等 OpenAI 兼容端点。'
              'Tailscale serve 是 https，自签证书已放行。',
        MediaBackendKind.generic =>
          '通用后端：任何「提交→轮询→取件」形状的服务，按 defaults 里的键填路径。',
        MediaBackendKind.acestep =>
          'ACE-Step（音乐专用）：X-Theater 的常驻生乐服务，填 '
              'http://<内网IP>:$kAceStepDefaultPort（跨网用 Tailscale 地址）。'
              '只出音乐。**预热与释放显存由服务端自管**，本端不提供 —— 首条多出的上卡'
          '时间会由服务端记在 warmup_seconds 里并在卡片上如实标出，慢是慢在服务端'
          '加载，不是你配错了。',
      };

  @override
  Widget build(BuildContext context) {
    return AlertDialog(
      title: Text(widget.existing == null ? '新增后端' : '编辑后端'),
      content: SizedBox(
        width: 420,
        child: SingleChildScrollView(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              TextField(
                controller: _name,
                decoration: const InputDecoration(labelText: '名称', isDense: true),
                onChanged: (_) => setState(() {}),
              ),
              const SizedBox(height: 8),
              DropdownButtonFormField<MediaBackendKind>(
                value: _kind,
                isDense: true,
                decoration: const InputDecoration(labelText: '类型', isDense: true),
                items: const [
                  DropdownMenuItem(
                      value: MediaBackendKind.comfyui, child: Text('ComfyUI（主）')),
                  DropdownMenuItem(
                      value: MediaBackendKind.unsloth, child: Text('Unsloth Studio（辅）')),
                  DropdownMenuItem(
                      value: MediaBackendKind.generic, child: Text('通用端点')),
                  DropdownMenuItem(
                      value: MediaBackendKind.acestep,
                      child: Text('ACE-Step（音乐·常驻服务）')),
                ],
                onChanged: (v) => setState(() {
                  _kind = v ?? _kind;
                  // 选到 ACE-Step 且地址还空着 → 填上它的默认端口，省得用户去查
                  // （ComfyUI 的 8188 是同类便利，见 kComfyuiDefaultPortLabel）。
                  if (_kind == MediaBackendKind.acestep &&
                      _baseUrl.text.trim().isEmpty &&
                      widget.existing == null) {
                    _baseUrl.text = 'http://<服务器IP>:${kAceStepDefaultPort}';
                  }
                }),
              ),
              Padding(
                padding: const EdgeInsets.only(top: 4, bottom: 4),
                child: Text(_kindHint,
                    style: TextStyle(fontSize: 11, color: Colors.grey.shade700)),
              ),
              TextField(
                controller: _baseUrl,
                decoration: const InputDecoration(
                    labelText: '服务地址 baseUrl',
                    hintText: 'http://192.168.1.20:8188',
                    isDense: true),
                keyboardType: TextInputType.url,
                onChanged: (_) => setState(() {}),
              ),
              const SizedBox(height: 8),
              TextField(
                controller: _apiKey,
                decoration: const InputDecoration(
                    labelText: 'API Key（Bearer，可空 = 无鉴权）', isDense: true),
                obscureText: true,
              ),
              // 显存/预热是**服务端**的事，app 只有消费权（真机 2026-12-01 定）。
              // 曾在这里放过「预热」「释放显存」两个按钮，撤掉的真正理由不是省一次点击：
              // 释放显存是**跨用户**的破坏性动作 —— 这台机器可能正被别人出片，一点就把
              // 人家常驻的权重踢下卡，下一个人白等 40 秒上卡。谁该管显存由服务端定
              // （ACE-Step 的 /unload 留给机器自己的看门狗/管理员去调），客户端一概不碰。
              if (_kind == MediaBackendKind.acestep) ...[
                const SizedBox(height: 4),
                _hint('显存与预热由服务端自管：模型常驻，首条多出的上卡时间由服务端记在 '
                    'warmup_seconds 里并在卡片上如实显示。App 不提供预热/释放显存 —— '
                    '那是共享机器上的跨用户动作，归服务端策略管。'),
              ],
              const SizedBox(height: 8),
              SwitchListTile(
                contentPadding: EdgeInsets.zero,
                dense: true,
                title: const Text('启用该后端', style: TextStyle(fontSize: 13)),
                value: _enabled,
                onChanged: (v) => setState(() => _enabled = v),
              ),
              Wrap(
                spacing: 6,
                children: [
                  for (final c in MediaCapability.values)
                    FilterChip(
                      label: Text(mediaKindLabel(mediaKindOfCapability(c))),
                      selected: _caps.contains(c),
                      onSelected: (sel) => setState(
                          () => sel ? _caps.add(c) : _caps.remove(c)),
                    ),
                ],
              ),
              Text('勾选＝告诉系统这台能出什么（不会自动扩，模型只调勾选过的）',
                  style: TextStyle(fontSize: 10.5, color: Colors.grey.shade600)),
              const SizedBox(height: 6),
              TextField(
                  controller: _imageModel,
                  decoration: const InputDecoration(
                      labelText: '默认出图模型名（可空）', isDense: true,
                      helperText: 'API 端点型后端必填；ComfyUI 可空',
                      helperMaxLines: 2),
                  style: const TextStyle(fontSize: 12)),
              TextField(
                  controller: _musicModel,
                  decoration: const InputDecoration(
                      labelText: '默认配乐模型名（可空）', isDense: true),
                  style: const TextStyle(fontSize: 12)),
              TextField(
                  controller: _videoModel,
                  decoration: const InputDecoration(
                      labelText: '默认视频模型名（可空）', isDense: true),
                  style: const TextStyle(fontSize: 12)),
              if (_testResult.isNotEmpty)
                Padding(
                  padding: const EdgeInsets.only(top: 8),
                  child: Container(
                    width: double.infinity,
                    padding: const EdgeInsets.all(8),
                    decoration: BoxDecoration(
                      color: Colors.grey.shade100,
                      borderRadius: BorderRadius.circular(6),
                    ),
                    child: Text(_testResult,
                        style: const TextStyle(fontSize: 11.5, height: 1.4)),
                  ),
                ),
            ],
          ),
        ),
      ),
      actions: [
        TextButton(onPressed: () => Navigator.pop(context), child: const Text('取消')),
        TextButton(
            onPressed: _testing ? null : _test,
            child: Text(_testing ? '探测中…' : '测试连接')),
        FilledButton(
          onPressed: () async {
            final draft = _build();
            // 顺序很关键：这行必须在**任何 await** 之前，并且用 (await
            // Future.value(...)) 之外的同步表达式求值完 —— 上次它在 upsert 之后
            // 打，upsert 一抛异常就整行消失，害我误判"保存没被点到"。
            debugPrint('[Media] backend save: kind=${draft.kind.name} '
                'name="${draft.name}" url="${draft.baseUrl}" '
                'effective="${draft.effectiveBaseUrl}" '
                'caps=${draft.capabilities.map((c) => c.name).toList()} '
                'enabled=${draft.enabled} key=${draft.apiKey.isEmpty ? "无" : "有"}');
            if (draft.name.isEmpty || draft.effectiveBaseUrl.isEmpty) {
              setState(() => _testResult = '名称与服务地址都必填');
              return;
            }
            try {
              await ref.read(settingsProvider.notifier).upsertMediaBackend(draft);
              debugPrint('[Media] backend ${draft.id} upsert 完成');
              if (mounted) Navigator.pop(context, true);
            } catch (e) {
              debugPrint('[Media] backend upsert 失败: $e');
              if (mounted) {
                setState(() => _testResult = '保存失败：$e');
              }
            }
          },
          child: const Text('保存'),
        ),
      ],
    );
  }
}

// ---------------------------------------------------------------------------
// 工作流对话框
// ---------------------------------------------------------------------------

class _WorkflowDialog extends ConsumerStatefulWidget {
  final MediaWorkflow? existing;
  final List<MediaBackend> backends;
  const _WorkflowDialog({this.existing, required this.backends});

  @override
  ConsumerState<_WorkflowDialog> createState() => _WorkflowDialogState();
}

class _WorkflowDialogState extends ConsumerState<_WorkflowDialog> {
  late final TextEditingController _name;
  late final TextEditingController _json;
  late final TextEditingController _outputNodes;
  late final TextEditingController _presets;
  late MediaKind _kind;
  late String _backendId;
  late bool _isDefault;
  String _parseNote = '';
  Map<String, dynamic>? _graph;
  Map<String, List<List<String>>> _bindings = {};

  bool get _isComfyui {
    for (final b in widget.backends) {
      if (b.id == _backendId) return b.kind == MediaBackendKind.comfyui;
    }
    return false;
  }

  @override
  void initState() {
    super.initState();
    final e = widget.existing;
    _name = TextEditingController(text: e?.name ?? '');
    _json = TextEditingController(
        text: e?.workflowJson == null ? '' : jsonEncode(e!.workflowJson));
    _outputNodes =
        TextEditingController(text: (e?.outputNodeIds ?? const []).join(','));
    _presets = TextEditingController(
        text: (e?.presets ?? const {})
            .entries
            .map((kv) => '${kv.key}=${kv.value}')
            .join('\n'));
    _kind = e?.kind ?? MediaKind.image;
    _backendId = e?.backendId ??
        (widget.backends.firstWhere(
                (b) => b.supports(_kind),
                orElse: () => widget.backends.first)
            .id);
    _isDefault = e?.isDefault ?? false;
    _bindings = Map.of(e?.argBindings ?? const {});
    if (_json.text.isNotEmpty) _reparse(silent: true);
  }

  @override
  void dispose() {
    _name.dispose();
    _json.dispose();
    _outputNodes.dispose();
    _presets.dispose();
    super.dispose();
  }

  /// 从手机里的 .json 文件读入工作流（ComfyUI 网页"Save (API Format)"下载的那个）。
  Future<void> _importFromJson() async {
    try {
      final r = await FilePicker.platform.pickFiles(
        type: FileType.custom,
        allowedExtensions: const ['json'],
        withData: false,
      );
      final path = (r == null || r.files.isEmpty) ? null : r.files.single.path;
      if (path == null) return; // 用户取消：静默
      final text = await File(path).readAsString();
      if (!mounted) return;
      _json.text = text;
      _reparse();
      if (_parseNote.isEmpty) {
        setState(() => _parseNote = '已载入 ${path.split('/').last}，记得点解析');
      }
    } catch (e) {
      if (!mounted) return;
      setState(() => _parseNote = '读取文件失败：$e');
    }
  }

  /// 解析粘贴的 ComfyUI API 格式 JSON；顺带自动发现参数落点（用户可再调）。
  void _reparse({bool silent = false}) {
    final r = parseComfyuiWorkflow(_json.text);
    if (!r.ok) {
      setState(() {
        _graph = null;
        _bindings = {};
        _parseNote = r.error ?? '解析失败';
      });
      return;
    }
    final graph = r.graph!;
    final detected = detectComfyuiBindings(graph);
    final errs = validateComfyuiBindings(graph, detected);
    setState(() {
      _graph = graph;
      // 已有绑定优先保留（用户手改过就别覆盖），只对新增槽位用自动发现结果。
      final merged = <String, List<List<String>>>{};
      for (final e in detected.entries) {
        merged[e.key] = _bindings[e.key] ?? e.value;
      }
      _bindings = merged;
      _parseNote = '节点 ${graph.length} 个 · 识别到 ${detected.length} 个可填参数'
          '${errs.isEmpty ? '' : '\n校验提示：${errs.take(3).join('；')}'}';
    });
  }

  Map<String, dynamic> _parsePresets() {
    final out = <String, dynamic>{};
    for (final line in _presets.text.split('\n')) {
      final i = line.indexOf('=');
      if (i <= 0) continue;
      final k = line.substring(0, i).trim();
      final v = line.substring(i + 1).trim();
      if (k.isEmpty || v.isEmpty) continue;
      out[k] = int.tryParse(v) ??
          double.tryParse(v) ??
          (v == 'true' ? true : (v == 'false' ? false : v));
    }
    return out;
  }

  @override
  Widget build(BuildContext context) {
    final comfyui = _isComfyui;
    return AlertDialog(
      title: Text(widget.existing == null ? '新增工作流' : '编辑工作流'),
      content: SizedBox(
        width: 440,
        child: SingleChildScrollView(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              TextField(
                controller: _name,
                decoration: const InputDecoration(
                    labelText: '名称（模型会看到，如「海报·竖版」）', isDense: true),
              ),
              const SizedBox(height: 8),
              DropdownButtonFormField<MediaKind>(
                value: _kind,
                isDense: true,
                decoration: const InputDecoration(labelText: '介质', isDense: true),
                items: const [
                  DropdownMenuItem(value: MediaKind.image, child: Text('图片')),
                  DropdownMenuItem(value: MediaKind.music, child: Text('音乐')),
                  DropdownMenuItem(value: MediaKind.video, child: Text('视频')),
                ],
                onChanged: (v) => setState(() => _kind = v ?? _kind),
              ),
              DropdownButtonFormField<String>(
                value: _backendId,
                isDense: true,
                decoration: const InputDecoration(labelText: '使用后端', isDense: true),
                items: [
                  for (final b in widget.backends)
                    DropdownMenuItem(value: b.id, child: Text(b.name)),
                ],
                onChanged: (v) => setState(() => _backendId = v ?? _backendId),
              ),
              SwitchListTile(
                contentPadding: EdgeInsets.zero,
                dense: true,
                title: const Text('设为该介质的默认', style: TextStyle(fontSize: 13)),
                value: _isDefault,
                onChanged: (v) => setState(() => _isDefault = v),
              ),
              if (comfyui) ...[
                TextField(
                  controller: _json,
                  maxLines: 8,
                  style: const TextStyle(fontSize: 11, fontFamily: 'monospace'),
                  decoration: const InputDecoration(
                    labelText: 'ComfyUI 工作流 JSON（菜单 Save → API Format）',
                    isDense: true,
                    alignLabelWithHint: true,
                  ),
                ),
                Row(
                  children: [
                    TextButton.icon(
                      onPressed: _reparse,
                      icon: const Icon(Icons.data_array_outlined, size: 16),
                      label: const Text('解析并自动识别参数落点'),
                    ),
                    // 手机上贴 10 万字符的 JSON 是不现实的（长按全选+粘贴在软键盘下
                    // 基本点不准），所以给一条"从文件选"的正路：把手机里的
                    // API 格式 JSON 直接读进输入框。
                    TextButton.icon(
                      onPressed: _importFromJson,
                      icon: const Icon(Icons.folder_open, size: 16),
                      label: const Text('从文件导入'),
                    ),
                    const SizedBox(width: 8),
                    Expanded(
                      child: Text(_parseNote,
                          style: const TextStyle(fontSize: 10.5, height: 1.3)),
                    ),
                  ],
                ),
                if (_graph != null && _bindings.isNotEmpty)
                  Padding(
                    padding: const EdgeInsets.only(top: 4),
                    child: Wrap(
                      spacing: 6,
                      runSpacing: 2,
                      children: [
                        for (final e in _bindings.entries)
                          Chip(
                            label: Text(
                                '${e.key}→${e.value.map((b) => '${b[0]}.${b[1]}').join(',')}',
                                style: const TextStyle(fontSize: 10)),
                            visualDensity: VisualDensity.compact,
                            materialTapTargetSize:
                                MaterialTapTargetSize.shrinkWrap,
                            onDeleted: () =>
                                setState(() => _bindings.remove(e.key)),
                          ),
                      ],
                    ),
                  ),
                Text('绑定＝"模型给的参数写进哪个节点的哪个输入"。识别错了就删掉那条再重新识别；'
                    '没绑定的参数不会写进节点（不会瞎猜）。',
                    style: TextStyle(fontSize: 10.5, color: Colors.grey.shade600)),
                TextField(
                  controller: _outputNodes,
                  decoration: const InputDecoration(
                      labelText: '产物节点 id（逗号分隔，可空＝全扫）',
                      hintText: '如 9,15',
                      isDense: true),
                  style: const TextStyle(fontSize: 12),
                ),
              ],
              TextField(
                controller: _presets,
                maxLines: 4,
                style: const TextStyle(fontSize: 11, fontFamily: 'monospace'),
                decoration: const InputDecoration(
                  labelText: '固定参数（每行 key=value，如 steps=4 / duration=30）',
                  isDense: true,
                  alignLabelWithHint: true,
                ),
              ),
            ],
          ),
        ),
      ),
      actions: [
        TextButton(onPressed: () => Navigator.pop(context), child: const Text('取消')),
        FilledButton(
          onPressed: () async {
            final name = _name.text.trim();
            if (name.isEmpty) {
              setState(() => _parseNote = '名称必填');
              return;
            }
            if (comfyui && _graph == null) {
              setState(() => _parseNote = _parseNote.isEmpty ? '请先解析工作流 JSON' : _parseNote);
              return;
            }
            final wf = MediaWorkflow(
              id: widget.existing?.id ?? const Uuid().v4(),
              name: name,
              backendId: _backendId,
              kind: _kind,
              isDefault: _isDefault,
              workflowJson: comfyui ? _graph : null,
              argBindings: _bindings,
              presets: _parsePresets(),
              outputNodeIds: _outputNodes.text
                  .split(',')
                  .map((e) => e.trim())
                  .where((e) => e.isNotEmpty)
                  .toList(),
              builtin: widget.existing?.builtin ?? false,
            );
            await ref.read(settingsProvider.notifier).upsertMediaWorkflow(wf);
            if (mounted) Navigator.pop(context, true);
          },
          child: const Text('保存'),
        ),
      ],
    );
  }
}
