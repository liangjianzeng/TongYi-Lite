part of '../settings_screen.dart';

// =========================================================================
// 媒体后端面板（生图 / 生乐 / 生视频）—— 左栏 🎬 图标的主体页面。
//
// 三层解耦在这里全部可见（这是**故意**的，不是没做完）：
//   ① 后端对象：一台机器/一个服务 = 一条记录，可配多个（ComfyUI 为主接入）；
//   ② 工作流槽位：具名配方，绑到某个后端，ComfyUI 贴「Save (API Format)」JSON；
//   ③ 快捷动作：/图 /乐 /视 口令（模型侧走同名工具）。
//
// 排版纪律（2026-12-02 重排，钉子见 test/screens/media_gen_panel_layout_test.dart）：
// - **一行一件事**：一台后端 / 一条配方 = 一行，图标承载"是什么"，标题承载"叫什么"，
//   摘要行承载"能不能用"（地址 · 能力 · 探测时间），异常才多一行橙色告警；
// - **不重复显示同一个字段**：物种由图标说（名字里写了才补后缀）、介质由图标说、
//   默认由星标说 —— 写两遍就是两遍噪音；
// - **解释性文字一律进底部「说明」折叠区**，且只说没法从界面自己看出来的事；
//   状态类文案（旧通道已关闭之类）没事可报时就不出现；
// - 低频动作收进尾部 ⋮ 菜单，尾部宽度是窄面板里标题的生死线。
//
// 其它纪律（照本仓既有做法）：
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
    // 工作流按介质聚合排列（默认配方顶到组首）：窄面板里同类条目相邻，
    // 就不用每行再写一遍"图片 / 音乐"来交代它是干什么的。
    final workflows = [...settings.mediaWorkflows]
      ..sort((a, b) => a.kind.index != b.kind.index
          ? a.kind.index - b.kind.index
          : (b.isDefault ? 1 : 0) - (a.isDefault ? 1 : 0));

    return ListView(
      padding: const EdgeInsets.fromLTRB(12, 10, 12, 24),
      children: [
        _buildToggleTitle(
          '启用媒体生成',
          settings.mediaEnabled,
          (v) => notifier.setMediaEnabled(v),
        ),
        if (!settings.mediaEnabled)
          _warn('已关闭：三个生成工具不注册，以下配置暂不生效。'),

        _sectionRow(
          context,
          '后端',
          count: backends.length,
          onAdd: () => _showBackendDialog(context, ref, null),
        ),
        if (backends.isEmpty)
          _hint('还没有后端 —— 点右上「新增」。ComfyUI 主接入，Unsloth 为辅。')
        else
          _group(context, [
            for (final b in backends) _backendRow(context, ref, b),
          ]),

        _sectionRow(
          context,
          '工作流',
          count: workflows.length,
          onAdd: backends.isEmpty
              ? null
              : () => _showWorkflowDialog(context, ref, null, backends),
        ),
        if (workflows.isEmpty)
          _hint('还没有工作流 —— API 端点型后端可不建，ComfyUI 必须建。')
        else
          _group(context, [
            for (final w in workflows) _workflowRow(context, ref, w, backends),
          ]),

        _help(context, settings),
      ],
    );
  }

  // ------------------------------------------------------------- 排版骨架

  /// 段落头 = 标题 + 条数 + 行尾「新增」。
  /// 原来"新增后端/新增工作流"是列表下方各一整行 TextButton，列表越长越要点到
  /// 屏幕外面去；标题行右侧是拇指最舒服的位置，也省掉两行高度。
  Widget _sectionRow(BuildContext context, String title,
      {required int count, VoidCallback? onAdd}) {
    return Padding(
      padding: const EdgeInsets.only(top: 14, bottom: 2),
      child: Row(
        children: [
          Expanded(
            child: Text(
              title,
              style: Theme.of(context)
                  .textTheme
                  .titleSmall
                  ?.copyWith(fontWeight: FontWeight.w700, fontSize: 13),
            ),
          ),
          Text('$count',
              style: TextStyle(fontSize: 11, color: Colors.grey.shade500)),
          if (onAdd != null)
            TextButton.icon(
              onPressed: onAdd,
              style: TextButton.styleFrom(
                visualDensity: VisualDensity.compact,
                minimumSize: const Size(0, 28),
                padding: const EdgeInsets.symmetric(horizontal: 6),
                tapTargetSize: MaterialTapTargetSize.shrinkWrap,
              ),
              icon: const Icon(Icons.add, size: 16),
              label: const Text('新增', style: TextStyle(fontSize: 12)),
            ),
        ],
      ),
    );
  }

  /// 同组条目收进一张圆角卡，行间用发丝分隔线 —— 省掉每条一个卡片的间距开销。
  Widget _group(BuildContext context, List<Widget> rows) {
    final scheme = Theme.of(context).colorScheme;
    final cells = <Widget>[];
    for (var i = 0; i < rows.length; i++) {
      if (i > 0) {
        cells.add(Divider(
            height: 1,
            thickness: 0.6,
            color: scheme.outlineVariant.withValues(alpha: 0.6)));
      }
      cells.add(rows[i]);
    }
    return Container(
      margin: const EdgeInsets.only(top: 4),
      decoration: BoxDecoration(
        color: scheme.surfaceContainerLow,
        borderRadius: BorderRadius.circular(10),
        border: Border.all(color: scheme.outlineVariant.withValues(alpha: 0.8)),
      ),
      child: Column(children: cells),
    );
  }

  Widget _hint(String text) => Padding(
        padding: const EdgeInsets.fromLTRB(4, 4, 4, 6),
        child: Text(text,
            style: TextStyle(fontSize: 11.5, height: 1.4, color: Colors.grey.shade600)),
      );

  Widget _warn(String text) => Padding(
        padding: const EdgeInsets.fromLTRB(4, 4, 4, 4),
        child: Text(text,
            style: TextStyle(
                fontSize: 11.5, height: 1.4, color: Colors.orange.shade800)),
      );

  static String _probeAgo(DateTime t) {
    final d = DateTime.now().difference(t);
    if (d.inMinutes < 1) return '刚刚';
    if (d.inMinutes < 60) return '${d.inMinutes} 分钟前';
    if (d.inHours < 24) return '${d.inHours} 小时前';
    return '${d.inDays} 天前';
  }

  static const Map<MediaBackendKind, String> _kindLabels = {
    MediaBackendKind.comfyui: 'ComfyUI',
    MediaBackendKind.unsloth: 'Unsloth',
    MediaBackendKind.generic: '通用',
    MediaBackendKind.acestep: 'ACE-Step',
  };

  static const Map<MediaBackendKind, IconData> _kindIcons = {
    MediaBackendKind.comfyui: Icons.account_tree_outlined,
    MediaBackendKind.unsloth: Icons.bolt_outlined,
    MediaBackendKind.generic: Icons.dns_outlined,
    MediaBackendKind.acestep: Icons.music_note_outlined,
  };

  /// 能力的单字标签 —— 与口令 /图 /乐 /视 同一套说法，比"图片/音乐/视频"省一半宽。
  static const Map<MediaKind, String> _capShort = {
    MediaKind.image: '图',
    MediaKind.music: '乐',
    MediaKind.video: '视',
  };

  /// 显示用地址：去掉 `http(s)://` 与尾部路径，窄面板里省 8~10 个字符。
  static String _hostLabel(String url) {
    if (url.isEmpty) return '';
    var s = url;
    final i = s.indexOf('://');
    if (i >= 0) s = s.substring(i + 3);
    final j = s.indexOf('/');
    if (j > 0) s = s.substring(0, j);
    return s.isEmpty ? url : s;
  }

  /// 名字里已经写了物种（"ComfyUI"、"ACE-Step 常驻"）就不再补一遍后缀。
  /// 截图里那三条 `ComfyUI · ComfyUI` 就是这么来的。
  static bool _nameMentionsKind(String name, String kindLabel) {
    final n = name.toLowerCase().replaceAll(RegExp(r'[\s·\-_/()]'), '');
    final k = kindLabel.toLowerCase().replaceAll(RegExp(r'[\s\-_]'), '');
    return n.contains(k);
  }

  // ---------------------------------------------------------------- 说明区

  /// 说明性文字全部收进这一个折叠区（默认收起）。原先"聊天里直接说 / 批量装机 /
  /// 旧图像生成设置"三段常驻灰字占了半屏，日常没人看、要找时又淹没在列表里。
  /// 旧通道那条**只在真的还开着时**才显示 —— "已关闭"不是需要播报的信息。
  Widget _help(BuildContext context, InferenceSettings s) {
    final lines = <Widget>[
      _cmd('/图 柴犬 --size 1024x1024 --seed 7'),
      _cmd('/乐 30 秒 lo-fi 暖音 --duration 30'),
      _cmd('/视 镜头推近，雪花飘落 --duration 4 --fps 8'),
      _note('旗标：--size --width --height --steps --seed --duration --fps --n，'
          '认不出的一律忽略不报错；未就绪时 /图 回落旧图像通道。'),
      _note('模型自动调用走同名工具 generate_image / generate_music / '
          'generate_video（智能体模式，需模型支持函数调用）。'),
      _note('批量装机：tongyilite_media_config.json 放进 Download/TongYi-Lite/ '
          '重启即预置，同一份只应用一次，不覆盖这里手改的地址。'),
      if (s.imageGenEnabled)
        _note('旧图像通道仍开启（${s.imageGenBaseUrl} · ${s.imageGenModel}），'
            '两条通道并存，可在「API 接入」里关掉它。'),
    ];
    return Theme(
      data: Theme.of(context).copyWith(dividerColor: Colors.transparent),
      child: ExpansionTile(
        tilePadding: EdgeInsets.zero,
        childrenPadding: const EdgeInsets.only(left: 2, bottom: 6),
        iconColor: Colors.grey.shade600,
        collapsedIconColor: Colors.grey.shade400,
        trailing: const Icon(Icons.expand_more, size: 18),
        title: Text('说明 · 口令 / 旗标 / 批量装机',
            style: TextStyle(fontSize: 12, color: Colors.grey.shade700)),
        children: lines,
      ),
    );
  }

  Widget _cmd(String text) => Padding(
        padding: const EdgeInsets.only(left: 2, bottom: 2),
        child: Text(text,
            style: const TextStyle(
                fontSize: 11, fontFamily: 'monospace', height: 1.4)),
      );

  Widget _note(String text) => Padding(
        padding: const EdgeInsets.only(left: 2, top: 4),
        child: Text(text,
            style: TextStyle(fontSize: 11, height: 1.4, color: Colors.grey.shade600)),
      );

  // ---------------------------------------------------------------- 后端行

  /// 一行一台后端：物种图标（颜色＝状态）+ 名称 + 一条"地址·能力·探测"摘要。
  /// 不再显示的东西各有原因：物种后缀由图标承担（名字里已写了才不重复）、
  /// "能力："前缀去掉（单字标签本身就是说能力）、探测结论只在**不通**时出现
  /// （绿色重复播报"可达"是噪音，健康度靠图标颜色 + 点一下就能重探）。
  Widget _backendRow(BuildContext context, WidgetRef ref, MediaBackend b) {
    final scheme = Theme.of(context).colorScheme;
    final kindLabel = _kindLabels[b.kind]!;
    final host = _hostLabel(b.effectiveBaseUrl);
    final caps = b.capabilities
        .map((c) => _capShort[mediaKindOfCapability(c)]!)
        .toList();
    final note = b.lastProbeNote ?? '';
    final probeFailed = b.enabled && note.startsWith('不通');

    final meta = <String>[
      if (!b.enabled) '已停用',
      host.isEmpty ? '未填地址' : host,
      if (caps.isNotEmpty) caps.join('/'),
      if (b.lastProbeAt != null) '探测 ${_probeAgo(b.lastProbeAt!)}',
    ].join('  ·  ');

    final warn = b.enabled
        ? (caps.isEmpty
            ? '未勾选能力，模型不会调用它'
            : (probeFailed ? note : null))
        : null;

    return _ItemRow(
      icon: _kindIcons[b.kind]!,
      iconColor: !b.enabled
          ? Colors.grey.shade400
          : host.isEmpty
              ? Colors.orange.shade700
              : probeFailed
                  ? Colors.red.shade400
                  : scheme.primary,
      dim: !b.enabled,
      title: _nameMentionsKind(b.name, kindLabel)
          ? b.name
          : '${b.name} · $kindLabel',
      meta: meta,
      warn: warn,
      onTap: () => _showBackendDialog(context, ref, b),
      trailing: _MoreMenu(
        tooltip: '${b.name} 的操作',
        items: [
          _MenuAction('probe', '测试连接并探测能力', Icons.wifi_tethering),
          _MenuAction(
              'toggle',
              b.enabled ? '停用这台' : '启用这台',
              b.enabled ? Icons.toggle_off_outlined : Icons.toggle_on_outlined),
          if (host.isNotEmpty) _MenuAction('copy', '复制地址', Icons.copy),
          _MenuAction('delete', '删除', Icons.delete_outline),
        ],
        onSelected: (v) async {
          switch (v) {
            case 'probe':
              await _probeBackend(context, ref, b);
            case 'toggle':
              await ref
                  .read(settingsProvider.notifier)
                  .upsertMediaBackend(b.copyWith(enabled: !b.enabled));
            case 'copy':
              await Clipboard.setData(ClipboardData(text: b.effectiveBaseUrl));
              if (context.mounted) {
                ScaffoldMessenger.of(context).showSnackBar(
                    SnackBar(content: Text('已复制 ${b.effectiveBaseUrl}')));
              }
            case 'delete':
              await _confirmDeleteBackend(context, ref, b);
          }
        },
      ),
    );
  }

  // ------------------------------------------------------------- 工作流行

  /// 一行一条配方：介质由图标承担（列表已按介质排在一起），默认由标题旁的
  /// 实心星承担 —— 原来标题写"★默认"、尾部又挂一个星标按钮，同一个信息两处见。
  Widget _workflowRow(
      BuildContext context, WidgetRef ref, MediaWorkflow w, List<MediaBackend> backends) {
    MediaBackend? backend;
    for (final b in backends) {
      if (b.id == w.backendId) backend = b;
    }
    final bound = w.argBindings.isEmpty
        ? (w.workflowJson == null ? 'API 端点' : '未绑参数')
        : '绑定 ${w.argBindings.length} 参数';
    final meta = <String>[
      if (!w.enabled) '已停用',
      backend?.name ?? '后端已删',
      bound,
      if (w.presets.isNotEmpty) '预设 ${w.presets.length}',
      if (w.outputNodeIds.isNotEmpty) '产物 ${w.outputNodeIds.join(',')}',
    ].join('  ·  ');
    // 停用条**不再报"跑不起来"**：那三句（后端已删/已停用/未填地址）是说给
    // "本该能跑却跑不了"的配方的，一条被有意关掉的配方不需要红字催办，
    // 摘要里的「已停用」已经说完了。图标转灰 + 整行压暗足以表达状态。
    final warn = w.enabled
        ? (backend == null
            ? '所指后端已删除，进编辑重新指定'
            : (!backend.enabled
                ? '后端已停用，这条跑不起来'
                : (backend.effectiveBaseUrl.isEmpty ? '后端未填地址，这条跑不起来' : null)))
        : null;

    return _ItemRow(
      icon: switch (w.kind) {
        MediaKind.image => Icons.image_outlined,
        MediaKind.music => Icons.music_note_outlined,
        MediaKind.video => Icons.videocam_outlined,
      },
      iconColor: !w.enabled
          ? Colors.grey.shade400
          : (warn == null
              ? Theme.of(context).colorScheme.primary
              : Colors.orange.shade700),
      dim: !w.enabled,
      // 星标 = "这条会被自动选中"，与停用互斥；关掉的配方即便仍占着 isDefault
      // 也不该亮星（provider 里"设为默认"会顺带启用，所以这个组合只在手工停用
      // 一条默认配方时出现）。
      starred: w.isDefault && w.enabled,
      title: w.name,
      meta: meta,
      warn: warn,
      onTap: () => _showWorkflowDialog(context, ref, w, backends),
      trailing: _MoreMenu(
        tooltip: '${w.name} 的操作',
        items: [
          _MenuAction(
              'toggle',
              w.enabled ? '停用这条' : '启用这条',
              w.enabled
                  ? Icons.toggle_off_outlined
                  : Icons.toggle_on_outlined),
          if (!w.isDefault)
            _MenuAction('default', '设为该介质的默认', Icons.star_outline),
          _MenuAction('edit', '编辑', Icons.edit_outlined),
          _MenuAction('delete', '删除', Icons.delete_outline),
        ],
        onSelected: (v) async {
          switch (v) {
            case 'toggle':
              await ref
                  .read(settingsProvider.notifier)
                  .setMediaWorkflowEnabled(w.id, !w.enabled);
            case 'default':
              await ref
                  .read(settingsProvider.notifier)
                  .setDefaultMediaWorkflow(w.id);
            case 'edit':
              await _showWorkflowDialog(context, ref, w, backends);
            case 'delete':
              await ref.read(settingsProvider.notifier).removeMediaWorkflow(w.id);
              if (context.mounted) {
                ScaffoldMessenger.of(context)
                    .showSnackBar(SnackBar(content: Text('已删除「${w.name}」')));
              }
          }
        },
      ),
    );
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
// 条目行 / 溢出菜单（媒体面板专用）
//
// 为什么不用 ListTile：rail 面板内容区窄（约 200~280dp），ListTile 的 leading 40dp
// + 尾部三个 IconButton（≈144dp）只给标题留 40dp 左右，地址被折成
// "http://100.100." / "140.75:8188" 三行（2026-12-02 截图就是这个样子）。
// 这里 leading 收成一个 16px 图标、尾部收成一个 ⋮ 菜单，标题与摘要各占一行。
// ---------------------------------------------------------------------------

/// 一行条目：状态图标 + 标题（可带默认星标）+ 单行摘要 + 可选橙色告警 + 尾部操作。
class _ItemRow extends StatelessWidget {
  final IconData icon;
  final Color iconColor;
  final String title;
  final String meta;
  final String? warn;
  final bool dim;
  final bool starred;
  final Widget? trailing;
  final VoidCallback? onTap;

  const _ItemRow({
    required this.icon,
    required this.iconColor,
    required this.title,
    required this.meta,
    this.warn,
    this.dim = false,
    this.starred = false,
    this.trailing,
    this.onTap,
  });

  @override
  Widget build(BuildContext context) {
    final titleStyle = TextStyle(
      fontSize: 13,
      fontWeight: FontWeight.w600,
      color: dim ? Colors.grey.shade500 : null,
    );
    return Material(
      color: Colors.transparent,
      child: InkWell(
        onTap: onTap,
        child: Padding(
          padding: const EdgeInsets.fromLTRB(10, 8, 2, 8),
          child: Row(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Padding(
                padding: const EdgeInsets.only(top: 2, right: 8),
                child: Icon(icon,
                    size: 16, color: dim ? Colors.grey.shade400 : iconColor),
              ),
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Row(
                      children: [
                        Expanded(
                            child: Text(title,
                                maxLines: 1,
                                overflow: TextOverflow.ellipsis,
                                style: titleStyle)),
                        if (starred)
                          const Padding(
                            padding: EdgeInsets.only(left: 4),
                            child: Icon(Icons.star,
                                size: 12, color: Colors.amber),
                          ),
                      ],
                    ),
                    if (meta.isNotEmpty) ...[
                      const SizedBox(height: 1),
                      Tooltip(
                        message: meta,
                        child: Text(meta,
                            maxLines: 1,
                            overflow: TextOverflow.ellipsis,
                            style: TextStyle(
                                fontSize: 11,
                                height: 1.25,
                                color: Colors.grey.shade600)),
                      ),
                    ],
                    if (warn != null) ...[
                      const SizedBox(height: 2),
                      Text(warn!,
                          maxLines: 2,
                          overflow: TextOverflow.ellipsis,
                          style: TextStyle(
                              fontSize: 10.5,
                              height: 1.25,
                              color: Colors.orange.shade800)),
                    ],
                  ],
                ),
              ),
              if (trailing != null) trailing!,
            ],
          ),
        ),
      ),
    );
  }
}

class _MenuAction {
  final String value;
  final String label;
  final IconData icon;
  const _MenuAction(this.value, this.label, this.icon);
}

/// 尾部单图标溢出菜单：把低频动作（启停 / 复制 / 删除）收起来，
/// 高频的"探测"仍是第一项。语义标签靠 tooltip，读屏与真机自动化都吃它。
class _MoreMenu extends StatelessWidget {
  final String tooltip;
  final List<_MenuAction> items;
  final ValueChanged<String> onSelected;

  const _MoreMenu({
    required this.tooltip,
    required this.items,
    required this.onSelected,
  });

  @override
  Widget build(BuildContext context) {
    return PopupMenuButton<String>(
      tooltip: tooltip,
      padding: EdgeInsets.zero,
      constraints: const BoxConstraints(minWidth: 30, minHeight: 30),
      icon: const Icon(Icons.more_vert),
      iconSize: 18,
      offset: const Offset(0, 26),
      onSelected: onSelected,
      itemBuilder: (_) => [
        for (final a in items)
          PopupMenuItem<String>(
            value: a.value,
            height: 40,
            child: Row(
              children: [
                Icon(a.icon, size: 16, color: Colors.grey.shade600),
                const SizedBox(width: 8),
                Text(a.label, style: const TextStyle(fontSize: 13)),
              ],
            ),
          ),
      ],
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

  /// 每种类型一句话说清"填什么、能出什么"就够；展开成段的教学文字是噪音，
  /// 需要细节的人去面板底部的「说明」折叠区看。
  String get _kindHint => switch (_kind) {
        MediaBackendKind.comfyui =>
          '填 WebUI 地址（默认端口 $kComfyuiDefaultPortLabel），'
              '工作流贴「Save (API Format)」JSON。',
        MediaBackendKind.unsloth =>
          'OpenAI 兼容端点（/v1/images/generations 等），Tailscale 自签 https 已放行。',
        MediaBackendKind.generic =>
          '「提交→轮询→取件」形状的服务，端点路径写在 defaults 键里。',
        MediaBackendKind.acestep =>
          '只出音乐，填 http://<内网IP>:$kAceStepDefaultPort；显存与预热由服务端自管。',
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
              Row(
                crossAxisAlignment: CrossAxisAlignment.end,
                children: [
                  Expanded(
                    flex: 3,
                    child: TextField(
                      controller: _name,
                      decoration:
                          const InputDecoration(labelText: '名称', isDense: true),
                      onChanged: (_) => setState(() {}),
                    ),
                  ),
                  const SizedBox(width: 8),
                  Expanded(
                    flex: 2,
                    child: DropdownButtonFormField<MediaBackendKind>(
                      value: _kind,
                      isDense: true,
                      decoration:
                          const InputDecoration(labelText: '类型', isDense: true),
                      items: const [
                        DropdownMenuItem(
                            value: MediaBackendKind.comfyui,
                            child: Text('ComfyUI')),
                        DropdownMenuItem(
                            value: MediaBackendKind.unsloth,
                            child: Text('Unsloth')),
                        DropdownMenuItem(
                            value: MediaBackendKind.generic,
                            child: Text('通用端点')),
                        DropdownMenuItem(
                            value: MediaBackendKind.acestep,
                            child: Text('ACE-Step')),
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
                  ),
                ],
              ),
              Padding(
                padding: const EdgeInsets.only(top: 4, bottom: 4),
                child: Text(_kindHint,
                    style: TextStyle(fontSize: 11, color: Colors.grey.shade700)),
              ),
              TextField(
                controller: _baseUrl,
                decoration: const InputDecoration(
                    labelText: '服务地址',
                    hintText: 'http://192.168.1.20:8188',
                    isDense: true),
                keyboardType: TextInputType.url,
                onChanged: (_) => setState(() {}),
              ),
              const SizedBox(height: 8),
              TextField(
                controller: _apiKey,
                decoration: const InputDecoration(
                    labelText: 'API Key（可空＝无鉴权）', isDense: true),
                obscureText: true,
              ),
              // 显存/预热是**服务端**的事，app 只有消费权（真机 2026-12-01 定）。
              // 曾在这里放过「预热」「释放显存」两个按钮，撤掉的真正理由不是省一次点击：
              // 释放显存是**跨用户**的破坏性动作 —— 这台机器可能正被别人出片，一点就把
              // 人家常驻的权重踢下卡，下一个人白等 40 秒上卡。谁该管显存由服务端定
              // （ACE-Step 的 /unload 留给机器自己的看门狗/管理员去调），客户端一概不碰。
              // 结论已并进 _kindHint 的 ACE-Step 一句话，不再单占一段灰字。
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
              Text('探测只报告，勾选才生效',
                  style: TextStyle(fontSize: 10.5, color: Colors.grey.shade600)),
              const SizedBox(height: 2),
              // 三个"默认模型名"是低频字段（ComfyUI 基本留空），收进折叠区，
              // 只在 API 端点型后端（必填）或已填过时默认展开。
              ExpansionTile(
                tilePadding: EdgeInsets.zero,
                childrenPadding: const EdgeInsets.only(left: 2),
                initiallyExpanded: _kind != MediaBackendKind.comfyui ||
                    _imageModel.text.isNotEmpty ||
                    _musicModel.text.isNotEmpty ||
                    _videoModel.text.isNotEmpty,
                trailing: const Icon(Icons.expand_more, size: 18),
                title: Text('默认模型名（可空）',
                    style: TextStyle(fontSize: 12, color: Colors.grey.shade700)),
                children: [
                  TextField(
                      controller: _imageModel,
                      decoration: const InputDecoration(
                          labelText: '出图', isDense: true,
                          helperText: 'API 端点型必填；ComfyUI 可空',
                          helperMaxLines: 1),
                      style: const TextStyle(fontSize: 12)),
                  TextField(
                      controller: _musicModel,
                      decoration: const InputDecoration(
                          labelText: '配乐', isDense: true),
                      style: const TextStyle(fontSize: 12)),
                  TextField(
                      controller: _videoModel,
                      decoration: const InputDecoration(
                          labelText: '视频', isDense: true),
                      style: const TextStyle(fontSize: 12)),
                ],
              ),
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
  late bool _enabled;
  String _parseNote = '';
  Map<String, dynamic>? _graph;
  Map<String, List<List<String>>> _bindings = {};

  /// 行内小按钮：默认 TextButton 高 40、左右 16 内边距，在 440dp 的对话框里
  /// 两个按钮加一句解析结论就挤成两行。
  static final ButtonStyle _denseTextButton = TextButton.styleFrom(
    visualDensity: VisualDensity.compact,
    minimumSize: const Size(0, 30),
    padding: const EdgeInsets.symmetric(horizontal: 6),
    tapTargetSize: MaterialTapTargetSize.shrinkWrap,
  );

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
    _enabled = e?.enabled ?? true; // 新建 = 默认启用（用户没理由为"建一条先用不上"的配方买单）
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
                    labelText: '名称',
                    hintText: '如「海报·竖版」（模型会看到）',
                    isDense: true),
              ),
              const SizedBox(height: 8),
              // 两个下拉各占半行：它们都只是"选一个"，竖着排两次是把一屏留给滚动。
              Row(
                crossAxisAlignment: CrossAxisAlignment.end,
                children: [
                  Expanded(
                    child: DropdownButtonFormField<MediaKind>(
                      value: _kind,
                      isDense: true,
                      decoration:
                          const InputDecoration(labelText: '介质', isDense: true),
                      items: const [
                        DropdownMenuItem(value: MediaKind.image, child: Text('图片')),
                        DropdownMenuItem(value: MediaKind.music, child: Text('音乐')),
                        DropdownMenuItem(value: MediaKind.video, child: Text('视频')),
                      ],
                      onChanged: (v) => setState(() => _kind = v ?? _kind),
                    ),
                  ),
                  const SizedBox(width: 8),
                  Expanded(
                    child: DropdownButtonFormField<String>(
                      value: _backendId,
                      isDense: true,
                      decoration: const InputDecoration(
                          labelText: '使用后端', isDense: true),
                      items: [
                        for (final b in widget.backends)
                          DropdownMenuItem(value: b.id, child: Text(b.name)),
                      ],
                      onChanged: (v) =>
                          setState(() => _backendId = v ?? _backendId),
                    ),
                  ),
                ],
              ),
              SwitchListTile(
                contentPadding: EdgeInsets.zero,
                dense: true,
                title: const Text('启用该工作流', style: TextStyle(fontSize: 13)),
                value: _enabled,
                onChanged: (v) => setState(() => _enabled = v),
              ),
              SwitchListTile(
                contentPadding: EdgeInsets.zero,
                dense: true,
                title: const Text('设为该介质的默认', style: TextStyle(fontSize: 13)),
                value: _isDefault,
                // 设默认即"以后就靠它跑" ⇒ 顺带打开启用开关（调度器只认启用的默认，
                // 一条关着的默认谁的活都抢不到，用户只会看到"设了默认没反应"）。
                // 这里同步翻开关是为了**别骗眼睛**：让两个开关显示成保存后的真状态。
                onChanged: (v) => setState(() {
                  _isDefault = v;
                  if (v) _enabled = true;
                }),
              ),
              if (comfyui) ...[
                TextField(
                  controller: _json,
                  maxLines: 8,
                  style: const TextStyle(fontSize: 11, fontFamily: 'monospace'),
                  decoration: const InputDecoration(
                    labelText: '节点图 JSON（API Format）',
                    hintText: 'ComfyUI 菜单 Save → API Format',
                    isDense: true,
                    alignLabelWithHint: true,
                  ),
                ),
                Row(
                  children: [
                    TextButton.icon(
                      onPressed: _reparse,
                      style: _denseTextButton,
                      icon: const Icon(Icons.data_array_outlined, size: 16),
                      label: const Text('解析节点图'),
                    ),
                    // 手机上贴 10 万字符的 JSON 是不现实的（长按全选+粘贴在软键盘下
                    // 基本点不准），所以给一条"从文件选"的正路：把手机里的
                    // API 格式 JSON 直接读进输入框。
                    TextButton.icon(
                      onPressed: _importFromJson,
                      style: _denseTextButton,
                      icon: const Icon(Icons.folder_open, size: 16),
                      label: const Text('从文件导入'),
                    ),
                    const SizedBox(width: 4),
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
                Text('识别错了删掉那条再重新解析；没绑定的参数不会写进节点。',
                    style: TextStyle(fontSize: 10.5, color: Colors.grey.shade600)),
                TextField(
                  controller: _outputNodes,
                  decoration: const InputDecoration(
                      labelText: '产物节点 id（可空＝全扫）',
                      hintText: '逗号分隔，如 9,15',
                      isDense: true),
                  style: const TextStyle(fontSize: 12),
                ),
              ],
              TextField(
                controller: _presets,
                maxLines: 3,
                style: const TextStyle(fontSize: 11, fontFamily: 'monospace'),
                decoration: const InputDecoration(
                  labelText: '固定参数（每行 key=value）',
                  hintText: 'steps=4 · duration=30',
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
              // 不拿 isDefault 反推 enabled，也不拿 enabled 反抹 isDefault：
              // "停用那条占位默认、让真配方顶上，回头再开回来还是默认"是这功能最值钱的
              // 用法（出厂播种的 出图/配乐/短片·默认 就是空壳，正该被这样按下去）。
              // 调度器只看启用的池子，所以"默认但停用"是安全的临让位，不是矛盾态。
              enabled: _enabled,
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
