// vm_eval_daemon.dart — 常驻 VM service evaluate 通道（S1 v7）。
// 用法：dart tool/vm_eval_daemon.dart <ws-url> [tcp-port]
// 协议：TCP 行制。客户端连 127.0.0.1:port，发一行表达式（\n 结尾），
//       回一行 RESULT: …/EVAL_ERROR: …/VM_EVAL_FATAL: …。
// 动机：Tailscale flap 频发的链路上，每次 vm_eval 冷启动要做 ~10 次 RPC
// 握手（getVM/getIsolate×N/lib 扫描/evaluate），任何一次撞上 flap 就整发
// 失败。常驻 daemon 维持 WS（2s 退避重连）＋缓存 isolate/lib id，把每发
// 成本降到 1 次 RPC；evaluate 失败自动重发现并重试一次（app 重启换 id）。
import 'dart:async';
import 'dart:convert';
import 'dart:io';

String wsUrl = '';
WebSocket? ws;
var id = 0;
final pending = <int, Completer<Map<String, dynamic>>>{};
String? mainIsoId;
String? libId;
bool wsUp = false;

Future<void> connectWs() async {
  while (true) {
    try {
      final s = await WebSocket.connect(wsUrl);
      ws = s;
      wsUp = true;
      s.listen((data) {
        try {
          final msg = jsonDecode(data as String) as Map<String, dynamic>;
          if (msg.containsKey('id')) {
            final c = pending.remove(msg['id']);
            c?.complete(msg);
          }
        } catch (_) {}
      }, onDone: () {
        wsUp = false;
      }, onError: (_) {
        wsUp = false;
      });
      mainIsoId = null;
      libId = null; // 重连后重新发现（实例可能已换）
      return;
    } catch (e) {
      await Future<void>.delayed(const Duration(seconds: 2));
    }
  }
}

Future<Map<String, dynamic>> rpc(String method, Map<String, dynamic> params,
    [int timeoutSec = 20]) {
  final myId = ++id;
  final c = Completer<Map<String, dynamic>>();
  pending[myId] = c;
  ws!.add(jsonEncode({'jsonrpc': '2.0', 'id': myId, 'method': method, 'params': params}));
  return c.future.timeout(Duration(seconds: timeoutSec));
}

Future<bool> discover() async {
  try {
    final vm = await rpc('getVM', {});
    final isolates = (((vm['result'] ?? {})['isolates']) as List?) ?? [];
    Map<String, dynamic>? mainIso;
    for (final iso in isolates.cast<Map<String, dynamic>>()) {
      final detail = await rpc('getIsolate', {'isolateId': iso['id']});
      final r = ((detail['result'] ?? {}) as Map<String, dynamic>);
      if ((r['name'] as String? ?? '') == 'main') {
        mainIso = r;
        break;
      }
    }
    mainIso ??= isolates.isEmpty ? null : isolates.first as Map<String, dynamic>;
    if (mainIso == null) return false;
    mainIsoId = mainIso['id'] as String?;
    for (var attempt = 0; attempt < 10 && libId == null; attempt++) {
      final detail = await rpc('getIsolate', {'isolateId': mainIsoId});
      final libs = ((((detail['result'] ?? {})['libraries'])) as List?) ?? [];
      for (final l in libs.cast<Map<String, dynamic>>()) {
        if ((l['uri'] as String? ?? '').endsWith('inference_service.dart')) {
          libId = l['id'] as String?;
          break;
        }
      }
      if (libId == null) await Future<void>.delayed(const Duration(seconds: 2));
    }
    return mainIsoId != null && libId != null;
  } catch (e) {
    return false;
  }
}

Future<String> evaluateOnce(String expr) async {
  if (!wsUp || ws == null) return 'VM_EVAL_FATAL: ws down';
  if (mainIsoId == null || libId == null) {
    if (!await discover()) return 'VM_EVAL_FATAL: discover failed';
  }
  final ev = await rpc('evaluate',
      {'isolateId': mainIsoId, 'targetId': libId, 'expression': expr}, 90);
  if (ev.containsKey('error')) return 'EVAL_ERROR: ${jsonEncode(ev['error'])}';
  final r = ((ev['result'] ?? {}) as Map<String, dynamic>);
  return 'RESULT: ${r['type']} ${r['valueAsString'] ?? r['id'] ?? ''}';
}

Future<String> evaluate(String expr) async {
  try {
    var out = await evaluateOnce(expr);
    if (out.startsWith('EVAL_ERROR') || out.startsWith('VM_EVAL_FATAL')) {
      mainIsoId = null;
      libId = null;
      if (await discover()) out = await evaluateOnce(expr);
    }
    return out;
  } catch (e) {
    return 'VM_EVAL_FATAL: $e';
  }
}

Future<void> main(List<String> args) async {
  if (args.length < 1) {
    stderr.writeln('usage: vm_eval_daemon.dart <ws-url> [tcp-port]');
    exit(2);
  }
  wsUrl = args[0];
  final port = args.length > 1 ? int.parse(args[1]) : 39443;
  connectWs();
  final server = await ServerSocket.bind(InternetAddress.loopbackIPv4, port);
  stderr.writeln('daemon ready on 127.0.0.1:$port ws=$wsUrl');
  await for (final client in server) {
    var buf = '';
    client.listen((data) async {
      buf += utf8.decode(data, allowMalformed: true);
      while (buf.contains('\n')) {
        final i = buf.indexOf('\n');
        final expr = buf.substring(0, i);
        buf = buf.substring(i + 1);
        if (expr.trim().isNotEmpty) {
          final out = await evaluate(expr);
          client.add(utf8.encode('$out\n'));
        }
      }
    }, onError: (_) {}, onDone: () {});
  }
}
