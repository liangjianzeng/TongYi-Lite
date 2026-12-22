#!/usr/bin/env bash
# s1_legs.sh v4 — 小米13 (740/A7X) MiniCPM5-15B-A2.5B-IQ3_XXS S1 驻留腿·抗flap持久跑手
# L1=D-cold（出货 GPU 姿态）/ L2=D-warm / L3=C-warm（纯 CPU 标准图）。
# v4 要点：
#  - 每腿一条合并表达式（loadModel.then→completionWithMessages）：一次 fire 覆盖
#    load+gen，链路窗口需求减半；fire 后表达式在设备侧自跑，flap 不怕。
#  - full_setup 改 attach-first：logcat -c → 起 attach（等行）→ 重启 app（新行被
#    attach 捕获）→ 解析 VM 行 → forward → 白名单 → autoload 等待 → 1+1 门控。
#    （修 v3 两缺陷：attach 晚于行导致 buffer 冲转抓不到；lib/main.dart CWD 错。）
#  - deviceidle whitelist 每 setup 打一次＋s1_fixer.sh 并行守护（MIUI 冻结判例）。
# 标记走 logcat（debugPrint→flutter tag）；计时走 LEGTIME 行（设备时钟）。
set -u
D=<redacted-tailscale-740>:5555
DART=/home/jianzengliang/flutter/bin/cache/dart-sdk/bin/dart
FL=/home/jianzengliang/flutter/bin/flutter
TOOL=/home/jianzengliang/MyWork/TongYi-Lite/TongYi-Lite/tool
REPO=/home/jianzengliang/MyWork/TongYi-Lite/TongYi-Lite
EXPRD="$TOOL/s1_expr"
APP=com.dgxspark.tongyilite
WS_URL=""
VMPORT=""
DEADLINE=$(( $(date +%s) + 9000 ))

log() { echo "[$(date +%H:%M:%S)] $*"; }
ensure_buffer() { ar 10 shell "logcat -G 16M" >/dev/null 2>&1; log "logcat buffer set 16M (rc=$?)"; }
ar() { local t="${1:-20}"; shift; timeout "$t" adb -s "$D" "$@" 2>&1; }
dev_state() { timeout 15 adb devices | grep -F "$D" | awk '{print $2}'; }

wait_device() { # wait_device <max_rounds>
  local max="${1:-30}" i=0 S P
  while [ $i -lt "$max" ]; do
    S=$(dev_state)
    if [ "$S" = "device" ] && timeout 12 adb -s "$D" shell true >/dev/null 2>&1; then
      log "device OK"; return 0
    fi
    timeout 25 adb connect "$D" >/dev/null 2>&1
    sleep 3
    S=$(dev_state)
    if [ "$S" = "device" ] && timeout 12 adb -s "$D" shell true >/dev/null 2>&1; then
      log "device OK (try $((i+1)))"; return 0
    fi
    if [ $((i % 5)) -eq 4 ]; then
      P=$(ping -c 3 -W 2 <redacted-tailscale-740> 2>/dev/null | tail -1 | awk -F'/' '{printf "%.0f", $5}')
      log "  wait_device r$((i+1)): state=$S ping=${P:-?}ms"
      timeout 15 adb disconnect "$D" >/dev/null 2>&1
    fi
    sleep 7
    i=$((i+1))
  done
  log "wait_device TIMEOUT state=$(dev_state)"
  return 1
}

ensure_forward() {
  local i=0
  [ -z "$VMPORT" ] && return 1
  timeout 15 adb -s "$D" forward "tcp:$VMPORT" "tcp:$VMPORT" >/dev/null 2>&1
  while [ $i -lt 4 ]; do
    timeout 3 bash -c "echo > /dev/tcp/127.0.0.1/$VMPORT" 2>/dev/null && return 0
    timeout 15 adb -s "$D" forward "tcp:$VMPORT" "tcp:$VMPORT" >/dev/null 2>&1
    sleep 2; i=$((i+1))
  done
  log "FORWARD_FAIL port=$VMPORT"
  return 1
}

eval_raw() { timeout "${2:-30}" "$DART" "$TOOL/vm_eval.dart" "$WS_URL" "$1" 2>&1 | tail -1; }

# [S1 v7] 常驻 evaluate 通道：daemon 持 WS（flap 自愈重连）＋缓存 isolate/lib id，
# 每发成本 1 次 RPC。作业侧走 /dev/tcp 行协议，不再依赖链路瞬时稳定。
DAEMON_PORT=39443
start_daemon() {
  pkill -f vm_eval_daemon >/dev/null 2>&1; sleep 1
  ( "$DART" "$TOOL/vm_eval_daemon.dart" "$WS_URL" "$DAEMON_PORT" > /tmp/s1_vm_daemon.log 2>&1 & )
  sleep 3
  log "daemon started (ws=$WS_URL port=$DAEMON_PORT)"
}
tcp_eval() { # tcp_eval <expr> [timeout-sec] — daemon 行协议客户端
  local expr="$1" tmo="${2:-25}" R
  exec 3<>/dev/tcp/127.0.0.1/$DAEMON_PORT 2>/dev/null || { echo "TCP_CONNECT_FAIL"; return 1; }
  printf '%s\n' "$expr" >&3
  R=$(timeout "$tmo" head -1 <&3 2>/dev/null)
  exec 3<&- 2>/dev/null; exec 3>&- 2>/dev/null
  echo "$R"
}

ensure_channel() {
  wait_device 6 || return 1
  ensure_forward || return 1
  local i=0 R
  while [ $i -lt 3 ]; do
    R=$(tcp_eval "1+1" 25)
    echo "$R" | grep -q "Instance" && { log "CHANNEL_OK: $R"; return 0; }
    log "  channel-try$((i+1)): ${R:0:90}"
    ensure_forward
    i=$((i+1)); sleep 4
  done
  return 1
}

full_setup() {
  log "FULL_SETUP: attach-first"
  wait_device 10 || return 1
  cd "$REPO" || return 1
  ar 12 shell "dumpsys deviceidle whitelist +$APP >/dev/null 2>&1"
  ar 15 logcat -c
  local ALOG="/tmp/flutter_attach_$(date +%s).log"
  pkill -f "flutter.*attach" >/dev/null 2>&1
  sleep 1
  ( sleep 5400 | "$FL" attach -d "$D" > "$ALOG" 2>&1 & )
  sleep 5
  ar 15 shell "am force-stop $APP"
  sleep 2
  ar 15 shell "am start -n $APP/.MainActivity" >/dev/null 2>&1
  local i=0
  while [ $i -lt 25 ]; do
    sleep 4
    grep -q "is available at" "$ALOG" 2>/dev/null && break
    i=$((i+1))
  done
  if grep -q "is available at" "$ALOG" 2>/dev/null; then log "attach confirmed ($ALOG)"; else log "attach NOT confirmed ($ALOG)"; fi
  local VL="" i=0
  while [ $i -lt 15 ]; do
    sleep 2
    VL=$(ar 15 shell "logcat -d -s flutter 2>/dev/null | grep 'Dart VM service is listening' | tail -1" | tr -d '\r')
    [ -n "$VL" ] && break
    i=$((i+1))
  done
  [ -z "$VL" ] && { log "FULL_SETUP: no VM line"; return 1; }
  local URL AUTH
  URL=$(echo "$VL" | grep -oE 'http://127\.0\.0\.1:[0-9]+/[^/ ]*/' | head -1)
  VMPORT=$(echo "$URL" | sed -E 's|http://127.0.0.1:([0-9]+)/.*|\1|')
  AUTH=$(echo "$URL" | sed -E 's|http://127.0.0.1:[0-9]+/([^/]*)/?$|\1|')
  WS_URL="ws://127.0.0.1:$VMPORT/$AUTH/ws"
  log "FULL_SETUP: VM=$WS_URL"
  printf '%s\n%s\n%s\n' "$VMPORT" "$AUTH" "$WS_URL" > /tmp/s1_vm_state 2>/dev/null
  start_daemon
  ensure_forward || return 1
  ar 25 shell "for j in \$(seq 1 20); do logcat -d -s flutter:V TongYiLite:V InferenceEngine:V llama:V 2>/dev/null | grep -qE 'Model loaded|loadModel result' && break; sleep 3; done" >/dev/null 2>&1
  ensure_channel
}

poll() { # poll <marker> <iters> — 设备侧循环；8 次链路重试（间隔 20s）
  local m="$1" it="$2" i=0 R
  while [ $i -lt 8 ]; do
    R=$(timeout 40 adb -s "$D" shell "for j in \$(seq 1 $it); do logcat -d -s flutter 2>/dev/null | grep -q '$m' && break; sleep 3; done; logcat -d -s flutter 2>/dev/null | grep '$m' | tail -3" | tr -d '\r')
    if [ -n "$R" ]; then echo "$R"; return 0; fi
    i=$((i+1)); sleep 20
  done
  echo "POLL_FAIL:$m"
  return 1
}

memsnap() { log "---MEM $1---"; ar 20 shell "grep -E 'MemAvailable|MemFree' /proc/meminfo; P=\$(pidof $APP); [ -n \"\$P\" ] && cat /proc/\$P/status | grep -E 'VmRSS|VmSwap'"; }
natlines() { log "---NATIVE $1---"; ar 25 shell "logcat -d -s TongYiLite:V llama:V flutter:V InferenceEngine:V 2>/dev/null | grep -E 'MoE cap|n_gpu_layers|split-MoE|KV cache|warmup|Model loaded|offload|compute buffer|cap gate|prefill' | tail -12"; }

run_leg() { # run_leg <L1|L2|L3> <arm> — 合并表达式一次 fire
  local L="$1" ARM="$2" el e
  el=$(echo "$L" | tr 'A-Z' 'a-z')
  log "=== LEG $L ARM=$ARM ==="
  memsnap "${L}-before"
  ar 15 shell "log -t LEGTIME FIRE_LEG_${L}"
  ensure_forward || true
  e=$(cat "$EXPRD/expr_leg_${el}.txt")
  R=$(tcp_eval "$e" 40)
  echo "$R" > "/tmp/s1_${L}_vm.txt"
  case "$R" in
    RESULT*) log "LEG ${L} FIRED: ${R:0:100}" ;;
    *)       log "LEG ${L} FIRE_ERROR: ${R:0:120}" ;;
  esac
  poll "LEG_LOAD_${L}" 200 || return 1
  ensure_forward || true
  natlines "${L}-load"
  memsnap "${L}-after-load"
  poll "GEN_${L}" 300 || return 1
  ensure_forward || true
  memsnap "${L}-after-gen"
  return 0
}

log "S1 v5 start — budget until $(date -d @$DEADLINE +%H:%M)"
ensure_buffer
ar 15 shell "svc power stayon true" >/dev/null 2>&1
# [S1 v6] 跨作业重启保留信道状态：上次成功 parse 的 VMPORT/AUTH/WS_URL。
# 陈旧（app 已被别人重启）时 gate 会失败并走 full_setup 自愈。
if [ -f /tmp/s1_vm_state ]; then
  VMPORT=$(sed -n 1p /tmp/s1_vm_state); AUTH=$(sed -n 2p /tmp/s1_vm_state); WS_URL=$(sed -n 3p /tmp/s1_vm_state)
  [ -n "$WS_URL" ] && log "state loaded: VM=$WS_URL"
fi
[ -n "$WS_URL" ] && start_daemon
DONE_L1=0; DONE_L2=0; DONE_L3=0
for pass in 1 2 3 4 5 6 7 8 9 10 11 12 13 14; do
  [ $DONE_L1 -eq 1 ] && [ $DONE_L2 -eq 1 ] && [ $DONE_L3 -eq 1 ] && break
  [ $(date +%s) -gt $DEADLINE ] && { log "DEADLINE reached"; break; }
  if ! ensure_channel; then
    full_setup || { log "pass$pass: setup failed — waiting"; wait_device 20; continue; }
  fi
  if [ $DONE_L1 -eq 0 ]; then
    run_leg L1 D && DONE_L1=1 || log "L1 failed — retry next pass"
  fi
  if [ $DONE_L2 -eq 0 ] && [ $DONE_L1 -eq 1 ]; then
    run_leg L2 D && DONE_L2=1 || log "L2 failed — retry next pass"
  fi
  if [ $DONE_L3 -eq 0 ] && [ $DONE_L2 -eq 1 ]; then
    run_leg L3 C && DONE_L3=1 || log "L3 failed — retry next pass"
  fi
done
log "=== FINAL: L1=$DONE_L1 L2=$DONE_L2 L3=$DONE_L3 ==="
ar 15 shell "svc power stayon false" >/dev/null 2>&1
ar 15 shell "input keyevent KEYCODE_SLEEP" >/dev/null 2>&1
