#!/bin/bash
# 线B 缺腿② verify-n8 真路由 census（goal-0cbf976a；40min 预算）
# 目标：temp0 产品 build 双窗 ids 区 → 激活专家命中谱（dequant-once charter 的 scratch 预算锚）
# 纪律：X3 / 冷却 150s / temp0 / MT64 / CTX2048 / 腿前机检 stayon=0 / WAKEUP 即用即 SLEEP /
#       MemAvailable courtesy 采样（<4GB 休机）/ 双 server 端口自探绝不 kill-server
# 用法：K90=<redacted-tailscale>:5555 MODEL_ID=minicpm5-15b-a2.5b-iq3_xxs ./leg2_verify_n8_census.sh
set -euo pipefail
K90="${K90:?need K90 adb target}"
MODEL_ID="${MODEL_ID:?need catalog modelId}"
APK=com.dgxspark.tongyilite
CMD=/storage/emulated/0/TongYiLite/measure_cmd.json
ACK=/storage/emulated/0/TongYiLite/measure_ack.json
OUT_DIR="_bench/census_n8_$(date +%Y%m%d)"
mkdir -p "$OUT_DIR"

probe_port() {  # 双 server 自探（判例：USB 来回换主）
  for p in "" "-P 15037"; do
    adb $p devices 2>/dev/null | grep -q "^${K90%%:*}" && { echo "adb $p -s $K90"; return; }
  done
  echo "adb -s $K90"  # 网络腿兜底
}
A="$(probe_port)"

preflight() {
  local s; s=$($A shell settings get global stay_on_while_plugged_in | tr -d '\r')
  [ "$s" = "0" ] || { $A shell svc power stayon false; echo "stayon $s -> 0 (trace!)"; }
  local mem; mem=$($A shell "grep MemAvailable /proc/meminfo" | grep -o '[0-9]*')
  [ "$mem" -ge 4194304 ] || { echo "MemAvailable ${mem}kB <4GB，休机再跑"; exit 2; }
}

census_window() {  # $1=window(1|2) $2=round
  local w="$1" rnd="$2" nonce="census_w${w}_r${rnd}_$(date +%s)"
  $A shell "am force-stop $APK; rm -f $CMD $ACK" 2>/dev/null
  printf '{"modelId":"%s","prompt":"请依次用一句话介绍春、夏、秋、冬四个季节，每个季节单独成行。","tag":"census","timeoutMs":300000,"backend":"opencl","nonce":"%s","n_ctx":2048,"n_threads":4,"temperature":0,"max_tokens":64}' \
    "$MODEL_ID" "$nonce" > /tmp/census_cmd.json
  $A shell "input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard; monkey -p $APK -c android.intent.category.LAUNCHER 1 >/dev/null 2>&1" 2>/dev/null
  $A push /tmp/census_cmd.json "$CMD" >/dev/null
  # ids 区抓取：AUDIT 路由行（ids/expert-hit 族）全量落盘后本地 grep（判例：在线翻主 buffer 必扑空）
  ( timeout 240 $A logcat -d -v time 2>/dev/null > "$OUT_DIR/raw_w${w}_r${rnd}.log" ) &
  local LP=$!
  for _ in $(seq 1 48); do
    sleep 5
    $A shell "test -f $ACK" 2>/dev/null | grep -q . && break
  done
  wait $LP 2>/dev/null || true
  grep -aoE "ids[^)]{0,120}|expert[_ ]?hit[^,;]{0,80}|selected=[a-z]+" "$OUT_DIR/raw_w${w}_r${rnd}.log" \
    > "$OUT_DIR/ids_w${w}_r${rnd}.txt" || true
  echo "window=$w round=$rnd ids_lines=$(wc -l < "$OUT_DIR/ids_w${w}_r${rnd}.txt")"
  $A shell "input keyevent KEYCODE_SLEEP" 2>/dev/null
  sleep 150
}

preflight
for r in 1 2 3; do
  census_window 1 "$r"   # 窗1＝产品默认路由
  census_window 2 "$r"   # 窗2＝verify-n8 路径（同轮交错；若窗2 需 env 闩，K90 复通首日核对闩名后补 vk_flags.conf 行）
done
echo "== census 产物：$OUT_DIR/ids_*.txt——激活专家命中谱聚合后钉 dequant-once charter scratch 预算锚"
