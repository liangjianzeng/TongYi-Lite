#!/bin/bash
# K90 15B 实机 t/s（用户令＝唯一要交的数；L308 事故后安全版）
# 用法：先人工确认 K90 可用（微信退干净/看屏），然后 K90=<adb目标> ./k90_15b_measure.sh [X3|X1]
# 纪律：守卫余量禁 <512（L308 判例）；腿前 mem 预检；X3/冷却 150s/temp0/MT64/CTX2048；WAKEUP 即用即 SLEEP
set -euo pipefail
K90="${K90:?adb target, e.g. <redacted-tailscale>:5555}"
ROUNDS="${1:-X3}"; ROUNDS="${ROUNDS#X}"
APK=com.dgxspark.tongyilite
CMD=/storage/emulated/0/TongYiLite/measure_cmd.json
ACK=/storage/emulated/0/TongYiLite/measure_ack.json
A="adb -s $K90"

# 0) 守卫安全配置（L308 教训：128/512 压死 adbd；512/1024 为下限）
printf 'TONGYILITE_OOM_PRE_HEADROOM_MB=512\nTONGYILITE_OOM_POST_HEADROOM_MB=1024\n' > /tmp/vk_flags.conf
$A push /tmp/vk_flags.conf /storage/emulated/0/TongYiLite/vk_flags.conf >/dev/null

# 1) 内存预检（avail 必须 >9GB 才跑 6.4GB 权重；不足直接退出让人清后台）
AVAIL=$($A shell "grep MemAvailable /proc/meminfo" | grep -o '[0-9]*')
AVAIL_GB=$((AVAIL/1048576))
echo "MemAvailable=${AVAIL_GB}GB"
[ "$AVAIL_GB" -ge 9 ] || { echo "AVAIL<9GB：请先清后台（微信等）再跑，禁压守卫硬来（L308 判例）"; exit 2; }

for r in $(seq 1 "$ROUNDS"); do
  NONCE="k15b_r${r}_$(date +%s)"
  $A shell "am force-stop $APK; rm -f $CMD $ACK; input keyevent KEYCODE_WAKEUP; sleep 1; wm dismiss-keyguard; monkey -p $APK -c android.intent.category.LAUNCHER 1 >/dev/null 2>&1" 2>/dev/null
  printf '{"modelId":"MiniCPM5-15B-A2.5B-IQ3_XXS","prompt":"请用三句话介绍量子计算的基本原理。","tag":"k15b","timeoutMs":280000,"backend":"opencl","nonce":"%s","n_ctx":2048,"n_threads":4,"temperature":0,"max_tokens":64}' "$NONCE" > /tmp/k15b.json
  $A push /tmp/k15b.json "$CMD" >/dev/null
  echo "round=$r nonce=$NONCE pushed, waiting ack..."
  DONE=0
  for _ in $(seq 1 60); do   # ≤300s
    sleep 5
    if $A shell "test -f $ACK" >/dev/null 2>&1; then
      ACKJ=$($A shell "head -c 700 $ACK" 2>/dev/null || true)
      echo "$ACKJ" | tr ',' '\n' | grep -E '"ok"|decode|tok|tFirst|error|backend' || true
      DONE=1; break
    fi
  done
  [ "$DONE" = 1 ] || echo "round=$r NO_ACK(300s)——查 logcat：adb -s $K90 logcat -d | grep -aE 'TongYiLite|llama|oom'"
  # 内容判据（防假绿，禁 tok-md5）
  $A shell "head -c 700 $ACK" 2>/dev/null | grep -q "responsePreview" && \
    echo "  preview: $($A shell "head -c 700 $ACK" 2>/dev/null | grep -o '"responsePreview":"[^"]*' | cut -c20-80)"
  $A shell "input keyevent KEYCODE_SLEEP" 2>/dev/null
  [ "$r" -lt "$ROUNDS" ] && { echo "cooldown 150s"; sleep 150; }
done
echo "== 判读：ok=true＋decode t/s 三行取中位＝今日 15B K90 GPU 数（对照 12-24 旧值 11.2-12.0；同机同模可比）"
