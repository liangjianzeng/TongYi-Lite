#!/usr/bin/env bash
# s1_fixer.sh — 并行抗冻结/抗息屏守护：每 ~60s 对小米13 重打
# deviceidle whitelist + WAKEUP + stayon true，并记录 mWakefulness。
# 与 s1_legs.sh 并行跑；MIUI 冻结（DL-DUPFIX 判例：冻结 ~1.5h）与息屏 idle
# 是 VM service 挂起的最可能根因，本守护持续抵消。
set -u
D=<redacted-tailscale-740>:5555
APP=com.dgxspark.tongyilite
for round in $(seq 1 100); do
  R=$(timeout 15 adb -s "$D" shell "dumpsys deviceidle whitelist +$APP >/dev/null 2>&1; input keyevent KEYCODE_WAKEUP; svc power stayon true; dumpsys power 2>/dev/null | grep -m1 mWakefulness; pidof $APP" 2>&1 | tr -d '\r' | tr '\n' ' ')
  if [ -n "$R" ]; then
    echo "[$(date +%H:%M:%S)] fixer r$round: $R"
  else
    echo "[$(date +%H:%M:%S)] fixer r$round: no-response"
  fi
  sleep 45
done
