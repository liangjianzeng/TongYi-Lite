#!/usr/bin/env bash
# s1_watchdog.sh v2 — attach 保活：10s 巡检。
# 健康判据：attach 进程在 ＋ 最新日志有 "is available at" ＋ 末行不是
# "Waiting for"（断连僵死）。任一不满足 → pkill 全部 attach 并重建。
# logcat -G 16M 后 VM 行长期驻留 buffer，发现式重建无需重启 app。
set -u
D=<redacted-tailscale-740>:5555
REPO=/home/jianzengliang/MyWork/TongYi-Lite/TongYi-Lite
FL=/home/jianzengliang/flutter/bin/flutter
for round in $(seq 1 600); do
  LATEST=$(ls -t /tmp/flutter_attach_*.log 2>/dev/null | head -1)
  HEALTHY=0
  if pgrep -f "flutter.*attach" >/dev/null 2>&1 && [ -n "$LATEST" ]; then
    if grep -q "is available at" "$LATEST" 2>/dev/null && ! tail -1 "$LATEST" 2>/dev/null | grep -q "Waiting for"; then
      HEALTHY=1
    elif [ $(( $(date +%s) - $(stat -c %Y "$LATEST" 2>/dev/null || echo 0) )) -lt 60 ]; then
      # 宽限：未确认但日志还新鲜的 attach（setup 进行中/正在等行）不动它，
      # 避免和作业 full_setup 的 attach 打架；>60s 仍无 "available" 才算僵尸。
      HEALTHY=1
    fi
  fi
  if [ "$HEALTHY" = "0" ]; then
    pkill -f "flutter.*attach" >/dev/null 2>&1
    sleep 1
    cd "$REPO" || exit 1
    ALOG="/tmp/flutter_attach_wd_$(date +%s).log"
    ( sleep 5400 | "$FL" attach -d "$D" > "$ALOG" 2>&1 & )
    i=0; OK=0
    while [ $i -lt 8 ]; do sleep 4; grep -q "is available at" "$ALOG" 2>/dev/null && { OK=1; break; }; i=$((i+1)); done
    echo "[$(date +%H:%M:%S)] wd r$round: attach rebuilt ok=$OK ($ALOG)"
    [ "$OK" = "1" ] && sleep 20
  fi
  sleep 10
done
