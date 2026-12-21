#!/usr/bin/env bash
# 明早预注册矩阵 driver（附 B，预算 10 轮 ≤13）。前置：用户已开 TongYi-Lite 并允许开跑。
# 判读：
#   阶段1 adapt×3 均值 ≥11.8 → 达标收口（P0 判决锤）；
#   阶段2 decomp×3 ≥7 → B' 收编进自适应组合；
#   阶段3 bm16 复现 5.9±0.2（对照组健康检查）；
#   阶段4 sched 取 split_dbg.txt（16 CPU 岛点名）；
#   阶段5 加载日志三新行（pinned/layer input buffer/[B'] 探针家族）。
# NO_ACK 纪律：连续 2 次 NO_ACK 即停，查焦点（历史判例=用户刷手机抢前台 MIUI 冻结加载）。
set -u
D=${DSDEV:-<redacted-tailscale-830>:5555}
W=/tmp/measure_window
LOG=$W/morning_$(date +%H%M).log
export DSDEV=$D
APK=/home/jianzengliang/MyWork/TongYi-Lite/TongYi-Lite/build/app/outputs/flutter-apk/app-debug.apk

echo "== phase 0: 通道与包 ==" | tee -a "$LOG"
adb devices | grep -q "$D" || { adb kill-server; sleep 2; adb start-server >/dev/null 2>&1; adb connect "$D"; sleep 2; }
adb -s "$D" shell 'dumpsys power | grep -m1 -o "mWakefulness=[A-Za-z]*"' | grep -q Awake \
    || echo "!! 屏幕非 Awake——请点亮并解锁后继续" | tee -a "$LOG"
timeout 240 adb -s "$D" install -r "$APK" 2>&1 | tail -1 | tee -a "$LOG"
adb -s "$D" shell "logcat -c"   # 清日志圈让阶段5取证纯净

focus_guard() {
  F=$(adb -s "$D" shell 'dumpsys window 2>/dev/null | grep -m1 mCurrentFocus' | tr -d '\r')
  echo "-- focus: $F" | tee -a "$LOG"
  case "$F" in *tongyilite*|*TongYiLite*) ;; *) echo "!! 前台非 TongYi-Lite（NO_ACK 高危），暂停等用户" | tee -a "$LOG"; return 1;; esac
}

# ds_x3.sh 内部即三连（勿再套循环——预算判例：误套=9×3 超支）
for CONF in adapt decomp bm16; do
  echo "===== phase: $CONF x3 ==" | tee -a "$LOG"
  focus_guard || break
  ( cd "$W" && bash ds_x3.sh "$CONF" on 64 ) 2>&1 | tee -a "$LOG"
  NACK=$(tail -6 "$LOG" | grep -c NO_ACK)
  [ "$NACK" -ge 2 ] && { echo "!! NO_ACK×2 停跑查焦点" | tee -a "$LOG"; break; }
done
# islands 取证单轮（sched 臂=GGML_SCHED_SPLIT_DEBUG，速度无意义只收 split_dbg）
echo "===== phase: sched x1 ==" | tee -a "$LOG"
if focus_guard; then
  MATHP="计算：一个水池有进水管和出水管。进水管单独注满需6小时，出水管单独放空需8小时。两管同开，注满空池需几小时？请给出推导与最终分数结果。"
  ( cd "$W" && MT=64 PROMPT="$MATHP" bash ds_one.sh on 0 sched sched_r1 ) 2>&1 | tee -a "$LOG"
fi

echo "===== phase 5: 取证日志 =====" | tee -a "$LOG"
adb -s "$D" shell "logcat -d | grep -aE 'pinned to injection-layer|layer input buffer|DFlash target features|B..' | tail -25" 2>&1 | grep -v adbd | tee -a "$LOG"
adb -s "$D" shell "cat /storage/emulated/0/TongYiLite/split_dbg.txt 2>/dev/null | head -30" 2>&1 | grep -v adbd | tee -a "$LOG"
echo "done. log=$LOG"
