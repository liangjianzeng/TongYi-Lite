#!/bin/bash
# K90 15B 实机 t/s（用户令＝唯一要交的数；L308 事故后安全版）
# 用法：先人工确认 K90 可用（微信退干净/看屏），然后 K90=<adb目标> ./k90_15b_measure.sh [X3|X1]
# 可选 env：MODEL_ID=<models/ 下文件名去 .gguf> TAG=<ack标签>（LCO 复测用；默认 IQ3_XXS/k15b）
#   SMARTMOE=<0|1>：非空时 cmd 追加 "smartMoe" 键（measure_cmd.dart:253-265 覆盖持久化
#   设置并 forceReload）——20261230 重打包件腿用 SMARTMOE=0 钉明整包形态＋强制重载新文件
# 纪律：守卫余量禁 <512（L308 判例）；腿前 mem 预检；X3/冷却 150s/temp0/MT64/CTX2048；WAKEUP 即用即 SLEEP
# 20261229 冻结案加固：①launch 验证（wakefulness+前台焦点，3 重试）②轮内屏幕守卫（每 ~60s 查 Dozing 即复醒）
#   ③NO_ACK 现场保全（wakefulness/focus/app_pid/cgroup.freeze/尾日志）④MODEL_ID/TAG 可覆盖
#   根因：stay_on_while_plugged_in 是 GLOBAL 键，护航误写 system → 屏 WAKEUP 后 ~10s 超时息屏
#   → Greeze FZ screen_off 冻结 app → 轮询 Timer 停摆 → NO_ACK（r2/r3 连体判例，日志 1129 场）。
set -euo pipefail
K90="${K90:?adb target, e.g. <redacted-tailscale>:5555}"
ROUNDS="${1:-X3}"; ROUNDS="${ROUNDS#X}"
APK=com.dgxspark.tongyilite
MODEL_ID="${MODEL_ID:-MiniCPM5-15B-A2.5B-IQ3_XXS}"
TAG="${TAG:-k15b}"
MODELS=/storage/emulated/0/TongYiLite/models
CMD=/storage/emulated/0/TongYiLite/measure_cmd.json
ACK=/storage/emulated/0/TongYiLite/measure_ack.json
A="adb -s $K90"

# 0) 守卫安全配置（L308 教训：128/512 压死 adbd；512/1024 为下限）
printf 'TONGYILITE_OOM_PRE_HEADROOM_MB=512\nTONGYILITE_OOM_POST_HEADROOM_MB=1024\n' > /tmp/vk_flags.conf
# [r7 H5b 20261230] VK_EXTRA 可选追加一行（如 LLAMA_Q3K_PLANES_VERIFY=1）；未设＝与 r6 逐位同
[ -n "${VK_EXTRA:-}" ] && printf '%s\n' "$VK_EXTRA" >> /tmp/vk_flags.conf
$A push /tmp/vk_flags.conf /storage/emulated/0/TongYiLite/vk_flags.conf >/dev/null

# 1) 内存预检（avail 必须 >9GB 才跑 6.4GB 权重；不足直接退出让人清后台）
AVAIL=$($A shell "grep MemAvailable /proc/meminfo" | grep -o '[0-9]*')
AVAIL_GB=$((AVAIL/1048576))
echo "MemAvailable=${AVAIL_GB}GB"
[ "$AVAIL_GB" -ge 9 ] || { echo "AVAIL<9GB：请先清后台（微信等）再跑，禁压守卫硬来（L308 判例）"; exit 2; }
$A shell "test -f $MODELS/$MODEL_ID.gguf" 2>/dev/null || { echo "模型文件缺失：$MODELS/$MODEL_ID.gguf"; exit 2; }

for r in $(seq 1 "$ROUNDS"); do
  NONCE="${TAG}_r${r}_$(date +%s)"
  # [teardown 静默窗移植 20261230] w2fix run1 r2 判例：force-stop 后 2s 即点火，
  #   7.7GB 页释放与加载 ramp 重叠 → LowMemDetector level 4(ai) → +117s SIGKILL。
  #   隔 12s 再 WAKEUP/点火；测量窗不变（load_ms 自 loadModel 起算），不触口径。
  #   LCO 轮2 同险（轮1 6.4GB app teardown）。轮1 干净首发，12s 仅为对齐纪律。
  $A shell "am force-stop $APK; rm -f $CMD $ACK; sleep 12" 2>/dev/null
  # [r5 暖态协议 20261230] prewarm 页缓存：force-stop 静默窗后、点火前把模型文件读进
  #   page cache，使 mmap load 走缓存。判例 L312/313 暖态 load 17.3s＜杀窗 19-26s
  #   （r1-r4 冷载 19-26s 死、仅 66-69% 载入，L356）。不改 decode t/s 口径（仅载入提速）。
  $A shell "cat $MODELS/$MODEL_ID.gguf > /dev/null" 2>/dev/null
  $A shell "input keyevent KEYCODE_WAKEUP; sleep 1; wm dismiss-keyguard; monkey -p $APK -c android.intent.category.LAUNCHER 1 >/dev/null 2>&1" 2>/dev/null
  # launch 验证（冻结案 20261229：不验证就 push，冻结轮白跑 300s）
  LOK=0
  for _ in 1 2 3; do
    sleep 3
    ST=$($A shell "dumpsys power | grep -m1 mWakefulness; dumpsys window | grep -m1 mCurrentFocus" 2>/dev/null | tr -d '\r' || true)
    WF=$(printf '%s' "$ST" | grep -o 'mWakefulness=[A-Za-z]*' | head -1 | cut -d= -f2 || true)
    if [ -n "$WF" ] && [ "$WF" != "Dozing" ] && [ "$WF" != "Off" ] && printf '%s' "$ST" | grep -q "$APK"; then LOK=1; break; fi
    echo "round=$r launch-verify retry (wakefulness=${WF:-?} focus=$(printf '%s' "$ST" | grep -o 'mCurrentFocus.*' | head -1 | cut -c1-60))"
    $A shell "input keyevent KEYCODE_WAKEUP; sleep 1; wm dismiss-keyguard; monkey -p $APK -c android.intent.category.LAUNCHER 1 >/dev/null 2>&1" 2>/dev/null
  done
  [ "$LOK" = 1 ] || echo "round=$r WARN：launch 验证未过（3 次重试后），仍 push——NO_ACK 时现场保全兜底"
  # [L329 键漂移修复] 原 n_ctx/temperature/max_tokens 三键与解析器错位
  # （真键 contextSize/temp/maxTokens，measure_cmd.dart:192/202/266）＝历史全程
  # 静默被忽略：事实条件一直是 ctx4096（配置值）/temp0.7（硬编码）/无上限/历史逐轮滚动。
  # 现名义化对齐事实＋纪律：contextSize4096（事实钉明）/ temp0（greedy 牌面 :200，
  # 首真用＝换带锚点，X3 重锚）/ maxTokens0（事实无上限，92-93tok 自然带为锚）/
  # newSession:true（R2' 判例灭历史滚动，今日 r1 实测 prompt 829ms clean-room）/
  # n_threads 摘除（解析器不认该键，线程数随 app 配置）。
  SMARTMOE_JSON=""
  [ -n "${SMARTMOE:-}" ] && SMARTMOE_JSON=",\"smartMoe\":\"$SMARTMOE\""
  printf '{"modelId":"%s","prompt":"请用三句话介绍量子计算的基本原理。","tag":"%s","timeoutMs":280000,"backend":"opencl","nonce":"%s","contextSize":4096,"temp":0,"maxTokens":0,"newSession":true%s}' "$MODEL_ID" "$TAG" "$NONCE" "$SMARTMOE_JSON" > /tmp/k15b.json
  $A push /tmp/k15b.json "$CMD" >/dev/null
  echo "round=$r nonce=$NONCE pushed, waiting ack..."
  DONE=0
  for i in $(seq 1 60); do   # ≤300s
    sleep 5
    if $A shell "test -f $ACK" >/dev/null 2>&1; then
      ACKJ=$($A shell "head -c 700 $ACK" 2>/dev/null || true)
      echo "$ACKJ" | tr ',' '\n' | grep -E '"ok"|decode|tok|tFirst|error|backend' || true
      DONE=1; break
    fi
    # 轮内屏幕守卫：每 ~60s 查一次，Dozing 即复醒（防 mid-round 超时冻结）
    # [20261230 增] 轮内后台守卫：焦点离开 app＝Greeze 冻结风险（r2 判例：用户开微信→
    #   app 退后台被冻 adj200→cmd 已消费但 load 挂起→无 ack，L354③），检出即 re-front。
    if [ $((i % 12)) -eq 0 ]; then
      WF=$($A shell "dumpsys power | grep -m1 mWakefulness" 2>/dev/null | tr -d '\r' || true)
      case "$WF" in *Dozing*|*Off*) echo "round=$r mid-round re-wake ($WF)"; \
        $A shell "input keyevent KEYCODE_WAKEUP; sleep 1; wm dismiss-keyguard" 2>/dev/null || true ;; esac
      # [r6 X2 教训 20261230] ③race 修复：原 pid 已死（lmkd 杀）⇒ cmd 被死实例
      # 消费，re-front 新实例仅启动时扫 cmd → cmdless 空转（r6 两轮判例）。
      # pid 死⇒先重推 cmd（同 nonce）再 monkey；pid 活⇒不重推（防生成中双发）。
      F=$($A shell "dumpsys window | grep -m1 mCurrentFocus" 2>/dev/null | tr -d '\r' || true)
      case "$F" in *"$APK"*) ;; *) echo "round=$r mid-round re-front ($F)"; \
        P=$($A shell "pidof $APK" 2>/dev/null | tr -d '\r' || true); \
        if [ -z "$P" ]; then echo "round=$r pid-dead -> re-push cmd"; $A push /tmp/k15b.json "$CMD" >/dev/null 2>&1 || true; fi; \
        $A shell "input keyevent KEYCODE_WAKEUP; sleep 1; monkey -p $APK -c android.intent.category.LAUNCHER 1" >/dev/null 2>&1 || true ;; esac
    fi
  done
  if [ "$DONE" != 1 ]; then
    echo "round=$r NO_ACK(300s)——现场保全："
    $A shell 'dumpsys power | grep -m1 mWakefulness; dumpsys window | grep -m1 mCurrentFocus; P=$(pidof com.dgxspark.tongyilite); echo app_pid=$P; for f in /sys/fs/cgroup/apps/uid_*/pid_$P/cgroup.freeze; do [ -f "$f" ] && echo "cgroup.freeze=$f:$(cat $f 2>/dev/null)"; done; logcat -d -t 400 | grep -aE "TongYiLite|llama|Greeze|PolicyMaker|oom" | tail -8' 2>/dev/null || true
  fi
  # 内容判据（防假绿，禁 tok-md5）
  $A shell "head -c 700 $ACK" 2>/dev/null | grep -q "responsePreview" && \
    echo "  preview: $($A shell "head -c 700 $ACK" 2>/dev/null | grep -o '"responsePreview":"[^"]*' | cut -c20-80)"
  # [20261230 K90 FP锁修正] 轮间 SLEEP→息屏复锁（FP 主锁，dismiss-keyguard no-op）→
  #   下轮启动于锁屏后（r2 判例：launch-verify 3 试皆败 focus=NotificationShade，L354②）。
  #   轮间保持亮屏（stay_on=7 护航，GLOBAL 键），仅末轮后 SLEEP；屏幕纪律不变：
  #   即用即睡、末轮即睡，不彻夜待命。
  if [ "$r" -ge "$ROUNDS" ]; then $A shell "input keyevent KEYCODE_SLEEP" 2>/dev/null; fi
  [ "$r" -lt "$ROUNDS" ] && { echo "cooldown 150s"; sleep 150; }
done
echo "== 判读：ok=true＋decode t/s 三行取中位＝今日 15B K90 GPU 数（对照 12-24 旧值 11.2-12.0；同机同模可比）"
