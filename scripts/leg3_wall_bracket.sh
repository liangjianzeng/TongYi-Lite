#!/bin/bash
# §6-2 K90 墙 bracket 臂B/臂C（goal-0cbf976a 腿③续；臂A＝shell 域 measure X3 已交 L313）
# 判据真源（L321 纸面检纪律）：
#   · mapped 计数器＝ggml-hexagon.cpp p1a_stats_json（:138）→ hex_p0_log `{"ev":"p1a-snapshot","live_mapped":..,"peak_mapped":..}` 行
#   · vmem 顶探针＝ggml_hexagon_measure_max_vmem（:3751，GGML_HEXAGON_VMEM 未设才跑——臂B 禁设该 env）
#   · 常量禁当顶：HTP_OP_MAX_VMEM_DEFAULT 3200MiB 是推导值，SM8550 真顶比常量低 ~800MiB（L213②）
# 【同池依赖闸（L322 纸面检判例）】臂B/C 全部依赖 NPU session 点火——NPU 候 HEXAGON_Tools。
#   preflight 用 HTP0 点火行判生死，未点火＝exit 2（防空烧机时）。
# 纪律：X3 / 冷却 150s / temp0 / MT64 / CTX2048 / 五件套机检 / WAKEUP 即用即 SLEEP / 双 server 自探
# 用法：K90=<redacted-tailscale>:5555 MODEL_ID=MiniCPM5-15B-A2.5B-IQ3_XXS ./leg3_wall_bracket.sh [B|C]
set -euo pipefail
K90="${K90:?need K90 adb target}"
MODEL_ID="${MODEL_ID:?need catalog modelId}"
ARM="${1:-B}"
APK=com.dgxspark.tongyilite
CMD=/storage/emulated/0/TongYiLite/measure_cmd.json
ACK=/storage/emulated/0/TongYiLite/measure_ack.json
OUT_DIR="_bench/bracket_${ARM}_$(date +%Y%m%d)"
mkdir -p "$OUT_DIR"

probe_port() {
  for p in "" "-P 15037"; do
    adb $p devices 2>/dev/null | grep -q "^${K90%%:*}" && { echo "adb $p -s $K90"; return; }
  done
  echo "adb -s $K90"
}
A="$(probe_port)"

preflight() {
  "$(dirname "$0")/../tool/k90_precheck.sh" "$K90" || { echo "precheck RED → 禁开工"; exit 2; }
  # instrument 实弹（L320 判例）
  local apk; apk=$($A shell pm path $APK | head -1 | tr -d '\r' | sed 's/package://')
  [ "$($A shell "unzip -p $apk lib/arm64-v8a/libggml-hexagon.so | grep -ac 'p1a-snapshot'" | tr -d '\r')" -ge "1" ] \
    || { echo "装机包缺 p1a instrument（空枪）"; exit 2; }
  # NPU 点火闸（同池依赖 L322）：近期日志找 HTP0 new session（对家金标行）——无＝Tools 未到，臂B/C 禁跑
  $A shell "logcat -d 2>/dev/null | grep -ac 'HTP0 new session'" | grep -qv '^0$' \
    || { echo "NPU 未点火（HTP0 零行）——臂B/C 与 NPU 同池，候 HEXAGON_Tools，禁空烧"; exit 2; }
  # vmem env 洁净闸：GGML_HEXAGON_VMEM 若被 conf 钉死，measure 探针哑火
  # [L330 判例] 同 leg5 型 set -e 陷阱：洁净态 grep -aq rc=1 收尾函数→调用点静默杀。改 if/fi＋显式 return。
  if $A shell "cat /storage/emulated/0/TongYiLite/vk_flags.conf 2>/dev/null" | grep -aq "GGML_HEXAGON_VMEM"; then
    echo "conf 里钉了 GGML_HEXAGON_VMEM＝探针被旁路，先撤该行"; exit 2
  fi
  return 0
}

run_round() {  # $1=臂参数：B=vmem 二分步 MiB 数 / C=n_ctx 值
  # [L330 判例] 同 leg5：local 单语句自引用＝set -u 雷，拆两条。
  local p="$1" rnd="$2"
  local nonce="brk${ARM}_${p}_r${rnd}_$(date +%s)"
  $A shell "logcat -c; am force-stop $APK; rm -f $CMD $ACK" 2>/dev/null
  local nctx=4096 extra=""   # [L329] 臂A/B 默认钉明事实条件 4096（原 n_ctx 键错位，事实一直是配置值）
  if [ "$ARM" = "C" ]; then nctx="$p"; fi   # 臂C 阶梯真生效（键修后 512/1024/2048 实打实变 ctx）
  # 臂B 的 32MiB 二分＝由外层二分器喂 $p（本次尝试的 vmem 上限 MiB）；探针自跑，我们只读计数器与成败
  if [ "$ARM" = "B" ]; then extra=""; fi
  # [L329 键漂移修复] n_ctx/temperature/max_tokens→contextSize/temp/maxTokens
  # （真键 measure_cmd.dart:192/202/266）；temp0 greedy；newSession:true 灭历史滚动；
  # n_threads 摘除。臂C 阶梯值经 $nctx 注入 contextSize（解析器下限 512，阶梯合规）。
  printf '{"modelId":"%s","prompt":"请用三句话介绍量子计算的基本原理。","tag":"bracket","timeoutMs":300000,"backend":"opencl","nonce":"%s","contextSize":%s,"temp":0,"maxTokens":0,"newSession":true}' \
    "$MODEL_ID" "$nonce" "$nctx" > /tmp/brk_cmd.json
  if [ "$ARM" = "B" ]; then
    # 用 conf 面钉探针上限（measure 口 env 只认 conf，L271 判例）——二分器设定
    $A shell "echo GGML_HEXAGON_VMEM_MEASURE_CAP=$p > /storage/emulated/0/TongYiLite/vk_flags.conf"
  fi
  $A shell "input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard; monkey -p $APK -c android.intent.category.LAUNCHER 1 >/dev/null 2>&1" 2>/dev/null
  $A push /tmp/brk_cmd.json "$CMD" >/dev/null
  ( timeout 320 $A logcat -v time > "$OUT_DIR/raw_${p}_r${rnd}.log" 2>/dev/null ) &
  local LP=$!
  for _ in $(seq 1 60); do
    sleep 5
    $A shell "test -f $ACK && cat $ACK" 2>/dev/null | grep -q "$nonce" && break
  done
  sleep 3; wait $LP 2>/dev/null || true
  local ack; ack=$($A shell cat "$ACK" 2>/dev/null || echo '{}')
  local ok peak live
  ok=$(echo "$ack" | grep -o '"ok":true' | wc -l)
  peak=$(grep -aoE '"peak_mapped":[0-9]+' "$OUT_DIR/raw_${p}_r${rnd}.log" | tail -1 | cut -d: -f2)
  live=$(grep -aoE '"live_mapped":[0-9]+' "$OUT_DIR/raw_${p}_r${rnd}.log" | tail -1 | cut -d: -f2)
  echo "arm=$ARM param=$p round=$rnd ok=$ok peak_mapped=${peak:-null} live_mapped=${live:-null}"
  # sanity（L213）：pass 轮 peak_mapped 必须 ≥1323MiB 当量（单位以计数器口径为准，首轮人工核口径后机检化）
  [ "$ok" = "1" ] && [ -z "${peak:-}" ] && echo "  WARN: pass 轮无 p1a-snapshot 行（哑火/计数器口径待核）"
  echo "$ack" | grep -q '"responsePreview"' || echo "  WARN: 内容判据缺（$p r$rnd）"
  $A shell "rm -f /storage/emulated/0/TongYiLite/vk_flags.conf" 2>/dev/null   # 跑后清 conf（防 CAP 残留串腿）
  $A shell "input keyevent KEYCODE_SLEEP" 2>/dev/null
  sleep 150
}

preflight
if [ "$ARM" = "B" ]; then
  echo "== 臂B：32MiB 二分由外层驱动——本脚本单轮模式，外层循环示例："
  echo "   lo=1024 hi=3584; while [ \$((hi-lo)) -gt 32 ]; do mid=\$(((lo+hi)/2)); ./leg3_wall_bracket.sh B ... 判 ok 收放边界"
  run_round "${VMEM_CAP:-2048}" 1
else
  for n in 512 1024 2048; do   # 臂C：形态忠实 n_ctx 阶梯
    for r in 1 2 3; do run_round "$n" "$r"; done
  done
fi
echo "== 产物：$OUT_DIR/；数字照抄 raw 日志 p1a-snapshot 行，禁转写"
