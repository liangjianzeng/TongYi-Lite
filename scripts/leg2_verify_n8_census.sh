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
  # 五件套机检（L319 判例）＋instrument 实弹验收（L320 空枪判例）
  "$(dirname "$0")/../tool/k90_precheck.sh" "$K90" || { echo "precheck RED → 禁开工"; exit 2; }
  local apk; apk=$($A shell pm path com.dgxspark.tongyilite | head -1 | tr -d '\r' | sed 's/package://')
  [ "$($A shell "unzip -p $apk lib/arm64-v8a/libggml-opencl.so | grep -ac moe-route-audit" | tr -d '\r')" = "1" ] \
    || { echo "装机包缺 instrument（空枪）→ 先 install -r 真包"; exit 2; }
  # 窗2 闩名预检（L271 conf-only 判例；闩真源＝jni :1311 TONGYILITE_DSPARK_NMAX，
  # 范围 1≤n≤dspark_block_size——**首轮先读 LOGI "dspark n_draft_max override" 行核生效值**，
  # 若被钳到 block 尺寸则窗2 实际 n≠8，census 口径按实 n 记，禁按 8 假记）
  [ "${W2_NMAX:-8}" -ge 1 ] && [ "${W2_NMAX:-8}" -le 8 ] || { echo "W2_NMAX 越界"; exit 2; }
}

census_window() {  # $1=window(1|2) $2=round
  # [L330 判例] 同 leg5：local 单语句自引用＝set -u 雷，拆两条。
  local w="$1" rnd="$2"
  local nonce="census_w${w}_r${rnd}_$(date +%s)"
  $A shell "am force-stop $APK; rm -f $CMD $ACK" 2>/dev/null
  # env 闩面（L271：measure 口 env 只认 conf 文件；整写覆盖防串键）
  if [ "$w" = "2" ]; then
    $A shell "echo TONGYILITE_DSPARK_NMAX=${W2_NMAX:-8} > /storage/emulated/0/TongYiLite/vk_flags.conf"
  else
    $A shell "rm -f /storage/emulated/0/TongYiLite/vk_flags.conf"   # 窗1＝产品默认零闩
  fi
  # [L329 键漂移修复] n_ctx/temperature/max_tokens→contextSize/temp/maxTokens
  # （真键 measure_cmd.dart:192/202/266）；temp0 greedy 牌面；newSession:true 灭
  # 历史滚动（窗间互不污染）；n_threads 摘除（解析器不认）。
  printf '{"modelId":"%s","prompt":"请依次用一句话介绍春、夏、秋、冬四个季节，每个季节单独成行。","tag":"census","timeoutMs":300000,"backend":"opencl","nonce":"%s","contextSize":4096,"temp":0,"maxTokens":0,"newSession":true}' \
    "$MODEL_ID" "$nonce" > /tmp/census_cmd.json
  $A shell "input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard; monkey -p $APK -c android.intent.category.LAUNCHER 1 >/dev/null 2>&1" 2>/dev/null
  $A push /tmp/census_cmd.json "$CMD" >/dev/null
  # ids 区抓取：**logcat -T 0 follow 流**（-d 是生成中快照，半窗判例 L321）落盘后本地 grep
  $A shell "logcat -c" 2>/dev/null
  ( timeout 300 $A logcat -v time > "$OUT_DIR/raw_w${w}_r${rnd}.log" 2>/dev/null ) &
  local LP=$!
  for _ in $(seq 1 48); do
    sleep 5
    $A shell "test -f $ACK && cat $ACK" 2>/dev/null | grep -q "$nonce" && break
  done
  sleep 3   # 尾窗：最后几条 audit 行入盘再收流
  wait $LP 2>/dev/null || true
  # 抓取模式对 instrument 真源字面量（L321 幻想判据判例：moe-route-audit 行格式 ggml-opencl.cpp:38921）
  grep -aoE "moe-route-audit: [^\"]*|ids[^)]{0,120}|expert[_ ]?hit[^,;]{0,80}" "$OUT_DIR/raw_w${w}_r${rnd}.log" \
    > "$OUT_DIR/ids_w${w}_r${rnd}.txt" || true
  echo "window=$w round=$rnd ids_lines=$(wc -l < "$OUT_DIR/ids_w${w}_r${rnd}.txt")"
  [ -s "$OUT_DIR/ids_w${w}_r${rnd}.txt" ] || echo "  WARN: 零行（哑火？）w$w r$rnd"
  # 闩生效自证（L320 空枪判例同款：写了≠生效，logcat 现形才算）
  if [ "$w" = "2" ]; then
    grep -a "n_draft_max override" "$OUT_DIR/raw_w${w}_r${rnd}.log" >/dev/null \
      || echo "  WARN: 窗2 NMAX 行缺失（dspark 未走/未 ACTIVE——窗2 可能仍产品路，本轮作废候裁）"
  fi
  $A shell "input keyevent KEYCODE_SLEEP" 2>/dev/null
  sleep 150
}

preflight
for r in 1 2 3; do
  census_window 1 "$r"   # 窗1＝产品默认路由
  census_window 2 "$r"   # 窗2＝verify-n8 路径（同轮交错；若窗2 需 env 闩，K90 复通首日核对闩名后补 vk_flags.conf 行）
done
echo "== census 产物：$OUT_DIR/ids_*.txt——激活专家命中谱聚合后钉 dequant-once charter scratch 预算锚"
