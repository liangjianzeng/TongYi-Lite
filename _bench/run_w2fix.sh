#!/bin/bash
# w2' 补跑（20261229）：census 窗2 空枪修复腿
# 根因：_lookupModelConfig 大小写敏感精确匹配（model_provider.dart:996 m.id==modelId），
#   目录 id=小写 minicpm5-15b-a2.5b-iq3_xxs，测量腿传混合大小写文件名干 → config=null
#   → dspark 判定链第一步死（"该模型目录未声明 dspark 草稿头"）→ NMAX env 无人读。
# 修复：cmd modelId 改小写目录 id＋"dspark":"1"（翻双开关，measure_cmd.dart:239-252）
#   ＋"smartMoe":"0"（钉死整包拓扑＝与既有 w1 三轮可比；否则 config 命中后
#   splitMoe 声明在场，设备 smartMoe 开关状态未知会引拓扑漂移）。
# 判据：raw 日志须现形 "dspark n_draft_max override" LOGI 行（L320 空枪判例：写了≠生效，
#   logcat 现形才算）＋生效 n 值照抄（若被钳到 block 尺寸，census 口径按实 n 记）。
# 纪律：X3 / 冷却 150s / temp0 / CTX4096 / WAKEUP 即用即 SLEEP / 腿前 precheck。
set -uo pipefail
export PATH="/c/Users/jianz/AppData/Local/Android/Sdk/platform-tools:$PATH"
export MSYS2_ARG_CONV_EXCL="/data;/storage"
cd /e/DTXY/TongYi-Lite
K90="${K90:?K90真值候环境变量传入（私有区，公开仓打码）}"
APK=com.dgxspark.tongyilite
MODEL_ID=minicpm5-15b-a2.5b-iq3_xxs
OUT_DIR="_bench/census_n8_20261229"
CMD=/storage/emulated/0/TongYiLite/measure_cmd.json
ACK=/storage/emulated/0/TongYiLite/measure_ack.json
CONF=/storage/emulated/0/TongYiLite/vk_flags.conf

# 双 server 自探（判例：USB 来回换主）
A="adb -s $K90"
for p in "" "-P 15037"; do
  adb $p devices 2>/dev/null | grep -q "^${K90%%:*}" && { A="adb $p -s $K90"; break; }
done
echo "== 用腿：$A"

# precheck 五件套＋instrument 实弹验收（L320 空枪判例）
bash tool/k90_precheck.sh "$K90" || { echo "precheck RED → 禁开工"; exit 2; }
apk=$($A shell pm path $APK | head -1 | tr -d '\r' | sed 's/package://')
IC=$($A shell "unzip -p $apk lib/arm64-v8a/libggml-opencl.so | grep -ac moe-route-audit" | tr -d '\r')
[ "$IC" = "1" ] || { echo "装机包缺 instrument（空枪，count=$IC）→ 禁开工"; exit 2; }
echo "== precheck 全绿（instrument count=1）"

for r in 1 2 3; do
  nonce="w2fix_r${r}_$(date +%s)"
  $A shell "am force-stop $APK; rm -f $CMD $ACK" 2>/dev/null
  # [run2 调整 20261230] teardown 静默窗：run1 判例 r2＝force-stop 后 2s 即点火，
  #   7.7GB 页释放与加载 ramp 重叠 → LowMemDetector level 4(ai) → +117s SIGKILL。
  #   隔 12s 再点火；测量窗不变（load_ms 自 loadModel 起算），不触 X3 口径。
  sleep 12
  echo "== r$r pre-launch MemAvailable: $($A shell grep MemAvailable /proc/meminfo | tr -d '\r')"
  # 闩面：守卫余量两行（L308 判例 512/1024 下限）＋NMAX=8（整写覆盖防串键；
  #   run1 判例：block=7 → 8 超界静默不生效，臂＝全块7＋自适应，判据线结构性不可达）
  $A shell "printf 'TONGYILITE_OOM_PRE_HEADROOM_MB=512\nTONGYILITE_OOM_POST_HEADROOM_MB=1024\nTONGYILITE_DSPARK_NMAX=8\n' > $CONF"
  # cmd：小写目录 id＋dspark=1＋smartMoe=0＋其余同 census 窗（temp0/CTX4096/newSession）
  printf '{"modelId":"%s","prompt":"请依次用一句话介绍春、夏、秋、冬四个季节，每个季节单独成行。","tag":"w2fix","timeoutMs":300000,"backend":"opencl","nonce":"%s","contextSize":4096,"temp":0,"maxTokens":0,"newSession":true,"dspark":"1","smartMoe":"0"}' \
    "$MODEL_ID" "$nonce" > /tmp/w2fix_cmd.json
  $A shell "input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard; monkey -p $APK -c android.intent.category.LAUNCHER 1 >/dev/null 2>&1" 2>/dev/null
  $A push /tmp/w2fix_cmd.json "$CMD" >/dev/null
  $A shell "logcat -c" 2>/dev/null
  ( timeout 300 $A logcat -v time > "$OUT_DIR/raw_w2fix_r${r}.log" 2>/dev/null ) &
  LP=$!
  for _ in $(seq 1 48); do
    sleep 5
    $A shell "test -f $ACK && cat $ACK" 2>/dev/null | grep -q "$nonce" && break
  done
  sleep 3
  wait $LP 2>/dev/null || true
  # 判据一：dspark 点火＋NMAX 生效行现形
  echo "== w2fix r$r 判据行 =="
  grep -aE "n_draft_max override|dspark|draft" "$OUT_DIR/raw_w2fix_r${r}.log" | grep -avE "MobileData|hyper_|SF-MIC" | head -8 | cut -c1-190
  # 判据二：ids 谱照收（与 census 窗同格式）
  grep -aoE "moe-route-audit: [^\"]*|ids[^)]{0,120}|expert[_ ]?hit[^,;]{0,80}" "$OUT_DIR/raw_w2fix_r${r}.log" \
    > "$OUT_DIR/ids_w2fix_r${r}.txt" || true
  echo "w2fix_r$r ids_lines=$(wc -l < "$OUT_DIR/ids_w2fix_r${r}.txt")"
  grep -a "n_draft_max override" "$OUT_DIR/raw_w2fix_r${r}.log" >/dev/null \
    && echo "  LATCH OK" || echo "  WARN: 仍无 n_draft_max override 行——w2' 空枪，报候裁"
  $A shell "input keyevent KEYCODE_SLEEP" 2>/dev/null
  [ "$r" -lt 3 ] && { echo "cooldown 150s"; sleep 150; }
done
echo "== w2fix 产物：$OUT_DIR/{raw,ids}_w2fix_r*.log/txt"
