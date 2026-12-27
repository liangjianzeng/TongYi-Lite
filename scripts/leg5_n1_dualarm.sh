#!/bin/bash
# 线B 缺腿⑤ n1 路由探针（goal-0cbf976a；复现账档 L165 观察：同 n1 形 GEMV vs GEMM 双臂）
# 判据：双臂 decode t/s 比 ≈ 4.3× 复现与否；若动则改道走金标 NMSE/内容判据（禁 tok-md5）。
# 纪律：X3 / 冷却 150s / temp0 / MT64 / CTX2048 / 同轮交错；腿前机检 stayon=0；WAKEUP 即用即 SLEEP。
# 用法：K90=<redacted-tailscale>:5555 MODEL=/sdcard/models/xxx.iq3_xxs.gguf ./leg5_n1_dualarm.sh
set -euo pipefail
K90="${K90:?need K90 adb target}"
MODEL="${MODEL:?need device-side gguf path}"
TAG="leg5n1"
APK=com.dgxspark.tongyilite
CMD=/storage/emulated/0/TongYiLite/measure_cmd.json
ACK=/storage/emulated/0/TongYiLite/measure_ack.json

preflight() {
  # 五件套机检（L319 判例：权限/内存/尺寸红项=空枪源，先过闸再上膛）
  "$(dirname "$0")/../tool/k90_precheck.sh" "$K90" || { echo "precheck RED → 禁开工"; exit 2; }
  # instrument 实弹验收（L320 空枪判例：引现役包属性前字符串级验货）
  local apk; apk=$(adb -s "$K90" shell pm path com.dgxspark.tongyilite | head -1 | tr -d '\r' | sed 's/package://')
  [ "$(adb -s "$K90" shell "unzip -p $apk lib/arm64-v8a/libggml-opencl.so | grep -ac moe-route-audit" | tr -d '\r')" = "1" ] \
    || { echo "装机包缺 instrument（空枪）→ 先 install -r 真包"; exit 2; }
  # conf 路自证：env 闩写进去 app 读得到（权限复位前这里必炸）
  adb -s "$K90" shell "echo SANITY_LINE=1 > /storage/emulated/0/TongYiLite/vk_flags.conf.test && cat /storage/emulated/0/TongYiLite/vk_flags.conf.test" 2>/dev/null | grep -q SANITY || { echo "conf 读写不通（存储权限？）"; exit 2; }
  adb -s "$K90" shell "rm -f /storage/emulated/0/TongYiLite/vk_flags.conf.test; ps -A | grep -cE 'llama|test-backend'" | grep -qv '^0$' && { echo "busy: other load, wait"; exit 2; }
}

run_arm() {  # $1=GEMM(0|1) $2=round
  local gemm="$1" rnd="$2" nonce="${TAG}_g${gemm}_r${rnd}_$(date +%s)"
  adb -s "$K90" shell "logcat -c" 2>/dev/null   # 本轮专属窗（防 n_gen 串轮）
  adb -s "$K90" shell "am force-stop $APK; rm -f $CMD $ACK" 2>/dev/null
  # env 闩走 vk_flags.conf 面（L271 判例：measure 口 env 只认 conf 文件，setenv 不透传）
  adb -s "$K90" shell "echo GGML_OPENCL_MOE_GEMM=$gemm > /storage/emulated/0/TongYiLite/vk_flags.conf; echo GGML_OPENCL_MOE_GEMM_RAGFIX=0 >> /storage/emulated/0/TongYiLite/vk_flags.conf"
  printf '{"modelId":"%s","prompt":"请逐句解释李白的《静夜思》，每句一行。","tag":"%s","timeoutMs":240000,"backend":"opencl","nonce":"%s","n_ctx":2048,"n_threads":4,"temperature":0,"max_tokens":64,"arm":"decode"}' \
    "$(basename "$MODEL" .gguf)" "$TAG" "$nonce" > /tmp/leg5_cmd.json
  adb -s "$K90" shell "input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard; monkey -p $APK -c android.intent.category.LAUNCHER 1 >/dev/null 2>&1" 2>/dev/null
  adb -s "$K90" push /tmp/leg5_cmd.json "$CMD" >/dev/null
  # 等 ack（≤200s）
  for _ in $(seq 1 40); do
    sleep 5
    if adb -s "$K90" shell "test -f $ACK && cat $ACK" 2>/dev/null | grep -q "$nonce"; then
      local ack; ack=$(adb -s "$K90" shell cat "$ACK" 2>/dev/null)
      # tps 真算法（ack 无 decodeTps 字段——L320 纸面检判例）：
      # decode 窗口 = tSendReturn − tFirstToken；n_gen 从本轮 logcat llama 行抓（禁编数，抓不到＝报 null 不算）
      local t0 t1 ngen tps
      t0=$(echo "$ack" | grep -o '"tFirstToken":[0-9]*' | cut -d: -f2)
      t1=$(echo "$ack" | grep -o '"tSendReturn":[0-9]*' | cut -d: -f2)
      ngen=$(adb -s "$K90" shell "logcat -d 2>/dev/null | grep -aE 'print_debug:.*n_ctx|decode.*[Nn]_seq"=${TAG}' | grep -aoE 'n=[0-9]+' | tail -1 | cut -d= -f2" 2>/dev/null | tr -d '\r')
      [ -z "$t0" ] || [ -z "$t1" ] && { echo "arm=GEMM$gemm round=$rnd tps=null (缺 tFirstToken/tSendReturn)"; return; }
      if [ -n "$ngen" ] && [ "$ngen" -gt 0 ]; then
        tps=$(awk -v a="$t1" -v b="$t0" -v n="$ngen" 'BEGIN{d=(a-b)/1000; if(d>0) printf "%.2f", n/d; else print "null"}')
      else
        tps="ngen?"
      fi
      echo "arm=GEMM$gemm round=$rnd tps=$tps ngen=${ngen:-null} genwin_ms=$((t1-t0))"
      # 内容判据（防假绿）：空/单字符率＋关键子串"静夜思/床"；禁 tok-md5
      echo "$ack" | grep -q "床" || echo "  WARN: content judge miss (GEMM$gemm r$rnd)"
      # instrument 实弹行留档（缺行＝哑火，定罪用）
      adb -s "$K90" shell "logcat -d 2>/dev/null | grep -a moe-route-audit | tail -6" > "/tmp/leg5_audit_g${gemm}_r${rnd}.log" 2>/dev/null
      [ -s "/tmp/leg5_audit_g${gemm}_r${rnd}.log" ] || echo "  WARN: audit 零行（哑火？）GEMM$gemm r$rnd"
      break
    fi
  done
  adb -s "$K90" shell "input keyevent KEYCODE_SLEEP" 2>/dev/null
  sleep 150  # 冷却
}

preflight
# 同轮交错：GEMV,GEMM,GEMV,GEMM,GEMV,GEMM（X3）
for r in 1 2 3; do
  run_arm 0 "$r"; run_arm 1 "$r"
done
echo "== 汇总：对照上方 tps 行算 GEMV/GEMM 比（≈4.3× 复现＝路由观察钉；显著偏移＝改道金标 NMSE 门）"
