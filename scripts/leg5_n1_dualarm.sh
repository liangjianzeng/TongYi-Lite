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
  # [L330 判例] busy 检查禁用「管线 && {...}」收尾函数：计数 0 时 grep -qv '^0$' rc=1
  # →函数返回非零→set -e 在 preflight 调用点静默杀脚本（L330 leg5 秒退案；外层 tee
  # 又掩 rc 看似 0）。改 if/fi＋显式 return 0。
  # 设备端 grep -c 计数 0 时按 grep 语义 rc=1（＝不忙的正常态）——adb shell 原样透传
  # 该 rc，pipefail 下会被误判「adb 调用失败」。设备端 `|| true` 吸收，宿主端保留
  # 真 adb 失败检测（设备离线等）。
  local busy
  if ! busy=$(adb -s "$K90" shell "rm -f /storage/emulated/0/TongYiLite/vk_flags.conf.test; ps -A | grep -cE 'llama|test-backend' || true" | tr -d '\r'); then
    echo "busy 检查 adb 调用失败"; exit 2
  fi
  if [ "$busy" != "0" ]; then echo "busy: other load ($busy), wait"; exit 2; fi
  return 0
}

run_arm() {  # $1=GEMM(0|1) $2=round
  # [L330 判例] local 单语句多赋值＋自引用＝set -u 雷：词展开先于 local 执行，
  # ${gemm} 展开时变量未声明→unbound variable（leg5 缺腿首跑实锤）。拆两条。
  local gemm="$1" rnd="$2"
  local nonce="${TAG}_g${gemm}_r${rnd}_$(date +%s)"
  adb -s "$K90" shell "logcat -c" 2>/dev/null   # 本轮专属窗（防 n_gen 串轮）
  adb -s "$K90" shell "am force-stop $APK; rm -f $CMD $ACK" 2>/dev/null
  # env 闩走 vk_flags.conf 面（L271 判例：measure 口 env 只认 conf 文件，setenv 不透传）
  adb -s "$K90" shell "echo GGML_OPENCL_MOE_GEMM=$gemm > /storage/emulated/0/TongYiLite/vk_flags.conf; echo GGML_OPENCL_MOE_GEMM_RAGFIX=0 >> /storage/emulated/0/TongYiLite/vk_flags.conf"
  # [L329 键漂移修复] n_ctx/temperature/max_tokens→contextSize/temp/maxTokens（真键
  # measure_cmd.dart:192/202/266）；temp0＝genwin 比值判据的两臂同 token 序前提
  # （:41 注释原判例，此前被 temperature 键错位静默破坏）；newSession:true 灭历史
  # 滚动（force-stop 每轮重启本已近 clean-room，此键把语义钉死）；n_threads 摘除。
  printf '{"modelId":"%s","prompt":"请逐句解释李白的《静夜思》，每句一行。","tag":"%s","timeoutMs":240000,"backend":"opencl","nonce":"%s","contextSize":4096,"temp":0,"maxTokens":0,"newSession":true,"arm":"decode"}' \
    "$(basename "$MODEL" .gguf)" "$TAG" "$nonce" > /tmp/leg5_cmd.json
  adb -s "$K90" shell "input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard; monkey -p $APK -c android.intent.category.LAUNCHER 1 >/dev/null 2>&1" 2>/dev/null
  adb -s "$K90" push /tmp/leg5_cmd.json "$CMD" >/dev/null
  # 等 ack（≤200s）
  for _ in $(seq 1 40); do
    sleep 5
    if adb -s "$K90" shell "test -f $ACK && cat $ACK" 2>/dev/null | grep -q "$nonce"; then
      local ack; ack=$(adb -s "$K90" shell cat "$ACK" 2>/dev/null)
      # 判据主体＝genwin（tSendReturn−tFirstToken，ms）——同 prompt/temp0 双臂同 token 序，
      # 原始时间比即路由比（4.3× 复现＝genwin_GEMM/genwin_GEMV）；tps 仅当 NGEN_REF 给定才换算（禁编 n_gen）。
      local t0 t1 genwin tps
      t0=$(echo "$ack" | grep -o '"tFirstToken":[0-9]*' | cut -d: -f2)
      t1=$(echo "$ack" | grep -o '"tSendReturn":[0-9]*' | cut -d: -f2)
      [ -z "$t0" ] || [ -z "$t1" ] && { echo "arm=GEMM$gemm round=$rnd tps=null (缺 tFirstToken/tSendReturn)"; return; }
      genwin=$((t1 - t0))
      tps="ngen?"
      if [ -n "${NGEN_REF:-}" ] && [ "$genwin" -gt 0 ]; then
        tps=$(awk -v g="$genwin" -v n="$NGEN_REF" 'BEGIN{printf "%.2f", n/(g/1000)}')
      fi
      echo "arm=GEMM$gemm round=$rnd genwin_ms=$genwin tps=$tps"
      # 内容判据（防假绿）：空/单字符率＋关键子串"静夜思/床"；禁 tok-md5
      echo "$ack" | grep -q "床" || echo "  WARN: content judge miss (GEMM$gemm r$rnd)"
      # instrument 实弹行留档（缺行＝哑火，定罪用）
      adb -s "$K90" shell "logcat -d 2>/dev/null | grep -a moe-route-audit | tail -6" > "/tmp/leg5_audit_g${gemm}_r${rnd}.log" 2>/dev/null
      [ -s "/tmp/leg5_audit_g${gemm}_r${rnd}.log" ] || echo "  WARN: audit 零行（哑火？）GEMM$gemm r$rnd"
      break
    fi
  done
  # [L330 判例] ack 窗超时显式输出——首跑静默 NO_ACK 是 15 分钟诊断延误主因
  # （设备侧 load_timeout ack 落在脚本窗后，宿主侧零线索）。超时≠作废即走：
  # 打印后照常冷却，判读时以本行＋设备侧 ack/error 为准。
  adb -s "$K90" shell "test -f $ACK && cat $ACK" 2>/dev/null | grep -q "$nonce" || \
    echo "arm=GEMM$gemm round=$rnd NO_ACK (ack窗200s超时——查设备侧 load/timeout 状态)"
  adb -s "$K90" shell "input keyevent KEYCODE_SLEEP" 2>/dev/null
  sleep 150  # 冷却
}

preflight
# 同轮交错：GEMV,GEMM,GEMV,GEMM,GEMV,GEMM（X3）
for r in 1 2 3; do
  run_arm 0 "$r"; run_arm 1 "$r"
done
echo "== 汇总：GEMM 组 genwin_ms 中位 ÷ GEMV 组 genwin_ms 中位（≈4.3× 复现＝路由观察钉；显著偏移＝改道金标 NMSE 门）；audit 行档 /tmp/leg5_audit_g*_r*.log 逐轮读，零行轮作废"
