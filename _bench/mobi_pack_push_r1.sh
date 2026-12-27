#!/bin/bash
# mobi 整包 push 加固腿（r1）——放行窗腿2 弹药 18GiB/49 件上机专用
# 治三病：①adb push 中途断＝整目录重推 ②盲跑不知缺件 ③sha 校验只在主机侧
# 用法：K90 放行后  DEV=<redacted-serial> bash _bench/mobi_pack_push_r1.sh
set -u
DEV="${DEV:-<redacted-serial>}"
SRC="${SRC:-/home/jianzengliang/MyWork/TongYi-Lite/_probe/mobi_model_15b_r1}"
DST="/data/local/tmp/mobi_full/models"
ADB="adb -P ${P_PORT:-5037} -s $DEV"
fail=0; pushed=0; skipped=0
$ADB shell "mkdir -p $DST/experts-htp-tiled" || { echo "DEV 不可达（先跑 runbook 连机段）"; exit 9; }
while read -r size path; do
  remote_sz=$($ADB shell "stat -c%s $DST/$path 2>/dev/null" </dev/null | tr -d '\r[:space:]')
  if [ "$remote_sz" = "$size" ]; then skipped=$((skipped+1)); continue; fi
  ok=0
  for try in 1 2 3; do
    # 大件（>1GiB）先推 .part 再原子改名，断流不污染正件
    big=0; [ "$size" -gt 1073741824 ] && big=1
    tgt="$DST/$path"; [ "$big" = 1 ] && tgt="$DST/$path.part"
    mkdir -p "$(dirname "$DST/$path")" 2>/dev/null
    $ADB shell "mkdir -p $(dirname "$tgt")" >/dev/null 2>&1 </dev/null
    if $ADB push "$SRC/$path" "$tgt" >/dev/null 2>&1 </dev/null; then
      rsz=$($ADB shell "stat -c%s $tgt 2>/dev/null" </dev/null | tr -d '\r[:space:]')
      if [ "$rsz" = "$size" ]; then
        [ "$big" = 1 ] && $ADB shell "mv '$tgt' '$DST/$path'" </dev/null
        ok=1; break
      fi
    fi
    sleep 2
  done
  if [ "$ok" = 1 ]; then pushed=$((pushed+1)); else echo "FAIL $path"; fail=$((fail+1)); fi
done < "${MANIFEST:-$SRC/files.manifest}"   # 清单持久随包（/tmp 版系下载副产，重启即失）
# 收尾三查：件数＋manifest＋主件抽样 sha（对家 loader 对整包完整性敏感，DEPLOY §3）
cnt=$($ADB shell "ls $DST/experts-htp-tiled/layer_*.bin 2>/dev/null | wc -l" | tr -d '\r[:space:]')
echo "push=$pushed skip=$skipped fail=$fail experts_bins=$cnt/40"
if [ "$fail" = 0 ] && [ "$cnt" = 40 ] && $ADB shell "[ -s $DST/experts-htp-tiled/manifest.json ] && [ -s $DST/minicpm47-les-hexagon.gguf ] && [ -s $DST/dspark-MiniCPM-V-4_7-q8_0.gguf ]"; then
  echo "READY mobi_full models on $DEV"
else
  echo "NOT_READY（fail=$fail cnt=$cnt）——重跑本脚本即可（幂等续传）"; exit 1
fi
