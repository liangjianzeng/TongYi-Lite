#!/bin/bash
# 对家同比窗收数枪（goal-0cbf976a 对标闭环；人机协作模式——L317 判例：MIUI 焦点劫持禁自动 UI 输入）
# 动作分工：**用户在 MobiInfer 里手动发一条消息**，本枪只收不碰触屏。
# 三源收数（任一命中即成）：
#   ① logcat follow 流落盘（对家 CLI 金标行格式 `tokens=N (X.X tok/s, Y.Ys)`——mobiinfer-src
#      tools/draft_align/dump_dflash_data_fast.cpp:459；App 侧引擎行格式未知，全量落盘事后 grep）
#   ② UI dump 文本（聊天气泡 t/s 串走 uiautomator，纯读安全）
#   ③ screencap（终判读图，OCR 不了我肉眼看）
# 口径注记（入台账必带）：对家 app 无 temp0 锁定/无 MT64 口径＝与 IQ3_XXS 10.6 比是「产品口径」
# 非「严格同参」，表上必须分行标注，禁混算（跨代禁抄的口径版）。
# 用法：K90=<redacted-tailscale>:5555 ./mobi_twin_watch.sh   →提示您发消息→收 3 分钟
set -uo pipefail
K90="${K90:?need K90 adb target}"
PKG=com.mobiinfer.demo
OUT="_bench/mobi_twin_$(date +%Y%m%d_%H%M)"
mkdir -p "$OUT"
A() { timeout 60 adb -s "$K90" shell "$1" 2>/dev/null | tr -d '\r'; }

echo ">> 请您现在在手机上打开 MobiInfer（MiniCPM5-15B Q3_K Compact NPU 档）发一条消息，例如「用三句话介绍量子计算」。我开始收 3 分钟。"
# 清 buffer 圈窗（只收本轮）
A "logcat -c"
timeout 185 adb -s "$K90" logcat -v time > "$OUT/logcat.log" 2>/dev/null &
LP=$!
sleep 20
for i in 1 2 3 4 5; do
  A "uiautomator dump /sdcard/mobi_ui_$i.xml >/dev/null 2>&1"
  A "cat /sdcard/mobi_ui_$i.xml" > "$OUT/ui_$i.xml"
  timeout 30 adb -s "$K90" exec-out screencap -p > "$OUT/shot_$i.png" 2>/dev/null
  sleep 25
done
wait $LP 2>/dev/null
# 三源初筛
echo "== ① 引擎性能行 =="
grep -aiE "tok/s|tokens=|decode|prefill|ttft" "$OUT/logcat.log" | grep -aivE "MobileData|hyper_|SF-MIC|adbd" | tail -12 | cut -c1-170
echo "== ② UI t/s 串 =="
grep -haoE "[0-9]+\.[0-9]+ ?(t/s|tok/s|tokens/s)" "$OUT"/ui_*.xml | sort | uniq -c | sort -rn | head -5
# ④ 后端/驻留证据（20261229 增，wangcai2.0 判据吸收）：t/s 数字不证 NPU 真驻留，
#    alloc-bytes 非零才算数；alloc 全零/缺失 → 该轮记「CPU-static 疑」档，禁入 NPU 行。
echo "== ④ 后端/驻留证据行（NPU_HEXAGON/htp/rpcmem/alloc bytes）=="
grep -aiE "npu|hexagon|htp|rpcmem|fastrpc|alloc.*bytes|bytes.*alloc|backend" "$OUT/logcat.log" \
  | grep -aivE "MobileData|hyper_|SF-MIC|adbd|alloc.*uid|dmabuf" | tail -15 | cut -c1-170
echo "== 产物：$OUT/（logcat.log ui_*.xml shot_*.png）——截图给 lead 读图终判；④ 为空＝驻留证据缺失，按预注册记 CPU-static 疑档 =="
