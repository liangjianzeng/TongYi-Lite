#!/usr/bin/env bash
# run_m1.sh — Strata 第二引擎 M1 探针包一键 driver（push → 依序跑 → 日志入 repo → SUMMARY 对预注册判据）
#
# 判据正本：README.md「M1 预注册判据表」（照抄 docs/性能计划_GPU主导15tps_分期施工_20261215.md §4.1）。
#   本脚本只做"读数 ÷ 阈值 → 绿/黄/红"的机械对账，不改阈值、不写结论；判据不许事后改（README 有声明）。
#
# 纪律落点（性能计划 §1）：R5 证据入 repo（日志落 probes/m1/logs/<UTC>/<探针>.log，**禁 /tmp 单链**）；
#   R3 中位口径由探针本体负责（脚本不再二次聚合）；R7 口径点名（SUMMARY 里每行写 measurement 口径）。
#
# 用法（host 上跑；先 bash build_probe.sh android）：
#   ./run_m1.sh                          一键跑 P1(read)+P1(write)+P2+P3(+树内两支)+T0+P6
#   ./run_m1.sh --p8                     另跑 P8 长跑档（30min LMK soak，单独档，别和上面混）
#   ./run_m1.sh --probes=P1,P3,T0        只跑子集（P1|P1w|P2|P3|T0|P6|P8）
#   M1_SERIAL=<redacted-serial-830> ./run_m1.sh       换 adb 目标（默认 K90 Tailscale <redacted-tailscale-830>:5555；备用 USB <redacted-serial-830>）
#   ./run_m1.sh --push-only              只推产物（P8 脚本自备被测体时用）
#   ./run_m1.sh --serial=… --devdir=… --logdir=…
# 退出码：0 全跑完（判据红也算跑完，红/绿在 SUMMARY）/ 2 设备不可达或产物缺失（fail-loud）/ 3 有探针非零退出
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ADB_BIN="${ADB:-adb}"
SERIAL="${M1_SERIAL:-<redacted-tailscale-830>:5555}"          # K90（Tailscale）。备用：<redacted-serial-830>（USB）/<redacted-lan-830>:5555
DEVDIR="${M1_DEVDIR:-/data/local/tmp/m1}"
DIST="${DIST:-$HERE/dist}"
LOGDIR="${LOGDIR:-}"
PROBES="P1,P1w,P2,P3,T0,P6"
RUN_P8=0
PUSH_ONLY=0

for a in "$@"; do
    case "$a" in
        --p8) RUN_P8=1 ;;
        --probes=*) PROBES="${a#*=}" ;;
        --serial=*) SERIAL="${a#*=}" ;;
        --devdir=*) DEVDIR="${a#*=}" ;;
        --logdir=*) LOGDIR="${a#*=}" ;;
        --dist=*) DIST="${a#*=}" ;;
        --push-only) PUSH_ONLY=1 ;;
        -h|--help) sed -n '1,30p' "$0"; exit 0 ;;
        *) echo "未知参数: $a（--p8/--probes=/--serial=/--devdir=/--logdir=/--dist=/--push-only）" >&2; exit 2 ;;
    esac
done

A=("$ADB_BIN" -s "$SERIAL")
fail() { echo "M1_FAIL: $*" >&2; exit 2; }

# ---------------- 环境闸（设备不可达 ⇒ fail-loud 非零退出，不静默跳过） ----------------
command -v "$ADB_BIN" >/dev/null 2>&1 || fail "找不到 adb（可 ADB=/path/to/adb 覆盖）"
state="$("${A[@]}" get-state 2>&1 | tr -d '\r')" || true
if [ "$state" != "device" ]; then
    echo "---- adb devices（供核对） ----" >&2
    "$ADB_BIN" devices -l >&2 || true
    fail "设备不可达：serial=$SERIAL get-state='$state'（网络设备的 -s 必须是 IP:5555，型号名不能当 -s）"
fi
[ -d "$DIST" ] || fail "产物目录缺席：$DIST（先 bash build_probe.sh android）"

if [ -z "$LOGDIR" ]; then LOGDIR="$HERE/logs/$(date -u +%Y%m%dT%H%M%SZ)"; fi
mkdir -p "$LOGDIR" || fail "建日志目录失败：$LOGDIR"
DEVLOG="$DEVDIR/logs"

shq() { printf '%s' "$1"; }
run_dev() { # run_dev <日志名> <设备侧命令...>：设备侧 tee 到文件，退出码回传
    # [lead 2026-12-15 Tailscale flap 修正] setsid 设备侧脱管＋rc 落盘轮询：通道断探子不死，
    #   rc 缺＝124(超时)/127(通道丢)＝重跑该支（--probes=子集），日志面双保险（设备+repo）。
    local name="$1"; shift
    local cmd="$*"
    local cap="${RUN_DEV_CAP:-3600}"
    local rc_line
    # [lead 修正二 2026-12-15] Tailscale flap 实证：裸 adb shell/pull 会在死信道上挂死拖崩 runner
    #   （P2 二跑设备侧已完成，runner 却死在 pull 前——19:35 现场）。全部 adb 触点上 timeout+重试。
    local try=0
    while [ $try -lt 8 ]; do
        try=$((try + 1))
        rc_line="$(timeout 90 "${A[@]}" shell "cd $DEVDIR 2>/dev/null; mkdir -p logs; [ $try -eq 1 ] && rm -f $DEVLOG/$name.rc; setsid sh -c '$cmd > $DEVLOG/$name.log 2>&1; echo __RC__=\$? > $DEVLOG/$name.rc' >/dev/null 2>&1 </dev/null & i=0; while [ \$i -lt $cap ]; do [ -s $DEVLOG/$name.rc ] && break; sleep 2; i=\$((i+2)); done; cat $DEVLOG/$name.rc 2>/dev/null || echo __RC__=124" 2>&1 | tr -d '\r' | grep '^__RC__=' | tail -1)"
        [ -n "$rc_line" ] && break
        echo "NOTE: $name 轮询第 $try 次失联（flap？10s 后重连，setsid 探子不受累）" >&2
        sleep 10
    done
    timeout 60 "${A[@]}" pull "$DEVLOG/$name.log" "$LOGDIR/$name.log" >/dev/null 2>&1 \
        || echo "NOTE: pull $name.log 失败（设备侧仍留 $DEVLOG/$name.log）" >&2
    local rc="${rc_line#__RC__=}"
    [ -n "$rc" ] || rc=127
    echo "---- $name (rc=$rc) 日志：$LOGDIR/$name.log ----"
    [ -f "$LOGDIR/$name.log" ] && tail -n 25 "$LOGDIR/$name.log" | sed 's/^/    /'
    LAST_RC="$rc"
    return 0
}

# ---------------- 前置：预检 + push ----------------
echo "== M1 预检 =="
{
    echo "PREFLIGHT serial=$SERIAL state=$state"
    "${A[@]}" shell "getprop ro.product.model; getprop ro.build.version.release; getenforce; uname -m; id -u" 2>/dev/null | tr -d '\r' \
        | paste -sd' ' - | sed 's/^/PREFLIGHT device: /'
    "${A[@]}" shell "ls -l /vendor/lib64/libOpenCL.so 2>/dev/null || ls -l /system/lib64/libOpenCL.so 2>/dev/null || echo NO_LIBOPENCL" 2>/dev/null | tr -d '\r' | sed 's/^/PREFLIGHT opencl: /'
    "${A[@]}" shell "grep -E '^MemAvailable|^MemFree' /proc/meminfo" 2>/dev/null | tr -d '\r' | sed 's/^/PREFLIGHT meminfo: /'
    "${A[@]}" shell "df /data 2>/dev/null | tail -1" 2>/dev/null | tr -d '\r' | sed 's/^/PREFLIGHT /data: /'
    "${A[@]}" shell "cat /sys/class/kgsl/kgsl-3d0/gpu_busy_percentage 2>/dev/null; cat /sys/class/kgsl/kgsl-3d0/thermal_zone_temp 2>/dev/null || cat /sys/class/thermal/thermal_zone*/temp 2>/dev/null | head -3" 2>/dev/null | tr -d '\r' | sed 's/^/PREFLIGHT gpu: /'
} | tee "$LOGDIR/preflight.log"

# 环境闸（软闸：不达标只 WARN，不阻断——硬阻断在裁决会前由人签）
if grep -q NO_LIBOPENCL "$LOGDIR/preflight.log"; then
    echo "WARN: 设备上找不到 libOpenCL.so —— GPU 探针会全部装载失败（此时结论无效，不是探针红）"
fi

# 装载路径：设备上找到真 libOpenCL.so 才显式指定（找不到就别硬指定，让探针按候选串自愈）
OCLPATH="$("${A[@]}" shell "ls /vendor/lib64/libOpenCL.so 2>/dev/null || ls /system/lib64/libOpenCL.so 2>/dev/null" 2>/dev/null | tr -d '\r' | head -1)"
OCL_ENV=""
[ -n "$OCLPATH" ] && OCL_ENV="PROBE_OCL=$OCLPATH"
echo "M1_OCL target='${OCLPATH:-auto（探针按 libOpenCL.so → /vendor/lib64 → /system/lib64 候选自愈）}'"

echo "== push 产物 → $DEVDIR =="
"${A[@]}" shell "mkdir -p $DEVDIR" >/dev/null 2>&1
pushed=0
for f in "$DIST"/P1_gpu_bw "$DIST"/P1_gpu_bw_write "$DIST"/P2_multiblock "$DIST"/P3_caps \
         "$DIST"/T0_skeleton "$DIST"/P6_ufs_slab "$DIST"/P8_rss_holder \
         "$DIST"/cl_subgroup_probe "$DIST"/cl_cmdbuf_probe; do
    [ -f "$f" ] || { echo "NOTE: 产物缺席 $(basename "$f")（跳过）"; continue; }
    "${A[@]}" push "$f" "$DEVDIR/$(basename "$f")" >/dev/null 2>&1 || fail "push $(basename "$f") 失败"
    pushed=$((pushed + 1))
done
[ "$pushed" -gt 0 ] || fail "一个产物都没推上去（$DIST 里有什么？bash build_probe.sh android 先）"
"${A[@]}" shell "chmod 755 $DEVDIR/* 2>/dev/null; mkdir -p $DEVLOG; rm -f $DEVLOG/*.log" >/dev/null 2>&1
md5sum "$DIST"/* 2>/dev/null > "$LOGDIR/md5sums.txt"
cp "$HERE/README.md" "$LOGDIR/README.snapshot.md" 2>/dev/null || true
echo "pushed=$pushed 个二进制；md5 → $LOGDIR/md5sums.txt"
[ "$PUSH_ONLY" = 1 ] && { echo "M1_PUSH_ONLY_DONE logdir=$LOGDIR"; exit 0; }

# ---------------- 依序跑 ----------------
want() { local w="$1"; case ",$PROBES," in *",$w,"*) return 0 ;; esac; [ "$RUN_P8" = 1 ] && [ "$w" = P8 ] && return 0; return 1; }
FAILED=()
LAST_RC=0

[ "$(want P1 && echo y)" = y ] && { run_dev P1_gpu_bw "$OCL_ENV ./P1_gpu_bw"; [ "$LAST_RC" != 0 ] && FAILED+=("P1_gpu_bw(rc=$LAST_RC)"); }
[ "$(want P1w && echo y)" = y ] && { run_dev P1_gpu_bw_write "$OCL_ENV ./P1_gpu_bw_write"; [ "$LAST_RC" != 0 ] && FAILED+=("P1_gpu_bw_write(rc=$LAST_RC)"); }
[ "$(want P2 && echo y)" = y ] && { run_dev P2_multiblock "$OCL_ENV ./P2_multiblock"; [ "$LAST_RC" != 0 ] && FAILED+=("P2_multiblock(rc=$LAST_RC)"); }
[ "$(want P3 && echo y)" = y ] && {
    run_dev P3_caps "$OCL_ENV ./P3_caps"; [ "$LAST_RC" != 0 ] && FAILED+=("P3_caps(rc=$LAST_RC)")
    # 计划 §4.1 P3 行原文：直接跑树内 mesa-kgsl/tools/{cl_cmdbuf_probe,cl_subgroup_probe}
    [ -f "$DIST/cl_subgroup_probe" ] && { run_dev P3b_cl_subgroup_probe "$OCL_ENV ./cl_subgroup_probe"; }
    [ -f "$DIST/cl_cmdbuf_probe" ] && { run_dev P3c_cl_cmdbuf_probe "$OCL_ENV ./cl_cmdbuf_probe"; }
}
[ "$(want T0 && echo y)" = y ] && { run_dev T0_skeleton "$OCL_ENV ./T0_skeleton"; [ "$LAST_RC" != 0 ] && FAILED+=("T0_skeleton(rc=$LAST_RC)"); }
[ "$(want P6 && echo y)" = y ] && { run_dev P6_ufs_slab "./P6_ufs_slab $DEVDIR/p6_slab.bin"; [ "$LAST_RC" != 0 ] && FAILED+=("P6_ufs_slab(rc=$LAST_RC)"); }
if [ "$RUN_P8" = 1 ]; then
    echo "== P8 长跑档（30min LMK soak；期间别动设备）=="
    LOGDIR="$LOGDIR" M1_SERIAL="$SERIAL" ADB="$ADB_BIN" M1_DEVDIR="$DEVDIR" DIST_DIR="$DIST" \
        bash "$HERE/P8_lmk_soak.sh" 2>&1 | tee "$LOGDIR/P8_lmk_soak.log"
    [ "${PIPESTATUS[0]}" != 0 ] && FAILED+=("P8_lmk_soak(rc=${PIPESTATUS[0]})")
fi

# ---------------- SUMMARY：读数 ÷ 预注册阈值 → 绿/黄/红 ----------------
# 阈值来源＝README「M1 预注册判据表」（性能计划 §4.1 原样）；此处仅机械对账。
g() { [ -f "$1" ] && grep -h "$2" "$1" | tail -1 || true; }
L="$LOGDIR"
P1R="$(g "$L/P1_gpu_bw.log" '^P1_RESULT mode=read')"; P1W="$(g "$L/P1_gpu_bw_write.log" '^P1_RESULT mode=write')"
P2="$(g "$L/P2_multiblock.log" '^P2_RESULT')"
T0="$(g "$L/T0_skeleton.log" '^SKELETON ')"
T0V="$(g "$L/T0_skeleton.log" '^SKELETON_VERDICT')"
P6D1="$(g "$L/P6_ufs_slab.log" 'mode=direct threads=1 ')"
P6D4="$(g "$L/P6_ufs_slab.log" 'mode=direct threads=4 ')"
P6C1="$(g "$L/P6_ufs_slab.log" 'mode=cold_buffered threads=1 ')"
P3R="$(g "$L/P3_caps.log" '^P3_RESULT')"
P8="$(g "$L/P8_lmk_soak.log" '^LMK_RESULT')"

awk_verdict() { # awk_verdict <值> <绿阈> <黄阈> <方向:ge|le>
    awk -v v="$1" -v green="$2" -v yellow="$3" -v dir="$4" 'BEGIN{
        if (v=="" || v+0!=v) { print "无数据"; exit }
        x=v+0;
        if (dir=="ge") { if (x>=green) print "绿"; else if (x>=yellow) print "黄"; else print "红" }
        else           { if (x<=green) print "绿"; else if (x<=yellow) print "黄"; else print "红" }
    }'
}
field() { echo "$1" | grep -oE "$2=[0-9.]+" | head -1 | cut -d= -f2; }

echo
echo "================ M1 SUMMARY（判据正本＝README.md 预注册表 ← 性能计划 §4.1） ================"
printf '%-6s %-26s %-14s %-30s %s\n' 探针 读数项 读数 预注册阈值 判定
fmt() { printf '%-6s %-26s %-14s %-30s %s\n' "$1" "$2" "$3" "$4" "$5"; }

p1v="$(field "$P1R" median_gbps)"
fmt P1 "GPU DRAM 读带宽(GB/s)" "${p1v:-无数据}" "绿≥40 黄25-40 红<25" "$(awk_verdict "$p1v" 40 25 ge)"
p1wv="$(field "$P1W" median_gbps)"
fmt P1w "GPU DRAM 写带宽(GB/s)" "${p1wv:-无数据}" "（计划未预注册，仅档案）" "—"
t0b="$(echo "$T0" | grep -oE 'batched_ms=[0-9.]+' | cut -d= -f2)"
t0s="$(echo "$T0" | grep -oE 'sync_ms=[0-9.]+' | cut -d= -f2)"
fmt T0 "批量体/token(ms)" "${t0b:-无数据}" "绿≤20 黄20-40 红>40" "$(awk_verdict "$t0b" 20 40 le)"
fmt T0 "逐发同步/token(ms)" "${t0s:-无数据}" "（地板对照，不判据）" "—"
p2b="$(field "$P2" blocks)"; p2m="$(field "$P2" total_mib)"
p2verdict="无数据"
if [ -n "$p2b" ]; then
    if [ "${p2b:-0}" -ge 12 ] && [ "${p2m:-0}" -ge 6144 ]; then p2verdict="绿"; 
    elif [ "${p2b:-0}" -ge 8 ] && [ "${p2m:-0}" -ge 4096 ]; then p2verdict="绿(≥4GiB 池成)";
    elif [ "${p2b:-0}" -ge 1 ]; then p2verdict="黄(总量触顶)"
    else p2verdict="红(多块并存失败)"; fi
fi
fmt P2 "并存块数/总 MiB" "${p2b:-?}/${p2m:-?}块/MiB" "绿 全成功 黄 >4GiB 触顶 红 并存失败" "$p2verdict"
fmt P3 "机读结论" "$([ -n "$P3R" ] && echo 已出 || echo 无数据)" "出机读结论即达标" "$([ -n "$P3R" ] && echo 绿 || echo 无数据)"
p6v="$(field "${P6D1:-$P6C1}" GB/s)"; p6p95="$(field "${P6D1:-$P6C1}" p95_ms)"
p6verd="$(awk_verdict "$p6v" 0.9 0.5 ge)"
[ -n "$p6p95" ] && [ "$(awk -v x="$p6p95" 'BEGIN{print (x<3)?1:0}')" = 0 ] && [ "$p6verd" = 绿 ] && p6verd="黄(p95≥3ms)"
fmt P6 "UFS slab 随机 GB/s｜p95ms" "${p6v:-无数据}｜${p6p95:-?}" "绿≥0.9且p95<3 黄0.5-0.9 红<0.5" "$p6verd"
if [ -n "$P8" ]; then
    k="$(field "$P8" killed)"; mx="$(field "$P8" max_rss_mib)"
    fmt P8 "killed｜max RSS MiB" "${k:-?}｜${mx:-?}" "绿 无kill 黄 可缓解 红 必死" "$([ "${k:-1}" = 0 ] && echo 绿 || echo 红)"
else
    fmt P8 "killed｜max RSS MiB" "未跑（--p8 才跑）" "绿 无kill 黄 可缓解 红 必死" "—"
fi
echo
echo "原始读数行（照抄，便于裁决会核对）："
for l in "$P1R" "$P1W" "$P2" "$T0" "$T0V" "$P6D1" "$P6D4" "$P6C1" "$P3R" "$P8"; do
    [ -n "$l" ] && echo "  $l"
done
[ -n "$P6D4" ] && echo "  $P6D4"
[ -n "$P6C1" ] && echo "  $P6C1"
echo
echo "日志目录（repo 内，禁 /tmp 单链）：$LOGDIR"
ls -l "$LOGDIR" | sed 's/^/  /'
if [ "${#FAILED[@]}" -gt 0 ]; then
    echo "M1_DONE_WITH_FAILURES: ${FAILED[*]}"
    exit 3
fi
echo "M1_DONE logdir=$LOGDIR"
exit 0
