#!/usr/bin/env bash
# P8_lmk_soak.sh — Strata 第二引擎 M1 探针包 · P8：LMK 驻留存活 soak（host 侧 adb 驱动）
#
# 出处：docs/性能计划_GPU主导15tps_分期施工_20261215.md §4.1 预注册表 P8 行（11-13GiB RSS 前台服务 30min，
#       无 kill＝绿）＋ §9 R-5（LMK 杀驻留 概率 ~20%，缓解＝池缩 + CPU 腿加权 + priority 试验）。
# 判据（预注册，**唯一正本在 README.md「M1 预注册判据表」**）：
#       绿 无 kill ｜ 黄 有 kill 可缓解（adj/priority 试验）｜ 红 必死 → 驻留上限按实测缩
# 本脚本只出数与事件，不写结论。
#
# 被测体＝P8_rss_holder（本目录，匿名页 mmap+touch 到目标 RSS 并驻留）。为什么需要它：shell 侧
#   没有"把 RSS 顶到 12GiB 并驻留"的现成工具，toybox 无此能力 ⇒ 自含一支载体，采样仍在本脚本。
#
# 三路采样（lead 派单口径：K90 是 HyperOS，lmkd 日志 tag 可能不全 ⇒ 三路都采，空源如实记 NOTE）：
#   ① dumpsys meminfo <pid>（Total RSS / 明细，Android 侧权威 RSS 口径）
#   ② /proc/pressure/memory（PSI，some/full avg10/avg60/avg300——LMK 压力的内核侧证据）
#   ③ lmkd / lowmemorykiller 事件：logcat -d -s lmkd、logcat -d -b all -s lmkd、
#      logcat -d 全 buffer grep lowmemorykiller|lmkd|am_kill|Killing，以及 /sys/module/lowmemorykiller/*
#   另采：/proc/meminfo（MemAvailable/MemFree）、/proc/<pid>/oom_score_adj（黄档 adj 试验的前置物证）、
#        holder 自报 HOLDER_RSS（进程内 statm 口径，与 dumpsys 口径互相校对）
#
# 用法（host 上跑；设备需已 push 好 dist/P8_rss_holder，或本脚本从 dist/ 自动补 push）：
#   ./P8_lmk_soak.sh                                    默认 12288MiB × 1800s × 30s 采样
#   ./P8_lmk_soak.sh --mib=11264 --secs=1800 --interval=30
#   M1_SERIAL=<redacted-serial-830> ./P8_lmk_soak.sh                 换 adb 目标（USB 备用）
#   LOGDIR=/path ./P8_lmk_soak.sh                        指定日志落盘目录（默认 probes/m1/logs/<UTC>/）
# 退出码：0 跑完（kill 与否都算跑完，判据在 LMK_RESULT 行）/ 2 设备不可达或前置缺失（fail-loud）
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ADB_BIN="${ADB:-adb}"
SERIAL="${M1_SERIAL:-<redacted-tailscale-830>:5555}"          # K90 Tailscale 目标（备用 <redacted-serial-830> USB；型号名不能当 -s）
DEVDIR="${M1_DEVDIR:-/data/local/tmp/m1}"
MIB=12288                                            # 计划口径 11-13GiB 的中位档
SECS=1800
INTERVAL=30
LOGDIR="${LOGDIR:-}"
HOLDER="${HOLDER:-$HERE/dist/P8_rss_holder}"
DIST_DIR="${DIST_DIR:-$HERE/dist}"

for a in "$@"; do
    case "$a" in
        --mib=*) MIB="${a#*=}" ;;
        --secs=*) SECS="${a#*=}" ;;
        --interval=*) INTERVAL="${a#*=}" ;;
        --devdir=*) DEVDIR="${a#*=}" ;;
        --logdir=*) LOGDIR="${a#*=}" ;;
        --holder=*) HOLDER="${a#*=}" ;;
        --serial=*) SERIAL="${a#*=}" ;;
        -h|--help) sed -n '1,40p' "$0"; exit 0 ;;
        *) echo "未知参数: $a（--mib/--secs/--interval/--devdir/--logdir/--holder/--serial）" >&2; exit 2 ;;
    esac
done

A=("$ADB_BIN" -s "$SERIAL")
fail() { echo "P8_FAIL: $*" >&2; exit 2; }

[ -n "$LOGDIR" ] || LOGDIR="$HERE/logs/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$LOGDIR" || fail "建日志目录失败: $LOGDIR"
SAMPLE="$LOGDIR/P8_samples.log"
: > "$SAMPLE"

# ---------------- 环境闸：设备必须可达（fail-loud，不静默降级） ----------------
command -v "$ADB_BIN" >/dev/null 2>&1 || fail "找不到 adb（可 ADB=/path/to/adb 覆盖）"
state="$("${A[@]}" get-state 2>&1 | tr -d '\r')" || true
[ "$state" = "device" ] || fail "设备不可达（serial=$SERIAL，get-state='$state'）；先 adb devices 核对目标"

sh_out() { timeout 30 "${A[@]}" shell "$1" 2>/dev/null | tr -d '\r' || true; }   # [lead 2026-12-15] flap 抗：单次采样失联不拖死 30min soak

echo "P8_CFG serial=$SERIAL state=$state devdir=$DEVDIR mib=$MIB secs=$SECS interval=$INTERVAL logdir=$LOGDIR"

# ---------------- 前置：被测体就位 ----------------
if ! sh_out "test -x $DEVDIR/P8_rss_holder && echo OK" | grep -q OK; then
    [ -f "$HOLDER" ] || fail "$DEVDIR/P8_rss_holder 不在设备上，且本地也没有 $HOLDER（先 bash build_probe.sh android && ./run_m1.sh --push-only）"
    "${A[@]}" push "$HOLDER" "$DEVDIR/P8_rss_holder" >/dev/null 2>&1 || fail "push P8_rss_holder 失败"
    sh_out "chmod 755 $DEVDIR/P8_rss_holder"
    echo "P8_NOTE holder=pushed_from_local"
fi
sh_out "mkdir -p $DEVDIR/logs; rm -f $DEVDIR/p8_done $DEVDIR/logs/P8_holder.log"

# ---------------- 拉起被测体（后台驻留；stdout/stderr 全落设备侧日志） ----------------
sh_out "cd $DEVDIR && nohup ./P8_rss_holder $MIB $SECS </dev/null > logs/P8_holder.log 2>&1 &" >/dev/null 2>&1
sleep 3
pid="$(sh_out "pidof P8_rss_holder" | awk '{print $1}')"
[ -n "$pid" ] || { tail -40 "$LOGDIR/P8_holder.log" 2>/dev/null; fail "被测体没起来（看 $DEVDIR/logs/P8_holder.log）"; }
oom_adj="$(sh_out "cat /proc/$pid/oom_score_adj 2>/dev/null")"
echo "P8_EVENT holder_started pid=$pid oom_score_adj=${oom_adj:-unknown}"

# ---------------- 采样循环 ----------------
kill_lines_total=0
amkill_lines_total=0
lmd_log_lines_total=0
samples=0
max_rss_mib=0
killed=0
gone_streak=0
elapsed=0
note_lmkd_empty=0
note_psi_empty=0
note_lmk_sysfs_empty=0

bump_max() { # $1=candidate mib
    local c="$1"
    [ -z "$c" ] && return 0
    case "$c" in (*[!0-9]*) return 0 ;; esac
    [ "$c" -gt "$max_rss_mib" ] && max_rss_mib="$c"
    return 0
}

while [ "$elapsed" -lt "$SECS" ]; do
    sleep "$INTERVAL"
    elapsed=$((elapsed + INTERVAL))
    pid="$(sh_out "pidof P8_rss_holder" | awk '{print $1}')"
    alive=0
    [ -n "$pid" ] && alive=1

    rss_mib=""
    dumpsys_rss=""
    if [ "$alive" = 1 ]; then
        # ① dumpsys meminfo（Android 权威 RSS 口径）
        dumpsys_out="$("${A[@]}" shell "dumpsys meminfo $pid" 2>/dev/null | tr -d '\r')"
        dumpsys_rss="$(printf '%s\n' "$dumpsys_out" | grep -iE '^ *(TOTAL RSS|Total RSS)' | awk '{for(i=NF;i>=1;i--) if($i ~ /^[0-9]+$/){print $i; exit}}')"
        # ④ 进程内自报（statm 口径，从 holder 日志尾部取）
        rss_mib="$("${A[@]}" shell "grep -o 'rss_mib=[0-9]*' $DEVDIR/logs/P8_holder.log 2>/dev/null | tail -1 | cut -d= -f2" | tr -d '\r')"
        oom_adj="$(sh_out "cat /proc/$pid/oom_score_adj 2>/dev/null")"
    fi
    [ -n "$rss_mib" ] && bump_max "$rss_mib"
    [ -n "$dumpsys_rss" ] && bump_max "$dumpsys_rss"

    # ② PSI（内核侧压力）
    psi="$("${A[@]}" shell "cat /proc/pressure/memory 2>/dev/null" | tr -d '\r' | tr '\n' '|')"
    [ -n "$psi" ] || note_psi_empty=1

    # ③ lmkd / lowmemorykiller 事件（三路来源，HyperOS 可能全空 ⇒ 如实记 NOTE，不当成"没杀"）
    lmkd_a="$("${A[@]}" shell "logcat -d -s lmkd 2>/dev/null" | tr -d '\r')"
    lmkd_b="$("${A[@]}" shell "logcat -d -b all -s lmkd 2>/dev/null" | tr -d '\r')"
    kill_lines="$(printf '%s\n%s\n' "$lmkd_a" "$lmkd_b" | grep -icE 'kill|reclaim' || true)"
    broad="$("${A[@]}" shell "logcat -d -t 4000 2>/dev/null" | tr -d '\r' \
             | grep -icE 'lowmemorykiller|lmkd|am_kill|Killing .*adj|killed .* due to' || true)"
    sysfs="$(sh_out "ls /sys/module/lowmemorykiller/parameters 2>/dev/null; cat /sys/module/lowmemorykiller/parameters/minfree 2>/dev/null" | tr '\n' '|')"
    [ -n "$sysfs" ] || note_lmk_sysfs_empty=1
    if [ -z "$(printf '%s%s' "$lmkd_a" "$lmkd_b" | tr -d '[:space:]')" ]; then note_lmkd_empty=1; fi
    kill_lines_total=$((kill_lines_total + ${kill_lines:-0}))
    amkill_lines_total=$((amkill_lines_total + ${broad:-0}))

    mem_avail="$("${A[@]}" shell "grep -E '^MemAvailable|^MemFree' /proc/meminfo 2>/dev/null" | tr -d '\r' \
                | awk '/MemAvailable/{a=$2} /MemFree/{f=$2} END{printf "%d %d", a/1024, f/1024}')"

    samples=$((samples + 1))
    echo "P8_SAMPLE t_s=$elapsed alive=$alive holder_rss_mib=${rss_mib:-NA} dumpsys_rss_mib=${dumpsys_rss:-NA} oom_score_adj=${oom_adj:-NA} mem_available_mib=${mem_avail%% *} mem_free_mib=${mem_avail##* } psi=\"$psi\" lmkd_kill_lines=${kill_lines:-0} lmkd_broad_lines=${broad:-0} lmkd_sysfs=\"${sysfs:-none}\"" | tee -a "$SAMPLE"

    # 存活判定：连续 3 个采样点 pidof 空 ⇒ 认定进程已消亡（防瞬时误判）
    if [ "$alive" = 0 ]; then
        gone_streak=$((gone_streak + 1))
        echo "P8_EVENT holder_missing t_s=$elapsed streak=$gone_streak" | tee -a "$SAMPLE"
        if [ "$gone_streak" -ge 3 ]; then killed=1; break; fi
    else
        gone_streak=0
    fi
    # 被测体自己报 done（说明它正常跑完，剩余时间没必要再等）
    if "${A[@]}" shell "test -f $DEVDIR/p8_done && echo OK" 2>/dev/null | tr -d '\r' | grep -q OK; then
        echo "P8_EVENT holder_done_early t_s=$elapsed" | tee -a "$SAMPLE"
        break
    fi
done

# ---------------- 收尾：收工、回拉日志、出判据行 ----------------
"${A[@]}" shell "pkill -f P8_rss_holder 2>/dev/null; kill -TERM $(sh_out "pidof P8_rss_holder") 2>/dev/null" >/dev/null 2>&1
sleep 3
done_ok=0
"${A[@]}" shell "test -f $DEVDIR/p8_done && echo OK" 2>/dev/null | tr -d '\r' | grep -q OK && done_ok=1
leftover="$(sh_out "pidof P8_rss_holder")"
[ -n "$leftover" ] && echo "P8_NOTE leftover_pid=$leftover（正常应空；非空＝收工腿没杀干净，不影响判据）"

"${A[@]}" pull "$DEVDIR/logs/P8_holder.log" "$LOGDIR/P8_holder.log" >/dev/null 2>&1 || echo "P8_NOTE pull holder 日志失败（本地仍有 samples）"
# holder 自报的 max RSS 再对一遍（三路 RSS 口径取最大者）
if [ -f "$LOGDIR/P8_holder.log" ]; then
    holder_max="$(grep -o 'max_rss_mib=[0-9]*' "$LOGDIR/P8_holder.log" | cut -d= -f2 | sort -n | tail -1)"
    [ -n "$holder_max" ] && bump_max "$holder_max"
fi
hold_completed=0
grep -q 'HOLDER_EXIT ok=1' "$LOGDIR/P8_holder.log" 2>/dev/null && hold_completed=1

if [ "$done_ok" = 1 ] || [ "$hold_completed" = 1 ]; then killed=0; fi
[ "$killed" = 1 ] && echo "P8_EVENT holder_killed（done 标记缺失且 pidof 连续为空）"

echo "P8_NOTES lmkd_tag_empty=$note_lmkd_empty psi_empty=$note_psi_empty lmk_sysfs_empty=$note_lmk_sysfs_empty"
echo "LMK_RESULT killed=$killed max_rss_mib=$max_rss_mib samples=$samples hold_completed=$hold_completed lmkd_kill_lines=$kill_lines_total lmkd_broad_lines=$amkill_lines_total target_mib=$MIB hold_s=$SECS"
echo "P8_DONE logdir=$LOGDIR"
exit 0
