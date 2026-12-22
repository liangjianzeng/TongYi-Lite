#!/usr/bin/env bash
# wave_run.sh — Strata 波次标准 runner（M0.4 波次测量 SOP · 靠谱纪律 R3/R5 工具化）
#
# 用法：
#   wave_run.sh <binary名> <波名> [KEY=VAL ...]        # 跑一个波次（连跑 WAVE_NRUN 次）
#   wave_run.sh --init-prereg <波名>                    # 生成预注册模板并自锁（然后必须人工改判据+重 seal）
#
# 参数：
#   <binary名>  设备侧 binary 基名（如 strata-q4-lite.w47foo）。host 侧件由 WAVE_HOST_BIN 给出（缺省＝设备已在位校核）。
#   <波名>      波目录名（证据落 <repo>/evidence/waves/<波名>/，R5：证据入 repo，禁 /tmp 单链）。
#   KEY=VAL…    追加到引擎 env（波变量不改脚本）。
#
# 环境变量面（全部可覆盖）：
#   WAVE_ADB=<redacted-tailscale-830>:5555        adb 目标（K90 Tailscale；备 <redacted-serial-830> / <redacted-lan-830>:5555）
#   WAVE_NRUN=3                        同 binary 连跑次数（R3：禁单次裁决）
#   WAVE_HOST_BIN=                     host 侧 binary 路径（给则 push＋md5 双端核验）
#   WAVE_EXPECT_BIN_MD5=               期望 binary md5（给则强校；回退复原对拍用）
#   WAVE_CL_DIR_HOST=                  host 侧 .cl 目录（给则整目录 push＋manifest md5 双端核验）
#   WAVE_CMDS=                         host 侧 cmds 文件（GEN 行协议；给则 push；缺省用设备在位文件）
#   WAVE_CMDS_DEV=/data/local/tmp/verify_gen8_cmds.lines   缺省设备 cmds（GEN8 协议先例）
#   WAVE_DEV=/data/local/tmp           设备工作目录
#   WAVE_MODEL=$WAVE_DEV/Qwen4-35B-A3B-Compact.strata
#   WAVE_FLAGS='--chunk 32 --max-context 2048 --threads 8 --embed-host on --elastic off --vram-budget 3.0'
#   WAVE_ENGINE_ENV=                   基础引擎 env 串（缺省＝设备在位 w45norm_run.sh 实证照抄，见下）
#   WAVE_TIMEOUT=1800                  单 run 引擎等待上限（秒）
#   WAVE_EVIDENCE_ROOT=                证据根目录（缺省 <repo>/evidence/waves）
#   WAVE_MAX_TEMP_C=45.0               电池温度阈（dumpsys battery temperature÷10）
#   WAVE_MIN_LEVEL=30                  电量下限（%）
#
# 缺省引擎 env（= 设备在位 w45norm_run.sh 实证，勿静默改——改动属"波变量"要进 prereg）：
#   LD_LIBRARY_PATH=/data/local/tmp/strata_cl STRATA_Q4_CL_DIR=/data/local/tmp/strata_cl
#   STRATA_CL_DEBUG=1 STRATA_CL_NO_BATCH=1 STRATA_Q4_SSD=1 STRATA_Q4_SSD_RING=512
#   STRATA_Q4_OS_RESERVE_MB=1024 STRATA_BW_Q4_ACT_Q8=0 STRATA_Q4_D_GRP=0
#
# 职责（对齐 M0.4 规格）：
#   ① 环境闸自动核验（fail-loud）：adb 可达／亮屏 mWakefulness=Awake／未锁屏／前台非 incallui／
#      电量>WAVE_MIN_LEVEL／温度记录（超阈退出）／无竞争引擎进程（静置窗保护）。
#   ② binary+.cl 目录 md5 双端核验（push 前后对拍，不符即退）。
#   ③ 同 binary 连跑 WAVE_NRUN 次（setsid 脱挂发起、设备侧 err 落盘——run_generic_launch.sh 三重容错先例）。
#   ④ 输出全量落 repo：stdout.raw.lines / stderr.err.lines / timeline.stamped.lines / env.json。
#   ⑤ 生成 result.json（调 wave_verdict.py --parse-run；DONE/PP/T 解析 + CLDBG 逐核表，单一实现）。
#   预注册闸：波目录必须有已自锁的 preregistration.md（R2），缺/篡改 ⇒ fail-loud（--init-prereg 起步）。
#
# 退出码：2 环境闸不过 / 3 预注册或文件核验不过 / 4 引擎未起、超时或无 DONE / 0 全绿。
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"

# run 目录文件契约（与 wave_verdict.py 同一组常量名，勿改名）
F_RAW=stdout.raw.lines
F_ERR=stderr.err.lines
F_TL=timeline.stamped.lines

WAVE_ADB=${WAVE_ADB:-<redacted-tailscale-830>:5555}
WAVE_NRUN=${WAVE_NRUN:-3}
WAVE_DEV=${WAVE_DEV:-/data/local/tmp}
WAVE_MODEL=${WAVE_MODEL:-$WAVE_DEV/Qwen4-35B-A3B-Compact.strata}
WAVE_FLAGS=${WAVE_FLAGS:---chunk 32 --max-context 2048 --threads 8 --embed-host on --elastic off --vram-budget 3.0}
WAVE_CMDS_DEV=${WAVE_CMDS_DEV:-$WAVE_DEV/verify_gen8_cmds.lines}
WAVE_TIMEOUT=${WAVE_TIMEOUT:-1800}
WAVE_EVIDENCE_ROOT=${WAVE_EVIDENCE_ROOT:-$REPO/evidence/waves}
WAVE_MAX_TEMP_C=${WAVE_MAX_TEMP_C:-45.0}
WAVE_MIN_LEVEL=${WAVE_MIN_LEVEL:-30}
WAVE_ENGINE_ENV=${WAVE_ENGINE_ENV:-LD_LIBRARY_PATH=$WAVE_DEV/strata_cl STRATA_Q4_CL_DIR=$WAVE_DEV/strata_cl STRATA_CL_DEBUG=1 STRATA_CL_NO_BATCH=1 STRATA_Q4_SSD=1 STRATA_Q4_SSD_RING=512 STRATA_Q4_OS_RESERVE_MB=1024 STRATA_BW_Q4_ACT_Q8=0 STRATA_Q4_D_GRP=0}

# 日志/致命错误走 stderr——保证 $(verify_pair …) 命令替换只拿到 md5
log() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*" 1>&2; }
die() { echo "FATAL($1): $2" 1>&2; exit "$1"; }
adbx() { local t=$1; shift; timeout "$t" adb -s "$WAVE_ADB" shell "$1" 2>&1 | tr -d '\r'; }
md5_of() { md5sum "$1" 2>/dev/null | awk '{print $1}'; }
utc() { date -u +%Y%m%dT%H%M%SZ; }

# ------------------------------------------------------------------ 模式 ----
if [ "${1:-}" = "--init-prereg" ]; then
  WAVE=${2:?用法: wave_run.sh --init-prereg <波名>}
  WDIR="$WAVE_EVIDENCE_ROOT/$WAVE"
  mkdir -p "$WDIR"
  [ -f "$WDIR/preregistration.md" ] && die 3 "已有 preregistration.md（预注册不许覆盖重写；要改用编辑器改完再 --seal 重锁）"
  cat > "$WDIR/preregistration.md" <<'PREREG'
# 波次预注册判据（跑前写死，跑后不许改——违例=裁决无效 R2）

- 波名：<填>
- 唯一变量：<填：binary/核/开关，逐项点名；不许"若干改动">
- 基线波：<evidence/waves/ 下目录名>
- 主判据：<decode_ms 比带，例 [0.95,1.05]；提速波另写下界>
- 漂移仲裁：<改动核清单（漂移豁免）＋阈值（默认 ±15%）>
- token 闸：<非简并判据 + 同 binary hash 对拍预期>
- 回退线：<触发即回退的条件；回退动作照 README「回退先例」>
- 环境闸参数：<WAVE_NRUN/温度阈/电量阈 若偏离默认，在此点名>

> 声明：本文件在 wave_run.sh 发起前写定并 --seal；发起后任何改动都会使 wave_verdict.py 以
> PREREG_TAMPERED 拒绝裁决。要改判据 = 作废本组数据重开波。
PREREG
  python3 "$HERE/wave_verdict.py" --seal "$WDIR/preregistration.md" 1>&2
  log "模板已立于 $WDIR/preregistration.md ——【先人工填判据，再重跑 --seal】才准发起"
  exit 0
fi

BIN=${1:?用法: wave_run.sh <binary名> <波名> [env...]}
WAVE=${2:?用法: wave_run.sh <binary名> <波名> [env...]}
shift 2
EXTRA_ENV="$*"   # KEY=VAL … 追加引擎 env

WDIR="$WAVE_EVIDENCE_ROOT/$WAVE"
mkdir -p "$WDIR"

# —— 预注册闸（R2）：存在且已自锁（只读校验，不 re-seal——re-seal 会掩盖篡改）——
[ -f "$WDIR/preregistration.md" ] || die 3 "波目录缺 preregistration.md——先 wave_run.sh --init-prereg $WAVE，填完判据 --seal"
python3 "$HERE/wave_verdict.py" --seal-check "$WDIR/preregistration.md" 1>&2 \
  || die 3 "preregistration.md 自锁校验失败（见上）——修文件后重 --seal"

# -------------------------------------------------------------- 环境闸 ----
gate() {
  local stage=$1 s i
  log "[$stage] 环境闸 @ $WAVE_ADB"
  for i in 1 2 3; do
    timeout 15 adb connect "$WAVE_ADB" >/dev/null 2>&1
    s=$(timeout 10 adb -s "$WAVE_ADB" get-state 2>&1 | tr -d '\r')
    [ "$s" = "device" ] && break
    sleep 3
  done
  [ "$s" = "device" ] || die 2 "环境闸：adb 不可达（get-state=$s）"
  local power win bat mem other level temp tc
  power=$(adbx 12 "dumpsys power | grep -m1 mWakefulness=")
  log "  $power"
  echo "$power" | grep -q "mWakefulness=Awake" || die 2 "环境闸：未亮屏（$power）——唤醒设备再来（SOP 禁盲跑）"
  win=$(adbx 12 "dumpsys window | grep -E 'mCurrentFocus|mDreamingLockscreen=|mShowingLockscreen=|mKeyguardShowing=' | head -6")
  log "  focus/lock: $(echo "$win" | tr '\n' '|')"
  echo "$win" | grep -qiE 'incallui' && die 2 "环境闸：前台为 incallui（来电界面抢焦点，测量场污染）"
  echo "$win" | grep -qE 'mDreamingLockscreen=true|mShowingLockscreen=true|mKeyguardShowing=true' \
    && die 2 "环境闸：锁屏在场（$win）"
  bat=$(adbx 12 "dumpsys battery | grep -E 'level:|temperature:|status:'")
  log "  battery: $(echo "$bat" | tr '\n' '|')"
  level=$(echo "$bat" | grep -E 'level:' | head -1 | tr -dc '0-9')
  temp=$(echo "$bat" | grep -E 'temperature:' | head -1 | tr -dc '0-9')
  [ -n "$level" ] || die 2 "环境闸：读不到电量（$bat）"
  [ "$level" -gt "$WAVE_MIN_LEVEL" ] || die 2 "环境闸：电量 $level% ≤ $WAVE_MIN_LEVEL%"
  if [ -n "$temp" ]; then
    tc=$(awk -v t="$temp" 'BEGIN{printf "%.1f", t/10}')
    log "  电池温度记录：${tc}°C（阈 $WAVE_MAX_TEMP_C）"
    awk -v t="$tc" -v m="$WAVE_MAX_TEMP_C" 'BEGIN{exit !(t>m)}' \
      && die 2 "环境闸：电池温度 ${tc}°C 超阈 $WAVE_MAX_TEMP_C（热场污染，静置后重跑）"
  else
    log "  WARN 电池温度行不可解析（记录位缺失，不假造）"
  fi
  mem=$(adbx 12 "grep MemAvailable /proc/meminfo")
  log "  $mem"
  other=$(adbx 12 "ps -A -o ARGS 2>/dev/null | grep -c '[s]trata-q4-lite'" | tr -dc '0-9')
  other=${other:-0}
  [ "$other" = "0" ] || die 2 "环境闸：检测到 $other 个 strata-q4-lite 进程在跑——先处置（静置窗 R3）"
  log "[$stage] 环境闸通过"
}

# ----------------------------------------------------- md5 双端核验函数 ----
# verify_pair <标签> <host文件> <设备路径> [期望md5] → stdout 只输出 md5（日志走 stderr）
verify_pair() {
  local tag=$1 hostf=$2 devf=$3 expect=${4:-} h d
  h=$(md5_of "$hostf")
  [ -n "$h" ] || { log "FATAL $tag：host 件缺失 $hostf"; return 1; }
  if [ -n "$expect" ] && [ "$h" != "$expect" ]; then
    log "FATAL $tag：host md5 $h ≠ 期望 $expect（版本钉死纪律 R5）"; return 1
  fi
  d=$(adbx 20 "md5sum $devf 2>/dev/null" | awk '{print $1}')
  if [ "$h" != "$d" ]; then
    log "  $tag：设备侧与 host 不符（${d:-无} ≠ $h）→ push 重推"
    timeout 300 adb -s "$WAVE_ADB" push "$hostf" "$devf" >/dev/null 2>&1 \
      || { log "FATAL $tag：push 失败"; return 1; }
    d=$(adbx 20 "md5sum $devf" | awk '{print $1}')
    [ "$h" = "$d" ] || { log "FATAL $tag：push 后双端对拍仍不符（host=$h dev=${d:-无}）"; return 1; }
  fi
  log "  $tag md5 MATCH: $h"
  printf '%s\n' "$h"
}

# --------------------------------------------------------------- 主流程 ----
gate "预检"

# —— binary 核验（WAVE_HOST_BIN 给则 push；缺省要求设备在位）——
DEVBIN=$WAVE_DEV/$BIN
BIN_MD5=""
if [ -n "${WAVE_HOST_BIN:-}" ]; then
  BIN_MD5=$(verify_pair "binary" "$WAVE_HOST_BIN" "$DEVBIN" "${WAVE_EXPECT_BIN_MD5:-}") \
    || die 3 "binary 双端核验失败"
else
  BIN_MD5=$(adbx 20 "md5sum $DEVBIN 2>/dev/null" | awk '{print $1}')
  [ -n "$BIN_MD5" ] || die 3 "binary 不在设备（$DEVBIN）且未给 WAVE_HOST_BIN——fail-loud 不猜"
  if [ -n "${WAVE_EXPECT_BIN_MD5:-}" ] && [ "$BIN_MD5" != "$WAVE_EXPECT_BIN_MD5" ]; then
    die 3 "binary md5 $BIN_MD5 ≠ 期望 $WAVE_EXPECT_BIN_MD5（回退复原对拍不过）"
  fi
  log "  binary 在位校核 md5: $BIN_MD5"
fi
adbx 12 "chmod 755 $DEVBIN" >/dev/null

# —— .cl 目录 manifest 双端核验（排序逐文件 md5 流再取 md5）——
cl_manifest_dev() {
  adbx 60 "cd $WAVE_DEV/strata_cl 2>/dev/null && ls *.cl 2>/dev/null | sort | while read f; do md5sum \"\$f\"; done | md5sum | awk '{print \$1}'"
}
CL_MANIFEST_MD5=""
if [ -n "${WAVE_CL_DIR_HOST:-}" ]; then
  [ -d "$WAVE_CL_DIR_HOST" ] || die 3 ".cl host 目录缺：$WAVE_CL_DIR_HOST"
  HOST_CL=$( (cd "$WAVE_CL_DIR_HOST" && ls *.cl | sort | while read f; do md5sum "$f"; done) | md5sum | awk '{print $1}')
  adbx 20 "mkdir -p $WAVE_DEV/strata_cl" >/dev/null
  for f in "$WAVE_CL_DIR_HOST"/*.cl; do
    timeout 60 adb -s "$WAVE_ADB" push "$f" "$WAVE_DEV/strata_cl/" >/dev/null 2>&1 || die 3 ".cl push 失败：$f"
  done
  CL_MANIFEST_MD5=$(cl_manifest_dev)
  [ -n "$CL_MANIFEST_MD5" ] && [ "$HOST_CL" = "$CL_MANIFEST_MD5" ] \
    || die 3 ".cl manifest 双端对拍不符 host=$HOST_CL dev=${CL_MANIFEST_MD5:-无}"
  log "  .cl manifest MATCH: $CL_MANIFEST_MD5"
else
  CL_MANIFEST_MD5=$(cl_manifest_dev)
  log "  .cl（设备在位）manifest: ${CL_MANIFEST_MD5:-无（strata_cl 目录空——引擎将 prog_fail，如实带上）}"
fi

# —— cmds 文件核验 ——
CMDS_DEV=$WAVE_CMDS_DEV
CMDS_MD5=""
if [ -n "${WAVE_CMDS:-}" ]; then
  [ -f "$WAVE_CMDS" ] || die 3 "host cmds 缺：$WAVE_CMDS"
  cp "$WAVE_CMDS" "$WDIR/cmds.lines"   # 协议入证据
  CMDS_MD5=$(verify_pair "cmds" "$WDIR/cmds.lines" "$CMDS_DEV") || die 3 "cmds 双端核验失败"
else
  CMDS_MD5=$(adbx 20 "md5sum $CMDS_DEV 2>/dev/null" | awk '{print $1}')
  [ -n "$CMDS_MD5" ] || die 3 "设备 cmds 缺（$CMDS_DEV）且未给 WAVE_CMDS——fail-loud"
  adbx 30 "cat $CMDS_DEV" > "$WDIR/cmds.lines" || true
  log "  cmds（设备在位）md5: $CMDS_MD5"
fi

# —— 生成设备侧 run 脚本（波命名先例：raw/err 名由发起方定义，run_generic_launch 命名坑内置）——
DEV_SCRIPT=$WAVE_DEV/${WAVE}_sop_dev_run.sh
LOCAL_SCRIPT=$WDIR/device_run.sh
{
  echo "# ${WAVE}_sop_dev_run.sh — wave_run.sh 自动生成 $(utc)（手改=非 SOP）"
  echo "cd $WAVE_DEV"
  # shellcheck disable=SC2086
  for kv in $WAVE_ENGINE_ENV $EXTRA_ENV; do echo "export $kv"; done
  echo "exec $DEVBIN --serve --model $WAVE_MODEL $WAVE_FLAGS < $CMDS_DEV"
} > "$LOCAL_SCRIPT"
SCRIPT_MD5=$(verify_pair "device_run.sh" "$LOCAL_SCRIPT" "$DEV_SCRIPT") || die 3 "device_run.sh 核验失败"

# —— meta.json（R5 钉版快照）——
python3 - "$WDIR" "$BIN" "$BIN_MD5" "$CL_MANIFEST_MD5" "$CMDS_MD5" "$SCRIPT_MD5" "$WAVE_ADB" "$WAVE_MODEL" "$WAVE_FLAGS" "$WAVE_ENGINE_ENV" "$EXTRA_ENV" "$WAVE_NRUN" "$WAVE_CMDS_DEV" <<'PYEOF'
import json, sys, datetime, pathlib
(w, bin_, bmd5, clmd5, cmdmd5, smd5, adb, model, flags, eenv, extra, nrun, cmdsdev) = sys.argv[1:14]
meta = {"wave": pathlib.Path(w).name,
        "created_utc": datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "binary_name": bin_, "binary_md5": bmd5 or None, "cl_manifest_md5": clmd5 or None,
        "cmds_md5": cmdmd5, "cmds_dev": cmdsdev, "device_script_md5": smd5,
        "adb_target": adb, "model": model, "flags": flags,
        "engine_env": eenv, "extra_env": extra, "nrun": int(nrun), "runs": []}
pathlib.Path(w, "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
PYEOF

# --------------------------------------------------------------- 连跑 N 次 ----
for i in $(seq 1 "$WAVE_NRUN"); do
  RUNTAG="$(utc)_run$i"
  RDIR="$WDIR/$RUNTAG"
  mkdir -p "$RDIR"
  log "===== run $i/$WAVE_NRUN（$RUNTAG）====="
  gate "run$i 前置"
  RAW_DEV=$WAVE_DEV/${WAVE}_${RUNTAG}_raw.lines
  ERR_DEV=$WAVE_DEV/${WAVE}_${RUNTAG}_err.lines
  adbx 15 "rm -f $RAW_DEV $ERR_DEV" >/dev/null
  # run 前环境快照 env.json
  adbx 15 "dumpsys battery | grep -E 'level:|temperature:|status:'; dumpsys power | grep -m1 mWakefulness=; dumpsys window | grep -m1 mCurrentFocus; grep MemAvailable /proc/meminfo; cat /proc/loadavg" \
    > "$RDIR/env.raw"
  python3 - "$RDIR/env.raw" "$RDIR/env.json" "$BIN" "$BIN_MD5" <<'PYEOF'
import json, re, sys, datetime
raw = open(sys.argv[1], encoding="utf-8", errors="replace").read()
def g(pat):
    m = re.search(pat, raw)
    return m.group(1) if m else None
env = {"captured_utc": datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
       "battery_level": int(g(r"level:\s*(\d+)") or -1),
       "battery_temperature_dC": int(g(r"temperature:\s*(\d+)") or -1),
       "battery_status": g(r"status:\s*(\w+)"),
       "wakefulness": g(r"mWakefulness=(\w+)"),
       "current_focus": g(r"mCurrentFocus=(.*)"),
       "mem_available_kb": int(g(r"MemAvailable:\s+(\d+)") or -1),
       "loadavg": g(r"([\d.]+ [\d.]+ [\d.]+ /)"),
       "binary_name": sys.argv[3], "binary_md5": sys.argv[4],
       "raw_text": raw}
open(sys.argv[2], "w", encoding="utf-8").write(json.dumps(env, ensure_ascii=False, indent=2) + "\n")
PYEOF
  t0=$(date +%s)
  # ① setsid 脱挂发起（引擎消费 cmds，QUIT 自退；stdout/stderr → 设备文件）
  adbx 30 "setsid sh -c 'sh $DEV_SCRIPT > $RAW_DEV 2> $ERR_DEV' >/dev/null 2>&1 &"
  sleep 5
  p=$(adbx 15 "pgrep -f '$BIN' | wc -l" | tr -dc '0-9'); p=${p:-0}
  [ "$p" -ge 1 ] || die 4 "引擎未起（procs=$p）——$ERR_DEV 首行：$(adbx 15 "head -3 $ERR_DEV" | tr '\n' '|')"
  # ② host 镜像 timeline（ts_stamp 单调毫秒戳；掉线容忍——pull 原件兜底）
  timeout $((WAVE_TIMEOUT + 120)) adb -s "$WAVE_ADB" shell "tail -f $ERR_DEV" 2>/dev/null \
    | python3 "$HERE/ts_stamp.py" > "$RDIR/$F_TL" &
  TPID=$!
  # ③ 等引擎退出（pgrep 轮询，上限 WAVE_TIMEOUT）
  exited=0
  while :; do
    sleep 10
    p=$(adbx 15 "pgrep -f '$BIN' | wc -l" | tr -dc '0-9'); p=${p:-1}
    if [ "$p" = "0" ]; then exited=1; log "  引擎退出 ~$(( $(date +%s) - t0 ))s"; break; fi
    [ $(( $(date +%s) - t0 )) -gt "$WAVE_TIMEOUT" ] && break
  done
  kill "$TPID" 2>/dev/null; wait "$TPID" 2>/dev/null
  [ "$exited" = 1 ] || die 4 "引擎超时 ${WAVE_TIMEOUT}s 未退——数据保留 $RDIR 与设备侧，人工处置"
  # ④ pull 全量证据（repo 内）
  adbx 90 "cat $RAW_DEV" > "$RDIR/$F_RAW" || true
  adbx 120 "cat $ERR_DEV" > "$RDIR/$F_ERR" || true
  [ -s "$RDIR/$F_RAW" ] || die 4 "raw 空（引擎没吐出任何协议行）——查 $F_ERR"
  grep -q '^DONE ' "$RDIR/$F_RAW" || die 4 "raw 无 DONE 行（中途死/协议断）——$F_ERR 尾部：$(tail -3 "$RDIR/$F_ERR" | tr '\n' '|')"
  # ⑤ result.json（唯一解析实现 = wave_verdict.py，不在 shell 另写一套）
  python3 "$HERE/wave_verdict.py" --parse-run "$RDIR" 1>&2 || die 4 "result.json 生成失败"
  adbx 15 "rm -f $RAW_DEV $ERR_DEV" >/dev/null
  python3 - "$WDIR" "$RUNTAG" <<'PYEOF'
import json, pathlib, sys
w, tag = sys.argv[1], sys.argv[2]
mp = pathlib.Path(w, "meta.json")
meta = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {"runs": []}
meta.setdefault("runs", []).append(tag)
mp.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
PYEOF
  log "  run$i 落盘 OK：$RDIR"
done

log "===== 波 $WAVE 完（$WAVE_NRUN runs）→ 裁决 ====="
log "  python3 $HERE/wave_verdict.py $WDIR --baseline <基线波> --changed-kernels <本波改动核>"
exit 0
