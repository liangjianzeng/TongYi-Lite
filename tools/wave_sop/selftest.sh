#!/usr/bin/env bash
# selftest.sh — wave_sop 自验（语法 + 干跑夹具证三条闸各自触发；全程 host 侧，不碰设备）
# 用法：bash selftest.sh    # 退出码 0＝全绿；非 0＝有场景不符预期
# 日志：fixtures/_selftest/_logs/（生成物，可整体重生成）
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
GEN="$HERE/fixtures/_selftest"
LOGS="$GEN/_logs"
FAILS=0

say() { printf '\n== %s ==\n' "$*"; }
ok()   { printf '  PASS  %s\n' "$*"; }
bad()  { printf '  FAIL  %s\n' "$*"; FAILS=$((FAILS + 1)); }

# check <期望退出码> <标签> -- <cmd...>
check() {
  local want=$1 tag=$2; shift 2
  [ "${1:-}" = "--" ] && shift
  local logf="$LOGS/$(echo "$tag" | tr ' /:' '___').log" rc=0
  "$@" >"$logf" 2>&1 || rc=$?
  if [ "$rc" = "$want" ]; then
    ok "$tag（exit=$rc）"
  else
    bad "$tag（期望 exit=$want 实得 $rc，日志：$logf）"
    tail -5 "$logf" | sed 's/^/        | /'
  fi
}

mkdir -p "$LOGS"

say "1. 语法自证（bash -n ×2 ／ py_compile ×4）"
for shf in "$HERE/wave_run.sh" "$HERE/selftest.sh"; do
  check 0 "bash -n $(basename "$shf")" -- bash -n "$shf"
done
for pyf in "$HERE/wave_verdict.py" "$HERE/smoke_check.py" "$HERE/ts_stamp.py" "$HERE/fixtures/make_fixtures.py"; do
  check 0 "py_compile $(basename "$pyf")" -- python3 -m py_compile "$pyf"
done

say "2. 夹具生成（仿真 DONE/CLDBG + 历史真件引用）"
check 0 "make_fixtures" -- python3 "$HERE/fixtures/make_fixtures.py" "$GEN"
mkdir -p "$LOGS"   # 夹具重建后兜底补目录

V="python3 $HERE/wave_verdict.py"
B="$GEN/demo-base"

say "3. 预注册闸（R2）"
check 0 "base --set-gate（复现+非简并后立闸）" -- $V "$B" --set-gate
check 3 "缺 prereg ⇒ PREREG_MISSING" -- $V "$GEN/demo-nopreg"
check 3 "事后改判据 ⇒ PREREG_TAMPERED" -- $V "$GEN/demo-tamperpreg"

say "4. 中位闸（3-run 中位·单次离群免疫）"
check 0 "base 无基线（基线态）" -- $V "$B"
check 0 "outlier run2=30000ms 中位仍带内" -- $V "$GEN/demo-outlier" --baseline "$B" --out "$LOGS/outlier.verdict.json"
if grep -q '"decode_ms_median": 1001.0' "$LOGS/outlier.verdict.json" 2>/dev/null; then
  ok "中位值点名＝1001.0（离群 30000 未拉爆：均值口径会是 10667）"
else
  bad "中位值不是 1001.0（见 $LOGS/outlier.verdict.json）"
fi

say "5. 漂移仲裁闸（R3·未改核 ±15%）"
check 2 "未改核 k_router ×1.30 ⇒ ENV_POLLUTED" -- $V "$GEN/demo-drift" --baseline "$B"
check 0 "同数据声明改动核 k_router ⇒ 豁免放行" -- $V "$GEN/demo-drift" --baseline "$B" --changed-kernels k_router

say "6. 主判据带（速度裁决）"
check 1 "decode ×1.25 ⇒ SPEED_FAIL" -- $V "$GEN/demo-slow" --baseline "$B"
check 0 "decode ×0.93 ⇒ 提速带外仍 OK" -- $V "$GEN/demo-fast" --baseline "$B"

say "7. 简并/token 闸（R1）"
check 4 "仿真简并环 ⇒ DEGENERATE" -- $V "$GEN/demo-degen" --baseline "$B"
check 4 "历史真件 w45norm（环 414 735 220…）⇒ DEGENERATE" -- $V "$GEN/real-w45norm"
check 5 "run 间输出不一 ⇒ NONREPRODUCIBLE" -- $V "$GEN/demo-nonrepro" --baseline "$B"
check 5 "同配置输出与闸不符 ⇒ TOKEN_DRIFT" -- $V "$GEN/demo-tokdrift" --baseline "$B"

say "8. smoke 人眼面（离线评已落盘波）"
check 0 "smoke-healthy ⇒ PASS" -- python3 "$HERE/smoke_check.py" --from-wave "$GEN/smoke-healthy"
check 6 "smoke-bad（环/短输出/跨条全同）⇒ FAIL" -- python3 "$HERE/smoke_check.py" --from-wave "$GEN/smoke-bad"

say "9. parse-run 单 run 解析（真件 DONE/PP/T 抽取）"
check 0 "parse real-w45norm run" -- $V --parse-run "$GEN/real-w45norm/run1"
if grep -q '"decode_ms": 15447.5' "$GEN/real-w45norm/run1/result.json" 2>/dev/null \
   && grep -q '"prefill_ms": 23291.6' "$GEN/real-w45norm/run1/result.json" 2>/dev/null; then
  ok "真件 result.json：prefill=23291.6 decode=15447.5（与 DONE 行逐字一致）"
else
  bad "真件 result.json 解析值与 DONE 行不符"
fi

say "汇总"
if [ "$FAILS" = "0" ]; then
  echo "ALL GREEN — 三条闸（中位/漂移/简并）+ 预注册 + smoke 人眼面全部按预期触发"
  exit 0
else
  echo "RED：$FAILS 个场景不符（日志 $LOGS）"
  exit 1
fi
