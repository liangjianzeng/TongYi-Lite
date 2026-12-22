#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""wave_verdict.py — Strata 波次裁决器（M0.4 波次测量 SOP · 靠谱纪律 R1/R2/R3 工具化）

职责（对拍 docs/性能计划_GPU主导15tps_分期施工_20261215.md §1/§3.0.3）：
  R1 非简并基线：token 闸三件（非简并检查 / 同 binary 复现对拍 / 输出 hash 集入 token_gate.json）。
  R2 预注册判据：波目录必须有 preregistration.md，尾行 `PREREG-SHA256:` 自锁，缺/被改 ⇒ 裁决无效。
  R3 3-run 中位 + 未改核漂移仲裁：decode/prefill 取中位；改动核清单外的核 mean 波动 >±15% ⇒ ENV_POLLUTED。

用法：
  解析单 run（wave_run.sh 内部调用，也可手跑）：
    wave_verdict.py --parse-run <run目录>
  建立基线波 token 闸（首次，过闸后生成 token_gate.json）：
    wave_verdict.py <波目录> --set-gate
  裁决（与基线波对拍）：
    wave_verdict.py <波目录> --baseline <基线波目录> --changed-kernels k_a,k_b \
        [--band-low 0.95 --band-high 1.05] [--drift-threshold 0.15] [--min-n 8] [--out verdict.json]
  预注册自锁（写判据后执行一次）：
    wave_verdict.py --seal <preregistration.md>

run 目录文件契约（wave_run.sh 落盘，夹具同构）：
  stdout.raw.lines   引擎 stdout（INFO/READY/PP/T/STAT/DONE，q4_serve.hpp 线协议实证）
  stderr.err.lines   引擎 stderr（CLDBG 无戳原件）
  timeline.stamped.lines  host 镜像加单调毫秒戳（ts_stamp.py）：'<ms> CLDBG enter|done <kernel>'
  env.json           环境快照（battery/level/temperature/wakefulness/focus/meminfo…）
  result.json        本脚本 --parse-run 生成（缺失时裁决现场补解析）
波目录：run*/ 若干 + preregistration.md + meta.json（wave_run.sh 写 binary/cl/cmds md5）

退出码（全裁决族共用，README 同步）：
  0 = OK（无基线 = 基线建立态；有基线 = decode 比在主判据带内）
  1 = SPEED_FAIL（decode 相对基线劣化超上界）
  2 = ENV_POLLUTED（未改核漂移越带，本组作废重跑，不出速度裁决）
  3 = PREREG_MISSING / PREREG_UNSEALED / PREREG_TAMPERED
  4 = DEGENERATE（简并：环/单 token 循环/周期≤4 复读/4-gram 重复率>50%/空输出）
  5 = TOKEN_GATE_FAIL（跨 run 不可复现 / 同 binary 输出 hash 与闸不符 / 闸样本过短）
"""
import argparse
import fnmatch
import hashlib
import json
import pathlib
import re
import statistics
import sys

# 历史简并环（波4.5 时代"位同硬闸"，永久作废为闸；复盘第一教训）
DEGENERATE_RING = [414, 735, 220, 735, 220, 735, 220, 735]
PREREG_MARKER = "PREREG-SHA256:"
RAW_NAME = "stdout.raw.lines"
ERR_NAME = "stderr.err.lines"
TIMELINE_NAME = "timeline.stamped.lines"
ENV_NAME = "env.json"
RESULT_NAME = "result.json"
META_NAME = "meta.json"
GATE_NAME = "token_gate.json"
PREREG_NAME = "preregistration.md"

ENTER_RE = re.compile(r"^([\d.]+)\s+CLDBG\s+enter\s+(\S+)\s*$")
DONE_RE = re.compile(r"^([\d.]+)\s+CLDBG\s+done\s+(\S+)\s*$")
CLDBG_KIND_RE = re.compile(r"^(?:[\d.]+\s+)?CLDBG\s+(\S+)")


# ---------------------------------------------------------------- 解析层 ----
def parse_raw(raw_path):
    """引擎 stdout → requests[]（DONE 行为单位，T 流归属当前请求）。口径点名（R7）：
    prefill_ms/decode_ms 取引擎 DONE 行自报（权威源）；tps 为派生口径，两个都算：
      tps_raw = made / (decode_ms/1000)；tps_engine = (made-1)/(decode_ms/1000)（与 STAT decode_tps 同式）。"""
    requests, toks = [], []
    info, ready, stats_seen = None, None, 0
    for line in pathlib.Path(raw_path).read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("T "):
            try:
                toks.append(int(line.split()[1]))
            except (IndexError, ValueError):
                pass
        elif line.startswith("DONE "):
            f = line.split()
            if len(f) < 6:
                requests.append({"malformed_done": line, "tokens": toks, "made": 0,
                                 "prompt_tokens": 0, "prefill_ms": None, "decode_ms": None,
                                 "finish": "malformed"})
                toks = []
                continue
            try:
                made, prompt_tokens = int(f[1]), int(f[2])
                prefill_ms, decode_ms = float(f[3]), float(f[4])
            except ValueError:
                requests.append({"malformed_done": line, "tokens": toks, "made": 0,
                                 "prompt_tokens": 0, "prefill_ms": None, "decode_ms": None,
                                 "finish": "malformed"})
                toks = []
                continue
            requests.append({
                "idx": len(requests), "made": made, "prompt_tokens": prompt_tokens,
                "prefill_ms": prefill_ms, "decode_ms": decode_ms, "finish": f[5],
                "tokens": toks,
                "token_hash": hashlib.sha256(" ".join(map(str, toks)).encode()).hexdigest(),
                "tps_raw": (made / (decode_ms / 1000.0)) if decode_ms and made else 0.0,
                "tps_engine": ((made - 1) / (decode_ms / 1000.0)) if decode_ms and made > 1 else 0.0,
            })
            toks = []
        elif line.startswith("INFO "):
            info = line.rstrip()
        elif line.startswith("READY "):
            ready = line.rstrip()
        elif line.startswith("STAT "):
            stats_seen += 1
        elif line.startswith("PP "):
            if requests:
                pass  # PP 行为 prefill 进度分块行，DONE 自报值已是权威源，不重复记账
    if toks:
        # T 流未闭合（引擎中途死）——如实带出，不静默丢
        requests.append({"idx": len(requests), "malformed": "T stream without DONE",
                         "made": len(toks), "prompt_tokens": 0, "prefill_ms": None,
                         "decode_ms": None, "finish": "truncated", "tokens": toks,
                         "token_hash": hashlib.sha256(" ".join(map(str, toks)).encode()).hexdigest(),
                         "tps_raw": 0.0, "tps_engine": 0.0})
    return {"info": info, "ready": ready, "stat_lines": stats_seen, "requests": requests}


def parse_kernels(timeline_path, decode_total_ms=None):
    """host 镜像 timeline → per-kernel {n, sum_ms, mean_ms}。FIFO enter/done 配对（同 dispatch 单队列语义，
    w2par_analysis.py 先例）。decode_total_ms 给定时另算窗口表（窗 = [tmax-decode_total, tmax]，
    与 w2par 同启发式——timeline 镜像只含 stderr，T 流不在其中，多请求波只能全窗+尾窗两表，不伪造逐请求切分）。"""
    events, tmax = [], 0.0
    for line in pathlib.Path(timeline_path).read_text(encoding="utf-8", errors="replace").splitlines():
        m = ENTER_RE.match(line)
        if m:
            events.append((float(m.group(1)), "e", m.group(2)))
            tmax = max(tmax, float(m.group(1)))
            continue
        m = DONE_RE.match(line)
        if m:
            events.append((float(m.group(1)), "d", m.group(2)))
            tmax = max(tmax, float(m.group(1)))
    w0 = (tmax - decode_total_ms) if decode_total_ms else None
    acc_all, acc_win, stack, warn = {}, {}, {}, 0
    for ts, typ, k in events:
        if typ == "e":
            stack.setdefault(k, []).append(ts)
        else:
            q = stack.get(k)
            if not q:
                warn += 1
                continue
            start = q.pop(0)
            a = acc_all.setdefault(k, [0, 0.0])
            a[0] += 1
            a[1] += ts - start
            if w0 is not None and w0 <= ts <= tmax:
                b = acc_win.setdefault(k, [0, 0.0])
                b[0] += 1
                b[1] += ts - start
    def pack(acc):
        return {k: {"n": v[0], "sum_ms": round(v[1], 3), "mean_ms": round(v[1] / v[0], 6) if v[0] else None}
                for k, v in sorted(acc.items(), key=lambda x: -x[1][1])}
    return {"kernels": pack(acc_all), "kernels_decode_window": pack(acc_win) if w0 is not None else None,
            "window": None if w0 is None else {"w0_ms": round(w0, 3), "tmax_ms": round(tmax, 3)},
            "done_without_enter": warn}


def parse_cldbg_census(err_path):
    """stderr CLDBG 种类计数（enter/done/no_reg/arg_fail/reg_ok/wb_*…），证据留存 + loud 面观察位。"""
    census = {}
    for line in pathlib.Path(err_path).read_text(encoding="utf-8", errors="replace").splitlines():
        m = CLDBG_KIND_RE.match(line)
        if m:
            census[m.group(1)] = census.get(m.group(1), 0) + 1
    return census


def parse_run_dir(run_dir, write=True):
    """单 run 目录 → result.json dict（含 env.json 与 meta 引用）；write=True 落 result.json。"""
    run_dir = pathlib.Path(run_dir)
    raw = run_dir / RAW_NAME
    if not raw.exists():
        die(3, "PARSE_FAIL: %s 缺 %s（run 未跑完或 wave_run.sh 落盘失败）" % (run_dir, RAW_NAME))
    parsed = parse_raw(raw)
    decode_total = sum(r["decode_ms"] or 0.0 for r in parsed["requests"])
    kernels = {}
    tl = run_dir / TIMELINE_NAME
    if tl.exists():
        kernels = parse_kernels(tl, decode_total if decode_total > 0 else None)
    census = parse_cldbg_census(run_dir / ERR_NAME) if (run_dir / ERR_NAME).exists() else {}
    env = {}
    if (run_dir / ENV_NAME).exists():
        try:
            env = json.loads((run_dir / ENV_NAME).read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            env = {"_error": "env.json 非合法 JSON"}
    res = {
        "run": run_dir.name,
        "requests": parsed["requests"],
        "totals": {
            "requests": len(parsed["requests"]),
            "made_total": sum(r["made"] for r in parsed["requests"]),
            "prefill_ms": sum(r["prefill_ms"] or 0.0 for r in parsed["requests"]) or None,
            "decode_ms": decode_total if decode_total else None,
            "token_hashes": [r["token_hash"] for r in parsed["requests"]],
        },
        "kernels": kernels,
        "cldbg_census": census,
        "env_snapshot": env,
        "files": {"raw": RAW_NAME, "err": ERR_NAME, "timeline": TIMELINE_NAME, "env": ENV_NAME},
    }
    if write:
        (run_dir / RESULT_NAME).write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n",
                                           encoding="utf-8")
    return res


# ---------------------------------------------------------- 简并 / token 闸 ----
def degeneracy_problems(tokens):
    """单请求 token 序列简并判定。返回问题列表（空 = 非简并）。"""
    problems = []
    n = len(tokens)
    if n == 0:
        return ["EMPTY_OUTPUT（T 流为空——引擎无输出，不得立闸/立速）"]
    if n >= 4 and tokens == DEGENERATE_RING[:n]:
        problems.append("RING_EXACT（与历史简并环 414 735 220 735 220 735 220 735 前缀全等）")
    if n >= 8:
        for p in (1, 2, 3, 4):
            if all(tokens[i] == tokens[i % p] for i in range(n)):
                problems.append("PERIODIC_LOOP（周期 %d 复读，n=%d）" % (p, n))
                break
    if n >= 8:
        grams = [tuple(tokens[i:i + 4]) for i in range(n - 3)]
        uniq = len(set(grams))
        rate = 1.0 - uniq / float(len(grams))
        if rate > 0.5:
            problems.append("4GRAM_REPEAT_RATE=%.3f>0.500" % rate)
    if n >= 4 and len(set(tokens)) == 1:
        problems.append("SINGLE_TOKEN（全列同一 token）")
    return problems


def check_reproducibility(runs):
    """跨 run 同 idx 请求输出 hash 唯一性。返回 (hashes_by_idx, violations[])。"""
    by_idx = {}
    for r in runs:
        for req in r["requests"]:
            by_idx.setdefault(req["idx"], set()).add(req["token_hash"])
    violations = ["request#%d：跨 run 输出 hash 不唯一（%d 种）——同 binary 不可复现" % (i, len(h))
                  for i, h in sorted(by_idx.items()) if len(h) > 1]
    hashes = {i: sorted(h)[0] for i, h in sorted(by_idx.items()) if len(h) == 1}
    return hashes, violations


def check_degeneracy(runs):
    problems = []
    for r in runs:
        for req in r["requests"]:
            for p in degeneracy_problems(req["tokens"]):
                problems.append("%s request#%d：%s" % (r["run"], req["idx"], p))
    return problems


# ------------------------------------------------------------- 漂移仲裁 ----
def wave_kernel_means(runs):
    """波级 per-kernel 均值 = Σsum_ms/Σn（跨 run 合并，核内计数加权——比"均值的均值"稳）。
    优先用 decode 窗表（与基线波同口径；两侧都必须有，否则该表 SKIP）。"""
    per = {}
    for r in runs:
        tab = (r.get("kernels") or {}).get("kernels_decode_window")
        if tab is None:
            tab = (r.get("kernels") or {}).get("kernels")
        if tab is None:
            return None, "no_timeline"
        for k, v in tab.items():
            a = per.setdefault(k, [0, 0.0])
            a[0] += v["n"]
            a[1] += v["sum_ms"]
    return {k: {"n": n, "mean_ms": s / n} for k, (n, s) in per.items() if n > 0}, None


def drift_arbitration(wave_means, base_means, changed, threshold, min_n):
    """未改核 mean 波动 >±threshold ⇒ 违规清单。changed 支持 fnmatch 通配。"""
    def changed_hit(name):
        return any(fnmatch.fnmatch(name, pat) for pat in changed)
    violations, checked = [], 0
    for k, wv in sorted(wave_means.items()):
        bv = base_means.get(k)
        if bv is None or changed_hit(k):
            continue
        if wv["n"] < min_n or bv["n"] < min_n:
            continue  # 小样本不判（n<min_n），如实记 skipped_small_n
        checked += 1
        ratio = wv["mean_ms"] / bv["mean_ms"] if bv["mean_ms"] else float("inf")
        if abs(ratio - 1.0) > threshold:
            violations.append({"kernel": k, "base_mean_ms": round(bv["mean_ms"], 4),
                               "wave_mean_ms": round(wv["mean_ms"], 4), "ratio": round(ratio, 4),
                               "n_base": bv["n"], "n_wave": wv["n"]})
    only_base = sorted(set(base_means) - set(wave_means))
    only_wave = sorted(set(wave_means) - set(base_means))
    return violations, {"checked": checked, "kernels_only_in_baseline": only_base,
                        "kernels_only_in_wave": only_wave}


# ----------------------------------------------------------- 预注册校验 ----
def prereg_status(wave_dir, required=True):
    p = pathlib.Path(wave_dir) / PREREG_NAME
    if not p.exists():
        return (3, "PREREG_MISSING", "缺 %s——R2 纪律：判据先写死后跑（wave_run.sh --init-prereg 起步）" % PREREG_NAME) if required \
            else (0, "PREREG_ABSENT_WARN", "%s 缺（基线侧软校：只 WARN）" % PREREG_NAME)
    data = p.read_bytes()
    lines = data.split(b"\n")
    last_i = max((i for i, l in enumerate(lines) if l.strip()), default=None)
    marker_i = None
    for i in range(len(lines) - 1, -1, -1):
        if lines[i].strip().startswith(PREREG_MARKER.encode()):
            marker_i = i
            break
    if marker_i is None:
        return (3, "PREREG_UNSEALED", "%s 无 %s 尾行——写完判据执行：wave_verdict.py --seal %s"
                % (PREREG_NAME, PREREG_MARKER, p))
    if last_i != marker_i:
        return (3, "PREREG_TAMPERED", "%s 自锁尾行之后仍有正文（第 %d 行起）＝密封后追加内容——裁决无效"
                % (PREREG_NAME, marker_i + 2))
    body = b"\n".join(lines[:marker_i]).rstrip(b"\n")
    want = lines[marker_i].split(b":", 1)[1].strip().decode().lower()
    got = hashlib.sha256(body).hexdigest()
    if want != got:
        return (3, "PREREG_TAMPERED", "%s 自锁失效（判据被事后改动？declared=%s computed=%s）——违例=裁决无效"
                % (PREREG_NAME, want[:16], got[:16]))
    return (0, "PREREG_OK", "%s 在场且 sha256 自锁吻合（%s…）" % (PREREG_NAME, got[:16]))


# --------------------------------------------------------------- 波装载 ----
def load_runs(wave_dir):
    wdir = pathlib.Path(wave_dir)
    cands = [d for d in sorted(wdir.iterdir())
             if d.is_dir() and ((d / RAW_NAME).exists() or (d / RESULT_NAME).exists())]
    if not cands:
        die(3, "NO_RUNS: %s 下无 run*/ 目录（缺 %s/%s）" % (wdir, RAW_NAME, RESULT_NAME))
    runs = []
    for d in cands:
        rf = d / RESULT_NAME
        runs.append(json.loads(rf.read_text(encoding="utf-8")) if rf.exists() else parse_run_dir(d, write=True))
    return runs


def load_meta(wave_dir):
    mf = pathlib.Path(wave_dir) / META_NAME
    if mf.exists():
        try:
            return json.loads(mf.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {"_error": "meta.json 非合法 JSON"}
    return {}


def med(vals):
    vals = [v for v in vals if v is not None]
    return statistics.median(vals) if vals else None


# ------------------------------------------------------------- 小工具 ----
def die(code, msg):
    print("VERDICT-EXIT %d: %s" % (code, msg))
    sys.exit(code)


def report(v):
    print("== wave_verdict ==")
    for k in ("wave", "verdict", "exit_code", "note"):
        if v.get(k) is not None:
            print("%-18s %s" % (k + ":", v[k]))
    for sec in ("prereg", "token_gate", "drift", "speed", "samples"):
        if sec in v:
            print("%-18s %s" % (sec + ":", json.dumps(v[sec], ensure_ascii=False)))


# ---------------------------------------------------------------- 主流程 ----
def cmd_parse_run(run_dir):
    res = parse_run_dir(run_dir)
    print("PARSED %s: requests=%d made=%d decode_ms=%s kernels=%d" % (
        run_dir, res["totals"]["requests"], res["totals"]["made_total"],
        res["totals"]["decode_ms"], len(res["kernels"].get("kernels", {}))))
    return 0


def cmd_seal(path):
    p = pathlib.Path(path)
    if not p.exists():
        die(3, "SEAL_FAIL: %s 不存在" % p)
    lines = p.read_bytes().split(b"\n")
    body_lines = [l for l in lines if not l.strip().startswith(PREREG_MARKER.encode())]
    body = b"\n".join(body_lines).rstrip(b"\n")
    h = hashlib.sha256(body).hexdigest()
    p.write_bytes(body + ("\n\n%s %s\n" % (PREREG_MARKER, h)).encode())
    print("SEALED %s sha256=%s" % (p, h))
    return 0


def cmd_seal_check(path):
    """只读校验（wave_run.sh 发起前用——不 re-seal，re-seal 会掩盖篡改）。"""
    code, status, note = prereg_status(str(pathlib.Path(path).parent))
    print("%s: %s" % (status, note))
    return code


def cmd_set_gate(wave_dir, out_path):
    code, status, note = prereg_status(wave_dir)
    if code:
        die(code, "%s：%s" % (status, note))
    runs = load_runs(wave_dir)
    _, repro = check_reproducibility(runs)
    if repro:
        die(5, "TOKEN_GATE_FAIL：立闸前先过复现闸 → " + "；".join(repro))
    deg = check_degeneracy(runs)
    if deg:
        die(4, "DEGENERATE：简并输出不得立闸 → " + "；".join(deg[:8]))
    short = ["%s request#%d n=%d<4" % (r["run"], q["idx"], len(q["tokens"]))
             for r in runs for q in r["requests"] if len(q["tokens"]) < 4]
    if short:
        die(5, "TOKEN_GATE_FAIL：闸样本过短（<4 tok 无法做 4-gram 判据）→ " + "；".join(short[:6]))
    meta = load_meta(wave_dir)
    hashes, _ = check_reproducibility(runs)
    gate = {
        "created_utc": __import__("datetime").datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_wave": str(wave_dir),
        "binary_name": meta.get("binary_name"),
        "binary_md5": meta.get("binary_md5"),
        "cl_manifest_md5": meta.get("cl_manifest_md5"),
        "cmds_md5": meta.get("cmds_md5"),
        "runs_count": len(runs),
        "requests": [{"idx": i, "hash": h} for i, h in sorted(hashes.items())],
    }
    out = pathlib.Path(out_path) if out_path else pathlib.Path(wave_dir) / GATE_NAME
    out.write_text(json.dumps(gate, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("GATE WRITTEN %s（requests=%d binary_md5=%s）" % (out, len(hashes), gate["binary_md5"]))
    print("VERDICT-EXIT 0: 基线波闸已立（此后各波对拍只读本文件，不再改写）")
    return 0


def cmd_verdict(wave_dir, baseline_dir, changed, band_low, band_high, drift_thr, min_n, gate_arg, out):
    v = {"wave": str(wave_dir), "samples": {"runs": 0}, "verdict": None}
    code, status, note = prereg_status(wave_dir)
    v["prereg"] = {"status": status, "detail": note}
    if code:
        v.update(verdict="PREREG_FAIL", exit_code=code, note=note)
        finish(v, out)
    runs = load_runs(wave_dir)
    v["samples"]["runs"] = len(runs)
    meta = load_meta(wave_dir)
    v["samples"]["binary_md5"] = meta.get("binary_md5")

    # —— token 闸 b：同 binary 跨 run 复现性
    hashes, repro = check_reproducibility(runs)
    if repro:
        v.update(verdict="NONREPRODUCIBLE", exit_code=5, note="；".join(repro),
                 token_gate={"reproducibility": "FAIL"})
        finish(v, out)

    # —— token 闸 a：非简并
    deg = check_degeneracy(runs)
    if deg:
        v.update(verdict="DEGENERATE", exit_code=4, note="；".join(deg[:8]),
                 token_gate={"degeneracy": "FAIL", "problems": deg[:20]})
        finish(v, out)

    # —— token 闸 c：hash 集对拍（基线波 / token_gate.json，同 binary 才硬判）
    gate, gate_src = None, None
    if gate_arg:
        gf = pathlib.Path(gate_arg)
        if gf.exists():
            gate, gate_src = json.loads(gf.read_text(encoding="utf-8")), str(gf)
    else:
        for cand in (pathlib.Path(wave_dir) / GATE_NAME,
                     pathlib.Path(baseline_dir) / GATE_NAME if baseline_dir else None):
            if cand and cand.exists():
                gate, gate_src = json.loads(cand.read_text(encoding="utf-8")), str(cand)
                break
    tok_info = {"reproducibility": "OK", "degeneracy": "OK", "gate": None}
    if gate is not None:
        # 硬判条件＝同配置（binary md5 且 .cl manifest 都相同）。.cl 重指波 binary 不变但输出本应可变量，
        # 只有"binary+.cl 双同"的输出漂移才是非确定性（M0.4 规格"同 binary 复现性"的完整语义）。
        same_bin = (meta.get("binary_md5") is not None and gate.get("binary_md5") == meta.get("binary_md5"))
        same_cl = (meta.get("cl_manifest_md5") is not None
                   and meta.get("cl_manifest_md5") == gate.get("cl_manifest_md5"))
        same_cfg = same_bin and same_cl
        gate_hashes = {r["idx"]: r["hash"] for r in gate.get("requests", [])}
        drift = [i for i, h in sorted(hashes.items()) if i in gate_hashes and gate_hashes[i] != h]
        tok_info["gate"] = {"file": gate_src, "binary_same": same_bin, "cl_same": same_cl,
                            "hard_check": same_cfg, "drift_requests": drift}
        if same_cfg and drift:
            v.update(verdict="TOKEN_DRIFT", exit_code=5,
                     note="同 binary（md5=%s）输出 hash 与闸不符 request#%s——输出面回归/非确定性，拒出速度裁决"
                          % (meta.get("binary_md5"), drift),
                     token_gate=tok_info)
            finish(v, out)
        elif not same_cfg:
            tok_info["gate"]["note"] = ("与闸非同配置（binary %s / .cl %s）：hash 只作观察位不硬判"
                                        "（换 binary 或 .cl 重指波输出本应可变量）"
                                        % ("同" if same_bin else "异", "同" if same_cl else "异"))

    # —— 中位
    decode_med = med([r["totals"]["decode_ms"] for r in runs])
    prefill_med = med([r["totals"]["prefill_ms"] for r in runs])
    made = med([r["totals"]["made_total"] for r in runs])
    tps_raw = (made / (decode_med / 1000.0)) if decode_med else None
    tps_engine = ((made - runs[0]["totals"]["requests"]) / (decode_med / 1000.0)) if decode_med else None
    v["speed"] = {"decode_ms_median": decode_med, "prefill_ms_median": prefill_med,
                  "made_total_median": made,
                  "decode_tps_raw": round(tps_raw, 4) if tps_raw else None,
                  "decode_tps_engine": round(tps_engine, 4) if tps_engine else None}
    v["token_gate"] = tok_info

    if not baseline_dir:
        v.update(verdict="BASELINE_MODE_OK", exit_code=0,
                 note="无基线波：只出中位/闸结论，不裁速度（立闸用 --set-gate）")
        finish(v, out)

    bruns = load_runs(baseline_dir)
    bmeta = load_meta(baseline_dir)
    bcode, bstatus, bnote = prereg_status(baseline_dir, required=False)
    v["samples"]["baseline"] = {"dir": str(baseline_dir), "runs": len(bruns),
                                "binary_md5": bmeta.get("binary_md5"), "prereg": bstatus}
    base_hashes, base_repro = check_reproducibility(bruns)
    b_deg = check_degeneracy(bruns)
    if b_deg:
        v.update(verdict="BASELINE_DEGENERATE", exit_code=4,
                 note="基线波本身简并（%s）——基线作废，先按 SOP 重建非简并基线" % b_deg[0],
                 token_gate=tok_info)
        finish(v, out)
    decode_b = med([r["totals"]["decode_ms"] for r in bruns])
    prefill_b = med([r["totals"]["prefill_ms"] for r in bruns])
    v["speed"].update({"baseline_decode_ms_median": decode_b,
                       "baseline_prefill_ms_median": prefill_b})

    # 同配置（binary+.cl 双同）vs 基线波：不依赖 gate 文件的第二重复现硬闸
    same_cfg_base = (meta.get("binary_md5") and bmeta.get("binary_md5")
                     and meta["binary_md5"] == bmeta["binary_md5"]
                     and meta.get("cl_manifest_md5")
                     and meta.get("cl_manifest_md5") == bmeta.get("cl_manifest_md5"))
    if same_cfg_base and base_hashes:
        drift2 = [i for i, h in sorted(hashes.items())
                  if i in base_hashes and base_hashes[i] != h]
        tok_info["vs_baseline_same_config_drift_requests"] = drift2
        if drift2:
            v.update(verdict="TOKEN_DRIFT", exit_code=5,
                     note="与基线波 binary+.cl 全同（md5=%s）但 request#%s 输出 hash 不符——非确定性，拒裁"
                          % (meta["binary_md5"], drift2),
                     token_gate=tok_info)
            finish(v, out)

    # —— 漂移仲裁（先于速度裁决：R3 未改核漂移 ⇒ 本组作废）
    w_means, wnote = wave_kernel_means(runs)
    b_means, bnote = wave_kernel_means(bruns)
    if wnote or bnote or not w_means or not b_means:
        v["drift"] = {"status": "SKIP", "reason": "timeline 缺失（wave=%s baseline=%s）——漂移仲裁不可用，如实降级并上屏"
                      % (wnote, bnote)}
    else:
        viols, dinfo = drift_arbitration(w_means, b_means, changed, drift_thr, min_n)
        v["drift"] = {"status": "ENV_POLLUTED" if viols else "OK",
                      "threshold": drift_thr, "changed_kernels": changed, **dinfo,
                      "violations": viols}
        if viols:
            v.update(verdict="ENV_POLLUTED", exit_code=2,
                     note="未改核漂移越带（±%.0f%%）：%s ——本组作废重跑（R3）"
                          % (drift_thr * 100, "; ".join(
                              "%s %.2f→%.2fms(×%.2f)" % (x["kernel"], x["base_mean_ms"],
                                                          x["wave_mean_ms"], x["ratio"]) for x in viols[:6])),
                     token_gate=tok_info)
            finish(v, out)

    # —— 主判据带
    if decode_b and decode_med is not None:
        ratio = decode_med / decode_b
        v["speed"].update({"decode_ratio_vs_baseline": round(ratio, 4),
                           "band": [band_low, band_high],
                           "prefill_ratio_vs_baseline": (round(prefill_med / prefill_b, 4)
                                                         if prefill_b and prefill_med else None)})
        if ratio > band_high:
            v.update(verdict="SPEED_FAIL", exit_code=1,
                     note="decode 中位 %.1fms vs 基线 %.1fms = ×%.4f，超上界 %.4f（劣化）"
                          % (decode_med, decode_b, ratio, band_high),
                     token_gate=tok_info)
            finish(v, out)
        if ratio < band_low:
            v.update(verdict="OK", exit_code=0,
                     note="decode ×%.4f 于带下界外＝提速（带 [%s,%s]）；三闸全绿" % (ratio, band_low, band_high),
                     token_gate=tok_info)
            finish(v, out)
    v.update(verdict="OK", exit_code=0, note="三闸全绿；decode 在主判据带内", token_gate=tok_info)
    finish(v, out)


def finish(v, out_path):
    report(v)
    if out_path:
        pathlib.Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(out_path).write_text(json.dumps(v, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    sys.exit(v.get("exit_code", 0))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog="exit: 0 OK / 1 SPEED_FAIL / 2 ENV_POLLUTED / 3 PREREG / 4 DEGENERATE / 5 TOKEN_GATE")
    ap.add_argument("wave_dir", nargs="?", help="波目录（含 run*/ 与 preregistration.md）")
    ap.add_argument("--parse-run", metavar="RUN_DIR", help="解析单 run → result.json 后退出")
    ap.add_argument("--seal", metavar="MD_PATH", help="给 preregistration.md 追加 sha256 自锁尾行后退出")
    ap.add_argument("--seal-check", dest="seal_check", metavar="MD_PATH",
                    help="只读校验 preregistration.md 自锁（wave_run.sh 发起前置闸）")
    ap.add_argument("--baseline", help="基线波目录（对拍：中位比/同 binary hash/漂移仲裁）")
    ap.add_argument("--changed-kernels", default="", help="本波改动核清单，逗号分隔，支持 fnmatch（漂移仲裁豁免）")
    ap.add_argument("--band-low", type=float, default=0.95, help="主判据带下界（decode_ms 比，默认 0.95）")
    ap.add_argument("--band-high", type=float, default=1.05, help="主判据带上界（默认 1.05＝容忍 +5%%）")
    ap.add_argument("--drift-threshold", type=float, default=0.15, help="未改核 mean 波动阈（默认 0.15=±15%%）")
    ap.add_argument("--min-n", type=int, default=8, help="漂移仲裁最小发射数（默认 8）")
    ap.add_argument("--gate", help="token_gate.json 路径（缺省：波目录 → 基线目录）")
    ap.add_argument("--set-gate", action="store_true", help="以本波立 token 闸（须过复现+非简并闸）")
    ap.add_argument("--out", help="verdict.json 落盘路径")
    a = ap.parse_args(argv)
    if a.seal:
        return cmd_seal(a.seal)
    if a.seal_check:
        return cmd_seal_check(a.seal_check)
    if a.parse_run:
        return cmd_parse_run(a.parse_run)
    if not a.wave_dir:
        ap.error("需要 wave_dir（或 --parse-run/--seal）")
    if a.set_gate:
        return cmd_set_gate(a.wave_dir, None)
    changed = [s.strip() for s in a.changed_kernels.split(",") if s.strip()]
    return cmd_verdict(a.wave_dir, a.baseline, changed, a.band_low, a.band_high,
                       a.drift_threshold, a.min_n, a.gate, a.out)


if __name__ == "__main__":
    sys.exit(main())
