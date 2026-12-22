#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""smoke_check.py — 非简并/连贯性冒烟集（M0.4 · R1「token 闸改多 prompt 输出 hash 集＋连贯性抽样」落地件）

做什么：
  ① 读 smoke_prompts/prompts_smoke.txt（4 条中文：天气问答/故事续写/翻译/算术，均强制长输出）；
  ② host 侧 tokenize（复用仓内资产链：third_party/strata engine/metal/tools/chat_tokens.py
     + /home/jianzengliang/MyWork/strata_models/tokenizer 三件，gen_g6_ids.py 同款调用面）→
     组 GEN 行 cmds（temperature=0 seed=42，与 G6 贪心口径一致）；
  ③ 经 wave_run.sh 的引擎调用面跑（环境闸/md5 双端核验/证据落盘全复用；本脚本只投 cmds 与波名）；
  ④ 读 result.json 出「人眼面」判据（每条 prompt）：
       非全同字符（解码文面）／非单 token 循环（含周期≤4 复读、简并环 414 735 220…）／
       跨 prompt 输出互异／长度≥8 tok；
  ⑤ 落 smoke_report.json（token 序列 + 解码文 + 逐判定位），退出码 0 全绿 / 6 冒烟不过。

离线对账模式（不碰设备）：
  smoke_check.py --from-wave <波目录> [--run <run目录名>]   # 直接评已落盘的 result.json

引擎调用面实况（本件不虚造，实证于 engine/src/q4lite/q4_serve.hpp:6-15 + 设备在位 verify_gen8_cmds.lines）：
  stdin: `GEN <max_new> temperature=0 seed=42 <id,id,...>` × N + `QUIT`；
  stdout: INFO/READY/PP `T <id>`…/STAT/DONE；引擎本体无文本 tokenize CLI（ids in/out），
  文本→ids 的唯一在案通路 = host 侧 chat_tokens.py（本件用它；缺件即 fail-loud 给接线点，不降级假造）。
"""
import argparse
import json
import pathlib
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from wave_verdict import (degeneracy_problems, parse_run_dir,  # noqa: E402  同一实现，不复写判据
                          RAW_NAME, RESULT_NAME)

STRATA = pathlib.Path("/home/jianzengliang/MyWork/TongYi-Lite/TongYi-Lite/third_party/strata")
CHAT_TOKENS = STRATA / "engine/metal/tools/chat_tokens.py"
TDIR = pathlib.Path("/home/jianzengliang/MyWork/strata_models/tokenizer")
PROMPTS = HERE / "smoke_prompts/prompts_smoke.txt"
WAVE_RUN = HERE / "wave_run.sh"
WAVE_VERDICT = HERE / "wave_verdict.py"
MIN_TOK = 8          # 长度下限（spec：长度≥8 tok）
MAXNEW = 16          # GEN 生成长度（>MIN_TOK 留余量；temp=0 seed=42 贪心）
SMOKE_EXIT_FAIL = 6


def tokenizer_ready():
    return CHAT_TOKENS.exists() and (TDIR / "vocab.json").exists() \
        and (TDIR / "merges.txt").exists() and (TDIR / "token_type.json").exists()


TOKENIZER_TODO = """FATAL: tokenizer 资产缺——文本→ids 唯一在案通路不可用，冒烟集不能假造输入。
接线点（按序补齐即可，勿绕）：
  1) chat_tokens.py：third_party/strata/engine/metal/tools/chat_tokens.py（缺则查 third_party 子模块检出）；
  2) tokenizer 三件 vocab.json/merges.txt/token_type.json：目录 /home/jianzengliang/MyWork/strata_models/tokenizer，
     缺件重建 = probes/tokenizer/convert_hf_to_strata.py（Tokenizer.from_hf :296 桥，pre=qwen4，
     HF 四件 tokenizer.json sha acfb8b5f… + tokenizer_config.json sha 316eca80… 已在案台账:112）；
  3) 生成 cmds 的参考实现 = probes/tokenizer/gen_g6_ids.py（本件调用面与之同构）。"""


def tokenize(prompt):
    r = subprocess.run([sys.executable, str(CHAT_TOKENS), str(STRATA / "engine"), str(TDIR), prompt],
                       capture_output=True, text=True, timeout=180, cwd=str(STRATA))
    ids = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
    if not ids or "," not in ids:
        raise RuntimeError("tokenize 失败：%r stdout=%s stderr=%s" % (prompt[:20], r.stdout[:120], r.stderr[:200]))
    return ids


def decode(ids_csv):
    r = subprocess.run([sys.executable, str(CHAT_TOKENS), str(STRATA / "engine"), str(TDIR), "--decode", ids_csv],
                       capture_output=True, text=True, timeout=180, cwd=str(STRATA))
    if r.returncode != 0:
        return None
    return r.stdout.rstrip("\n")


def load_prompts():
    out = []
    for line in PROMPTS.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        cat, text = line.split("|", 1)
        out.append((cat, text))
    if len(out) != 4:
        raise RuntimeError("冒烟集固定 4 条，实得 %d" % len(out))
    return out


def build_cmds(prompts, maxnew):
    lines = []
    for _, text in prompts:
        ids = tokenize(text)
        lines.append("GEN %d temperature=0 seed=42 %s" % (maxnew, ids))
    lines.append("QUIT")
    return "\n".join(lines) + "\n"


def prereg_for_smoke(wdir):
    """烟波也讲 R2：判据是固定的（本文件），建波时写入并自锁——固定判据先于跑存在。"""
    p = wdir / "preregistration.md"
    if p.exists():
        return
    p.write_text(
        "# smoke 波预注册判据（固定判据 · R2 自锁）\n\n"
        "- 波类：smoke（非简并/连贯性冒烟，非速度裁决波）\n"
        "- prompt 集：smoke_prompts/prompts_smoke.txt（4 条，文件 md5 见 meta 同目录）\n"
        "- 判据（每条 prompt）：长度≥%d tok；非单 token 循环/周期≤4 复读/简并环；解码文非全同字符\n"
        "- 判据（跨 prompt）：4 条输出 token 序列两两互异\n"
        "- 采样：GEN temperature=0 seed=42 max_new=%d（与 G6 贪心口径一致）\n"
        "- 声明：判据随代码入库固定，改动须改本脚本并换波名重开\n" % (MIN_TOK, MAXNEW),
        encoding="utf-8")
    subprocess.run([sys.executable, str(WAVE_VERDICT), "--seal", str(p)], check=True,
                   stdout=subprocess.DEVNULL)


def find_latest_run(wdir):
    cands = sorted([d for d in wdir.iterdir()
                    if d.is_dir() and ((d / RESULT_NAME).exists() or (d / RAW_NAME).exists())])
    if not cands:
        raise RuntimeError("%s 下无含 result.json/stdout.raw.lines 的 run 目录" % wdir)
    run = cands[-1]
    if not (run / RESULT_NAME).exists():
        parse_run_dir(run)  # 现场补解析（与裁决器同一实现）
    return run


def judge(requests, texts):
    """人眼面判据。返回 (rows[], all_pass)。"""
    rows, all_pass = [], True
    for req in requests:
        toks = req["tokens"]
        probs = degeneracy_problems(toks)
        uniq_tail = sorted(set(toks[-MIN_TOK:]))
        text = texts.get(req["idx"])
        chars_pass = None
        if text is not None:
            body = "".join(text.split())
            chars_pass = (len(body) < 6) or (len(set(body)) > 1)
            if not chars_pass:
                probs.append("ALL_SAME_CHAR（解码文全同字符）")
        # 长度闸（spec：≥8 tok；引擎 made 与 T 流双计）
        if len(toks) < MIN_TOK or req["made"] < MIN_TOK:
            probs.append("TOO_SHORT（T流 %d tok / made %d < %d）" % (len(toks), req["made"], MIN_TOK))
        row = {"idx": req["idx"], "made": req["made"], "n_tokens": len(toks),
               "uniq_tokens_in_last_%d" % MIN_TOK: len(uniq_tail),
               "decoded_text": text, "chars_nonuniform": chars_pass,
               "problems": probs, "token_head": toks[:12]}
        rows.append(row)
        if probs:
            all_pass = False
    # 跨 prompt 互异（全序列两两等值 ⇒ 挂）
    seqs = [tuple(r["tokens"]) for r in requests]
    dup = [(i, j) for i, sa in enumerate(seqs) for j, sb in enumerate(seqs) if i < j and sa == sb and sa]
    for (i, j) in dup:
        all_pass = False
        rows[i]["problems"].append("DUP_WITH_PROMPT_%d（与 request#%d 输出全同）" % (j, j))
    # 输出面全空也算挂
    if all(len(r["tokens"]) == 0 for r in requests):
        all_pass = False
    return rows, all_pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("binary", nargs="?", help="设备 binary 基名（live 模式必填）")
    ap.add_argument("--wave", help="波名（缺省 smoke-<binary>-<utc>）")
    ap.add_argument("--maxnew", type=int, default=MAXNEW)
    ap.add_argument("--nrun", default="1", help="透传 wave_run.sh WAVE_NRUN（默认 1）")
    ap.add_argument("--adb", default=None, help="透传 WAVE_ADB")
    ap.add_argument("--from-wave", help="离线：直接评已落盘波目录")
    ap.add_argument("--run", help="离线模式指定 run 目录名（缺省最新）")
    ap.add_argument("--dry-cmds", action="store_true", help="只生成 cmds 不跑（tokenize 自检）")
    a = ap.parse_args()

    prompts = load_prompts()
    evidence_root = pathlib.Path(__import__("os").environ.get(
        "WAVE_EVIDENCE_ROOT", str(HERE / "../../evidence/waves")))

    if a.from_wave:
        wdir = pathlib.Path(a.from_wave)
        run_dir = wdir / a.run if a.run else find_latest_run(wdir)
        res = json.loads((run_dir / RESULT_NAME).read_text(encoding="utf-8"))
        cmds_note = "offline"
    else:
        if not a.binary:
            ap.error("live 模式需要 <binary名>（或用 --from-wave 离线评）")
        if not tokenizer_ready():
            print(TOKENIZER_TODO)
            return SMOKE_EXIT_FAIL
        cmds = build_cmds(prompts, a.maxnew)
        wave = a.wave or "smoke-%s-%s" % (a.binary, time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()))
        wdir = evidence_root / wave
        wdir.mkdir(parents=True, exist_ok=True)
        (wdir / "cmds.smoke.lines").write_text(cmds, encoding="utf-8")
        (wdir / "prompts_smoke.snapshot.txt").write_text(PROMPTS.read_text(encoding="utf-8"), encoding="utf-8")
        if a.dry_cmds:
            print(cmds)
            print("DRY-CMDS OK → %s" % (wdir / "cmds.smoke.lines"))
            return 0
        prereg_for_smoke(wdir)
        env = dict(__import__("os").environ)
        env["WAVE_CMDS"] = str(wdir / "cmds.smoke.lines")
        env["WAVE_NRUN"] = str(a.nrun)
        if a.adb:
            env["WAVE_ADB"] = a.adb
        print("== smoke live：%s（%d prompt × GEN %d）==" % (wave, len(prompts), a.maxnew))
        r = subprocess.run(["bash", str(WAVE_RUN), a.binary, wave], env=env)
        if r.returncode != 0:
            print("FATAL: wave_run.sh 退出 %d（环境闸/核验/引擎面故障——判据未及评估，先修跑）" % r.returncode)
            return SMOKE_EXIT_FAIL
        run_dir = find_latest_run(wdir)
        res = json.loads((run_dir / RESULT_NAME).read_text(encoding="utf-8"))
        cmds_note = str(wdir / "cmds.smoke.lines")

    # 解码（best-effort：缺 tokenizer 只降级文面判定位，token 面照判，如实标注）
    texts, decode_note = {}, "ok"
    for req in res["requests"]:
        if req["tokens"]:
            if tokenizer_ready():
                t = decode(",".join(map(str, req["tokens"])))
                texts[req["idx"]] = t
            else:
                texts[req["idx"]] = None
                decode_note = "TOKENIZER_MISSING（解码位缺失＝人眼面降级；token 面判据照常）"
        else:
            texts[req["idx"]] = ""

    rows, ok = judge(res["requests"], texts)
    report = {"wave_dir": str(run_dir.parent), "run": run_dir.name, "cmds": cmds_note,
              "prompts": [{"idx": i, "cat": c, "text": t} for i, (c, t) in enumerate(prompts)],
              "decode": decode_note, "requests": rows,
              "verdict": "PASS" if ok else "FAIL", "exit_code": 0 if ok else SMOKE_EXIT_FAIL}
    (run_dir / "smoke_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                               encoding="utf-8")
    print("== smoke 判定（run=%s）==" % run_dir.name)
    for row in rows:
        cat = prompts[row["idx"]][0] if row["idx"] < len(prompts) else "?"
        flag = "PASS" if not row["problems"] else "FAIL"
        print("  [%s] #%d %s  n_tok=%s made=%s" % (flag, row["idx"], cat, row["n_tokens"], row["made"]))
        if row["decoded_text"]:
            print("      解码文：%s" % row["decoded_text"][:120].replace("\n", "⏎"))
        for p in row["problems"]:
            print("      ✗ %s" % p)
    print("smoke → %s（报告：%s）" % (report["verdict"], run_dir / "smoke_report.json"))
    return report["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
