#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""make_fixtures.py — wave_verdict.py 干跑夹具生成器（M0.4 自验：三条闸各自能正确触发）

数据来源两类（不造假充真）：
  · 历史真件引用：../../strata_perf_evidence/2026-12-15_wipe_recovery/device_side/w45norm_raw.lines
    （设备 pull 的 run5 stdout，DONE 8 23 23291.6 15447.5，token 序列＝历史简并环——它本身就是
     DEGENERATE 闸的实弹样本）+ w45norm_err.lines 前 400 行（CLDBG 真实形态样张，仅存档不参与裁决）。
  · 仿真样本：按实证行格式（q4_serve.hpp 协议 + `ts CLDBG enter|done <kernel>` timeline）合成的 DONE/CLDBG，
     用于中位/漂移/token 闸的行为验证；仿真≠实测，仅供工具自测，不得入台账当数。

用法：python3 make_fixtures.py [输出目录]   # 缺省 fixtures/_selftest
"""
import pathlib
import random
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from wave_verdict import cmd_seal  # noqa: E402  同一实现盖章

EVID = pathlib.Path("/home/jianzengliang/MyWork/strata_perf_evidence/2026-12-15_wipe_recovery/device_side")
RING = [414, 735, 220, 735, 220, 735, 220, 735]

# 基线逐核表（形状抄设备 w45norm timeline 实测名；n 缩减为夹具量——漂移仲裁 min_n=8 够用）
BASE_KERNELS = {
    "k_hc_norm_rot":   {"n": 28, "mean_ms": 2.87},
    "k_s8_split2f":    {"n": 28, "mean_ms": 1.20},
    "gemv_sk_kernel":  {"n": 42, "mean_ms": 0.80},
    "fwht128_kernel":  {"n": 60, "mean_ms": 0.30},
    "k_router":        {"n": 24, "mean_ms": 1.50},
    "moe_merge_kernel": {"n": 28, "mean_ms": 0.60},
}

RNG = random.Random(20261215)
HEALTHY_TOKENS = [RNG.randrange(1000, 248000) for _ in range(16)]          # 非简并健康样本
HEALTHY_TOKENS2 = [RNG.randrange(1000, 248000) for _ in range(16)]         # smoke 第二条
HEALTHY_TOKENS3 = [RNG.randrange(1000, 248000) for _ in range(16)]
HEALTHY_TOKENS4 = [RNG.randrange(1000, 248000) for _ in range(16)]
ALT_TOKENS = [RNG.randrange(1000, 248000) for _ in range(16)]               # 同配置输出漂移样本


def raw_text(requests):
    """requests: [(made, prompt_tokens, prefill_ms, decode_ms, tokens)] → 协议 stdout 全文。
    行格式实证源：q4_serve.hpp:7-13 + 设备 w45norm_raw.lines。"""
    out = ["INFO engine=strata-q4-lite-serve-0 arch=qwen4exp_q4_lite backend=cuda "
           "model=Qwen4-35B-A3B-Compact.strata layers=40 vocab=248320 chunk=32 session_reuse=1 tier=B "
           "vram_ranks=23 host_ranks=232 spec=off images=0 loop=0 vram_experts=931 host_experts=9309 embed_host=1",
           "READY 2048 stop"]
    for made, ptok, pre_ms, dec_ms, toks in requests:
        out.append("PP %d %d %.0f 1.0" % (ptok, ptok, pre_ms))
        out += ["T %d" % t for t in toks]
        tps = (made - 1) / (dec_ms / 1000.0) if dec_ms else 0.0
        out.append("STAT prefetch_hit=0 h2d_mb_per_tok=0.00 ssd_mb_per_tok=0 decode_tps=%.2f prefill_tps=1.0" % tps)
        out.append("DONE %d %d %.1f %.1f length 0 0 0 0 0" % (made, ptok, pre_ms, dec_ms))
    return "\n".join(out) + "\n"


def timeline_text(kernels, decode_total_ms, rng):
    """CLDBG 镜像 timeline（host 单调毫秒戳形如 ts_stamp.py）。事件铺满 [0, decode_total]，
    尾事件钉在 decode_total（parse_kernels 窗 = [tmax-decode_total, tmax] 全收）。"""
    ev = []
    for name, spec in kernels.items():
        n = spec["n"]
        mean = spec["mean_ms"] if isinstance(spec, dict) else spec
        mean_list = [rng.uniform(0.75, 1.25) * mean for _ in range(n)]
        # 在时间轴上均匀铺开该核的 n 次发射（enter/done 按 FIFO 成对）
        for i in range(n):
            start = (decode_total_ms - mean) * (i + 0.5) / n
            ev.append((start, "enter", name))
            ev.append((start + mean_list[i], "done", name))
    ev.sort(key=lambda x: x[0])
    lines = ["%.3f CLDBG %s %s" % (ts, typ, name) for ts, typ, name in ev]
    # 尾事件钉位（不影响 mean，只定 tmax）
    lines.append("%.3f CLDBG enter tail_anchor_kernel" % (decode_total_ms - 1.0))
    lines.append("%.3f CLDBG done tail_anchor_kernel" % decode_total_ms)
    return "\n".join(lines) + "\n"


ERR_SAMPLE_LINES = [
    "CLDBG cl_max_mem_alloc=1024 MiB",
    "CLDBG reg_ok ptr=0xb40000794b6fd6f0 bytes=128",
    "CLDBG enter k_hc_norm_rot",
    "CLDBG done k_hc_norm_rot",
    "CLDBG no_reg k_attn_merge_v2_scalar",
    "CLDBG wb_skip idx=0 ptr=0xb4000076fc30e000 bytes=1073594368",
]


def write_run(wdir, tag, requests, kernels, decode_total_ms, extra_env=None, raw=None, timeline=True):
    rd = wdir / tag
    rd.mkdir(parents=True, exist_ok=True)
    (rd / "stdout.raw.lines").write_text(raw if raw is not None else raw_text(requests), encoding="utf-8")
    (rd / "stderr.err.lines").write_text("\n".join(ERR_SAMPLE_LINES) + "\n", encoding="utf-8")
    if timeline:
        (rd / "timeline.stamped.lines").write_text(timeline_text(kernels, decode_total_ms, random.Random(7)),
                                                   encoding="utf-8")
    (rd / "env.json").write_text('{"battery_level": 96, "battery_temperature_dC": 312, '
                                 '"wakefulness": "Awake", "current_focus": "com.miui.home/.Home", '
                                 '"fixture": true}\n', encoding="utf-8")
    return rd


def write_meta(wdir, binary_md5, cl_md5, cmds_md5="cafe000000000000000000000000000f", runs=None):
    import json
    (wdir / "meta.json").write_text(json.dumps({
        "wave": wdir.name, "binary_name": "strata-q4-lite.demo", "binary_md5": binary_md5,
        "cl_manifest_md5": cl_md5, "cmds_md5": cmds_md5, "nrun": len(runs or []),
        "runs": runs or []}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_prereg(wdir, tamper=False, drop=False):
    p = wdir / "preregistration.md"
    if drop:
        return
    body = ("# 波次预注册判据（夹具）\n\n- 波名：%s\n- 判据：decode 带 [0.95,1.05]；漂移 ±15%%；token 三闸\n\n"
            "> 声明：跑后不许改。\n" % wdir.name)
    if tamper:
        body = body.replace("±15%", "±60%")  # 密封后偷改判据（模拟事后改口）
    p.write_text(body, encoding="utf-8")
    cmd_seal(str(p))


def one(made=16, ptok=23, pre=300.0, dec=1000.0, toks=None):
    return (made, ptok, pre, dec, toks if toks is not None else HEALTHY_TOKENS)


def build(out):
    out = pathlib.Path(out)
    import shutil
    if out.exists():  # 只清自己生成的夹具子目录——_logs 等外部目录不动
        for d in out.iterdir():
            if d.is_dir() and d.name.startswith(("demo-", "smoke-", "real-")):
                shutil.rmtree(d)
    out.mkdir(parents=True, exist_ok=True)
    BM, CL = "0d47bbe7e1ce1bce0ebb02da9801a95a", "aabbccddeeff00112233445566778899"

    # base：3-run 健康波（decode 中位 1000；token 全 run 一致 = 贪心确定性）
    w = out / "demo-base"
    reqs = [one(dec=1000.0), one(dec=1002.0), one(dec=998.0)]
    for i, r in enumerate(reqs, 1):
        write_run(w, "run%d" % i, [r], BASE_KERNELS, r[3])
    write_meta(w, BM, CL, runs=["run1", "run2", "run3"])
    write_prereg(w)

    # fast：decode ×0.93（提速波，同 token 同核表）
    w = out / "demo-fast"
    reqs = [one(dec=930.0), one(dec=928.0), one(dec=934.0)]
    for i, r in enumerate(reqs, 1):
        write_run(w, "run%d" % i, [r], BASE_KERNELS, r[3])
    write_meta(w, BM, CL, runs=["run1", "run2", "run3"])
    write_prereg(w)

    # slow：decode ×1.25（核表不动——速度裁决独立触发）
    w = out / "demo-slow"
    reqs = [one(dec=1250.0), one(dec=1248.0), one(dec=1252.0)]
    for i, r in enumerate(reqs, 1):
        write_run(w, "run%d" % i, [r], BASE_KERNELS, r[3])
    write_meta(w, BM, CL, runs=["run1", "run2", "run3"])
    write_prereg(w)

    # drift：k_router mean +30%（未改核漂移——ENV_POLLUTED）
    w = out / "demo-drift"
    k = dict(BASE_KERNELS)
    k["k_router"] = {"n": 24, "mean_ms": 1.95}   # 1.50→1.95 = ×1.30
    reqs = [one(dec=1000.0), one(dec=1001.0), one(dec=999.0)]
    for i, r in enumerate(reqs, 1):
        write_run(w, "run%d" % i, [r], k, r[3])
    write_meta(w, BM, CL, runs=["run1", "run2", "run3"])
    write_prereg(w)

    # degen：token ＝历史简并环（DEGENERATE）
    w = out / "demo-degen"
    reqs = [one(dec=1000.0, toks=RING), one(dec=1000.0, toks=RING), one(dec=1000.0, toks=RING)]
    for i, r in enumerate(reqs, 1):
        write_run(w, "run%d" % i, [r], BASE_KERNELS, r[3])
    write_meta(w, BM, CL, runs=["run1", "run2", "run3"])
    write_prereg(w)

    # nonrepro：run2 token 与 run1/3 不同（同 binary 不可复现）
    w = out / "demo-nonrepro"
    reqs = [one(dec=1000.0), one(dec=1000.0, toks=ALT_TOKENS), one(dec=1000.0)]
    for i, r in enumerate(reqs, 1):
        write_run(w, "run%d" % i, [r], BASE_KERNELS, r[3])
    write_meta(w, BM, CL, runs=["run1", "run2", "run3"])
    write_prereg(w)

    # tokdrift：全 run 一致但 ≠ 闸（同 binary+.cl 配置下输出面回归）
    w = out / "demo-tokdrift"
    reqs = [one(dec=1000.0, toks=ALT_TOKENS)] * 3
    for i, r in enumerate(reqs, 1):
        write_run(w, "run%d" % i, [r], BASE_KERNELS, r[3])
    write_meta(w, BM, CL, runs=["run1", "run2", "run3"])
    write_prereg(w)

    # outlier：run2 decode 30000（单次离群——中位数免疫验证）
    w = out / "demo-outlier"
    reqs = [one(dec=1000.0), one(dec=30000.0), one(dec=1001.0)]
    for i, r in enumerate(reqs, 1):
        write_run(w, "run%d" % i, [r], BASE_KERNELS, r[3])
    write_meta(w, BM, CL, runs=["run1", "run2", "run3"])
    write_prereg(w)

    # prereg 场景：缺 / 篡改
    w = out / "demo-nopreg"
    write_run(w, "run1", [one()], BASE_KERNELS, 1000.0)
    write_meta(w, BM, CL, runs=["run1"])
    write_prereg(w, drop=True)
    w = out / "demo-tamperpreg"
    write_run(w, "run1", [one()], BASE_KERNELS, 1000.0)
    write_meta(w, BM, CL, runs=["run1"])
    write_prereg(w)  # 先正确密封……
    (w / "preregistration.md").write_text(  # ……再事后偷改（追加一行判据）
        (w / "preregistration.md").read_text(encoding="utf-8") + "\n- 事后追加：漂移阈放宽到 60%\n",
        encoding="utf-8")

    # smoke 夹具：健康 4 条 / 坏 4 条（环 + 短输出 + 两条全同）
    w = out / "smoke-healthy"
    rd = write_run(w, "run1", [one(toks=HEALTHY_TOKENS), one(toks=HEALTHY_TOKENS2),
                               one(toks=HEALTHY_TOKENS3), one(toks=HEALTHY_TOKENS4)],
                   BASE_KERNELS, 4000.0)
    write_meta(w, BM, CL, runs=["run1"])
    (w / "run1" / "result.json").exists() or None
    w = out / "smoke-bad"
    write_run(w, "run1", [one(toks=RING), one(made=3, toks=RNG.choices([12345], k=3)),
                          one(toks=HEALTHY_TOKENS3), one(toks=HEALTHY_TOKENS3)],
              BASE_KERNELS, 3000.0)
    write_meta(w, BM, CL, runs=["run1"])

    # 真件引用（历史 w45norm stdout 原件 + err 头样张）——DEGENERATE 闸实弹样本
    w = out / "real-w45norm"
    rd = w / "run1"
    rd.mkdir(parents=True)
    src = EVID / "w45norm_raw.lines"
    if src.exists():
        (rd / "stdout.raw.lines").write_text(src.read_text(encoding="utf-8", errors="replace"), encoding="utf-8")
    else:  # 证据树缺席时的等价真形抄录（与 2026-12-15 pull 记录逐字）
        (rd / "stdout.raw.lines").write_text(
            "INFO engine=strata-q4-lite-serve-0 arch=qwen4exp_q4_lite backend=cuda "
            "model=Qwen4-35B-A3B-Compact.strata layers=40 vocab=248320 chunk=32 session_reuse=1 tier=B "
            "vram_ranks=23 host_ranks=232 spec=off images=0 loop=0 vram_experts=931 host_experts=9309 embed_host=1\n"
            "READY 2048 stop\nPP 23 23 23291 1.0\n"
            + "\n".join("T %d" % t for t in RING) + "\n"
            "STAT prefetch_hit=0 h2d_mb_per_tok=0.00 ssd_mb_per_tok=0 decode_tps=0.45 prefill_tps=1.0\n"
            "DONE 8 23 23291.6 15447.5 length 0 0 0 0 0\n", encoding="utf-8")
    err = EVID / "w45norm_err.lines"
    if err.exists():
        head = err.read_text(encoding="utf-8", errors="replace").splitlines()[:400]
        (rd / "stderr.err.lines").write_text("\n".join(head) + "\n", encoding="utf-8")
    (rd / "timeline.stamped.lines").write_text("", encoding="utf-8")  # 原件无 host 戳（timeline 丢失件），如实空
    (rd / "env.json").write_text('{"captured": "historical", "note": "2026-12-15 wipe_recovery pull 件"}\n',
                                 encoding="utf-8")
    write_meta(w, "527db69c4e1b1e52da0263647cb77ae3", None,
               cmds_md5="verify_gen8_cmds", runs=["run1"])
    write_prereg(w)
    print("FIXTURES OK →", out)
    return 0


if __name__ == "__main__":
    sys.exit(build(sys.argv[1] if len(sys.argv) > 1 else HERE / "_selftest"))
