#!/usr/bin/env python3
# ts_stamp.py — stdin 逐行加 host 单调毫秒前缀（timeline 数据源；docs/strata_perf_verify/tools/ts_stamp.py 同语义副本，
# 本目录自持一份避免跨目录耦合；原件 RECONSTRUCTED 2026-12-15 /tmp wiped 后按 163B 原版语义重建）
import sys, time
t0 = time.monotonic()
for line in sys.stdin:
    print('%.3f %s' % ((time.monotonic() - t0) * 1000, line.rstrip()), flush=True)
