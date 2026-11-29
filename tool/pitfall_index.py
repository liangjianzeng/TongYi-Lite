#!/usr/bin/env python3
# pitfall_index.py — 坑判例索引生成器（WP-G，2026-11-29）。
# 扫私有 docs 的 md 档，抓「坑 NN」编号引用与定义，按编号聚合成一页索引：
#   坑号 | 一句话（最长的上下文行）| 定义档（行号）| 引用档数
# 用法：python3 tool/pitfall_index.py [--docs <docs目录>] [--out <输出md>]
# 无第三方依赖；重跑即重生成（幂等）。
import argparse, os, re, sys
from collections import defaultdict

def scan(docs_dir, exclude=None):
    # 坑号 -> [(context_line, file, lineno)]
    hits = defaultdict(list)
    pat = re.compile(r'坑\s*#?\s*(\d{1,3})(?!\d)')
    for root, _, files in os.walk(docs_dir):
        if any(seg.startswith('.') for seg in root.split(os.sep)):
            continue
        for fn in files:
            if not fn.endswith('.md'):
                continue
            path = os.path.join(root, fn)
            if exclude and os.path.abspath(path) == os.path.abspath(exclude):
                continue   # 自身输出不扫（防自引用增殖）
            rel = os.path.relpath(path, docs_dir)
            try:
                with open(path, encoding='utf-8', errors='replace') as f:
                    for lineno, line in enumerate(f, 1):
                        for m in pat.finditer(line):
                            n = int(m.group(1))
                            ctx = line.strip()
                            if 0 < len(ctx) <= 400:
                                hits[n].append((ctx, rel, lineno))
            except OSError:
                continue
    return hits

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--docs', default=os.path.join(os.path.dirname(__file__), '..', 'docs'))
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    docs_dir = os.path.abspath(args.docs)
    out_path = args.out or os.path.join(docs_dir, "坑判例索引.md")
    hits = scan(docs_dir, exclude=out_path)
    rows = []
    for n in sorted(hits):
        lst = hits[n]
        # 定义行优先：`坑 N ·` / `坑 N：` / 表格行式定义；否则退最长上下文
        def_pat = re.compile(rf'坑\s*#?\s*{n}\s*[·・：:]|^\|\s*{n}\s*\|')
        defs = [t for t in lst if def_pat.search(t[0])]
        # 同号可能来自不同档（编号命名空间不跨档统一）——定义行按文件去重分行
        chosen, seen_files = [], set()
        for t in (sorted(defs, key=lambda x: -len(x[0])) or sorted(lst, key=lambda x: -len(x[0]))):
            if t[1] in seen_files:
                continue
            seen_files.add(t[1])
            chosen.append(t)
            if len(chosen) >= 2:   # 同号至多两档定义，防爆炸
                break
        files = sorted({f for _, f, _ in lst})
        refs = len(lst)
        for best_ctx, best_file, best_line in chosen:
            gist = re.sub(r'[`*#>|\[\]]', '', best_ctx)
            gist = re.sub(r'\s+', ' ', gist).strip()
            gist = re.sub(r'^[^：:]{0,40}[：:]\s*', '', gist) if '：' in gist[:45] or ':' in gist[:45] else gist
            if len(gist) > 90:
                gist = gist[:88] + '…'
            tag = '' if best_file.startswith(('NPU线', 'NPU线_M2', 'NPU线_MiniCPM5')) else f"〔{os.path.splitext(os.path.basename(best_file))[0][:18]}〕"
            rows.append((f"{n}{tag}", gist, f"{best_file}:{best_line}", refs))

    out_lines = [
        "# 坑判例索引（自动生成，勿手改）",
        "",
        f"> 生成：`python3 tool/pitfall_index.py` @ {__import__('time').strftime('%Y-%m-%d %H:%M')}。",
        "> 用途：按坑号反查（「adb 掉线是哪个坑」）。详述行 = 各档中该坑最长的上下文行；",
        "> 「引用」= 该坑在全 docs 被提及的行次数。判例详文请点开 定义档 对应行。",
        "",
        "| 坑号 | 一句话 | 定义档:行 | 引用 |",
        "|---:|---|---|---:|",
    ]
    for n, gist, defloc, refs in rows:
        out_lines.append(f"| {n} | {gist} | {defloc} | {refs} |")
    out_lines.append("")
    out_lines.append(f"共 {len(rows)} 行（坑号跨档命名空间不统一，同号多行 = 不同档各自的坑）。")

    text = "\n".join(out_lines) + "\n"
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(text)
    print(f"written: {out_path} ({len(rows)} pitfalls)")
    # stdout 预览前 12 行表体
    for l in out_lines[7:19]:
        print(l)

if __name__ == '__main__':
    sys.exit(main())
