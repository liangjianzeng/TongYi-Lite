"""Build data/tasks.jsonl: HumanEval (164), GSM8K (150 seeded), MMLU-Pro (10 per category = 140)."""
import gzip, json, random, sys, urllib.parse, urllib.request, pathlib

D = pathlib.Path(sys.argv[1])
tasks = []

for line in gzip.open(D / "HumanEval.jsonl.gz", "rt", encoding="utf-8"):
    p = json.loads(line)
    tasks.append({"id": p["task_id"], "suite": "humaneval",
                  "prompt": "Complete the following Python function. Reply with the complete function "
                            "(including the signature and any needed imports) in a single ```python code block.\n\n"
                            + p["prompt"],
                  "meta": {"prompt": p["prompt"], "test": p["test"], "entry_point": p["entry_point"]}})

gsm = [json.loads(l) for l in open(D / "gsm8k_test.jsonl", encoding="utf-8")]
for i in sorted(random.Random(0).sample(range(len(gsm)), 150)):
    q = gsm[i]
    tasks.append({"id": f"gsm8k/{i}", "suite": "gsm8k",
                  "prompt": q["question"] + "\n\nSolve the problem. End your reply with a final line of the form "
                                            "\"ANSWER: <number>\".",
                  "meta": {"answer": q["answer"].split("####")[-1].strip().replace(",", "")}})

CATS = ["biology", "business", "chemistry", "computer science", "economics", "engineering", "health",
        "history", "law", "math", "other", "philosophy", "physics", "psychology"]
L = "ABCDEFGHIJ"
# local network-face patch (2026-12-12 lead): huggingface.co datasets-server TCP-blocked on this host;
# read the same split from the mirror parquet (hf-mirror.com resolve), first 10 rows per category in file order.
import pyarrow.parquet as pq
_tab = pq.read_table(D / "mmlu_pro_test.parquet")
_cols = {name: _tab.column(name).to_pylist() for name in ("question_id", "question", "options", "answer", "category")}
_rows_by_cat = {}
for i in range(_tab.num_rows):
    c = _cols["category"][i]
    _rows_by_cat.setdefault(c, []).append({"row": {k: _cols[k][i] for k in _cols}})
for c in CATS:
    rows = _rows_by_cat.get(c, [])[:10]
    assert len(rows) == 10, (c, len(rows))
    for r in rows:
        r = r["row"]
        opts = "\n".join(f"{L[k]}. {o}" for k, o in enumerate(r["options"]))
        tasks.append({"id": f"mmlupro/{r['question_id']}", "suite": "mmlupro",
                      "prompt": f"{r['question']}\n\n{opts}\n\nChoose the correct option. End your reply with a final "
                                f"line of the form \"ANSWER: <letter>\".",
                      "meta": {"answer": r["answer"], "category": c}})

with open(D / "tasks.jsonl", "w", encoding="utf-8") as f:
    for t in tasks:
        f.write(json.dumps(t) + "\n")
from collections import Counter
print(Counter(t["suite"] for t in tasks))
