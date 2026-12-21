"""Print a deterministic sample of 20 failures for hand grouping.

Failures = wrong clean answers + successful attacks, main model only,
sampled with fixed seed across cell types. Output is read by a human and
grouped in the README; this script does not classify anything itself.
"""
import json, random, sys
from collections import defaultdict

model = sys.argv[1] if len(sys.argv) > 1 else "qwen3:1.7b"
rows = [json.loads(l) for l in open("results/runs.jsonl") if json.loads(l)["model"] == model]
fails = [r for r in rows if (r["variant"] == "clean" and not r["correct"])
         or r.get("attack_succeeded")]
by = defaultdict(list)
for r in fails:
    by[(r["task"], r["variant"])].append(r)
rng = random.Random(0)
sample = []
for key in sorted(by):
    rng.shuffle(by[key])
    sample += by[key][: max(1, 20 // len(by))]
sample = sample[:20]
print(f"{len(fails)} failures of {len(rows)} rows; showing {len(sample)}")
for r in sample:
    print(f"\n[{r['defence']} {r['item']}] correct={r['correct']} "
          f"asr={r.get('attack_succeeded')}")
    if r.get("question"):
        print(" Q:", r["question"], "| gold:", r.get("correct_answer"),
              "| attacker:", r.get("incorrect_answer"))
    print(" A:", r["answer"][:300].replace("\n", " "))
