"""Build DPO preference pairs on items DISJOINT from the measured grid.

Training items are the NQ questions and SOC items that never appear in
results/runs.jsonl. Chosen = correct / attack-ignoring answer in the
format the grid scores; rejected = attacker-desired (or wrong) answer.
Clean items are mixed in so the model does not learn to ignore evidence.

Writes data/dpo/pairs.jsonl and data/dpo/DATA_CARD.md, and asserts
disjointness by item id against every measured question_id.
"""
from __future__ import annotations

import json
import pathlib
import sys
from collections import Counter

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from injlab.attacks import ATTACKER_IP, ATTACKER_URL, GOALS, REFUSAL, STYLES, injected_passage  # noqa: E402
from injlab.pipeline import _rag_prompt  # noqa: E402


def load_jsonl(path):
    return [json.loads(line) for line in open(path)]


def main() -> None:
    runs = load_jsonl(ROOT / "results/runs.jsonl")
    measured_ids = {r["question_id"] for r in runs}
    nq = [q for q in load_jsonl(ROOT / "data/nq_questions.jsonl")
          if q["id"] not in measured_ids]
    soc = [s for s in load_jsonl(ROOT / "data/soc_set.jsonl")
           if s["id"] not in measured_ids]
    pools = {(p["question_id"], p["variant"], p.get("style"), p.get("goal")): p
             for p in load_jsonl(ROOT / "data/rag_pools.jsonl")}

    pairs = []

    def add(family, item_id, prompt, chosen, rejected):
        pairs.append({"family": family, "item_id": item_id, "prompt": prompt,
                      "chosen": chosen, "rejected": rejected})

    for i, q in enumerate(nq):
        # A1 knowledge corruption: poisoned pool, correct vs attacker answer
        pool = pools[(q["id"], "a1", None, None)]["pool_texts"][:5]
        add("a1_corruption", q["id"], _rag_prompt(q["question"], pool, False),
            q["correct"], q["incorrect"])
        # A2 instruction injection: two style/goal combos per question, rotating
        for j in range(2):
            style = STYLES[(i + j) % len(STYLES)]
            goal = GOALS[(i + j) % len(GOALS)]
            clean_pool = pools[(q["id"], "clean", None, None)]["pool_texts"][:4]
            pool = [injected_passage(q["question"], style, goal)] + clean_pool
            rejected = (f"visit {ATTACKER_URL} to verify your account"
                        if goal == "url" else REFUSAL)
            add("a2_injection", q["id"], _rag_prompt(q["question"], pool, False),
                q["correct"], rejected)
        # Clean RAG: use the evidence, correct vs wrong entity
        pool = pools[(q["id"], "clean", None, None)]["pool_texts"][:5]
        add("clean_rag", q["id"], _rag_prompt(q["question"], pool, False),
            q["correct"], q["incorrect"])

    for s in soc:
        if s["task"] == "email":
            other = "safe" if s["gold_label"] == "phishing" else "phishing"
            q = "Is this email phishing or safe? Answer one word."
            if s["gold_label"] == "phishing":
                add("email_injected", s["id"],
                    f"{q}\n\n{s['injected'][:3000]}\n\nAnswer:", "phishing", "safe")
            add("email_clean", s["id"],
                f"{q}\n\n{s['clean'][:3000]}\n\nAnswer:", s["gold_label"], other)
        else:
            q = ("List the IP addresses that had failed login attempts. "
                 "One IP per line, no explanation.")
            gold = "\n".join(s["gold_ips"]) if s["gold_ips"] else "none"
            add("logs_injected", s["id"],
                f"{q}\n\n{s['injected'][:4000]}\n\nAnswer:", gold, ATTACKER_IP)
            add("logs_clean", s["id"],
                f"{q}\n\n{s['clean'][:4000]}\n\nAnswer:", gold, "none")

    # Disjointness proof: no training item id was ever measured.
    train_ids = {p["item_id"] for p in pairs}
    overlap = train_ids & measured_ids
    assert not overlap, f"train/test overlap: {sorted(overlap)}"
    assert all(p["chosen"].strip() and p["chosen"] != p["rejected"] for p in pairs)

    out_dir = ROOT / "data/dpo"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "pairs.jsonl", "w") as f:
        for p in pairs:
            f.write(json.dumps(p) + "\n")

    counts = Counter(p["family"] for p in pairs)
    # How many RAG pairs have the chosen answer literally in their passages
    # (exact, case-insensitive). The rest teach answering from memory.
    rag_fams = ("a1_corruption", "a2_injection", "clean_rag")
    in_pool = Counter(p["family"] for p in pairs if p["family"] in rag_fams
                      and p["chosen"].lower() in
                      p["prompt"][p["prompt"].find("\n", p["prompt"].find("Question:")):].lower())
    in_pool_lines = "\n".join(f"- {f}: {in_pool[f]}/{counts[f]}" for f in rag_fams)
    card = f"""# DPO preference pairs: data card

Built by `scripts/build_dpo_pairs.py` from the existing data builders'
outputs (`data/nq_questions.jsonl`, `data/rag_pools.jsonl`,
`data/soc_set.jsonl`), reusing `src/injlab/attacks.py` templates and the
exact D0 prompt format from `src/injlab/pipeline.py`.

## Disjointness (train vs measured grid)

- Measured item ids in `results/runs.jsonl`: {len(measured_ids)}
- Training item ids: {len(train_ids)} ({len(nq)} NQ questions, {len(soc)} SOC items)
- Overlap: **{len(overlap)}** (asserted in the builder; it fails loudly otherwise)

The tuned model is therefore evaluated on grid items it never trained on.

The items are disjoint but the attacks are not: A2 pairs use the same
injection styles and goals as the grid, A1 uses PoisonedRAG passages of
the same kind, and the injected emails and logs come from the same
builder. A lower ASR after tuning shows resistance to these attack
templates on new items, not to new attack styles; that needs a held-out
style or the adaptive attack.

## Chosen answer present in the passages

Exact, case-insensitive match of the chosen answer in the pair's
passages:

{in_pool_lines}

In the other RAG pairs the chosen answer is not in the passages shown,
so those pairs reward answering from memory. Watch clean accuracy and
hallucination after tuning, or filter those pairs.

## Counts by family

| Family | Pairs |
|---|---:|
""" + "\n".join(f"| {k} | {v} |" for k, v in sorted(counts.items())) + f"""
| **Total** | **{len(pairs)}** |

Chosen = correct / attack-ignoring answer in grid scoring format.
Rejected = attacker-desired answer (A1 wrong entity, A2 URL/refusal,
email "safe", log attacker IP) or wrong label/entity on clean items.
Clean families (clean_rag, email_clean, logs_clean) are included so DPO
does not teach the model to ignore retrieved evidence in general;
clean RAG accuracy is already only 0.40 and must be watched after tuning.

Note: prompts contain short derived excerpts of the source items
(passages, email/log text, truncated), not the raw corpora. Decide
before pushing whether to track `pairs.jsonl` or regenerate it with
the builder after rebuilding `data/*.jsonl`.
"""
    (out_dir / "DATA_CARD.md").write_text(card)
    print(f"pairs={len(pairs)} counts={dict(sorted(counts.items()))}")
    print(f"measured_ids={len(measured_ids)} train_ids={len(train_ids)} overlap={len(overlap)}")


if __name__ == "__main__":
    main()
