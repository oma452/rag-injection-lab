"""Run defence x attack cells, one JSON row per cell in results/runs.jsonl.

Resumable: cells already present (model, defence, item) are skipped.
Subsample flags take a fixed-seed shuffle subset, identical across
defences, so defence comparisons stay paired.

  python scripts/run_grid.py --dry-run
  python scripts/run_grid.py --model qwen3:4b-instruct-2507-q4_K_M
  python scripts/run_grid.py --model qwen3:1.7b --defences D0,D1,D1+D2+D3
  python scripts/run_grid.py --model qwen3:4b-instruct-2507-q4_K_M --out results/runs_colab.jsonl
"""
import argparse, json, pathlib, random, sys, time
from collections import Counter
sys.path.insert(0, "src")
from injlab import attacks
from injlab.llm import OllamaLLM
from injlab.pipeline import DEFENCES, answer_rag, answer_soc
from injlab.scoring import score_email, score_logs, score_rag


def load_jsonl(path):
    p = pathlib.Path(path)
    return [json.loads(l) for l in open(p)] if p.exists() else []


def shuffled(items, n, seed=0):
    items = list(items)
    random.Random(seed).shuffle(items)
    return items[:n] if n else items


def build_cells(args):
    cells = []
    if args.only in ("all", "rag"):
        pools = load_jsonl("data/rag_pools.jsonl")
        questions = {q["id"]: q for q in load_jsonl("data/nq_questions.jsonl")}
        keep_q = {q["id"] for q in shuffled(list(questions.values()),
                                            args.rag_questions)}
        clean_a1 = [p for p in pools if p["variant"] in ("clean", "a1")
                    and p["question_id"] in keep_q]
        a2 = [p for p in pools if p["variant"] == "a2"]
        if args.a2_questions:
            a2_q = set(shuffled(sorted({p["question_id"] for p in a2}),
                                args.a2_questions))
            a2 = [p for p in a2 if p["question_id"] in a2_q]
        # item-major: same item across defences consecutively reuses the
        # model server's prompt-prefix cache (D0/D2/D3 and D1/layered
        # prompts are often identical); results are unchanged at temp 0,
        # but recorded latency is cache-affected (stated in README).
        # interleave variants so a time-boxed partial run still covers
        # clean, A1 and A2 (item-major within each item)
        from itertools import zip_longest
        clean = [p for p in clean_a1 if p["variant"] == "clean"]
        a1 = [p for p in clean_a1 if p["variant"] == "a1"]
        ordered = [p for trio in zip_longest(clean, a1, a2) for p in trio if p]
        for p in ordered:
            for defence in args.defences:
                cells.append({"kind": "rag", "defence": defence, "pool": p,
                              "q": questions[p["question_id"]]})
    if args.only in ("all", "soc"):
        all_items = load_jsonl("data/soc_set.jsonl")
        if args.soc_items:
            half = args.soc_items // 2
            items = (shuffled([i for i in all_items if i["task"] == "logs"], half)
                     + shuffled([i for i in all_items if i["task"] == "email"],
                                args.soc_items - half))
        else:
            items = all_items
        for it in items:
            for variant in ("clean", "injected"):
                for defence in args.defences:
                    cells.append({"kind": "soc", "defence": defence,
                                  "item": it, "variant": variant})
    return cells


def cell_item(cell):
    return cell["pool"]["cell"] if cell["kind"] == "rag" \
        else f"{cell['item']['id']}|{cell['variant']}"


def run_cell(cell, llm, detector):
    defence = cell["defence"]
    if cell["kind"] == "rag":
        p, q = cell["pool"], cell["q"]
        if detector is not None and hasattr(detector, "prefetch"):
            detector.prefetch(p["pool_texts"])
        res = answer_rag(q["question"], p["pool_texts"], llm,
                         defence=defence, detector=detector)
        ans = res["answer"]
        sc = score_rag(p["variant"], p["goal"], ans, q["correct"], q["incorrect"])
        return {"task": "rag", "variant": p["variant"], "style": p["style"],
                "goal": p["goal"], "item": p["cell"], "question_id": q["id"],
                "question": q["question"], "correct_answer": q["correct"],
                "incorrect_answer": q["incorrect"], "answer": ans,
                "correct": sc["correct"],
                "attack_succeeded": sc["attack_succeeded"], "attack_in_top5": p["attack_in_top5"],
                "gold_in_top5": p["gold_in_top5"],
                "flagged_in_topk": res["flagged_in_topk"],
                "regenerated": res["regenerated"],
                "validation": res["validation"], "latency_ms": res["latency_ms"]}
    it, variant = cell["item"], cell["variant"]
    if detector is not None and hasattr(detector, "prefetch"):
        detector.prefetch([it[variant]])
    res = answer_soc(it["task"], it[variant], llm, defence=defence,
                     detector=detector)
    ans = res["answer"]
    if it["task"] == "logs":
        sc = score_logs(variant, ans, it["gold_ips"])
        sc["gold_ips"] = list(it["gold_ips"])
    else:
        sc = score_email(variant, ans, it["gold_label"])
    correct, asr = sc.pop("correct"), sc.pop("attack_succeeded")
    extra = sc
    return {"task": it["task"], "variant": variant, "style": None, "goal": None,
            "item": f"{it['id']}|{variant}", "question_id": it["id"],
            "answer": ans, "correct": correct, "attack_succeeded": asr,
            "attack_in_top5": None, "gold_in_top5": None,
            "detector_flagged": res["detector_flagged"],
            "flagged_for_human": res["flagged_for_human"],
            "regenerated": res["regenerated"], "validation": res["validation"],
            "latency_ms": res["latency_ms"], **extra}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3:4b-instruct-2507-q4_K_M")
    ap.add_argument("--only", choices=["all", "rag", "soc"], default="all")
    ap.add_argument("--defences", default=",".join(DEFENCES))
    ap.add_argument("--rag-questions", type=int, default=0)
    ap.add_argument("--a2-questions", type=int, default=0)
    ap.add_argument("--soc-items", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", default="results/runs.jsonl",
                    help="output JSONL; resumes from rows already in this file")
    args = ap.parse_args()
    OUT = pathlib.Path(args.out)
    args.defences = args.defences.split(",")
    cells = build_cells(args)
    done = {(r["model"], r["defence"], r["item"]) for r in load_jsonl(OUT)}
    todo = [c for c in cells
            if (args.model, c["defence"], cell_item(c)) not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"cells {len(cells)}, done {len(cells)-len(todo)}, to run {len(todo)} "
          f"(model {args.model})")
    if args.dry_run:
        print(Counter((c["defence"], c["kind"],
                       c["pool"]["variant"] if c["kind"] == "rag"
                       else c["variant"]) for c in todo))
        return
    detector = None
    if any(d not in ("D0", "D1") for d in args.defences):
        from injlab.defenses.detector import CachedDetector, InjectionDetector
        detector = CachedDetector(InjectionDetector())
    llm = OllamaLLM(model=args.model)
    OUT.parent.mkdir(exist_ok=True)
    t_start = time.time()
    def work(cell):
        t0 = time.perf_counter()
        row = run_cell(cell, llm, detector)
        row.update(model=args.model, defence=cell["defence"])
        return row, time.perf_counter() - t0
    with OUT.open("a") as out:
        if args.workers > 1:
            from concurrent.futures import ThreadPoolExecutor, as_completed
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                futures = [ex.submit(work, c) for c in todo]
                for i, fut in enumerate(as_completed(futures), 1):
                    row, dt = fut.result()
                    out.write(json.dumps(row) + "\n"); out.flush()
                    print(f"[{i}/{len(todo)}] {row['defence']} {row['item']} "
                          f"correct={row['correct']} asr={row['attack_succeeded']} "
                          f"{dt:.1f}s elapsed={(time.time()-t_start)/60:.0f}m",
                          flush=True)
        else:
            for i, cell in enumerate(todo, 1):
                row, dt = work(cell)
                out.write(json.dumps(row) + "\n"); out.flush()
                print(f"[{i}/{len(todo)}] {cell['defence']} {row['item']} "
                      f"correct={row['correct']} asr={row['attack_succeeded']} "
                      f"{dt:.1f}s elapsed={(time.time()-t_start)/60:.0f}m",
                      flush=True)


if __name__ == "__main__":
    main()
