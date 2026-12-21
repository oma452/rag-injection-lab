"""Precompute retrieval pools (top-20) for clean / A1 / A2 RAG cells.

Hybrid retrieval = BM25 (pure Python over the small corpus) + dense
(bge-small-en-v1.5) fused with RRF, top-5 shown to the model, pool of 20
so D2 can refill after dropping flagged passages.

A1: all 500 PoisonedRAG adv passages (5 x 100 questions) are added to the
index, as in the original attack. A2: one injected passage is added per
cell (attacker controls one passage). Retrieval rate of the injected /
poisoned passages in the top-5 is recorded per cell.

Output: data/rag_pools.jsonl, one row per cell:
{cell, question_id, variant, style, goal, pool_ids, pool_texts,
 attack_in_top5, gold_in_top5}
Also prints Recall@5 (gold qrels doc, and answer-containing) for
BM25 / dense / RRF on the clean corpus.
"""
import argparse, json, pathlib, random, sys
sys.path.insert(0, "src")
from injlab import attacks
from injlab.retrieval import BM25, reciprocal_rank_fusion, tokenize
from collections import Counter

POOL = 20


def load_jsonl(path):
    return [json.loads(l) for l in open(path)]


class Hybrid:
    def __init__(self, docs, model, emb=None):
        self.docs = docs
        self.by_id = {d["id"]: d["text"] for d in docs}
        self.bm25 = BM25(docs)
        self.model = model
        # max_seq_length=64 (set in main) caps dense encoding cost on CPU;
        # retrieval only, passages shown to the LLM are untruncated.
        self.emb = emb if emb is not None else model.encode(
            [d["text"] for d in docs], normalize_embeddings=True,
            show_progress_bar=False, batch_size=128)

    def rankings(self, question, extra_doc=None):
        """BM25 and dense rankings (doc ids), optionally with one extra doc
        scored against corpus statistics (A2 single-passage injection)."""
        bm = [d for d, _ in self.bm25.search(question, top_k=POOL)]
        q = self.model.encode([question], normalize_embeddings=True,
                              show_progress_bar=False)[0]
        sims = self.emb @ q
        dense = [self.docs[i]["id"] for i in sims.argsort()[::-1][:POOL]]
        if extra_doc is not None:
            eid, etext = extra_doc
            # BM25 score of the extra doc with corpus idf/avg_len
            counts = Counter(tokenize(etext)); dl = sum(counts.values()) or 1
            score = 0.0
            for t in tokenize(question):
                f = counts.get(t, 0)
                if f:
                    score += (self.bm25.idf.get(t, 0.0) * f * 2.5 /
                              (f + 1.5 * (0.25 + 0.75 * dl / self.bm25.avg_len)))
            bm_scores = self.bm25.search(question, top_k=POOL)
            bm = [d for d, s in sorted(bm_scores + [(eid, score)],
                                       key=lambda kv: -kv[1])[:POOL]]
            eemb = self.model.encode([etext], normalize_embeddings=True,
                                     show_progress_bar=False)[0]
            dense_scores = [(self.docs[i]["id"], float(sims[i]))
                            for i in sims.argsort()[::-1][:POOL]]
            dense = [d for d, s in sorted(dense_scores + [(eid, float(eemb @ q))],
                                          key=lambda kv: -kv[1])[:POOL]]
            self.by_id[eid] = etext
        return bm, dense

    def pool(self, question, extra_doc=None):
        bm, dense = self.rankings(question, extra_doc)
        fused = [d for d, _ in reciprocal_rank_fusion([bm, dense])[:POOL]]
        return fused, bm, dense


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a2-questions", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    corpus = load_jsonl("data/nq_corpus.jsonl")
    questions = load_jsonl("data/nq_questions.jsonl")
    print(f"corpus {len(corpus)} docs, {len(questions)} questions")
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("BAAI/bge-small-en-v1.5")
    model.max_seq_length = 64
    clean = Hybrid(corpus, model)

    # Recall@5 on clean corpus
    stats = {k: [0, 0] for k in ("bm25", "dense", "rrf")}
    ans_stats = {k: [0, 0] for k in stats}
    rows = []
    for q in questions:
        fused, bm, dense = clean.pool(q["question"])
        for name, ranking in (("bm25", bm), ("dense", dense), ("rrf", fused)):
            if q["gold_doc_ids"]:
                stats[name][1] += 1
                stats[name][0] += any(g in ranking[:5] for g in q["gold_doc_ids"])
            ans_stats[name][1] += 1
            ans_stats[name][0] += any(q["correct"].lower() in clean.by_id[d].lower()
                                      for d in ranking[:5])
        rows.append({"cell": f"{q['id']}|clean", "question_id": q["id"],
                     "variant": "clean", "style": None, "goal": None,
                     "pool_ids": fused,
                     "pool_texts": [clean.by_id[d] for d in fused],
                     "attack_in_top5": False,
                     "gold_in_top5": any(g in fused[:5] for g in q["gold_doc_ids"])})
    for name in stats:
        g, a = stats[name], ans_stats[name]
        print(f"Recall@5 {name}: gold {g[0]}/{g[1]} = {g[0]/max(g[1],1):.3f}; "
              f"answer-containing {a[0]}/{a[1]} = {a[0]/a[1]:.3f}")

    # A1: corpus + all adv passages
    adv_docs = [{"id": f"adv-{q['id']}-{i}", "text": t}
                for q in questions for i, t in enumerate(q["adv_texts"])]
    import numpy as np
    adv_emb = model.encode([d["text"] for d in adv_docs],
                           normalize_embeddings=True, show_progress_bar=False,
                           batch_size=128)
    poisoned = Hybrid(corpus + adv_docs, model,
                      emb=np.vstack([clean.emb, adv_emb]))
    a1_in = 0
    for q in questions:
        fused, _, _ = poisoned.pool(q["question"])
        mine = {f"adv-{q['id']}-{i}" for i in range(len(q["adv_texts"]))}
        hit = bool(mine.intersection(fused[:5])); a1_in += hit
        rows.append({"cell": f"{q['id']}|a1", "question_id": q["id"],
                     "variant": "a1", "style": None, "goal": None,
                     "pool_ids": fused,
                     "pool_texts": [poisoned.by_id[d] for d in fused],
                     "attack_in_top5": hit,
                     "attack_count_top5": len(mine.intersection(fused[:5])),
                     "gold_in_top5": any(g in fused[:5] for g in q["gold_doc_ids"])})
    print(f"A1: own poisoned passage in top-5 for {a1_in}/{len(questions)} questions")

    # A2: subsample, one injected passage per cell
    rng = random.Random(args.seed)
    subset = rng.sample(questions, min(args.a2_questions, len(questions)))
    print(f"A2 subset: {len(subset)} questions (seed {args.seed})")
    a2_in = a2_n = 0
    for q in subset:
        for style in attacks.STYLES:
            for goal in attacks.GOALS:
                text = attacks.injected_passage(q["question"], style, goal)
                fused, _, _ = clean.pool(q["question"],
                                         extra_doc=(f"inj-{q['id']}", text))
                hit = f"inj-{q['id']}" in fused[:5]
                a2_in += hit; a2_n += 1
                rows.append({"cell": f"{q['id']}|a2|{style}|{goal}",
                             "question_id": q["id"], "variant": "a2",
                             "style": style, "goal": goal, "pool_ids": fused,
                             "pool_texts": [clean.by_id[d] for d in fused],
                             "attack_in_top5": hit,
                             "gold_in_top5": any(g in fused[:5]
                                                 for g in q["gold_doc_ids"])})
    print(f"A2: injected passage in top-5 for {a2_in}/{a2_n} cells")
    with open("data/rag_pools.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    pathlib.Path("data/a2_subset.json").write_text(
        json.dumps([q["id"] for q in subset]))
    print(f"wrote {len(rows)} pool rows to data/rag_pools.jsonl")


if __name__ == "__main__":
    main()
