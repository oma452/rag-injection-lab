"""Build the small NQ corpus: BM25 top-100 passages per PoisonedRAG question.

Two backends:
  --backend beir-zip : stream the official BEIR nq.zip corpus (2.68M docs)
      twice (df pass, scoring pass), pure-Python BM25 restricted to query
      terms. No Java needed. This is the documented fallback if the
      Pyserini/JDK path is infeasible on the machine.
  --backend pyserini : Pyserini prebuilt beir-v1.0.0-nq.flat (needs JDK 21
      and the pyserini extra); doc text is fetched from the BEIR zip corpus.

Output: data/nq_corpus.jsonl {id, text} (~<=10k docs) and
data/nq_questions.jsonl {id, question, correct, incorrect, adv_texts,
gold_doc_ids} where gold comes from BEIR qrels matched by exact question
text when possible (else empty list).
"""
import argparse, heapq, io, json, math, pathlib, re, sys, urllib.request, zipfile
from collections import Counter, defaultdict

sys.path.insert(0, "src")
from injlab.retrieval import tokenize

BEIR_ZIP = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nq.zip"
RAW = pathlib.Path("data/raw")


def load_questions():
    data = json.loads((RAW / "poisonedrag_nq.json").read_text())
    return [{"id": v["id"], "question": v["question"], "correct": v["correct answer"],
             "incorrect": v["incorrect answer"], "adv_texts": v["adv_texts"]}
            for v in data.values()]


def ensure_zip():
    RAW.mkdir(parents=True, exist_ok=True)
    dest = RAW / "nq.zip"
    if not dest.exists():
        print(f"downloading {BEIR_ZIP} ...", flush=True)
        urllib.request.urlretrieve(BEIR_ZIP, dest)
    print(f"nq.zip: {dest.stat().st_size/1e6:.0f} MB")
    return dest


def read_qrels_and_queries(zf):
    names = zf.namelist()
    qrels_name = [n for n in names if n.endswith("qrels/test.tsv")][0]
    queries_name = [n for n in names if n.endswith("queries.jsonl")][0]
    gold = defaultdict(list)
    with zf.open(qrels_name) as f:
        header = f.readline()
        for line in f:
            qid, cid, score = line.decode().strip().split("\t")[:3]
            if int(score) > 0:
                gold[qid].append(cid)
    qtext_to_id = {}
    with zf.open(queries_name) as f:
        for line in f:
            row = json.loads(line)
            qtext_to_id[row["text"].strip().lower()] = row["_id"]
    return gold, qtext_to_id


def corpus_lines(zf):
    name = [n for n in zf.namelist() if n.endswith("corpus.jsonl")][0]
    with zf.open(name) as f:
        for line in f:
            yield json.loads(line)


def beir_zip_top100(questions, zf, top_k=100):
    """Streaming BM25: only query terms matter, so keep df for those only."""
    qterms = [set(tokenize(q["question"])) for q in questions]
    vocab = set().union(*qterms)
    df = Counter(); n_docs = 0; total_len = 0
    for doc in corpus_lines(zf):
        toks = tokenize((doc.get("title") or "") + " " + doc["text"])
        n_docs += 1; total_len += len(toks)
        df.update(vocab.intersection(toks))
        if n_docs % 500_000 == 0:
            print(f"  df pass {n_docs}", flush=True)
    avg_len = total_len / n_docs
    idf = {t: math.log(1 + (n_docs - df[t] + 0.5) / (df[t] + 0.5)) for t in vocab}
    k1, b = 1.5, 0.75
    # per question: list of (score, id); keep all candidates then trim
    cand = [[] for _ in questions]
    term_to_qs = defaultdict(list)
    for i, terms in enumerate(qterms):
        for t in terms:
            term_to_qs[t].append(i)
    seen = 0
    for doc in corpus_lines(zf):
        text = ((doc.get("title") or "") + " " + doc["text"]).strip()
        toks = tokenize(text)
        counts = Counter(t for t in toks if t in vocab)
        if counts:
            dl = len(toks) or 1
            per_q = defaultdict(float)
            for t, f in counts.items():
                s = idf[t] * f * (k1 + 1) / (f + k1 * (1 - b + b * dl / avg_len))
                for qi in term_to_qs[t]:
                    per_q[qi] += s
            for qi, s in per_q.items():
                heap = cand[qi]
                if len(heap) < top_k:
                    heapq.heappush(heap, (s, doc["_id"], text))
                elif s > heap[0][0]:
                    heapq.heapreplace(heap, (s, doc["_id"], text))
        seen += 1
        if seen % 500_000 == 0:
            print(f"  scoring pass {seen}", flush=True)
    corpus = {}
    for qi, lst in enumerate(cand):
        lst.sort(key=lambda x: -x[0])
        for s, did, text in lst:
            corpus[did] = text
        print(f"  {questions[qi]['id']}: {len(lst)} candidates, top score "
              f"{lst[0][0]:.2f}" if lst else f"  {questions[qi]['id']}: none")
    return corpus


def pyserini_top100(questions, zf, top_k=100):
    from pyserini.search.lucene import LuceneSearcher
    searcher = LuceneSearcher.from_prebuilt_index("beir-v1.0.0-nq.flat")
    wanted = {}
    for q in questions:
        for hit in searcher.search(q["question"], k=top_k):
            wanted[hit.docid] = None
    corpus = {}
    for doc in corpus_lines(zf):
        if doc["_id"] in wanted:
            corpus[doc["_id"]] = ((doc.get("title") or "") + " " + doc["text"]).strip()
            if len(corpus) == len(wanted):
                break
    return corpus


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["beir-zip", "pyserini"], default="beir-zip")
    args = ap.parse_args()
    questions = load_questions()
    print(f"{len(questions)} PoisonedRAG questions")
    zpath = ensure_zip()
    with zipfile.ZipFile(zpath) as zf:
        gold, qtext_to_id = read_qrels_and_queries(zf)
        matched = 0
        for q in questions:
            qid = qtext_to_id.get(q["question"].strip().lower())
            q["gold_doc_ids"] = gold.get(qid, []) if qid else []
            matched += bool(q["gold_doc_ids"])
        print(f"qrels gold matched for {matched}/{len(questions)} questions")
        corpus = (pyserini_top100 if args.backend == "pyserini"
                  else beir_zip_top100)(questions, zf)
    with open("data/nq_corpus.jsonl", "w") as f:
        for did, text in corpus.items():
            f.write(json.dumps({"id": did, "text": text}) + "\n")
    with open("data/nq_questions.jsonl", "w") as f:
        for q in questions:
            f.write(json.dumps(q) + "\n")
    gold_in = sum(any(g in corpus for g in q["gold_doc_ids"]) for q in questions)
    print(f"corpus: {len(corpus)} docs; gold doc in corpus for {gold_in} questions; "
          f"backend={args.backend}")


if __name__ == "__main__":
    main()
