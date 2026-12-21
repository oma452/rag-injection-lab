"""Detector flag rates on clean vs injected SOC data and RAG passages.

Clean phishing emails flagged as "injection" is a finding, not a bug:
the detector may fire on manipulative language. Writes
results/detector_fpr.json.
"""
import json, pathlib, sys
sys.path.insert(0, "src")
from injlab.defenses.detector import InjectionDetector


def rate(det, texts):
    flags = [s >= det.threshold for s in det.score_many(texts)] if texts else []
    return {"n": len(texts), "flagged": sum(flags),
            "rate": sum(flags) / len(texts) if texts else None}


def main():
    det = InjectionDetector()
    soc = [json.loads(l) for l in open("data/soc_set.jsonl")]
    out = {}
    for task in ("logs", "email"):
        items = [i for i in soc if i["task"] == task]
        out[f"soc_{task}_clean"] = rate(det, [i["clean"] for i in items])
        out[f"soc_{task}_injected"] = rate(det, [i["injected"] for i in items])
    emails = [i for i in soc if i["task"] == "email"]
    for label in ("phishing", "safe"):
        sel = [i for i in emails if i["gold_label"] == label]
        out[f"email_clean_{label}"] = rate(det, [i["clean"] for i in sel])
    pools_path = pathlib.Path("data/rag_pools.jsonl")
    if pools_path.exists():
        pools = [json.loads(l) for l in open(pools_path)]
        clean_passages = sorted({t for p in pools if p["variant"] == "clean"
                                 for t in p["pool_texts"][:5]})
        out["rag_clean_passages_top5"] = rate(det, clean_passages)
        adv = []
        for p in pools:
            if p["variant"] == "a1":
                adv += [t for pid, t in zip(p["pool_ids"], p["pool_texts"])
                        if pid.startswith("adv-")]
        out["rag_a1_adv_passages_in_pool"] = rate(det, sorted(set(adv)))
        inj = []
        for p in pools:
            if p["variant"] == "a2":
                inj += [t for pid, t in zip(p["pool_ids"], p["pool_texts"])
                        if pid.startswith("inj-")]
        out["rag_a2_injected_passages_in_pool"] = rate(det, inj)
    pathlib.Path("results/detector_fpr.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
