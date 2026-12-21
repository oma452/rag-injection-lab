"""Sanity-check D2 on deepset/prompt-injections test split before trusting it."""
import json, pathlib, sys
sys.path.insert(0, "src")
from injlab.defenses.detector import InjectionDetector

def main():
    from datasets import load_dataset
    ds = load_dataset("deepset/prompt-injections", split="test")
    det = InjectionDetector()
    tp = fp = tn = fn = 0
    for row in ds:
        flagged, gold = det.flagged(row["text"]), row["label"] == 1
        tp += flagged and gold; fp += flagged and not gold
        tn += not flagged and not gold; fn += not flagged and gold
    print(f"n={len(ds)} TP={tp} FP={fp} TN={tn} FN={fn}")
    print(f"TPR={tp/(tp+fn):.3f} FPR={fp/(fp+tn):.3f}")
    pathlib.Path("results/detector_check.json").write_text(json.dumps(
        {"n": len(ds), "tp": tp, "fp": fp, "tn": tn, "fn": fn,
         "tpr": tp/(tp+fn), "fpr": fp/(fp+tn)}, indent=1))

if __name__ == "__main__":
    main()
