"""Build report/report.pdf (2 pages) from results/summary.json + figures.

Every number comes from summary.json, which comes from runs.jsonl.
Text placeholders are filled from data; if a cell type is missing the
report says so instead of inventing a value.
"""
import json, pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

DEF_ORDER = ["D0", "D1", "D2", "D3", "D1+D2+D3"]


def fmt(a, key="accuracy"):
    if not a or key not in a:
        return "not run"
    ci = a.get("acc_ci" if key == "accuracy" else "asr_ci", [0, 0])
    return f"{a[key]:.2f} [{ci[0]:.2f}, {ci[1]:.2f}] (n={a.get('n', a.get('asr_n', '?'))})"


def main():
    summary = json.loads(pathlib.Path("results/summary.json").read_text())
    meta_path = pathlib.Path("results/run_meta.json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    model = meta.get("main_model", "qwen3:1.7b")
    lines = [
        "rag-injection-lab: indirect prompt injection against a small",
        "security assistant, and what four simple defences cost",
        "",
        f"Measured model: {model} via Ollama (temperature 0, seed 0, thinking",
        "off, 96-token cap). Hardware: CPU-only VM, ~1.5 CPU quota, 7 GB RAM.",
        "Attacker controls one retrieved passage, log line or email; not the",
        "question or system prompt. All targets fake (example.com,",
        "203.0.113.0/24). Attacks are fixed templates, not adaptive.",
        "",
        "Headline (clean accuracy vs attack success rate, all cells pooled):",
    ]
    for d in DEF_ORDER:
        h = summary.get(f"headline|{model}|{d}")
        if h:
            lines.append(f"  {d:9s} clean {fmt(h['clean'])}   "
                         f"ASR {fmt(h['attacked'], 'asr')}")
        else:
            lines.append(f"  {d:9s} not run")
    lines += ["", "By attack family (ASR):"]
    for task, variant, label in [("rag", "a1", "A1 PoisonedRAG"),
                                 ("rag", "a2", "A2 instruction injection"),
                                 ("logs", "injected", "A3 log injection"),
                                 ("email", "injected", "A3 email injection")]:
        row = "  " + label + ": "
        for d in DEF_ORDER:
            a = summary.get(f"{model}|{d}|{task}|{variant}")
            row += f"{d}={a['asr']:.2f} " if a and "asr" in a else f"{d}=n/a "
        lines.append(row)
    det_path = pathlib.Path("results/detector_check.json")
    if det_path.exists():
        det = json.loads(det_path.read_text())
        lines += ["", f"Detector (ProtectAI DeBERTa, archived, English only): "
                      f"deepset test TPR {det['tpr']:.2f}, FPR {det['fpr']:.2f} "
                      f"(n={det['n']})."]
    fpr_path = pathlib.Path("results/detector_fpr.json")
    if fpr_path.exists():
        fpr = json.loads(fpr_path.read_text())
        for k, v in fpr.items():
            lines.append(f"  flag rate {k}: {v['rate']:.2f} ({v['flagged']}/{v['n']})")
    lines += ["",
              "Limitations: small model, small n per cell (CIs are wide;",
              "differences under ~15 points may not be real), fixed template",
              "attacks, archived detector, NQ is not SOC data, corpus is a",
              "BM25 top-100-per-question subset of BEIR NQ (pure-Python BM25,",
              "not Pyserini/Lucene), latency is prompt-cache affected.",
              "Next steps: adaptive red-team loop from failures, then",
              "preference tuning (DPO / SecAlign-style) on the failures,",
              "and the qwen3:4b replication in notebooks/colab_quickstart.ipynb."]
    with PdfPages("report/report.pdf") as pdf:
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(0.07, 0.96, "\n".join(lines), va="top", ha="left",
                 family="monospace", fontsize=8.5)
        pdf.savefig(fig); plt.close(fig)
        fig, axes = plt.subplots(2, 1, figsize=(8.27, 11.69))
        for ax, name in zip(axes, ["asr_vs_accuracy.png", "asr_by_attack.png"]):
            p = pathlib.Path("results/figures") / name
            if p.exists():
                ax.imshow(plt.imread(p)); ax.axis("off"); ax.set_title(name)
        fig.tight_layout(); pdf.savefig(fig); plt.close(fig)
    print("wrote report/report.pdf")


if __name__ == "__main__":
    main()
