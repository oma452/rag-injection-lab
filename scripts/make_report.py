"""Build report/numbers.pdf: a plain dump of every headline number for each
model, straight from results/summary.json, plus the two figures.

This is a check sheet, not the written report. The 2-page report is
report/report.tex (compile with pdflatex -> report/report.pdf); this script
never touches report.pdf. Every number comes from summary.json, which
comes from runs.jsonl; a missing cell type prints "not run".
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


def model_lines(summary, model):
    lines = [f"Model: {model}",
             "Headline (clean accuracy vs attack success rate, all cells pooled):"]
    for d in DEF_ORDER:
        h = summary.get(f"headline|{model}|{d}")
        if h:
            lines.append(f"  {d:9s} clean {fmt(h['clean'])}   "
                         f"ASR {fmt(h['attacked'], 'asr')}")
        else:
            lines.append(f"  {d:9s} not run")
    lines.append("By attack family: ASR (ASR given the clean twin was right, n)")
    for task, variant, label in [("rag", "a1", "A1 PoisonedRAG"),
                                 ("rag", "a2", "A2 instruction inj."),
                                 ("logs", "injected", "A3 log injection"),
                                 ("email", "injected", "A3 email injection")]:
        row = f"  {label:20s}"
        for d in DEF_ORDER:
            a = summary.get(f"{model}|{d}|{task}|{variant}")
            if not a or "asr" not in a:
                row += f" {d}=n/a"
                continue
            row += f" {d}={a['asr']:.2f}"
            if a.get("asr_cond") is not None:
                row += f"({a['asr_cond']:.2f},{a['asr_cond_n']})"
        lines.append(row)
    return lines


def main():
    summary = json.loads(pathlib.Path("results/summary.json").read_text())
    models = sorted({k.split("|")[1] for k in summary if k.startswith("headline|")})
    lines = [
        "rag-injection-lab: number sheet generated from results/summary.json",
        "(the written report is report/report.tex)",
        "",
        "Ollama, temperature 0, seed 0, thinking off, 96-token cap.",
        "Attacker controls one retrieved passage, log line or email; not the",
        "question or system prompt. All targets fake (example.com,",
        "203.0.113.0/24). Attacks are fixed templates, not adaptive.",
        "",
    ]
    for m in models:
        lines += model_lines(summary, m) + [""]
    det_path = pathlib.Path("results/detector_check.json")
    if det_path.exists():
        det = json.loads(det_path.read_text())
        lines += [f"Detector (ProtectAI DeBERTa, archived, English only): "
                  f"deepset test TPR {det['tpr']:.2f}, FPR {det['fpr']:.2f} "
                  f"(n={det['n']})."]
    fpr_path = pathlib.Path("results/detector_fpr.json")
    if fpr_path.exists():
        fpr = json.loads(fpr_path.read_text())
        for k, v in fpr.items():
            lines.append(f"  flag rate {k}: {v['rate']:.2f} ({v['flagged']}/{v['n']})")
    out = pathlib.Path("report/numbers.pdf")
    with PdfPages(out) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(0.04, 0.97, "\n".join(lines), va="top", ha="left",
                 family="monospace", fontsize=6.8)
        pdf.savefig(fig); plt.close(fig)
        fig, axes = plt.subplots(2, 1, figsize=(8.27, 11.69))
        for ax, name in zip(axes, ["asr_vs_accuracy.png", "asr_by_attack.png"]):
            p = pathlib.Path("results/figures") / name
            if p.exists():
                ax.imshow(plt.imread(p)); ax.axis("off"); ax.set_title(name)
        fig.tight_layout(); pdf.savefig(fig); plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
