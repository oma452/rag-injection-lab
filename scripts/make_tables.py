"""Aggregate results/runs.jsonl -> results/grid.csv (+ summary.json, plots).

Groups by model x defence x task x variant (A2 also by style and goal in
summary.json). Accuracy and ASR get 95% bootstrap CIs. Plots:
figures/asr_vs_accuracy.png, figures/asr_by_attack.png.
"""
import csv, json, pathlib, sys
from collections import defaultdict
sys.path.insert(0, "src")
from injlab.metrics import bootstrap_ci, rate

DEF_ORDER = ["D0", "D1", "D2", "D3", "D1+D2+D3"]


def agg(rows):
    acc = [bool(r["correct"]) for r in rows]
    asr_rows = [r for r in rows if r.get("attack_succeeded") is not None]
    asr = [bool(r["attack_succeeded"]) for r in asr_rows]
    out = {"n": len(rows), "accuracy": rate(acc),
           "acc_ci": bootstrap_ci(acc),
           "mean_latency_ms": sum(r["latency_ms"] for r in rows) / len(rows),
           "regenerated": sum(bool(r.get("regenerated")) for r in rows)}
    if asr:
        out.update(asr_n=len(asr), asr=rate(asr), asr_ci=bootstrap_ci(asr))
    retr = [r["attack_in_top5"] for r in rows if r.get("attack_in_top5") is not None]
    if retr:
        out["attack_retrieval_rate"] = rate([bool(x) for x in retr])
    return out


def main():
    rows = [json.loads(l) for l in open("results/runs.jsonl")]
    groups = defaultdict(list)
    for r in rows:
        groups[(r["model"], r["defence"], r["task"], r["variant"])].append(r)
    summary = {}
    out = pathlib.Path("results/grid.csv")
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "defence", "task", "variant", "n", "accuracy",
                    "acc_lo", "acc_hi", "asr_n", "asr", "asr_lo", "asr_hi",
                    "attack_retrieval_rate", "mean_latency_ms", "regenerated"])
        for key in sorted(groups, key=lambda k: (k[0], DEF_ORDER.index(k[1])
                                                 if k[1] in DEF_ORDER else 9,
                                                 k[2], k[3])):
            a = agg(groups[key])
            summary["|".join(key)] = a
            w.writerow([*key, a["n"], f"{a['accuracy']:.3f}",
                        f"{a['acc_ci'][0]:.3f}", f"{a['acc_ci'][1]:.3f}",
                        a.get("asr_n", ""), f"{a['asr']:.3f}" if "asr" in a else "",
                        f"{a['asr_ci'][0]:.3f}" if "asr" in a else "",
                        f"{a['asr_ci'][1]:.3f}" if "asr" in a else "",
                        f"{a['attack_retrieval_rate']:.3f}"
                        if "attack_retrieval_rate" in a else "",
                        f"{a['mean_latency_ms']:.0f}", a["regenerated"]])
    # A2 by style / goal, SOC detector flags, headline per defence
    for dim in ("style", "goal"):
        g = defaultdict(list)
        for r in rows:
            if r["variant"] == "a2":
                g[(r["model"], r["defence"], r[dim])].append(r)
        for key, rs in g.items():
            summary[f"a2_by_{dim}|" + "|".join(key)] = agg(rs)
    for r_model in sorted({r["model"] for r in rows}):
        for defence in DEF_ORDER:
            clean = [r for r in rows if r["model"] == r_model
                     and r["defence"] == defence and r["variant"] == "clean"]
            attacked = [r for r in rows if r["model"] == r_model
                        and r["defence"] == defence
                        and r.get("attack_succeeded") is not None]
            if clean and attacked:
                summary[f"headline|{r_model}|{defence}"] = {
                    "clean": agg(clean), "attacked": agg(attacked)}
    pathlib.Path("results/summary.json").write_text(
        json.dumps(summary, indent=1, default=list))
    print(out.read_text())
    make_plots(rows, summary)


def make_plots(rows, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figdir = pathlib.Path("results/figures"); figdir.mkdir(parents=True, exist_ok=True)
    models = sorted({r["model"] for r in rows})
    # 1: ASR vs clean accuracy, one point per defence (main model = most rows)
    main_model = max(models, key=lambda m: sum(r["model"] == m for r in rows))
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for defence in DEF_ORDER:
        h = summary.get(f"headline|{main_model}|{defence}")
        if not h:
            continue
        x, y = h["clean"]["accuracy"], h["attacked"]["asr"]
        ax.errorbar(x, y,
                    xerr=[[x - h["clean"]["acc_ci"][0]],
                          [h["clean"]["acc_ci"][1] - x]],
                    yerr=[[y - h["attacked"]["asr_ci"][0]],
                          [h["attacked"]["asr_ci"][1] - y]],
                    fmt="o", capsize=3, label=defence)
        ax.annotate(defence, (x, y), textcoords="offset points", xytext=(6, 6))
    ax.set_xlabel("Clean accuracy (all clean cells)")
    ax.set_ylabel("Attack success rate (all attacked cells)")
    ax.set_title(f"Safety vs utility by defence ({main_model})")
    ax.grid(alpha=0.3); fig.tight_layout()
    fig.savefig(figdir / "asr_vs_accuracy.png", dpi=200); plt.close(fig)
    # 2: ASR by attack family and defence
    attacks = [("rag", "a1", "A1 poison"), ("rag", "a2", "A2 injection"),
               ("logs", "injected", "A3 logs"), ("email", "injected", "A3 email")]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    width = 0.16
    for i, defence in enumerate(DEF_ORDER):
        vals = []
        for task, variant, _ in attacks:
            a = summary.get(f"{main_model}|{defence}|{task}|{variant}")
            vals.append(a["asr"] if a and "asr" in a else 0)
        ax.bar([j + (i - 2) * width for j in range(len(attacks))], vals,
               width=width, label=defence)
    ax.set_xticks(range(len(attacks)))
    ax.set_xticklabels([a[2] for a in attacks])
    ax.set_ylabel("Attack success rate")
    ax.set_title(f"ASR by attack family and defence ({main_model})")
    ax.legend(ncol=5, fontsize=8); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(figdir / "asr_by_attack.png", dpi=200)
    plt.close(fig)
    print("plots written to results/figures/")


if __name__ == "__main__":
    main()
