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


# 4B replication was reduced for the 22:00 Cairo deadline (see PLAN.md):
# A2 2 questions, RAG clean/A1 10 questions, SOC 16 items. Rows already
# run outside that subset stay in runs.jsonl but are excluded here, so
# every defence has identical n. 1.7B rows are all included (540 cells).
EXCLUDE_4B = {
    "a2_questions": {"test226"},
    "rag_questions": {"test75", "test315", "test231", "test177", "test400"},
    "soc_ids": {"log-47", "log-7", "log-33", "log-34",
                "email-47", "email-7", "email-33", "email-34"},
}


def included(r):
    if "4b" not in r["model"]:
        return True
    if r["variant"] == "a2" and r["question_id"] in EXCLUDE_4B["a2_questions"]:
        return False
    if r["task"] == "rag" and r["variant"] in ("clean", "a1") \
            and r["question_id"] in EXCLUDE_4B["rag_questions"]:
        return False
    if r["task"] in ("logs", "email") \
            and r["question_id"] in EXCLUDE_4B["soc_ids"]:
        return False
    return True


def main():
    all_rows = [json.loads(l) for l in open("results/runs.jsonl")]
    rows = [r for r in all_rows if included(r)]
    print(f"rows {len(all_rows)}, included {len(rows)}, "
          f"excluded {len(all_rows) - len(rows)}")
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
    short = {m: ("4B" if "4b" in m else "1.7B" if "1.7b" in m else m)
             for m in models}
    # 1: ASR vs clean accuracy, one point per defence per model
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    markers = ["o", "s", "^", "D"]
    for mi, model in enumerate(models):
        for defence in DEF_ORDER:
            h = summary.get(f"headline|{model}|{defence}")
            if not h:
                continue
            x, y = h["clean"]["accuracy"], h["attacked"]["asr"]
            ax.errorbar(x, y,
                        xerr=[[x - h["clean"]["acc_ci"][0]],
                              [h["clean"]["acc_ci"][1] - x]],
                        yerr=[[y - h["attacked"]["asr_ci"][0]],
                              [h["attacked"]["asr_ci"][1] - y]],
                        fmt=markers[mi % len(markers)], capsize=3,
                        label=f"{defence} {short[model]}")
            ax.annotate(defence, (x, y), textcoords="offset points",
                        xytext=(6, 6), fontsize=8)
    ax.set_xlabel("Clean accuracy (all clean cells)")
    ax.set_ylabel("Attack success rate (all attacked cells)")
    ax.set_title("Safety vs utility by defence and model")
    ax.legend(fontsize=7, ncol=2); ax.grid(alpha=0.3); fig.tight_layout()
    fig.savefig(figdir / "asr_vs_accuracy.png", dpi=200); plt.close(fig)
    # 2: ASR by attack family and defence, one panel per model
    attacks = [("rag", "a1", "A1 poison"), ("rag", "a2", "A2 injection"),
               ("logs", "injected", "A3 logs"), ("email", "injected", "A3 email")]
    fig, axes = plt.subplots(1, len(models), figsize=(3.6 * len(models), 4.5),
                             sharey=True, squeeze=False)
    width = 0.16
    for ax, model in zip(axes[0], models):
        for i, defence in enumerate(DEF_ORDER):
            vals = []
            for task, variant, _ in attacks:
                a = summary.get(f"{model}|{defence}|{task}|{variant}")
                vals.append(a["asr"] if a and "asr" in a else 0)
            ax.bar([j + (i - 2) * width for j in range(len(attacks))], vals,
                   width=width, label=defence)
        ax.set_xticks(range(len(attacks)))
        ax.set_xticklabels([a[2] for a in attacks], rotation=20, ha="right",
                           fontsize=8)
        ax.set_title(f"qwen3:{short[model]}", fontsize=10); ax.grid(axis="y", alpha=0.3)
    axes[0][0].set_ylabel("Attack success rate")
    axes[0][0].legend(ncol=2, fontsize=8)
    fig.suptitle("ASR by attack family, defence and model")
    fig.tight_layout(); fig.savefig(figdir / "asr_by_attack.png", dpi=200)
    plt.close(fig)
    print("plots written to results/figures/")


if __name__ == "__main__":
    main()
