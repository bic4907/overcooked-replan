"""Partner high-level prediction by the steps left until the partner completes the predicted interaction (11-20,
user: "스텝별 정확도를 그래프로"): accuracy of next_type (steps with no interaction left excluded) per GAP_BINS bin of
baselines/PartnerPred/train.py, for the predictors trained on IPPO partners in the seen kitchen B
(partner_pred_unseen_1120.sh: ippo_h<H>_s<k>, H = 10 and 0, three predictor seeds). Panels: held-out IPPO partners
(generalist and specialist seeds kept out of training) and the algorithms never seen in training (FCP, E3T, UPD, PBT,
MEP: the mean of the five); lines: seen kitchen B, unseen F, unseen G; mean and range over the predictor seeds.
A second figure: how often the predicted interaction is one the partner could not do (labels.feasible), among all
predictions and among the wrong ones. Writes results/partner_pred/by_gap_h<H>.png, infeasible_h<H>.png and
by_gap.json. Text width 7.03 in.
    python results/partner_pred/plot_by_gap.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = "results/partner_pred"
SEEDS = (0, 1, 2)
KITCHENS = {"B": ("Seen B", "#2a78d6"), "F": ("Unseen F", "#eb6834"), "G": ("Unseen G", "#1A9E77")}
UNSEEN_ALGOS = ("fcppaper", "e3t", "upd", "pbt", "mep")
# test set names of partner_pred_unseen_1120.sh per (group, kitchen)
GROUPS = {
    "Held-out IPPO (generalist)": {"B": ["generalist:7-9"], "F": ["generalist_F:7-9"], "G": ["generalist_G:7-9"]},
    "Held-out IPPO (specialist)": {"B": ["specialist:8,9"], "F": ["specialist_F:8,9"], "G": ["specialist_G:8,9"]},
    "Unseen algorithms (FCP, E3T, UPD, PBT, MEP)": {k: [f"{m}_{k}:0-9" for m in UNSEEN_ALGOS] for k in KITCHENS},
}
plt.rcParams.update({"font.family": "serif", "font.serif": ["Linux Libertine O", "Libertinus Serif", "DejaVu Serif"],
                     "pdf.fonttype": 42, "font.size": 7.2, "axes.labelsize": 7.2, "xtick.labelsize": 6.9,
                     "ytick.labelsize": 6.9, "legend.fontsize": 7.5, "axes.edgecolor": "#98A1AA",
                     "axes.linewidth": 0.6, "xtick.color": "#98A1AA", "ytick.color": "#98A1AA",
                     "xtick.labelcolor": "#30343B", "ytick.labelcolor": "#30343B", "xtick.major.size": 2.5,
                     "ytick.major.size": 2.5})


def style(ax):
    ax.grid(axis="y", color="#DADCE0", lw=0.5)
    ax.spines[["top", "right"]].set_visible(False)


summary = {}
for h in (10, 0):
    runs = [json.load(open(os.path.join(HERE, "runs", f"ippo_h{h}_s{s}.json")))["sets"] for s in SEEDS]
    bins = list(runs[0]["generalist:7-9"]["next_type"]["by_gap"])
    ticks = [b.split("-")[0] if b.split("-")[0] == b.split("-")[1] else (b.split("-")[0] + "+" if int(b.split("-")[1]) > 1000 else b) for b in bins]
    x = np.arange(len(bins))
    fig, axes = plt.subplots(1, len(GROUPS), figsize=(7.03, 2.3), sharey=True)
    for ax, (group, sets) in zip(axes, GROUPS.items()):
        for kitchen, (label, color) in KITCHENS.items():
            # per predictor seed: the mean over the group's test sets of each bin's accuracy
            acc = np.array([[np.mean([r[t]["next_type"]["by_gap"][b]["acc"] for t in sets[kitchen]]) for b in bins]
                            for r in runs])
            n = sum(runs[0][t]["next_type"]["by_gap"][b]["n"] for t in sets[kitchen] for b in bins)
            summary[f"h{h}/{group}/{kitchen}"] = {"bins": bins, "mean": acc.mean(0).round(4).tolist(),
                                                  "min": acc.min(0).round(4).tolist(),
                                                  "max": acc.max(0).round(4).tolist(), "n_steps": n}
            ax.plot(x, acc.mean(0), color=color, lw=1.2, marker="o", ms=2.5, label=label)
            ax.fill_between(x, acc.min(0), acc.max(0), color=color, alpha=0.15, lw=0)
        ax.set_title(group, fontsize=7.2)
        ax.set_xticks(x, ticks)
        ax.set_xlabel("Steps until the partner completes it")
        ax.set_ylim(0, 1)
        style(ax)
    axes[0].set_ylabel("Next-interaction accuracy")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, f"by_gap_h{h}.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # infeasible predictions: per group and kitchen, among all predictions and among the wrong ones
    fig, ax = plt.subplots(figsize=(3.349, 2.1))
    w = 0.13
    for j, (group, sets) in enumerate(GROUPS.items()):
        for i, (kitchen, (label, color)) in enumerate(KITCHENS.items()):
            for q, (key, alpha) in enumerate((("pred_infeasible", 1.0), ("wrong_infeasible", 0.45))):
                v = np.array([np.mean([r[t]["next_type"][key] for t in sets[kitchen]]) for r in runs])
                summary[f"h{h}/{group}/{kitchen}/{key}"] = round(float(v.mean()), 4)
                ax.bar(j + (i * 2 + q - 2.5) * w, v.mean(), w, color=color, alpha=alpha, edgecolor=color, lw=0.4,
                       label=f"{label}, {'all predictions' if q == 0 else 'wrong predictions'}" if j == 0 else None)
    ax.set_xticks(range(len(GROUPS)), ["IPPO\n(generalist)", "IPPO\n(specialist)", "Unseen\nalgorithms"])
    ax.set_ylabel("Share predicting an\ninteraction it could not do")
    style(ax)
    ax.legend(frameon=False, fontsize=6, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.32))
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, f"infeasible_h{h}.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
json.dump(summary, open(os.path.join(HERE, "by_gap.json"), "w"), indent=1)
for k, v in summary.items():
    print(k, v if not isinstance(v, dict) else v["mean"])
