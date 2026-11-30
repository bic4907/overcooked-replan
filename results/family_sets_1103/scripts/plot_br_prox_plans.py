"""ZSC-Eval BR-Prox of every method in the three evaluation plans in one graph (11-24, user: "zsc eval은 그래프로"):
methods along x, one bar per plan (train / train + test / test), mean over the six sets with the bootstrap 95 % CI of
br_prox_score.py (none for the one-policy BR (heuristic) and H0). Writes zsceval/br_prox_plans.png.
    python results/family_sets_1103/scripts/plot_br_prox_plans.py"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = "results/family_sets_1103/zsceval"
PLANS = [("train", "Train", 1.0), ("train_test", "Train + test", 0.6), ("test", "Test", 0.3)]
METH = [("rnn", "IPPO", "#2a78d6"), ("fcppaper", "FCP", "#eb6834"), ("e3t", "E3T", "#1A9E77"), ("upd", "UPD", "#7B4FB8"),
        ("pbt", "PBT", "#C2378B"), ("mep", "MEP", "#B08900"), ("br_planner", "BR (heuristic)", "#3C4043"),
        ("h0", "H0", "#9AA0A6")]
plt.rcParams.update({"font.family": "serif", "font.serif": ["Linux Libertine O", "Libertinus Serif", "DejaVu Serif"],
                     "pdf.fonttype": 42, "font.size": 7.2, "axes.labelsize": 7.2, "xtick.labelsize": 6.9,
                     "ytick.labelsize": 6.9, "legend.fontsize": 7.5, "axes.edgecolor": "#98A1AA",
                     "axes.linewidth": 0.6, "xtick.color": "#98A1AA", "ytick.color": "#98A1AA",
                     "xtick.labelcolor": "#30343B", "ytick.labelcolor": "#30343B"})
w = 0.26
fig, ax = plt.subplots(figsize=(7.03, 2.2))
for j, (plan, name, alpha) in enumerate(PLANS):
    d = json.load(open(os.path.join(HERE, f"br_prox_{plan}.json")))
    for i, (key, label, col) in enumerate(METH):
        r = d[key]["mean"]
        x = i + (j - 1) * w
        ax.bar(x, r["iqm"], w * 0.92, color=col, alpha=alpha, edgecolor=col, lw=0.6, zorder=2)
        if key not in ("br_planner", "h0"):
            lo, hi = r["ci95"]
            ax.errorbar(x, r["iqm"], yerr=[[r["iqm"] - lo], [hi - r["iqm"]]], fmt="none", ecolor="#30343B",
                        elinewidth=0.6, capsize=1.2, zorder=3)
ax.set_xticks(range(len(METH)), [label for _, label, _ in METH])
ax.set_ylim(0, 1)
ax.set_ylabel("BR-Prox")
ax.grid(axis="y", color="#DADCE0", lw=0.5, zorder=0)
ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color="#5F6368", alpha=a, label=n) for _, n, a in PLANS],
          ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.18))
fig.tight_layout()
fig.savefig(os.path.join(HERE, "br_prox_plans.png"), dpi=300, bbox_inches="tight")
print("wrote", os.path.join(HERE, "br_prox_plans.png"))
