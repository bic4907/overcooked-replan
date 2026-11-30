"""Test plan (A F G F G F / A G F G F G), alert 20: the models trained on A + B-E beside the test-only models trained on
A + F, G (the upper reference for F, G), SP hatched behind XP solid, 95 % CI over the 10 seeds, the general ORACLE
(oracle_plans_general.json) as a black tick. Reads data/eval_cache/alert-20/{test,testonly_test}/ (summarize_testonly.py).
    python results/family_sets_1103/scripts/plot_testonly.py"""
import gzip, json, os
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = "results/family_sets_1103"; CACHE = os.path.join(HERE, "data", "eval_cache", "alert-20")
SETS = ["split_2_family", "split_3_family", "outage_2_family", "outage_3_family", "distance_2_family", "distance_3_family"]
NAMES = ["Partition 1", "Partition 2", "Blackout 1", "Blackout 2", "Inversion 1", "Inversion 2"]
MODELS = [("test", "Trained on A + B-E", "#34A853"), ("testonly_test", "Trained on A + F, G (test only)", "#7B61C4")]
plt.rcParams.update({"font.family": "serif", "font.serif": ["Linux Libertine O", "Libertinus Serif", "DejaVu Serif"],
                     "font.size": 7.2, "axes.labelsize": 7.2, "xtick.labelsize": 6.9, "ytick.labelsize": 6.9,
                     "legend.fontsize": 7.5, "axes.edgecolor": "#98A1AA", "xtick.color": "#98A1AA", "ytick.color": "#98A1AA",
                     "xtick.labelcolor": "#30343B", "ytick.labelcolor": "#30343B", "hatch.linewidth": 0.5,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5})


def per_seed(path):
    per = {"SP": defaultdict(list), "XP": defaultdict(list)}
    for pair in json.load(gzip.open(path)):
        for seed in {pair["agent_0_seed"], pair["agent_1_seed"]}:
            per[pair["pair_type"]][seed] += [ep["team_return"] for ep in pair["agent_reward_episodes"]]
    return {k: np.array([np.mean(v) for v in d.values()]) for k, d in per.items()}


def ci95(x):
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x))


oracle = json.load(open(os.path.join(HERE, "oracle_plans_general.json")))["test"]
fig, ax = plt.subplots(figsize=(7.03, 2.0))
x = np.arange(len(SETS)); w = 0.18
for j, (plan, label, color) in enumerate(MODELS):
    d = {s: per_seed(os.path.join(CACHE, plan, s, "agent_reward_episodes.json.gz")) for s in SETS}
    off = (j - 0.5) * (w + 0.03)
    for metric in ("SP", "XP"):
        vals = [d[s][metric].mean() for s in SETS]; errs = [ci95(d[s][metric]) for s in SETS]
        sp = metric == "SP"
        ax.bar(x + off, vals, w, color="white" if sp else color, edgecolor=color, linewidth=0.8, hatch="//" if sp else None,
               zorder=2 if sp else 3)
        ax.errorbar(x + off, vals, yerr=errs, fmt="none", ecolor="#30343B", elinewidth=0.7, capsize=2.0, zorder=4)
for xi, s in zip(x, SETS):
    ax.hlines(oracle[s]["total"], xi - 0.25, xi + 0.25, color="#30343B", lw=1.1, zorder=5)
ax.set_xticks(x, NAMES); ax.set_ylabel("Episode Return ↑")
ax.grid(axis="y", color="#DDE2E7", lw=0.65, zorder=0); ax.spines[["top", "right"]].set_visible(False)
h = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in MODELS] + [
    plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="#5F6368", hatch="//"),
    plt.Rectangle((0, 0), 1, 1, color="#5F6368"), plt.Line2D([0], [0], color="#30343B", lw=1.1)]
ax.legend(h, [m[1] for m in MODELS] + ["SP", "XP", "Oracle"], ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.22),
          frameon=False, handlelength=1.4)
ax.set_title("Test: A F G F G F / A G F G F G, alert 20", fontsize=7.5, color="#30343B", loc="left", pad=16)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "alert20", "paper_a20_testonly.png"), dpi=300, bbox_inches="tight")
