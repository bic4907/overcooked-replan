"""SP, XP, with-H0 and ZSC-Eval BR-Prox on one scale (11-24, user: "스케일이 다른데 어떻게 보여주는 것이 가장 효율적인지,
다른 논문 참고; 결과 분석도"). As normalized-score reporting does (Atari human-normalized scores; Agarwal et al. 2021,
rliable), each team score is divided by its set's ORACLE score in the same plan (the joint planner, the best play we
have: ~150-240 points a set), so SP / XP / with-H0 read as a share of the achievable score, like BR-Prox reads as a
share of each partner's own best response. A seed's value is its mean over the six sets; 95 % t-interval over the 10
seeds (BR-Prox: the seed's per-set IQM of min(1, J/J_BR), as plot_zsceval_1120.py tests it).
Figure 1 (normalized_metrics.png): one dot plot per plan, methods down, the four metrics as markers.
Figure 2 (metric_scatter.png): SP and XP against BR-Prox, train and test plans (seeds faint, method means joined
by an arrow); train + test is left out (it interpolates the two, alpha ~0.5).
Also prints the analysis numbers (rank correlations, train -> test drops with paired tests) to normalized_metrics.json.
    python results/family_sets_1103/scripts/plot_normalized_metrics.py"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from scipy.stats import trim_mean

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, "baselines/ZSCEval")
from plot_baselines_1117 import SETS, partner, selfplay  # noqa: E402
from br_prox_score import ratios  # noqa: E402

HERE = "results/family_sets_1103"
SET_KEYS = [s for s, _ in SETS]
PLANS = {"train": "Train kitchens", "train_test": "Train + test", "test": "Test kitchens"}
METH = [("rnn", "IPPO", "#2a78d6", "rnn"), ("fcp", "FCP", "#eb6834", "fcppaper"), ("e3t", "E3T", "#1A9E77", "e3t"),
        ("upd", "UPD", "#7B4FB8", "upd"), ("pbt", "PBT", "#C2378B", "pbt"), ("mep", "MEP", "#B08900", "mep")]
METRICS = [("SP", "o", "none"), ("XP", "o", "fill"), ("H0", "^", "fill"), ("BR-Prox", "s", "fill")]
plt.rcParams.update({"font.family": "serif", "font.serif": ["Linux Libertine O", "Libertinus Serif", "DejaVu Serif"],
                     "pdf.fonttype": 42, "font.size": 7.2, "axes.labelsize": 7.2, "xtick.labelsize": 6.9,
                     "ytick.labelsize": 6.9, "legend.fontsize": 7.2, "axes.edgecolor": "#98A1AA",
                     "axes.linewidth": 0.6, "xtick.color": "#98A1AA", "ytick.color": "#98A1AA",
                     "xtick.labelcolor": "#30343B", "ytick.labelcolor": "#30343B"})

oracle = json.load(open(os.path.join(HERE, "data", "baselines_1117.json")))["ref"]["oracle"]


def per_seed(m, key, plan, metric):
    """{seed: value} of one method, metric and plan: the mean over the six sets (only seeds present in all)."""
    per_set = []
    for s in SET_KEYS:
        if metric == "BR-Prox":
            r, _ = ratios(plan, key, s)
            per_set.append({int(k): float(trim_mean(v, 0.25)) for k, v in r.items()})
        elif metric in ("SP", "XP"):
            v = selfplay(m, plan, s)[metric]
            per_set.append({k: x / oracle[plan][s] for k, x in v.items()})
        else:
            v = partner(m, "h0", plan, s)
            per_set.append({k: x / oracle[plan][s] for k, x in v.items()})
    seeds = sorted(set.intersection(*(set(d) for d in per_set)))
    return {k: float(np.mean([d[k] for d in per_set])) for k in seeds}


data = {(plan, m, metric): per_seed(m, key, plan, metric)
        for plan in PLANS for m, _, _, key in METH for metric, _, _ in METRICS}


def ci(v):
    v = np.asarray(list(v))
    return v.mean(), stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))


# Figure 1: dot plot, methods down, metrics as markers, one panel per plan
fig, axes = plt.subplots(1, 3, figsize=(7.03, 2.6), sharey=True)
off = {"SP": -0.27, "XP": -0.09, "H0": 0.09, "BR-Prox": 0.27}
for ax, (plan, title) in zip(axes, PLANS.items()):
    for i, (m, label, col, _) in enumerate(METH):
        y = len(METH) - 1 - i
        for metric, marker, fill in METRICS:
            mu, half = ci(data[(plan, m, metric)].values())
            ax.errorbar(mu, y + off[metric], xerr=half, fmt=marker, ms=3.6, color=col, lw=0.7, capsize=1.2,
                        markerfacecolor="white" if fill == "none" else col, markeredgewidth=0.8)
    ax.set_xlim(0, 1)
    ax.set_title(title, fontsize=7.2, color="#30343B")
    ax.set_xlabel("Normalized score")
    ax.grid(axis="x", color="#DADCE0", lw=0.5)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_yticks(range(len(METH)), [label for _, label, _, _ in METH][::-1])
handles = [plt.Line2D([], [], marker=mk, ls="", color="#5F6368", markerfacecolor="white" if f == "none" else "#5F6368",
                      ms=4, label=lab) for (_, mk, f), lab in zip(METRICS, [
    "SP", "XP", "H0", "BR-Prox"])]
fig.legend(handles=handles, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.07), frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "zsceval", "normalized_metrics.png"), dpi=300, bbox_inches="tight")
plt.close(fig)

# Figure 2: SP and XP against BR-Prox. 11-24 (user: "지나치게 선형"): the train + test plan is half seen and half
# unseen stretches, so its point sits halfway between train and test on both axes (alpha ~0.5 for every method and
# metric) and made each method's three points a straight line by construction; it is left out here. Each method
# goes from its train point (circle) to its test point (triangle) by an arrow; the faint dots are the seeds.
fig, axes = plt.subplots(1, 2, figsize=(7.03, 2.6), sharey=True)
for ax, metric in zip(axes, ("SP", "XP")):
    for m, label, col, _ in METH:
        pts = {}
        for plan, marker in (("train", "o"), ("test", "^")):
            d1, d2 = data[(plan, m, metric)], data[(plan, m, "BR-Prox")]
            ks = sorted(set(d1) & set(d2))
            ax.scatter([d1[k] for k in ks], [d2[k] for k in ks], marker=marker, color=col, s=5, alpha=0.3, lw=0, zorder=2)
            pts[plan] = (np.mean([d1[k] for k in ks]), np.mean([d2[k] for k in ks]))
            ax.scatter(*pts[plan], marker=marker, color=col, s=26, edgecolor="white", lw=0.5, zorder=4)
        ax.annotate("", xy=pts["test"], xytext=pts["train"],
                    arrowprops={"arrowstyle": "->", "color": col, "lw": 0.8, "shrinkA": 4, "shrinkB": 4}, zorder=3)
        ax.annotate(label, pts["train"], xytext=(4, 3), textcoords="offset points", fontsize=6.5, color=col)
    ax.set_xlabel(metric)
    ax.set_xlim(0, 0.8)
    ax.set_ylim(0, 0.85)
    ax.plot([0, 0.8], [0, 0.8], color="#DADCE0", lw=0.6, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("BR-Prox")
axes[1].legend(handles=[plt.Line2D([], [], marker="o", ls="", color="#5F6368", ms=4, label="Train"),
                        plt.Line2D([], [], marker="^", ls="", color="#5F6368", ms=4, label="Test")],
               frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig(os.path.join(HERE, "zsceval", "metric_scatter.png"), dpi=300, bbox_inches="tight")
plt.close(fig)

# analysis numbers
out = {"means": {}, "spearman_methods": {}, "spearman_seeds": {}, "drop_train_to_test": {}}
for plan in PLANS:
    for m, label, _, _ in METH:
        out["means"][f"{plan}/{label}"] = {metric: round(ci(data[(plan, m, metric)].values())[0], 3) for metric, _, _ in METRICS}
    for metric in ("SP", "XP", "H0"):
        a = [np.mean(list(data[(plan, m, metric)].values())) for m, *_ in METH]
        b = [np.mean(list(data[(plan, m, "BR-Prox")].values())) for m, *_ in METH]
        r = stats.spearmanr(a, b)
        out["spearman_methods"][f"{plan}/{metric}~BR-Prox"] = {"rho": round(float(r.statistic), 3), "p": float(r.pvalue), "n": 6}
        xs, ys = [], []
        for m, *_ in METH:
            d1, d2 = data[(plan, m, metric)], data[(plan, m, "BR-Prox")]
            for k in sorted(set(d1) & set(d2)):
                xs.append(d1[k]); ys.append(d2[k])
        r = stats.spearmanr(xs, ys)
        out["spearman_seeds"][f"{plan}/{metric}~BR-Prox"] = {"rho": round(float(r.statistic), 3), "p": float(r.pvalue), "n": len(xs)}
for m, label, _, _ in METH:
    for metric, _, _ in METRICS:
        tr, te = data[("train", m, metric)], data[("test", m, metric)]
        seeds = sorted(set(tr) & set(te))
        a, b = np.array([tr[k] for k in seeds]), np.array([te[k] for k in seeds])
        t = stats.ttest_rel(a, b)
        out["drop_train_to_test"][f"{label}/{metric}"] = {"train": round(a.mean(), 3), "test": round(b.mean(), 3),
                                                          "kept": round(b.mean() / a.mean(), 3), "p": float(t.pvalue), "n": len(seeds)}
json.dump(out, open(os.path.join(HERE, "zsceval", "normalized_metrics.json"), "w"), indent=1)
print(json.dumps(out, indent=0))
