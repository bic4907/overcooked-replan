"""plot_zsceval_with_xp_h0.py per set (11-24, user: "맵별 결과도 비슷하게"): one figure per evaluation plan, one row per
set (Partition 1-2, Blackout 1-2, Inversion 1-2); left SP / XP / H0 in points per episode, right BR-Prox, the methods in
the same order and colours on both sides. 95 % CI over the 10 seeds within the set (SP / XP / H0: t-interval;
BR-Prox: the bootstrap of br_prox_score.py). BR (heuristic) and H0 are one policy each (no XP, no CI); BR's SP is the
GREEDY round-2 cell, as in plot_baselines_1117.py.
Writes zsceval/xp_h0_brprox_sets_<plan>.png. Text width 7.03 in.
    python results/family_sets_1103/scripts/plot_zsceval_sets.py"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from scipy import stats

sys.path.insert(0, os.path.dirname(__file__))
from plot_baselines_1117 import SETS, partner, selfplay  # noqa: E402

HERE = "results/family_sets_1103"
PLANS = {"train": "Train", "train_test": "Train + test", "test": "Test"}
METH = [("rnn", "IPPO", "#2a78d6", "rnn"), ("fcp", "FCP", "#eb6834", "fcppaper"), ("e3t", "E3T", "#1A9E77", "e3t"),
        ("upd", "UPD", "#7B4FB8", "upd"), ("pbt", "PBT", "#C2378B", "pbt"), ("mep", "MEP", "#B08900", "mep"),
        ("br", "BR (heuristic)", "#3C4043", "br_planner"), ("h0", "H0", "#9AA0A6", "h0")]
PAL = {"split_2_family": "partition_1", "split_3_family": "partition_2", "outage_2_family": "blackout_1",
       "outage_3_family": "blackout_2", "distance_2_family": "inversion_1", "distance_3_family": "inversion_2"}
plt.rcParams.update({"font.family": "serif", "font.serif": ["Linux Libertine O", "Libertinus Serif", "DejaVu Serif"],
                     "pdf.fonttype": 42, "font.size": 7.2, "axes.labelsize": 7.2, "xtick.labelsize": 6.9,
                     "ytick.labelsize": 6.9, "legend.fontsize": 7.5, "axes.edgecolor": "#98A1AA",
                     "axes.linewidth": 0.6, "xtick.color": "#98A1AA", "ytick.color": "#98A1AA",
                     "xtick.labelcolor": "#30343B", "ytick.labelcolor": "#30343B", "hatch.linewidth": 0.5,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5})
g2 = json.load(open("outputs/oracle/improve_1116_greedy_r2_tests.json"))["cells"]


def scripted(who, s, plan):
    f = os.path.join(HERE, "data", "partner_eval", "h0", who, "alert-20", plan, f"{s}.json")
    return float(np.mean([x for v in json.load(open(f))["returns"].values() for x in v]))


def value(m, kind, plan, s):
    """(mean, CI half-width or None) of one method, metric, plan and set."""
    if m == "br":
        return (g2[f"plan_{plan}:palette_{PAL[s]}"]["after"] if kind == "SP" else scripted("br", s, plan)), None
    if m == "h0":
        return scripted("h0", s, plan), None
    v = selfplay(m, plan, s)[kind] if kind in ("SP", "XP") else partner(m, "h0", plan, s)
    x = np.array(list(v.values()))
    return x.mean(), stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


w = 0.26
for plan, plan_name in PLANS.items():
    bp = json.load(open(os.path.join(HERE, "zsceval", f"br_prox_{plan}.json")))
    fig, axes = plt.subplots(len(SETS), 2, figsize=(7.03, 9.4), gridspec_kw={"width_ratios": [2.4, 1]}, sharex="col")
    top = max(value("br", "SP", plan, s)[0] for s, _ in SETS) * 1.05
    for (ax, bx), (s, set_name) in zip(axes, SETS):
        for i, (m, label, col, key) in enumerate(METH):
            for j, (kind, sty) in enumerate((("SP", "hatch"), ("XP", "solid"), ("H0", "dot"))):
                if kind == "XP" and m in ("br", "h0"):
                    continue
                mu, half = value(m, kind, plan, s)
                x = i + (j - 1) * w
                ax.bar(x, mu, w * 0.92, color="white" if sty == "hatch" else col, edgecolor=col, lw=0.8,
                       hatch="////" if sty == "hatch" else None, ls=":" if sty == "dot" else "-",
                       alpha=0.4 if sty == "dot" else 1, zorder=2)
                if half is not None:
                    ax.errorbar(x, mu, yerr=half, fmt="none", ecolor="#30343B", elinewidth=0.6, capsize=1.2, zorder=3)
            r = bp[key][s]
            lo, hi = r["ci95"]
            bx.bar(i, r["iqm"], 0.62, color=col, edgecolor=col, lw=0.8, zorder=2)
            if key not in ("br_planner", "h0"):
                bx.errorbar(i, r["iqm"], yerr=[[max(r["iqm"] - lo, 0)], [max(hi - r["iqm"], 0)]], fmt="none",
                            ecolor="#30343B", elinewidth=0.6, capsize=1.2, zorder=3)
        ax.set_ylim(0, top)
        bx.set_ylim(0, 1)
        ax.set_ylabel(set_name)
        bx.set_ylabel("")
        for a in (ax, bx):
            a.spines[["top", "right"]].set_visible(False)
            a.grid(axis="y", color="#DADCE0", lw=0.5, zorder=0)
            a.set_axisbelow(True)
    axes[0][0].set_title(f"{plan_name}: score", fontsize=7.2, color="#30343B")
    axes[0][1].set_title(f"{plan_name}: BR-Prox", fontsize=7.2, color="#30343B")
    labels = [label for _, label, _, _ in METH]
    axes[-1][0].set_xticks(range(len(METH)), labels, rotation=25, ha="right")
    axes[-1][1].set_xticks(range(len(METH)), labels, rotation=35, ha="right")
    legend = [Patch(facecolor="white", edgecolor="#5F6368", hatch="////", label="SP"),
              Patch(facecolor="#5F6368", edgecolor="#5F6368", label="XP"),
              Patch(facecolor="#5F6368", alpha=0.4, edgecolor="#5F6368", ls=":", label="H0")]
    fig.legend(handles=legend, ncol=3, loc="upper left", bbox_to_anchor=(0.06, 1.015), frameon=False)
    fig.tight_layout()
    out = os.path.join(HERE, "zsceval", f"xp_h0_brprox_sets_{plan}.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out)
