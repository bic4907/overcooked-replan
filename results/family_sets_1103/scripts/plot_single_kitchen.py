"""Single-kitchen specialists against the pooled baselines (11-25, user: each method shown as soon as it is evaluated).

single_kitchen_eval.py's multi-SP / multi-XP of one method (the specialist of each stretch's kitchen in both seats)
beside the same method trained on the pooled kitchens (A + B-E; plot_baselines_1117.py's eval cache): per set and
evaluation plan, the whole-episode team score (450 steps). Specialist SP: per seed (n = 5), XP: per ordered seed pair
(n = 20); pooled SP: per seed (n = 10), XP: per seed, its mean over partners. Welch t-test specialist vs pooled per set
and mode; over the sets, the per-seed (pair) means over the six sets.
Writes single_kitchen_30m/<method>.png and <method>.md (single_kitchen_15m/ or single_kitchen/ with --budget 15m / 30m). Text width 7.03 in.
    python results/family_sets_1103/scripts/plot_single_kitchen.py --method ippo [--budget 30m-rooms]"""
import argparse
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
from plot_baselines_1117 import SETS, selfplay  # noqa: E402

HERE = "results/family_sets_1103"
PLANS = {"train": "Train", "train_test": "Train + test", "test": "Test"}
# method -> (label, colour, pooled eval-cache key)
METH = {"ippo": ("IPPO", "#2a78d6", "rnn"), "fcp": ("FCP", "#eb6834", "fcp"), "e3t": ("E3T", "#1A9E77", "e3t")}
POOLED = "#9AA0A6"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Linux Libertine O", "Libertinus Serif", "DejaVu Serif"],
                     "pdf.fonttype": 42, "font.size": 7.2, "axes.labelsize": 7.2, "xtick.labelsize": 6.9,
                     "ytick.labelsize": 6.9, "legend.fontsize": 7.5, "axes.edgecolor": "#98A1AA",
                     "axes.linewidth": 0.6, "xtick.color": "#98A1AA", "ytick.color": "#98A1AA",
                     "xtick.labelcolor": "#30343B", "ytick.labelcolor": "#30343B", "hatch.linewidth": 0.5,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5})


def specialist(folder, method, plan, s):
    """{"SP": {seed: score}, "XP": {"i-j": score}} of one set, or None if not evaluated."""
    f = os.path.join(folder, method, plan, f"{s}.json")
    if not os.path.exists(f):
        return None
    out = {"SP": {}, "XP": {}}
    for pair, d in json.load(open(f))["pairs"].items():
        i, j = pair.split("-")
        total = float(np.sum(d["stretch_scores"], axis=1).mean())
        if i == j:
            out["SP"][int(i)] = total
        else:
            out["XP"][pair] = total
    return out


def ci(x):
    x = np.asarray(x, dtype=float)
    return x.mean(), stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


def welch(a, b):
    return stats.ttest_ind(a, b, equal_var=False).pvalue if len(a) > 1 and len(b) > 1 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=METH, required=True)
    ap.add_argument("--budget", choices=("15m", "30m", "30m-rooms"), default="30m-rooms")
    ap.add_argument("--folder", default=None, help="11-25: single_kitchen_eval.py --out folder (a first look)")
    a = ap.parse_args()
    folder = a.folder or os.path.join(HERE, {"15m": "single_kitchen_15m", "30m": "single_kitchen", "30m-rooms": "single_kitchen_30m"}[a.budget])
    label, col, key = METH[a.method]
    fig, axes = plt.subplots(len(PLANS), 1, figsize=(7.03, 5.4), sharex=True)
    lines = [f"# {label}: specialists (one kitchen each, {a.budget}) vs pooled (A + B-E)", "",
             "Whole-episode team score (450 steps). Specialist SP n = seeds, XP n = ordered seed pairs (see the files); "
             "pooled SP / XP n = 10 seeds. p: Welch t-test.", "",
             "| plan | set | mode | specialist | pooled | difference | p |", "|---|---|---|---|---|---|---|"]
    w = 0.2
    for ax, (plan, plan_name) in zip(axes, PLANS.items()):
        over = {"SP": ({}, {}), "XP": ({}, {})}
        for i, (s, set_name) in enumerate(SETS):
            spec, pool = specialist(folder, a.method, plan, s), selfplay(key, plan, s)
            for j, mode in enumerate(("SP", "XP")):
                bars = ((spec[mode] if spec else None, col), (pool[mode] if pool else None, POOLED))
                for k, (v, c) in enumerate(bars):
                    if not v:
                        continue
                    mu, half = ci(list(v.values()))
                    x = i + (2 * j + k - 1.5) * w
                    ax.bar(x, mu, w * 0.92, color="white" if mode == "SP" else c, edgecolor=c, lw=0.8,
                           hatch="////" if mode == "SP" else None, zorder=2)
                    ax.errorbar(x, mu, yerr=half, fmt="none", ecolor="#30343B", elinewidth=0.6, capsize=1.2, zorder=3)
                if spec and pool:
                    sv, pv = list(spec[mode].values()), list(pool[mode].values())
                    lines.append(f"| {plan} | {set_name} | {mode} | {np.mean(sv):.1f} | {np.mean(pv):.1f} | "
                                 f"{np.mean(sv) - np.mean(pv):+.1f} | {welch(sv, pv):.2g} |")
                    for d, v in enumerate((spec[mode], pool[mode])):
                        for unit, score in v.items():
                            over[mode][d].setdefault(unit, []).append(score)
        for mode in ("SP", "XP"):
            sv = [np.mean(v) for v in over[mode][0].values() if len(v) == len(SETS)]
            pv = [np.mean(v) for v in over[mode][1].values() if len(v) == len(SETS)]
            if sv and pv:
                lines.append(f"| {plan} | **6 sets** | {mode} | {np.mean(sv):.1f} (n={len(sv)}) | "
                             f"{np.mean(pv):.1f} (n={len(pv)}) | {np.mean(sv) - np.mean(pv):+.1f} | {welch(sv, pv):.2g} |")
        ax.set_ylabel(f"{plan_name}\nScore")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#DADCE0", lw=0.5, zorder=0)
        ax.set_axisbelow(True)
    axes[-1].set_xticks(range(len(SETS)), [n for _, n in SETS])
    legend = [Patch(facecolor="white", edgecolor=col, hatch="////", label=f"{label} single-kitchen SP"),
              Patch(facecolor=col, edgecolor=col, label=f"{label} single-kitchen XP"),
              Patch(facecolor="white", edgecolor=POOLED, hatch="////", label=f"{label} SP"),
              Patch(facecolor=POOLED, edgecolor=POOLED, label=f"{label} XP")]
    fig.legend(handles=legend, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.03), frameon=False)
    fig.tight_layout()
    out = os.path.join(folder, f"{a.method}.png")
    os.makedirs(folder, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    open(os.path.join(folder, f"{a.method}.md"), "w").write("\n".join(lines) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
