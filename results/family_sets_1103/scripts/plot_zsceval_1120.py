"""ZSC-Eval BR-Prox of the six baselines (11-20; baselines/ZSCEval/br_prox_score.py), in the style of
plot_baselines_1117.py: left the mean over the six sets with its 95 % CI (bootstrap over the ego seeds), right each
set. Welch vs IPPO over the seeds' six-set means (n = 10 each), Holm over the five tests; printed, not drawn.
    python results/family_sets_1103/scripts/plot_zsceval_1120.py [--plan train_test]
Writes zsceval/br_prox_<plan>.png beside zsceval/br_prox_<plan>.json."""
import argparse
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
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "baselines", "ZSCEval"))
from plot_baselines_1117 import METH, SETS  # noqa: E402
from summarize_zoo import holm  # noqa: E402
from br_prox_score import ratios  # noqa: E402

ROOT = "results/family_sets_1103/zsceval"
ORDER = ["rnn", "fcp", "e3t", "upd", "pbt", "mep"]
KEY = {"rnn": "rnn", "fcp": "fcppaper", "e3t": "e3t", "upd": "upd", "pbt": "pbt", "mep": "mep", "br": "br_planner",
       "h0": "h0"}
# 11-20 (user): BR (heuristic) and H0 drawn beside the methods (one policy each: CI over the partners' episodes only
# through the bootstrap, no test)
DRAW = ORDER + ["br", "h0"]
PLAN_NAME = {"train_test": "train + test", "train": "train only", "test": "test only"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default="train_test")
    a = ap.parse_args()
    d = json.load(open(os.path.join(ROOT, f"br_prox_{a.plan}.json")))
    # per seed six-set mean of the IQM, for the tests
    per_seed = {}
    for m in ORDER:
        rs = [ratios(a.plan, KEY[m], s)[0] for s, _ in SETS]
        seeds = sorted(set.intersection(*(set(r) for r in rs)))
        per_seed[m] = np.array([np.mean([trim_mean(r[sd], 0.25) for r in rs]) for sd in seeds])
    tests = {m: stats.ttest_ind(per_seed[m], per_seed["rnn"], equal_var=False).pvalue for m in ORDER[1:]}
    adj = dict(zip(tests, holm(np.array(list(tests.values())))))
    for m in ORDER[1:]:
        print(f"{METH[m][0]} vs IPPO: mean {per_seed[m].mean():.3f} vs {per_seed['rnn'].mean():.3f}, "
              f"Welch p={tests[m]:.2g}, Holm p={adj[m]:.2g}, n={len(per_seed[m])}/{len(per_seed['rnn'])}")

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.03, 2.3), gridspec_kw={"width_ratios": [1, 3.2]})
    for i, m in enumerate(DRAW):
        r = d[KEY[m]]["mean"]
        lo, hi = r["ci95"]
        ax0.bar(i, r["iqm"], 0.7, color=METH[m][1], edgecolor=METH[m][1], linewidth=0.8)
        ax0.errorbar(i, r["iqm"], yerr=[[r["iqm"] - lo], [hi - r["iqm"]]], color="#30343B", capsize=2, lw=0.8)
    ax0.set_xticks(range(len(DRAW)), [METH[m][0] for m in DRAW], rotation=30, ha="right")
    ax0.set_ylabel(f"BR-Prox (IQM, {PLAN_NAME[a.plan]})")
    ax0.set_title("Mean over the six sets", fontsize=7.2)
    width = 0.8 / len(DRAW)
    for i, m in enumerate(DRAW):
        xs = np.arange(len(SETS)) + (i - (len(DRAW) - 1) / 2) * width
        vals = [d[KEY[m]][s]["iqm"] for s, _ in SETS]
        err = np.array([[d[KEY[m]][s]["iqm"] - d[KEY[m]][s]["ci95"][0], d[KEY[m]][s]["ci95"][1] - d[KEY[m]][s]["iqm"]]
                        for s, _ in SETS]).T
        ax1.bar(xs, vals, width * 0.92, color=METH[m][1], label=METH[m][0])
        ax1.errorbar(xs, vals, yerr=err, fmt="none", color="#30343B", capsize=1, lw=0.6)
    ax1.set_xticks(range(len(SETS)), [n for _, n in SETS])
    ax1.set_title("Each set", fontsize=7.2)
    ax1.legend(ncol=8, loc="upper center", bbox_to_anchor=(0.5, 1.3), frameon=False, handlelength=1.2)
    for ax in (ax0, ax1):
        ax.set_ylim(0, 1)
        ax.grid(axis="y", color="#DDE3EA", lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.tight_layout()
    out = os.path.join(ROOT, f"br_prox_{a.plan}.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    main()
