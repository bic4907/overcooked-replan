"""The palette 1103 models trained on A + B-E with the alert fixed at 20 steps (the setting of the 11-02 family sets),
drawn as the 11-02/03 figures (outputs/family_sets_1102/plot_family_main.py, plot_stretch_paper.py), one per evaluation
plan (train / train_test / test):
  paper_a20_main_<plan>     -- per family set SP (hatched) and XP (solid) episode return, 95 % CI over the 10 seeds,
                               ORACLE of the same plan as a black tick (Figure 5 form, text width 7.03 in)
  paper_a20_stretch_<plan>  -- team points per 75-step stretch, RNN cross-play (solid) and self-play (dashed) vs
                               ORACLE, six sets and their mean
Reads the eval artifacts cached by plot_palette_main.py (data/eval_cache/alert-20/) and oracle_plans.json.
    python results/family_sets_1103/scripts/plot_alert20.py
"""
import gzip
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = "results/family_sets_1103"
CACHE = os.path.join(HERE, "data", "eval_cache", "alert-20")
OUT = os.path.join(HERE, "alert20")
PLANS = {"train": "Train: A B C D E B", "train_test": "Train + test: A x F y G z",
         "test": "Test: A F G F G F / A G F G F G"}
SETS = ["split_2_family", "split_3_family", "outage_2_family", "outage_3_family", "distance_2_family", "distance_3_family"]
NAMES = ["Partition 1", "Partition 2", "Blackout 1", "Blackout 2", "Inversion 1", "Inversion 2"]
RNN = "#34A853"  # IPPO-RNN as in the family-set main figure
COLOR = {"RNN": "#2a78d6", "ORACLE": "#eb6834"}  # as in the family-set stretch figure
STEP_X = 37.5 + 75 * np.arange(6)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Linux Libertine O", "Libertinus Serif", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "pdf.fonttype": 42, "font.size": 7.2, "axes.labelsize": 7.2,
                     "xtick.labelsize": 6.9, "ytick.labelsize": 6.9, "legend.fontsize": 7.5,
                     "axes.edgecolor": "#98A1AA", "xtick.color": "#98A1AA", "ytick.color": "#98A1AA",
                     "xtick.labelcolor": "#30343B", "ytick.labelcolor": "#30343B", "hatch.linewidth": 0.5,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5})


def load(path):
    """per-seed SP / XP means and the mean SP / XP stretch curves"""
    per = {"SP": defaultdict(list), "XP": defaultdict(list)}
    stretch = {"SP": [], "XP": []}
    for pair in json.load(gzip.open(path)):
        ret = [ep["team_return"] for ep in pair["agent_reward_episodes"]]
        for seed in {pair["agent_0_seed"], pair["agent_1_seed"]}:
            per[pair["pair_type"]][seed].extend(ret)
        stretch[pair["pair_type"]] += [np.asarray(ep["team_rewards"][:450], float).reshape(6, 75).sum(1)
                                       for ep in pair["agent_reward_episodes"]]
    return ({k: np.array([np.mean(v) for v in d.values()]) for k, d in per.items()},
            {k: np.mean(v, 0) for k, v in stretch.items()})


def ci95(x):
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


oracle = json.load(open(os.path.join(HERE, "oracle_plans.json")))
for plan, title in PLANS.items():
    data = {s: load(os.path.join(CACHE, plan, s, "agent_reward_episodes.json.gz")) for s in SETS}

    # main: per set SP / XP bars, ORACLE tick
    fig, ax = plt.subplots(figsize=(7.03, 2.0))
    x = np.arange(len(SETS)); w = 0.105 / 7.03 * 6 * 1.6; gap = 0.013 / 7.03 * 6 * 1.6
    for j, metric in enumerate(("SP", "XP")):
        off = (j - 0.5) * (w + gap)
        vals = [data[s][0][metric].mean() for s in SETS]
        errs = [ci95(data[s][0][metric]) for s in SETS]
        ax.bar(x + off, vals, w, color="white" if metric == "SP" else RNN, edgecolor=RNN, linewidth=0.8,
               hatch="//" if metric == "SP" else None, zorder=3)
        ax.errorbar(x + off, vals, yerr=errs, fmt="none", ecolor="#30343B", elinewidth=0.7, capsize=2.0, zorder=4)
    half = (w + gap) + 0.04
    for xi, s in zip(x, SETS):
        ax.hlines(oracle[plan][s]["total"], xi - half, xi + half, color="#30343B", lw=1.1, zorder=5)
    ax.set_xticks(x, NAMES)
    ax.set_ylabel("Episode Return ↑")
    ax.grid(axis="y", color="#DDE2E7", lw=0.65, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=RNN),
               plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="#5F6368", hatch="//"),
               plt.Rectangle((0, 0), 1, 1, color="#5F6368"), plt.Line2D([0], [0], color="#30343B", lw=1.1)]
    ax.legend(handles, ["IPPO-RNN (alert 20)", "SP", "XP", "Oracle"], ncol=4, loc="upper center",
              bbox_to_anchor=(0.5, 1.2), frameon=False, handlelength=1.4)
    ax.set_title(title, fontsize=7.5, color="#30343B", loc="left", pad=14)
    fig.tight_layout()
    for ext in ("png",):
        fig.savefig(os.path.join(OUT, f"paper_a20_main_{plan}.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # stretch: six sets and their mean, RNN cross-play and (11-05, user) self-play vs ORACLE
    series = {"RNN": [data[s][1]["XP"] for s in SETS], "RNN SP": [data[s][1]["SP"] for s in SETS],
              "ORACLE": [np.asarray(oracle[plan][s]["stretch"]) for s in SETS]}
    for who in series:
        series[who] = series[who] + [np.mean(series[who], 0)]
    fig, axes = plt.subplots(1, 7, figsize=(7.03, 1.55), sharey=True)
    for k, ax in enumerate(axes):
        for who in ("RNN", "RNN SP", "ORACLE"):
            sp = who == "RNN SP"
            # 11-11 (user): the ORACLE in a quiet grey, behind the RNN lines
            quiet = who == "ORACLE"
            ax.plot(STEP_X, series[who][k], "--" if sp else "-", color="#B8BEC6" if quiet else COLOR["RNN"], marker="o",
                    ms=2.2, lw=1.0, mfc="white" if sp else None, label=who, zorder=1.5 if quiet else 2.5)
        if plan == "train_test":
            for m in (2, 4):
                ax.axvspan(75 * m, 75 * (m + 1), color="#F2E6D9", zorder=0, lw=0)
        if plan == "test":
            ax.axvspan(75, 450, color="#F2E6D9", zorder=0, lw=0)
        ax.set_title((NAMES + ["Mean"])[k], fontsize=7.2, pad=3)
        ax.set_xticks(range(0, 451, 150), ["0" if k == 0 else "", "150", "300", "450" if k == len(axes) - 1 else ""])
        ax.set_xticks(range(0, 451, 75), minor=True); ax.set_xlim(0, 450)
        ax.grid(which="minor", axis="x", color="#DDE2E7", lw=0.65)
        ax.grid(color="#DDE2E7", lw=0.65); ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        if k == 3:
            ax.set_xlabel("Step of the episode (points: team points in each 75-step stretch; shaded: test kitchens)")
    axes[0].set_ylabel("Team points")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, ["RNN cross-play (XP, alert 20)", "RNN self-play (SP)", "Oracle"], loc="upper center", ncol=3,
               frameon=False,
               bbox_to_anchor=(0.5, 1.04))
    fig.suptitle(title, fontsize=7.5, color="#30343B", x=0.01, ha="left", y=1.04)
    fig.tight_layout(pad=0.3, w_pad=0.4)
    fig.subplots_adjust(top=0.78)
    for ext in ("png",):
        fig.savefig(os.path.join(OUT, f"paper_a20_stretch_{plan}.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(plan, "SP", [round(data[s][0]["SP"].mean(), 1) for s in SETS], "XP", [round(data[s][0]["XP"].mean(), 1) for s in SETS])

# 11-11 (user): the models trained on A + F, G only (test only) on the test plan, drawn as paper_a20_main_test, in their
# own colour (purple): paper_a20_main_testonly
TO_COLOR = "#54278F"
data = {s: load(os.path.join(CACHE, "testonly_test", s, "agent_reward_episodes.json.gz")) for s in SETS}
fig, ax = plt.subplots(figsize=(7.03, 2.0))
x = np.arange(len(SETS)); w = 0.105 / 7.03 * 6 * 1.6; gap = 0.013 / 7.03 * 6 * 1.6
for j, metric in enumerate(("SP", "XP")):
    off = (j - 0.5) * (w + gap)
    vals = [data[s][0][metric].mean() for s in SETS]
    errs = [ci95(data[s][0][metric]) for s in SETS]
    ax.bar(x + off, vals, w, color="white" if metric == "SP" else TO_COLOR, edgecolor=TO_COLOR, linewidth=0.8,
           hatch="//" if metric == "SP" else None, zorder=3)
    ax.errorbar(x + off, vals, yerr=errs, fmt="none", ecolor="#30343B", elinewidth=0.7, capsize=2.0, zorder=4)
half = (w + gap) + 0.04
for xi, s in zip(x, SETS):
    ax.hlines(oracle["test"][s]["total"], xi - half, xi + half, color="#30343B", lw=1.1, zorder=5)
ax.set_xticks(x, NAMES)
ax.set_ylabel("Episode Return ↑")
ax.grid(axis="y", color="#DDE2E7", lw=0.65, zorder=0)
ax.spines[["top", "right"]].set_visible(False)
handles = [plt.Rectangle((0, 0), 1, 1, color=TO_COLOR),
           plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="#5F6368", hatch="//"),
           plt.Rectangle((0, 0), 1, 1, color="#5F6368"), plt.Line2D([0], [0], color="#30343B", lw=1.1)]
ax.legend(handles, ["IPPO-RNN trained on A + F, G (test only, alert 20)", "SP", "XP", "Oracle"], ncol=4, loc="upper center",
          bbox_to_anchor=(0.5, 1.2), frameon=False, handlelength=1.4)
ax.set_title(PLANS["test"], fontsize=7.5, color="#30343B", loc="left", pad=14)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "paper_a20_main_testonly.png"), dpi=300, bbox_inches="tight")
plt.close(fig)
