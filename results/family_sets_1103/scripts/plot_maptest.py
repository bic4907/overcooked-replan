"""Blackout 2 against its two map tests (11-06), alert-20 RNN (10 seeds), drawn as the alert-20 figures (Fig 5 style):
  maptest_main      -- episode return per set, SP hatched behind XP solid, 95 % CI over seeds; train_test and test plans
  maptest_stretch   -- team points per 75-step stretch, XP solid / SP dashed, one panel per set and plan (test kitchens shaded)
  maptest_kitchens  -- points per 75-step stretch by kitchen (train_test plan), training B-E vs test F, G
Reads data/eval_cache/alert-20/{train_test,test}/outage_3_family and data/eval_cache/maptest/{plan}/<set>.
    python results/family_sets_1103/scripts/plot_maptest.py"""
import gzip, json, os
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from jaxmarl.environments.overcooked_v3.palette_layout_data import palette_grids

HERE = "results/family_sets_1103"; OUT = os.path.join(HERE, "maptest")
SETS = [("outage_3_family", "Blackout 2 (current)", "#34A853"), ("outage_3_maptest", "Map test", "#2a78d6"),
        ("outage_3_maptest_swap", "Map test, C/F swapped", "#eb6834")]
PLANS = {"train_test": "Train + test: A x F y G z", "test": "Test: A F G F G F / A G F G F G"}
NAMES = [f"{s}:{L}" for s, k in palette_grids().items() for L in k]
STEP_X = 37.5 + 75 * np.arange(6)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Linux Libertine O", "Libertinus Serif", "DejaVu Serif"],
                     "font.size": 7.2, "axes.labelsize": 7.2, "xtick.labelsize": 6.9, "ytick.labelsize": 6.9,
                     "legend.fontsize": 7.5, "axes.edgecolor": "#98A1AA", "xtick.color": "#98A1AA", "ytick.color": "#98A1AA",
                     "xtick.labelcolor": "#30343B", "ytick.labelcolor": "#30343B", "hatch.linewidth": 0.5,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5})


def path(s, plan):
    sub = f"alert-20/{plan}" if s == "outage_3_family" else f"maptest/{plan}"
    return os.path.join(HERE, "data", "eval_cache", sub, s, "agent_reward_episodes.json.gz")


def load(s, plan):
    per = {"SP": defaultdict(list), "XP": defaultdict(list)}; stretch = {"SP": [], "XP": []}
    kit = {"SP": defaultdict(list), "XP": defaultdict(list)}
    for p in json.load(gzip.open(path(s, plan))):
        t = p["pair_type"]
        for e in p["agent_reward_episodes"]:
            for seed in {p["agent_0_seed"], p["agent_1_seed"]}:
                per[t][seed].append(e["team_return"])
            rw, ph = np.asarray(e["team_rewards"][:450], float), np.asarray(e["phase_indices"][:450])
            stretch[t].append(rw.reshape(6, 75).sum(1))
            for k in range(6):
                kit[t][NAMES[int(ph[75 * k + 5])].split(":")[1]].append(rw[75 * k:75 * k + 75].sum())
    return ({t: np.array([np.mean(v) for v in d.values()]) for t, d in per.items()},
            {t: np.mean(v, 0) for t, v in stretch.items()}, kit)


def ci95(x):
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x))


def style(ax):
    ax.grid(axis="y", color="#DDE2E7", lw=0.65, zorder=0); ax.spines[["top", "right"]].set_visible(False)


SETS = [x for x in SETS if all(os.path.exists(path(x[0], p)) for p in PLANS)]
D = {(s, p): load(s, p) for s, _, _ in SETS for p in PLANS}
os.makedirs(OUT, exist_ok=True)

# main: per plan, three sets, SP hatched behind XP solid
fig, axes = plt.subplots(1, 2, figsize=(7.03, 2.0 + 0.2 * (len(SETS) > 3)), sharey=True)
w = 0.34
for ax, (plan, title) in zip(axes, PLANS.items()):
    for i, (s, name, c) in enumerate(SETS):
        for t in ("SP", "XP"):
            v = D[(s, plan)][0][t]; sp = t == "SP"
            ax.bar(i, v.mean(), w * (1 if sp else 0.62), color="white" if sp else c, edgecolor=c, lw=0.8,
                   hatch="//" if sp else None, zorder=2 if sp else 3)
            ax.errorbar(i + (-0.1 if sp else 0.1), v.mean(), yerr=ci95(v), fmt="none", ecolor="#30343B", elinewidth=0.7,
                        capsize=2.0, zorder=4)
            print(plan, s, t, round(v.mean(), 1), "+-", round(ci95(v), 1))
    ax.set_xticks(range(len(SETS)), [n for _, n, _ in SETS], rotation=20 if len(SETS) > 3 else 0, ha="right" if len(SETS) > 3 else "center")
    ax.set_title(title, fontsize=7.5, color="#30343B", loc="left")
    style(ax)
axes[0].set_ylabel("Episode Return ↑")
h = [plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="#5F6368", hatch="//"), plt.Rectangle((0, 0), 1, 1, color="#5F6368")]
fig.legend(h, ["SP (self-play)", "XP (cross-play)"], ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.08), frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "maptest_main.png"), dpi=300, bbox_inches="tight"); plt.close(fig)

# stretch: rows = plans, columns = sets
fig, axes = plt.subplots(2, len(SETS), figsize=(7.03, 2.9), sharey=True, sharex=True)
for r, (plan, title) in enumerate(PLANS.items()):
    for k, (s, name, c) in enumerate(SETS):
        ax = axes[r, k]; st = D[(s, plan)][1]
        ax.plot(STEP_X, st["XP"], "-", color=c, marker="o", ms=2.2, lw=1.0, label="XP")
        ax.plot(STEP_X, st["SP"], "--", color=c, marker="o", ms=2.2, lw=1.0, mfc="white", label="SP")
        for m in ((2, 4) if plan == "train_test" else range(1, 6)):
            ax.axvspan(75 * m, 75 * (m + 1), color="#F2E6D9", zorder=0, lw=0)
        ax.set_xticks(range(0, 451, 150)); ax.set_xticks(range(0, 451, 75), minor=True); ax.set_xlim(0, 450)
        ax.grid(which="minor", axis="x", color="#DDE2E7", lw=0.65); ax.grid(color="#DDE2E7", lw=0.65); ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        if r == 0:
            ax.set_title(name, fontsize=7.2, pad=3)
    axes[r, 0].set_ylabel(f"{'Train + test' if plan == 'train_test' else 'Test'}\nteam points")
axes[1, len(SETS) // 2].set_xlabel("Step of the episode (points per 75-step stretch; shaded: test kitchens F, G)")
fig.legend([plt.Line2D([0], [0], color="#5F6368", lw=1.0, marker="o", ms=2.2),
            plt.Line2D([0], [0], color="#5F6368", lw=1.0, ls="--", marker="o", ms=2.2, mfc="white")],
           ["XP (cross-play)", "SP (self-play)"], ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.04), frameon=False)
fig.tight_layout(pad=0.3); fig.subplots_adjust(top=0.88)
fig.savefig(os.path.join(OUT, "maptest_stretch.png"), dpi=300, bbox_inches="tight"); plt.close(fig)

# kitchens: train_test plan, points per stretch per kitchen
fig, axes = plt.subplots(1, len(SETS), figsize=(7.03, 1.9), sharey=True)
for ax, (s, name, c) in zip(axes, SETS):
    kit = D[(s, "train_test")][2]
    for i, L in enumerate("ABCDEFG"):
        for t in ("SP", "XP"):
            sp = t == "SP"; v = np.mean(kit[t][L])
            ax.bar(i, v, 0.7 * (1 if sp else 0.62), color="white" if sp else c, edgecolor=c, lw=0.8,
                   hatch="//" if sp else None, zorder=2 if sp else 3)
    ax.axvspan(4.5, 6.5, color="#F2E6D9", zorder=0, lw=0)
    ax.set_xticks(range(7), list("ABCDEFG")); ax.set_title(name, fontsize=7.2, pad=3); style(ax)
axes[0].set_ylabel("Points per 75-step\nstretch (train + test)")
fig.legend(h, ["SP (self-play)", "XP (cross-play)"], ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.1), frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "maptest_kitchens.png"), dpi=300, bbox_inches="tight"); plt.close(fig)
