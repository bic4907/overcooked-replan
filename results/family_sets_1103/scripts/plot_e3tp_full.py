"""The original E3T at each epsilon vs IPPO, all trained on every kitchen (11-28, user: "e3t 결과 먼저 나와서 일단
보여줘야 한다"): sampled cross-play on the plan "all" (e3tp_eval_chain_1128b.sh, 24 episodes, 10 seeds, both seat orders).
Per group (the mean over the six sets, then each set) eight bars: per method SP (a seed with itself, hatched) and XP (a
seed with every other seed, filled), the mean over the 10 seeds of each seed's value (all_kitchen / over_sets of
plot_single_kitchen_figures.py), 95 % CI (1.96 s / sqrt n). Tests (Welch over seeds) are printed by e3tp_vs_ippo_full.py.
    PYTHONPATH=. python results/family_sets_1103/scripts/plot_e3tp_full.py
Writes single_kitchen_figures/e3tp_full/{mean,sets,epsilon_mean,epsilon_sets}.png."""
import os, sys

import matplotlib
import matplotlib.patches
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from plot_single_kitchen_figures import SETS, all_kitchen, ci95, over_sets  # noqa: E402

HERE = "results/family_sets_1103"
ROOT = os.path.join(HERE, "data", "eval_cache", "single_kitchen")
OUT = os.path.join(HERE, "single_kitchen_figures", "e3tp_full")
# IPPO / E3T colours of plot_baselines_1117.py; the other epsilons in fixed order (validate_palette.js: all checks pass,
# adjacent and all pairs)
METHODS = [("IPPO", "rnn", "#2a78d6"), ("E3T ε=0", "e3tp00", "#B03A2E"), ("E3T ε=0.1", "e3tp01", "#1A9E77"), ("E3T ε=0.3", "e3tp03", "#D98C1F"),
           ("E3T ε=0.5", "e3tp05", "#9B59B6")]
KINDS = ("sp", "xp")
plt.rcParams.update({"font.family": "serif", "font.serif": ["Linux Libertine O", "Libertinus Serif", "DejaVu Serif"],
                     "font.size": 7.2, "axes.labelsize": 7.2, "xtick.labelsize": 6.9, "ytick.labelsize": 6.9,
                     "legend.fontsize": 7.5, "axes.edgecolor": "#98A1AA", "xtick.color": "#98A1AA", "ytick.color": "#98A1AA",
                     "xtick.labelcolor": "#30343B", "ytick.labelcolor": "#30343B", "hatch.linewidth": 0.5,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5})


def draw(groups, res, name, size):
    fig, ax = plt.subplots(figsize=size)
    w = 0.08
    for i, (g, sets) in enumerate(groups):
        for j, ((_, m, col), kind) in enumerate([(mm, k) for mm in METHODS for k in KINDS]):
            v = over_sets({s: res[m][s][kind] for s in sets})
            pos = i + (j - (2 * len(METHODS) - 1) / 2) * w
            ax.bar(pos, v.mean(), w * 0.9, color="white" if kind == "sp" else col, edgecolor=col, lw=0.8,
                   hatch="//" if kind == "sp" else None, zorder=2)
            ax.errorbar(pos, v.mean(), yerr=ci95(v), fmt="none", ecolor="#30343B", elinewidth=0.6, capsize=1.2, zorder=3)
    ax.set_xticks(range(len(groups)), [g for g, _ in groups])
    ax.set_ylabel("Score (450 steps, plan all)")
    ax.grid(axis="y", color="#DDE2E7", lw=0.65); ax.spines[["top", "right"]].set_visible(False); ax.set_axisbelow(True)
    handles = [matplotlib.patches.Patch(facecolor="white" if k == "sp" else col, edgecolor=col, hatch="//" if k == "sp" else None)
               for _, _, col in METHODS for k in KINDS]
    labels = [f"{lab} {k.upper()}" for lab, _, _ in METHODS for k in KINDS]
    fig.legend(handles, labels, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.12), frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, name), dpi=300, bbox_inches="tight"); plt.close(fig)


def draw_mean(res, sets, name, size):
    """11-30 (user: "그래프로 그려줘"): the six-set mean, one group per method, SP hatched / XP filled in its colour."""
    fig, ax = plt.subplots(figsize=size)
    w = 0.36
    for i, (_, m, col) in enumerate(METHODS):
        for j, kind in enumerate(KINDS):
            v = over_sets({s: res[m][s][kind] for s in sets})
            pos = i + (j - 0.5) * w
            ax.bar(pos, v.mean(), w * 0.9, color="white" if kind == "sp" else col, edgecolor=col, lw=0.8,
                   hatch="//" if kind == "sp" else None, zorder=2)
            ax.errorbar(pos, v.mean(), yerr=ci95(v), fmt="none", ecolor="#30343B", elinewidth=0.6, capsize=1.5, zorder=3)
            ax.text(pos, v.mean() + ci95(v) + 2, f"{v.mean():.0f}", ha="center", va="bottom", fontsize=6.2, color="#30343B")
    ax.set_xticks(range(len(METHODS)), [lab.replace("E3T ", "E3T\n") for lab, _, _ in METHODS])
    ax.set_ylabel("Score, mean of 6 sets")
    ax.grid(axis="y", color="#DDE2E7", lw=0.65); ax.spines[["top", "right"]].set_visible(False); ax.set_axisbelow(True)
    handles = [matplotlib.patches.Patch(facecolor="white", edgecolor="#5d6762", hatch="//"),
               matplotlib.patches.Patch(facecolor="#5d6762", edgecolor="#5d6762")]
    fig.legend(handles, ["SP (seed with itself)", "XP (other seeds)"], ncol=2, loc="upper center",
               bbox_to_anchor=(0.5, 1.08), frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, name), dpi=300, bbox_inches="tight"); plt.close(fig)


EPS = [(0.0, "e3tp00"), (0.1, "e3tp01"), (0.3, "e3tp03"), (0.5, "e3tp05")]
E3T_COL, IPPO_COL = "#1A9E77", "#2a78d6"


def trend(ax, res, sets, title):
    """E3T SP (dashed, open) and XP (solid, filled) against epsilon; IPPO's SP / XP as flat lines with their 95 % CI."""
    x = [e for e, _ in EPS]
    for kind, ls, face in (("sp", "--", "white"), ("xp", "-", E3T_COL)):
        v = [over_sets({s: res[m][s][kind] for s in sets}) for _, m in EPS]
        ax.errorbar(x, [a.mean() for a in v], yerr=[ci95(a) for a in v], color=E3T_COL, ls=ls, lw=1.0, marker="o", ms=3.2,
                    mfc=face, mec=E3T_COL, mew=0.8, elinewidth=0.6, capsize=1.5, zorder=3)
        b = over_sets({s: res["rnn"][s][kind] for s in sets})
        ax.axhline(b.mean(), color=IPPO_COL, ls=ls, lw=0.9, zorder=2)
        ax.axhspan(b.mean() - ci95(b), b.mean() + ci95(b), color=IPPO_COL, alpha=0.10, lw=0, zorder=1)
    ax.set_xticks(x, ["0", "0.1", "0.3", "0.5"]); ax.set_title(title, fontsize=7.2, pad=3)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color="#DDE2E7", lw=0.65); ax.spines[["top", "right"]].set_visible(False); ax.set_axisbelow(True)


def trend_legend(fig, y):
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=E3T_COL, ls="--", marker="o", mfc="white", ms=3.2, lw=1.0),
               Line2D([], [], color=E3T_COL, ls="-", marker="o", ms=3.2, lw=1.0),
               Line2D([], [], color=IPPO_COL, ls="--", lw=0.9), Line2D([], [], color=IPPO_COL, ls="-", lw=0.9)]
    fig.legend(handles, ["E3T SP", "E3T XP", "IPPO SP", "IPPO XP"], ncol=4, loc="upper center", bbox_to_anchor=(0.5, y),
               frameon=False)


def main():
    os.makedirs(OUT, exist_ok=True)
    res = {m: {s: all_kitchen(None, s, os.path.join(ROOT, f"{m}-full"), "all_sampled") for s, _ in SETS} for _, m, _ in METHODS}
    missing = [f"{m}:{s}" for m in res for s, v in res[m].items() if v is None]
    if missing:
        print("missing:", " ".join(missing)); return
    every = tuple(s for s, _ in SETS)
    draw_mean(res, every, "mean.png", (3.349, 2.2))
    draw([("Mean", every)] + [(name, (s,)) for s, name in SETS], res, "sets.png", (7.03, 2.2))
    # 11-30: the score against the partner noise epsilon, the six-set mean and each set
    fig, ax = plt.subplots(figsize=(3.349, 2.2))
    trend(ax, res, every, "Mean of 6 sets")
    ax.set_xlabel("E3T partner noise ε"); ax.set_ylabel("Score (450 steps, plan all)")
    trend_legend(fig, 1.1)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "epsilon_mean.png"), dpi=300, bbox_inches="tight"); plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(7.03, 3.4))
    for ax, (s, name) in zip(axes.flat, SETS):
        trend(ax, res, (s,), name)
    for ax in axes[1]:
        ax.set_xlabel("E3T partner noise ε")
    for ax in axes[:, 0]:
        ax.set_ylabel("Score")
    trend_legend(fig, 1.04)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "epsilon_sets.png"), dpi=300, bbox_inches="tight"); plt.close(fig)
    print("written:", OUT)


if __name__ == "__main__":
    main()
