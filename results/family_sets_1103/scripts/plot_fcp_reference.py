"""FCP as it was trained and evaluated before the 11-27 rules, for reference (11-30, user: "참고용 결과로 제시해줘. 기존 세팅
해서 fcp 결과만 맵별로 sp/xp", "결과는 있고 수치로 그래프만 뽑아주면 된다"): the FCP trained on A + B-E (11-17, ...-alert-20-
fcp-train, BR LR 7e-4 / GAE 0.9 of then), its 11-17 cross-play (data/eval_cache/v1117/fcp/<plan>/<set>, 24 episodes,
10 seeds, both seat orders, greedy actions as evaluated then). Per plan one panel; per group (the mean over the six sets,
then each set) SP (a seed with itself, hatched) and XP (a seed with every other seed, filled), the mean over the seeds
of each seed's value (all_kitchen / over_sets of plot_single_kitchen_figures.py), 95 % CI (1.96 s / sqrt n).
    PYTHONPATH=. python results/family_sets_1103/scripts/plot_fcp_reference.py
Writes reference_1130/fcp_v1117.png (three plans), fcp_v1117_train.png (train only) and fcp_v1117_train_seeds.png (the
seed x seed tables of train) and prints the numbers."""
import os, sys

import matplotlib
import matplotlib.patches
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from plot_single_kitchen_figures import SETS, all_kitchen, ci95, over_sets  # noqa: E402

HERE = "results/family_sets_1103"
ROOT = os.path.join(HERE, "data", "eval_cache", "v1117", "fcp")
OUT = os.path.join(HERE, "reference_1130")
COL = "#eb6834"  # FCP in plot_baselines_1117.py
PLANS = [("train", "train (A + B–E)"), ("train_test", "train + test (A × F y G z)"), ("test", "test (A F G F G F)")]
plt.rcParams.update({"font.family": "serif", "font.serif": ["Linux Libertine O", "Libertinus Serif", "DejaVu Serif"],
                     "font.size": 7.2, "axes.labelsize": 7.2, "xtick.labelsize": 6.9, "ytick.labelsize": 6.9,
                     "legend.fontsize": 7.5, "axes.edgecolor": "#98A1AA", "xtick.color": "#98A1AA", "ytick.color": "#98A1AA",
                     "xtick.labelcolor": "#30343B", "ytick.labelcolor": "#30343B", "hatch.linewidth": 0.5,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5})


def main():
    os.makedirs(OUT, exist_ok=True)
    draw(PLANS, "fcp_v1117.png")
    draw(PLANS[:1], "fcp_v1117_train.png")  # 11-30 (user: "train 결과만 보여줌면 된다")
    seed_tables("train", "fcp_v1117_train_seeds.png")  # 11-30 (user: "시드별 표로 보여줄래?")


def seed_tables(plan, name):
    """Per set the 10 x 10 table of mean team returns, row the seed in seat 0, column the seed in seat 1 (the diagonal,
    outlined, is SP), on a one-hue sequential scale from white to FCP orange."""
    import gzip, json
    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("fcp", ["#ffffff", "#f7c3a8", COL, "#8f3511"])
    fig, axes = plt.subplots(2, 3, figsize=(7.03, 5.0))
    for ax, (s, title) in zip(axes.flat, SETS):
        f = os.path.join(ROOT, plan, s, "agent_reward_episodes.json")
        ps = json.load(gzip.open(f + ".gz")) if os.path.exists(f + ".gz") else json.load(open(f))
        m = np.full((10, 10), np.nan)
        for p in ps:
            m[int(p["agent_0_seed"]), int(p["agent_1_seed"])] = np.mean([e["team_return"] for e in p["agent_reward_episodes"]])
        ax.imshow(m, cmap=cmap, vmin=0, vmax=200)
        for i in range(10):
            for j in range(10):
                ax.text(j, i, f"{m[i, j]:.0f}", ha="center", va="center", fontsize=4.6,
                        color="white" if m[i, j] > 120 else "#30343B")
            ax.add_patch(matplotlib.patches.Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, ec="#30343B", lw=0.7))
        ax.set_xticks(range(10)); ax.set_yticks(range(10))
        ax.tick_params(length=0, labelsize=5.8)
        ax.set_title(title, fontsize=7.2, pad=3)
        ax.set_xlabel("seed in seat 1", fontsize=6.5, labelpad=1); ax.set_ylabel("seed in seat 0", fontsize=6.5, labelpad=1)
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, name), dpi=300, bbox_inches="tight"); plt.close(fig)
    print("written:", os.path.join(OUT, name))


def draw(plans, name):
    every = tuple(s for s, _ in SETS)
    groups = [("Mean", every)] + [(name, (s,)) for s, name in SETS]
    fig, axes = plt.subplots(len(plans), 1, figsize=(7.03, 1.75 * len(plans) + 0.25 * (len(plans) == 1)), sharex=True,
                             squeeze=False)
    axes = axes[:, 0]
    w = 0.36
    for ax, (plan, title) in zip(axes, plans):
        res = {s: all_kitchen(None, s, ROOT, plan) for s, _ in SETS}
        missing = [s for s, v in res.items() if v is None]
        if missing:
            print(plan, "missing:", missing); continue
        print(f"== {plan}")
        for i, (g, sets) in enumerate(groups):
            row = []
            for j, kind in enumerate(("sp", "xp")):
                v = over_sets({s: res[s][kind] for s in sets})
                pos = i + (j - 0.5) * w
                ax.bar(pos, v.mean(), w * 0.9, color="white" if kind == "sp" else COL, edgecolor=COL, lw=0.8,
                       hatch="//" if kind == "sp" else None, zorder=2)
                ax.errorbar(pos, v.mean(), yerr=ci95(v), fmt="none", ecolor="#30343B", elinewidth=0.6, capsize=1.5, zorder=3)
                ax.text(pos, v.mean() + ci95(v) + 3, f"{v.mean():.0f}", ha="center", va="bottom", fontsize=6.0, color="#30343B")
                row.append(f"{kind.upper()} {v.mean():6.1f} ±{ci95(v):4.1f}")
            print(f"  {g:12s} " + "   ".join(row) + f"   (n {len(v)})")
        ax.set_title(title, fontsize=7.2, pad=3, loc="left")
        ax.set_ylabel("Score (450 steps)")
        ax.set_ylim(0, None); ax.margins(y=0.12)
        ax.grid(axis="y", color="#DDE2E7", lw=0.65); ax.spines[["top", "right"]].set_visible(False); ax.set_axisbelow(True)
    axes[-1].set_xticks(range(len(groups)), [g for g, _ in groups])
    handles = [matplotlib.patches.Patch(facecolor="white", edgecolor=COL, hatch="//"), matplotlib.patches.Patch(facecolor=COL, edgecolor=COL)]
    fig.legend(handles, ["FCP SP (seed with itself)", "FCP XP (other seeds)"], ncol=2, loc="upper center",
               bbox_to_anchor=(0.5, 1.03 if len(plans) > 1 else 1.1), frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, name), dpi=300, bbox_inches="tight"); plt.close(fig)
    print("written:", os.path.join(OUT, name))


if __name__ == "__main__":
    main()
