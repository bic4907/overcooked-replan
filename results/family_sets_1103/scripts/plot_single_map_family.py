"""Each kitchen alone, by map family (11-27, user: "그래프로 그려줘", "일단 맵 패밀리 별로", "sp 기준으로 ippo/e3t 비교"):
the single-kitchen specialists (IPPO, E3T) on the kitchen they were trained on, sampled actions
(single_kitchen_eval.py --plan single --stochastic, 4 episodes a pair), SP (a seed with itself). Per seed the mean over
the family's two sets x seven kitchens; bars the mean over the five seeds, 95 % CI (1.96 s / sqrt n); Welch over seeds.
    python results/family_sets_1103/scripts/plot_single_map_family.py
Writes single_kitchen_figures/single_map/{family,sets}.png and data/single_map_family.json (SP and XP)."""
import json, os

import matplotlib
import matplotlib.patches
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

HERE = "results/family_sets_1103"; R = os.path.join(HERE, "single_kitchen_30m")
OUT = os.path.join(HERE, "single_kitchen_figures", "single_map")
FAMILIES = [("Partition", ("split_2_family", "split_3_family")), ("Blackout", ("outage_2_family", "outage_3_family")),
            ("Inversion", ("distance_2_family", "distance_3_family"))]
METHODS = [("IPPO", "ippo", "#2a78d6"), ("E3T", "e3t", "#1A9E77")]  # colours of plot_baselines_1117.py
plt.rcParams.update({"font.family": "serif", "font.serif": ["Linux Libertine O", "Libertinus Serif", "DejaVu Serif"],
                     "font.size": 7.2, "axes.labelsize": 7.2, "xtick.labelsize": 6.9, "ytick.labelsize": 6.9,
                     "legend.fontsize": 7.5, "axes.edgecolor": "#98A1AA", "xtick.color": "#98A1AA", "ytick.color": "#98A1AA",
                     "xtick.labelcolor": "#30343B", "ytick.labelcolor": "#30343B", "hatch.linewidth": 0.5,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5})


def per_seed(folder, sets, sp=True):
    """{seed: mean over the sets' kitchens} -- SP the seed with itself; XP (11-27, user: "xp도 넣어라") the seed in either
    seat with every other seed"""
    acc = {}
    for s in sets:
        for pairs in json.load(open(os.path.join(R, folder, "single_sampled", f"{s}.json")))["kitchens"].values():
            for p, v in pairs.items():
                i, j = p.split("-")
                if (i == j) != sp:
                    continue
                for k in {int(i), int(j)}:
                    acc.setdefault(k, []).append(np.mean(v))
    return np.array([np.mean(acc[k]) for k in sorted(acc)])


def ci95(x):
    return 1.96 * np.std(x, ddof=1) / np.sqrt(len(x))


SETS = [("Partition 1", ("split_2_family",)), ("Partition 2", ("split_3_family",)), ("Blackout 1", ("outage_2_family",)),
        ("Blackout 2", ("outage_3_family",)), ("Inversion 1", ("distance_2_family",)), ("Inversion 2", ("distance_3_family",))]
KINDS = (("SP", True), ("XP", False))


def draw(groups, name, size, report):
    """Per group four bars: IPPO SP, IPPO XP, E3T SP, E3T XP (11-27 user: SP hatched, XP filled, as summary_1117)."""
    fig, ax = plt.subplots(figsize=size)
    w = 0.2
    for i, (g, sets) in enumerate(groups):
        x = {}
        for j, ((m, folder, col), (kind, sp)) in enumerate([(mm, kk) for mm in METHODS for kk in KINDS]):
            x[(m, kind)] = v = per_seed(folder, sets, sp)
            pos = i + (j - 1.5) * w
            ax.bar(pos, v.mean(), w * 0.9, color="white" if sp else col, edgecolor=col, lw=0.8,
                   hatch="//" if sp else None, zorder=2)
            ax.errorbar(pos, v.mean(), yerr=ci95(v), fmt="none", ecolor="#30343B", elinewidth=0.6, capsize=1.5, zorder=3)
        report[g] = {}
        for kind, _ in KINDS:
            a, b = x[("IPPO", kind)], x[("E3T", kind)]
            p = float(stats.ttest_ind(a, b, equal_var=False).pvalue)
            report[g][kind] = {"IPPO": float(a.mean()), "E3T": float(b.mean()), "ci95": [float(ci95(a)), float(ci95(b))],
                               "n": [len(a), len(b)], "p_welch": p}
            print(f"{g:12s} {kind}  IPPO {a.mean():6.1f} ±{ci95(a):5.1f}  E3T {b.mean():6.1f} ±{ci95(b):5.1f}  "
                  f"diff {b.mean() - a.mean():+6.1f}  Welch p {p:.2g}")
    ax.set_xticks(range(len(groups)), [g for g, _ in groups])
    ax.set_ylabel("Score (single kitchen)")
    ax.grid(axis="y", color="#DDE2E7", lw=0.65); ax.spines[["top", "right"]].set_visible(False); ax.set_axisbelow(True)
    handles = [matplotlib.patches.Patch(facecolor="white" if sp else col, edgecolor=col, hatch="//" if sp else None)
               for _, _, col in METHODS for _, sp in KINDS]
    labels = [f"{m} {kind}" for m, _, _ in METHODS for kind, _ in KINDS]
    fig.legend(handles, labels, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.07), frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, name), dpi=300, bbox_inches="tight"); plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    report = {}
    # 11-27 (user: "mean도 가져와"): the mean over all six sets (42 kitchens) per seed
    draw([("Mean (6 sets)", tuple(s for _, sets in SETS for s in sets))], "mean.png", (3.349, 2.0), report)
    draw(FAMILIES, "family.png", (3.349 * 1.25, 2.0), report)  # by map family
    draw(SETS, "sets.png", (7.03, 2.1), report)  # 11-27 (user: "맵별로 6개로 보여줘"): per set
    for old in ("sp_family.png", "sp_sets.png"):  # the SP-only versions of before
        if os.path.exists(os.path.join(OUT, old)):
            os.remove(os.path.join(OUT, old))
    json.dump(report, open(os.path.join(HERE, "data", "single_map_family.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
