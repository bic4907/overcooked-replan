"""FCP and its two variants of 11-10 / 11-12, the same check as plot_fcp_reference.py (11-30, user: "지금 베이스라인 중
fcp 개선판이 있지?", "걔도 똑같이 확인해보자"): FCP (11-17, ...-fcp-train, data/eval_cache/v1117/fcp), FCP split (11-10,
best responses 0-4 against population seeds 10-14 and 5-9 against 15-19, so the two halves never share a partner;
fcp_split/alert-20) and FCP zoo (11-12, the whole SP population plus a random partner as likely as the whole population;
zoo/fcpzoo), beside IPPO (v1117/rnn) -- all trained on A + B-E, cross-play on the plan train as evaluated then (24
episodes, 10 seeds, both seat orders, greedy actions). The variants have five sets (no Blackout 2).
Per method: SP / XP per set and over the five sets (the mean over seeds of each seed's value, Welch against IPPO), the
seeds whose SP is below 10 (collapse), for FCP split the XP within a half (shared partners) and across the halves
(zero-shot); the seed x seed tables.
    PYTHONPATH=. python results/family_sets_1103/scripts/plot_fcp_variants.py
Writes reference_1130/fcp_variants_sets.png and fcp_variants_seeds_<method>.png."""
import gzip, json, os, sys

import matplotlib
import matplotlib.patches
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats

sys.path.insert(0, os.path.dirname(__file__))
from plot_fcp_reference import OUT  # noqa: E402  (also sets the figure style)
from plot_single_kitchen_figures import ci95  # noqa: E402

C = "results/family_sets_1103/data/eval_cache"
SETS = [("split_2_family", "Partition 1"), ("split_3_family", "Partition 2"), ("outage_2_family", "Blackout 1"),
        ("distance_2_family", "Inversion 1"), ("distance_3_family", "Inversion 2")]
# label, cache folder of the plan, colour (IPPO / FCP of plot_baselines_1117.py; the variants validated with them)
METHODS = [("IPPO", f"{C}/v1117/rnn", "#2a78d6"), ("FCP", f"{C}/v1117/fcp", "#eb6834"),
           ("FCP split", f"{C}/fcp_split/alert-20", "#1A9E77"), ("FCP zoo", f"{C}/zoo/fcpzoo", "#7B4FB8")]
COLLAPSE = 10


def table(root, s, plan="train"):
    f = os.path.join(root, plan, s, "agent_reward_episodes.json")
    ps = json.load(gzip.open(f + ".gz")) if os.path.exists(f + ".gz") else json.load(open(f))
    m = np.full((10, 10), np.nan)
    for p in ps:
        m[int(p["agent_0_seed"]), int(p["agent_1_seed"])] = np.mean([e["team_return"] for e in p["agent_reward_episodes"]])
    return m


def sp_xp(m, seeds=range(10), partners=None):
    """per seed: SP with itself, XP the mean over both seat orders with the partners (default every other seed)"""
    sp = np.array([m[i, i] for i in seeds])
    xp = np.array([np.mean([(m[i, j] + m[j, i]) / 2 for j in (partners(i) if partners else range(10)) if j != i]) for i in seeds])
    return sp, xp


def main():
    os.makedirs(OUT, exist_ok=True)
    tabs = {lab: {s: table(root, s) for s, _ in SETS} for lab, root, _ in METHODS}
    res = {lab: {s: sp_xp(tabs[lab][s]) for s, _ in SETS} for lab, _, _ in METHODS}
    print(f"collapse: a seed whose SP < {COLLAPSE}")
    for s, name in SETS:
        row = []
        for lab, _, _ in METHODS:
            sp, xp = res[lab][s]
            p = "" if lab == "IPPO" else f" (p {stats.ttest_ind(sp, res['IPPO'][s][0], equal_var=False).pvalue:.2g})"
            row.append(f"{lab} SP {sp.mean():5.1f}{p} XP {xp.mean():5.1f} collapse {int((sp < COLLAPSE).sum())}")
        print(f"{name:12s} " + " | ".join(row))
    for lab, _, _ in METHODS:
        sp = np.mean([res[lab][s][0] for s, _ in SETS], axis=0); xp = np.mean([res[lab][s][1] for s, _ in SETS], axis=0)
        b_sp = np.mean([res["IPPO"][s][0] for s, _ in SETS], axis=0)
        print(f"mean of 5 sets {lab:9s} SP {sp.mean():6.1f} ±{ci95(sp):4.1f}  XP {xp.mean():6.1f} ±{ci95(xp):4.1f}"
              + ("" if lab == "IPPO" else f"  SP vs IPPO Welch p {stats.ttest_ind(sp, b_sp, equal_var=False).pvalue:.2g}"))
    # FCP split: XP inside a half (the same five population seeds) and across the halves (no shared partner)
    half = lambda i: range(5) if i < 5 else range(5, 10)
    other = lambda i: range(5, 10) if i < 5 else range(5)
    for s, name in SETS:
        m = tabs["FCP split"][s]
        _, inside = sp_xp(m, partners=half); _, across = sp_xp(m, partners=other)
        print(f"FCP split {name:12s} XP inside a half {inside.mean():6.1f}  across {across.mean():6.1f}  "
              f"paired t p {stats.ttest_rel(inside, across).pvalue:.2g}")
    # per set bars: SP hatched, XP filled
    fig, ax = plt.subplots(figsize=(7.03, 2.3))
    groups = [("Mean", [s for s, _ in SETS])] + [(name, [s]) for s, name in SETS]
    w = 0.1
    for i, (g, sets) in enumerate(groups):
        for j, ((lab, _, col), kind) in enumerate([(mm, k) for mm in METHODS for k in (0, 1)]):
            v = np.mean([res[lab][s][kind] for s in sets], axis=0)
            pos = i + (j - 3.5) * w
            ax.bar(pos, v.mean(), w * 0.9, color="white" if kind == 0 else col, edgecolor=col, lw=0.8,
                   hatch="//" if kind == 0 else None, zorder=2)
            ax.errorbar(pos, v.mean(), yerr=ci95(v), fmt="none", ecolor="#30343B", elinewidth=0.6, capsize=1.2, zorder=3)
    ax.set_xticks(range(len(groups)), [g for g, _ in groups]); ax.set_ylabel("Score (450 steps, plan train)")
    ax.grid(axis="y", color="#DDE2E7", lw=0.65); ax.spines[["top", "right"]].set_visible(False); ax.set_axisbelow(True)
    handles = [matplotlib.patches.Patch(facecolor="white" if k == 0 else col, edgecolor=col, hatch="//" if k == 0 else None)
               for _, _, col in METHODS for k in (0, 1)]
    fig.legend(handles, [f"{lab} {'SP' if k == 0 else 'XP'}" for lab, _, _ in METHODS for k in (0, 1)], ncol=4,
               loc="upper center", bbox_to_anchor=(0.5, 1.13), frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fcp_variants_sets.png"), dpi=300, bbox_inches="tight"); plt.close(fig)
    # seed x seed tables of each FCP
    for lab, _, col in METHODS[1:]:
        cmap = LinearSegmentedColormap.from_list(lab, ["#ffffff", col, "#1f1f1f"])
        fig, axes = plt.subplots(2, 3, figsize=(7.03, 5.0))
        for ax, (s, name) in zip(axes.flat, SETS):
            m = tabs[lab][s]
            ax.imshow(m, cmap=cmap, vmin=0, vmax=260)
            for i in range(10):
                for j in range(10):
                    ax.text(j, i, f"{m[i, j]:.0f}", ha="center", va="center", fontsize=4.6,
                            color="white" if m[i, j] > 120 else "#30343B")
                ax.add_patch(matplotlib.patches.Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, ec="#30343B", lw=0.7))
            if lab == "FCP split":  # the two halves (separate populations)
                ax.axhline(4.5, color="#30343B", lw=0.6, ls="--"); ax.axvline(4.5, color="#30343B", lw=0.6, ls="--")
            ax.set_xticks(range(10)); ax.set_yticks(range(10)); ax.tick_params(length=0, labelsize=5.8)
            ax.set_title(name, fontsize=7.2, pad=3)
            ax.set_xlabel("seed in seat 1", fontsize=6.5, labelpad=1); ax.set_ylabel("seed in seat 0", fontsize=6.5, labelpad=1)
            for sp in ax.spines.values():
                sp.set_visible(False)
        axes.flat[-1].axis("off")
        fig.suptitle(f"{lab}: plan train, seed x seed (diagonal outlined = SP)", fontsize=7.5, y=1.0)
        fig.tight_layout()
        fn = f"fcp_variants_seeds_{lab.lower().replace(' ', '_')}.png"
        fig.savefig(os.path.join(OUT, fn), dpi=300, bbox_inches="tight"); plt.close(fig)
    print("written:", OUT)


if __name__ == "__main__":
    main()
