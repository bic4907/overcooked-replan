"""The baselines of plot_baselines_1117.py per 75-step stretch (11-19, user: results per phase): team points in each of
the six stretches of the 450-step evaluation episodes, mean over the six sets, one panel per evaluation plan (train /
train + test / test), one line per method, BR (heuristic) and ORACLE of the same plan dashed. A seed's value is its
mean over the six sets; 95 % CI over the seeds. A method is drawn in a plan only once all six sets are evaluated there
(10 seeds). In train + test the 3rd and 5th stretches are the test kitchens F, G; in test every stretch after A.
H0 is left out: its partner JSONs keep episode returns only.
Reads the per-method caches of plot_baselines_1117.py (data/eval_cache/v1117/, fetched there and here) and
{oracle,greedy}_plans.json. Writes baselines/stretch_1117_xp.png and stretch_1117_sp.png. Text width 7.03 in.
    python results/family_sets_1103/scripts/plot_baselines_stretch_1117.py
"""
import gzip
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
import wandb

HERE = "results/family_sets_1103"; OUT = os.path.join(HERE, "baselines"); CACHE = os.path.join(HERE, "data", "eval_cache", "v1117")
E = "cilab-overcooked"; P = "overcooked-v3-palette-1103-eval-"
SETS = ["split_2_family", "split_3_family", "outage_2_family", "outage_3_family", "distance_2_family", "distance_3_family"]
PLANS = {"train": "Train: A + B-E", "train_test": "Train + test: A x F y G z", "test": "Test: A F G F G F / A G F G F G"}
# the order and colours of plot_baselines_1117.py
METH = {"rnn": ("IPPO", "#2a78d6"), "fcp": ("FCP", "#eb6834"), "e3t": ("E3T", "#1A9E77"),
        "upd": ("UPD", "#7B4FB8"), "pbt": ("PBT", "#C2378B"), "mep": ("MEP", "#B08900")}
STEP_X = 1 + np.arange(6)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Linux Libertine O", "Libertinus Serif", "DejaVu Serif"],
                     "pdf.fonttype": 42, "font.size": 7.2, "axes.labelsize": 7.2, "xtick.labelsize": 6.9,
                     "ytick.labelsize": 6.9, "legend.fontsize": 7.5, "axes.edgecolor": "#98A1AA",
                     "axes.linewidth": 0.6, "xtick.color": "#98A1AA", "ytick.color": "#98A1AA",
                     "xtick.labelcolor": "#30343B", "ytick.labelcolor": "#30343B", "xtick.major.size": 2.5,
                     "ytick.major.size": 2.5})


def fetch(m):
    """As plot_baselines_1117.fetch: each finished <m>_selfplay_<set>_<plan> run's pair episodes into CACHE."""
    project = P + m
    try:
        runs = list(wandb.Api(timeout=180).runs(f"{E}/{project}", per_page=300))
    except ValueError:
        return
    for r in runs:
        parts = r.name.split("_selfplay_")
        if r.state != "finished" or len(parts) != 2 or parts[0] != m:
            continue
        plan = r.config.get("run_label") or r.config.get("run-label")
        s = (r.config.get("source_config") or {}).get("ENV_KWARGS.pool_maps")
        f = os.path.join(CACHE, m, plan or "", s or "", "agent_reward_episodes.json.gz")
        if plan not in PLANS or not s or os.path.exists(f):
            continue
        arts = [a for a in r.logged_artifacts() if a.type == "crossplay-evaluation" and f"/{project}/" in a.qualified_name]
        if arts:
            arts[-1].download(root=os.path.dirname(f))


def stretch_per_seed(m, plan, s):
    """{'SP'|'XP': {seed: mean points per stretch (6,)}}, or None before the set is evaluated."""
    f = os.path.join(CACHE, m, plan, s, "agent_reward_episodes.json.gz")
    if not os.path.exists(f):
        return None
    rows = {"SP": defaultdict(list), "XP": defaultdict(list)}
    for p in json.load(gzip.open(f)):
        kind = "SP" if p["agent_0_seed"] == p["agent_1_seed"] else "XP"
        for ep in p["agent_reward_episodes"]:
            points = np.asarray(ep["team_rewards"][:450], dtype=float).reshape(6, 75).sum(1)
            for seed in {p["agent_0_seed"], p["agent_1_seed"]}:
                rows[kind][seed].append(points)
    return {k: {seed: np.mean(v, 0) for seed, v in d.items()} for k, d in rows.items()}


def method_curve(m, plan, kind):
    """(mean, CI half-width) per stretch over the seeds, each seed's mean over the six sets; None unless all six."""
    per_set = [stretch_per_seed(m, plan, s) for s in SETS]
    if any(d is None for d in per_set):
        return None
    seeds = set.intersection(*(set(d[kind]) for d in per_set))
    if len(seeds) < 2:
        return None
    v = np.array([np.mean([d[kind][seed] for d in per_set], 0) for seed in sorted(seeds)])
    half = stats.t.ppf(0.975, len(v) - 1) * v.std(0, ddof=1) / np.sqrt(len(v))
    return v.mean(0), half, len(v)


for m in METH:
    fetch(m)
oracle = json.load(open(os.path.join(HERE, "oracle_plans.json")))
greedy = json.load(open(os.path.join(HERE, "greedy_plans.json")))
summary = {}
for kind, suffix, title in (("XP", "xp", "XP (same method, other seeds)"), ("SP", "sp", "SP (with itself)")):
    fig, axes = plt.subplots(1, 3, figsize=(7.03, 2.2), sharey=True)
    for ax, (plan, name) in zip(axes, PLANS.items()):
        for m, (label, color) in METH.items():
            c = method_curve(m, plan, kind)
            if c is None:
                continue
            mean, half, n = c
            summary[f"{kind}/{plan}/{m}"] = {"mean": [round(x, 2) for x in mean], "ci": [round(x, 2) for x in half], "n": n}
            ax.plot(STEP_X, mean, color=color, lw=1.2, marker="o", ms=2.5, label=label)
            ax.fill_between(STEP_X, mean - half, mean + half, color=color, alpha=0.15, lw=0)
        for ref, label, color in ((greedy, "BR (heuristic)", "#3C4043"), (oracle, "Oracle", "#3C4043")):
            curve = np.mean([ref[plan][s]["stretch"] for s in SETS], 0)
            ax.plot(STEP_X, curve, color=color, lw=0.9, ls="--" if label == "Oracle" else ":", label=label)
        if plan == "train_test":
            for x in (3, 5):
                ax.axvspan(x - 0.5, x + 0.5, color="#E8EAED", lw=0, zorder=0)
        elif plan == "test":
            ax.axvspan(1.5, 6.5, color="#E8EAED", lw=0, zorder=0)
        ax.set_title(name, fontsize=7.2)
        ax.set_xticks(STEP_X, ["A", "2", "3", "4", "5", "6"])
        ax.set_xlabel("75-step stretch")
        ax.grid(axis="y", color="#DADCE0", lw=0.5)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel(f"Team points per stretch\n{title}")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, f"stretch_1117_{suffix}.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
json.dump(summary, open(os.path.join(HERE, "data", "baselines_stretch_1117.json"), "w"), indent=1)
print(json.dumps({k: v["mean"] for k, v in summary.items()}, indent=0))
