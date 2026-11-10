"""Palette 1103 results in the paper's Figure 5 form (11-05): cross-play (XP; self-play SP in the *_sp files) episode return of the IPPO-RNN models
per alert condition (no alert, 5, 10, 15, 20 steps, random 5-20) on the three evaluations of the models trained on
A + B-E (train: A + B-E, train_test: F and G 3rd and 5th, test: F and G only), with 95 % confidence intervals over
the 10 training seeds and the ORACLE of the same plan as a black tick. Two figures, SP and XP overlaid (alert_sweep/):
  paper_alert_main_spxp  -- mean over the six family sets (per seed index the mean of its six sets' runs)
  paper_alert_sets_spxp  -- one panel per evaluation, the six sets side by side
Inputs: each finished eval run's crossplay-matrix artifact (agent_reward_episodes.json.gz, cached under data/eval_cache/)
and oracle_plans.json. Text width 7.03 in.
    python results/family_sets_1103/scripts/plot_palette_main.py
"""
import gzip
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import wandb

HERE = "results/family_sets_1103"
DATA = os.path.join(HERE, "data")
CACHE = os.path.join(DATA, "eval_cache")
OUT = os.path.join(HERE, "alert_sweep")
CONDS = ["alert-00", "alert-05", "alert-10", "alert-15", "alert-20", "alert-rd"]
COND_NAMES = ["No alert", "5 steps", "10 steps", "15 steps", "20 steps", "Random 5-20"]
# a single-hue ramp for the alert length, random apart in orange
COLORS = ["#C6DBEF", "#9ECAE1", "#6BAED6", "#3182BD", "#08519C", "#E6550D"]
PLANS = ["train", "train_test", "test"]
PLAN_NAMES = ["Train (A + B-E)", "Train + test (F, G 3rd and 5th)", "Test (F, G only)"]
SETS = ["split_2_family", "split_3_family", "outage_2_family", "outage_3_family", "distance_2_family", "distance_3_family"]
SET_NAMES = ["Partition 1", "Partition 2", "Blackout 1", "Blackout 2", "Inversion 1", "Inversion 2"]
plt.rcParams.update({"font.family": "serif", "font.serif": ["Linux Libertine O", "Libertinus Serif", "DejaVu Serif"],
                     "pdf.fonttype": 42, "font.size": 7.2, "axes.labelsize": 7.2, "xtick.labelsize": 6.9,
                     "ytick.labelsize": 6.9, "legend.fontsize": 7.5, "axes.edgecolor": "#98A1AA",
                     "xtick.color": "#98A1AA", "ytick.color": "#98A1AA", "xtick.labelcolor": "#30343B",
                     "ytick.labelcolor": "#30343B", "xtick.major.size": 2.5, "ytick.major.size": 2.5})


def seed_scores(path):
    """{'XP'|'SP': {seed: mean team return of the pairs it is in}} -- SP a seed with itself, XP with every other."""
    per = {"XP": defaultdict(list), "SP": defaultdict(list)}
    for pair in json.load(gzip.open(path)):
        ret = [ep["team_return"] for ep in pair["agent_reward_episodes"]]
        for seed in {pair["agent_0_seed"], pair["agent_1_seed"]}:
            per[pair["pair_type"]][seed].extend(ret)
    return {k: {s: float(np.mean(v)) for s, v in d.items()} for k, d in per.items()}


def load():
    api = wandb.Api(timeout=120)
    data = {}  # (cond, plan, set) -> {seed: xp}
    for cond in CONDS:
        for run in api.runs(f"cilab-overcooked/overcooked-v3-palette-1103-{cond}-eval", per_page=100):
            plan = run.config.get("run_label")
            set_ = (run.config.get("source_config") or {}).get("ENV_KWARGS.pool_maps")
            if run.state != "finished" or plan not in PLANS or set_ not in SETS:
                continue
            root = os.path.join(CACHE, cond, plan, set_)
            f = os.path.join(root, "agent_reward_episodes.json.gz")
            if not os.path.exists(f):
                art = next(a for a in run.logged_artifacts() if a.name.startswith("crossplay-matrix"))
                art.download(root=root)
            data[(cond, plan, set_)] = seed_scores(f)
    return data


def ci95(x):
    x = np.asarray(x)
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


def style(ax):
    ax.grid(axis="y", color="#DDE2E7", lw=0.65, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)


data = load()
oracle = json.load(open(os.path.join(HERE, "oracle_plans.json")))
# XP and SP means over the six sets (the one-metric figures were dropped 11-05: the SP + XP figures below hold both)
for kind in ("XP", "SP"):

    # main: mean over the six sets, per seed index
    values = []
    for plan in PLANS:
        row = []
        for cond in CONDS:
            cells = [data[(cond, plan, s)][kind] if (cond, plan, s) in data else None for s in SETS]
            if any(c is None for c in cells):
                row.append(None)
                continue
            seeds = sorted(set.intersection(*(set(c) for c in cells)))
            row.append(np.array([np.mean([c[k] for c in cells]) for k in seeds]))
        values.append(row)
    orc = [np.mean([oracle[p][s]["total"] for s in SETS]) for p in PLANS]

    # the numbers behind the main figure
    summary = {plan: {cond: (None if v is None else {"mean": float(v.mean()), "ci95": float(ci95(v)), "seeds": len(v)})
                      for cond, v in zip(CONDS, row)} for plan, row in zip(PLANS, values)}
    summary["oracle"] = dict(zip(PLANS, map(float, orc)))
    json.dump(summary, open(os.path.join(DATA, f"alert_sweep_means_{kind}.json"), "w"), indent=1)
    for plan, row in zip(PLANS, values):
        print(kind, plan, "  ".join(f"{c} {v.mean():.1f}±{ci95(v):.1f}" if v is not None else f"{c} -" for c, v in zip(CONDS, row)))


# 11-05 (user): SP and XP in one figure in the paper's form, the two overlaid at one position per condition: SP an
# outlined hatched bar behind, XP the solid bar in front; Figure 5 bar width 0.105 in, gap 0.013 in.
def bars_spxp(ax, groups, sp, xp, oracle, axes_width_in=6.4):
    """sp/xp[g][c] = per-seed array or None."""
    n = len(CONDS)
    per_unit = axes_width_in / len(groups)  # inches per x unit
    w, gap = 0.105 / per_unit, 0.013 / per_unit
    x = np.arange(len(groups))
    for c in range(n):
        off = (c - (n - 1) / 2) * (w + gap)
        for metric, vals_ in (("SP", sp), ("XP", xp)):
            vals = [np.mean(vals_[g][c]) if vals_[g][c] is not None else np.nan for g in range(len(groups))]
            errs = [ci95(vals_[g][c]) if vals_[g][c] is not None else 0 for g in range(len(groups))]
            if metric == "SP":
                ax.bar(x + off, vals, w, color="white", edgecolor=COLORS[c], linewidth=0.7, hatch="//", zorder=3)
            else:
                ax.bar(x + off, vals, w, color=COLORS[c], edgecolor=COLORS[c], linewidth=0.7, zorder=4)
            ax.errorbar(x + off, vals, yerr=errs, fmt="none", ecolor="#30343B", elinewidth=0.7, capsize=2.0,
                        zorder=5)
    half = (n / 2) * (w + gap) + 0.03
    for xi, o in zip(x, oracle):
        if o is not None:
            ax.hlines(o, xi - half, xi + half, color="#30343B", lw=1.1, zorder=6)
    ax.set_xticks(x, groups)
    style(ax)


def spxp_legend(target, ncol_override=None, **kw):
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in COLORS]
    handles += [plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="#5F6368", hatch="//"),
                plt.Rectangle((0, 0), 1, 1, color="#5F6368"), plt.Line2D([0], [0], color="#30343B", lw=1.1)]
    target.legend(handles, COND_NAMES + ["SP (behind)", "XP", "Oracle"], ncol=ncol_override or len(handles),
                  frameon=False, handlelength=1.2, columnspacing=0.9, **kw)


def mean_over_sets(kind, plan, cond):
    cells = [data[(cond, plan, s)][kind] if (cond, plan, s) in data else None for s in SETS]
    if any(c is None for c in cells):
        return None
    seeds = sorted(set.intersection(*(set(c) for c in cells)))
    return np.array([np.mean([c[k] for c in cells]) for k in seeds])


plt.rcParams["hatch.linewidth"] = 0.5
# mean over sets: column width (3.349 in), the legend in two rows
fig, ax = plt.subplots(figsize=(3.349, 2.3))
bars_spxp(ax, ["Train", "Train + test", "Test"], [[mean_over_sets("SP", p, c) for c in CONDS] for p in PLANS],
          [[mean_over_sets("XP", p, c) for c in CONDS] for p in PLANS], orc, axes_width_in=2.85)
ax.set_ylabel("Episode Return ↑")
spxp_legend(ax, loc="upper center", bbox_to_anchor=(0.45, 1.5), ncol_override=3, fontsize=7.0)
fig.tight_layout()
for ext in ("png",):
    fig.savefig(os.path.join(OUT, f"paper_alert_main_spxp.{ext}"), dpi=300, bbox_inches="tight")
plt.close(fig)

fig, axes = plt.subplots(3, 1, figsize=(7.03, 5.8), sharey=True)
for ax, plan, name in zip(axes, PLANS, PLAN_NAMES):
    cell = lambda kind, s, c: np.array(list(data[(c, plan, s)][kind].values())) if (c, plan, s) in data else None
    bars_spxp(ax, SET_NAMES, [[cell("SP", s, c) for c in CONDS] for s in SETS],
              [[cell("XP", s, c) for c in CONDS] for s in SETS], [oracle[plan][s]["total"] for s in SETS])
    ax.set_title(name, fontsize=7.5, color="#30343B", loc="left", pad=3)
    ax.set_ylabel("Episode Return ↑")
spxp_legend(fig, loc="upper center", bbox_to_anchor=(0.5, 1.02))
fig.tight_layout(rect=(0, 0, 1, 0.97))
for ext in ("png",):
    fig.savefig(os.path.join(OUT, f"paper_alert_sets_spxp.{ext}"), dpi=300, bbox_inches="tight")
plt.close(fig)
print(os.path.join(OUT, "paper_alert_main_spxp.png"), os.path.join(OUT, "paper_alert_sets_spxp.png"))
