"""(Whole-episode totals at the end: report those, 11-20 user.) The one-cook PPO runs (11-20; sweep aj7nnar2, evaluated by solo_eval.py) per 75-step stretch, in the layout of
plot_baselines_stretch_1117.py: one panel per evaluation plan (train / train + test / test), one line per solo set,
95 % CI over the seeds (a seed's value is its mean over the plan's 24 episodes). Shaded stretches are the test kitchens.
Also prints seen vs unseen per set: stretches 2-6 of the train plan against stretches 2-6 of the test plan, paired over
the seeds (paired t-test). Writes results/solo_1120/stretch_solo.png and stretch_solo.json. Text width 7.03 in.
    python results/solo_1120/plot_solo_stretch.py
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

HERE = "results/solo_1120"
PLANS = {"train": "Train: A + B-E", "train_test": "Train + test: A x F y G z", "test": "Test: A F G F G F / A G F G F G"}
SETS = {"solo_outage": ("Outage", "#2a78d6"), "solo_distance": ("Distance", "#eb6834"), "solo_split": ("Split", "#1A9E77")}
STEP_X = 1 + np.arange(6)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Linux Libertine O", "Libertinus Serif", "DejaVu Serif"],
                     "pdf.fonttype": 42, "font.size": 7.2, "axes.labelsize": 7.2, "xtick.labelsize": 6.9,
                     "ytick.labelsize": 6.9, "legend.fontsize": 7.5, "axes.edgecolor": "#98A1AA",
                     "axes.linewidth": 0.6, "xtick.color": "#98A1AA", "ytick.color": "#98A1AA",
                     "xtick.labelcolor": "#30343B", "ytick.labelcolor": "#30343B", "xtick.major.size": 2.5,
                     "ytick.major.size": 2.5})


def per_seed(plan, s):
    """{seed: mean points per stretch (6,)} of the set's runs evaluated in the plan."""
    out = {}
    for f in glob.glob(os.path.join(HERE, "eval", plan, "*.json")):
        d = json.load(open(f))
        if d["set"] == s:
            out[d["seed"]] = np.mean(d["stretches"], 0)
    return out


summary = {}
fig, axes = plt.subplots(1, 3, figsize=(7.03, 2.2), sharey=True)
for ax, (plan, name) in zip(axes, PLANS.items()):
    for s, (label, color) in SETS.items():
        v = np.array(list(per_seed(plan, s).values()))
        if len(v) < 2:
            continue
        mean = v.mean(0)
        half = stats.t.ppf(0.975, len(v) - 1) * v.std(0, ddof=1) / np.sqrt(len(v))
        summary[f"{plan}/{s}"] = {"mean": [round(x, 2) for x in mean], "ci": [round(x, 2) for x in half], "n": len(v)}
        ax.plot(STEP_X, mean, color=color, lw=1.2, marker="o", ms=2.5, label=label)
        ax.fill_between(STEP_X, mean - half, mean + half, color=color, alpha=0.15, lw=0)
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
axes[0].set_ylabel("Points per stretch (one cook)")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, bbox_to_anchor=(0.5, 1.06))
fig.tight_layout()
fig.savefig(os.path.join(HERE, "stretch_solo.png"), dpi=300, bbox_inches="tight")
plt.close(fig)

for s in SETS:
    seen, unseen = per_seed("train", s), per_seed("test", s)
    seeds = sorted(set(seen) & set(unseen))
    a = np.array([seen[k][1:].mean() for k in seeds])
    b = np.array([unseen[k][1:].mean() for k in seeds])
    t, p = stats.ttest_rel(a, b) if len(seeds) > 1 else (np.nan, np.nan)
    summary[f"seen_vs_unseen/{s}"] = {"seen": round(a.mean(), 2), "unseen": round(b.mean(), 2), "n": len(seeds),
                                      "t": round(float(t), 3), "p": float(p)}
json.dump(summary, open(os.path.join(HERE, "stretch_solo.json"), "w"), indent=1)
for k, v in summary.items():
    print(k, v)

# 11-20 user: report the whole-episode score, not stretch means (what an early stretch sets up can pay off later).
# Episode total = sum of the six stretches; a seed's value is its mean over the plan's 24 episodes. Paired t-tests
# over the seeds: train vs train_test and train vs test. Writes total_solo.png and total_solo.json.
total = {}
fig, ax = plt.subplots(figsize=(3.349, 2.0))
width = 0.26
for j, (plan, short) in enumerate((("train", "Train"), ("train_test", "Train + test"), ("test", "Test"))):
    for i, (s, (label, color)) in enumerate(SETS.items()):
        d = {k: v.sum() for k, v in per_seed(plan, s).items()}
        v = np.array([d[k] for k in sorted(d)])
        half = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
        total.setdefault(s, {})[plan] = {"mean": round(v.mean(), 2), "ci": round(half, 2), "n": len(v),
                                         "per_seed": {int(k): round(float(d[k]), 2) for k in sorted(d)}}
        ax.bar(i + (j - 1) * width, v.mean(), width, yerr=half, color=color, alpha=(1.0, 0.65, 0.35)[j],
               edgecolor="#30343B", lw=0.4, error_kw={"lw": 0.6, "capsize": 1.5},
               label=short if i == 0 else None)
for s in SETS:
    tr = total[s]["train"]["per_seed"]
    for plan in ("train_test", "test"):
        o = total[s][plan]["per_seed"]
        seeds = sorted(set(tr) & set(o))
        t, p = stats.ttest_rel([tr[k] for k in seeds], [o[k] for k in seeds])
        total[s][f"train_vs_{plan}"] = {"t": round(float(t), 3), "p": float(p), "n": len(seeds)}
ax.set_xticks(range(len(SETS)), [v[0] for v in SETS.values()])
ax.set_ylabel("Points per 450-step episode")
ax.grid(axis="y", color="#DADCE0", lw=0.5)
ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)
leg = ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.18))
for h in leg.legend_handles:
    h.set_color("#7A828C")
fig.tight_layout()
fig.savefig(os.path.join(HERE, "total_solo.png"), dpi=300, bbox_inches="tight")
plt.close(fig)
json.dump(total, open(os.path.join(HERE, "total_solo.json"), "w"), indent=1)
for s, d in total.items():
    print(s, {k: (v if "vs" in k else (v["mean"], v["ci"], v["n"])) for k, v in d.items()})
