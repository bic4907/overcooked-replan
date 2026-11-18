"""The test plan (A F G F G F / A G F G F G) played by three RNN models (11-11): trained on A + B-E (the F, G kitchens never
seen), on the full pool A + B-G (F, G seen among the rest) and on A + F, G only (test only); SP hatched behind XP solid,
95 % CI over the 10 seeds, ORACLE (oracle_plans_general.json) as a black tick; one row per alert condition that has the
full-pool evaluations (alert 0 and 20; sets still training are left out). Reads data/eval_cache/<cond>/{test,testonly_test}/
and data/eval_cache/full/<cond>/test/ (fetched from ...-<cond>-eval_full).
    python results/family_sets_1103/scripts/plot_testonly_three.py"""
import gzip, json, os
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import wandb

HERE = "results/family_sets_1103"; CACHE = os.path.join(HERE, "data", "eval_cache"); OUT = os.path.join(HERE, "alert20")
SETS = [("split_2_family", "Partition 1"), ("split_3_family", "Partition 2"), ("outage_2_family", "Blackout 1"),
        ("outage_3_family", "Blackout 2"), ("distance_2_family", "Inversion 1"), ("distance_3_family", "Inversion 2")]
CONDS = {"alert-00": "No alert", "alert-20": "Alert 20"}
# model -> (label, colour, cache path under CACHE given cond, set)
MODELS = {"train": ("Trained on A + B-E", "#34A853", lambda c, s: (c, "test", s)),
          "full": ("Trained on A + B-G (full pool)", "#E8A33D", lambda c, s: ("full", c, "test", s)),
          "testonly": ("Trained on A + F, G (test only)", "#7B61C4", lambda c, s: (c, "testonly_test", s))}
plt.rcParams.update({"font.family": "serif", "font.serif": ["Linux Libertine O", "Libertinus Serif", "DejaVu Serif"],
                     "font.size": 7.2, "axes.labelsize": 7.2, "xtick.labelsize": 6.9, "ytick.labelsize": 6.9,
                     "legend.fontsize": 7.5, "axes.edgecolor": "#98A1AA", "xtick.color": "#98A1AA", "ytick.color": "#98A1AA",
                     "xtick.labelcolor": "#30343B", "ytick.labelcolor": "#30343B", "hatch.linewidth": 0.5,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5})

api = wandb.Api(timeout=120)
for c in CONDS:  # the full-pool test-plan matrices
    try:
        runs = list(api.runs(f"cilab-overcooked/overcooked-v3-palette-1103-{c}-eval_full"))
    except Exception:
        runs = []
    for r in runs:
        s = (r.config.get("source_config") or {}).get("ENV_KWARGS.pool_maps")
        f = os.path.join(CACHE, "full", c, "test", str(s), "agent_reward_episodes.json.gz")
        if r.state == "finished" and r.config.get("run_label") == "test" and s and not os.path.exists(f):
            next(a for a in r.logged_artifacts() if a.name.startswith("crossplay-matrix")).download(root=os.path.dirname(f))


def scores(f):
    per = {"SP": defaultdict(list), "XP": defaultdict(list)}
    for p in json.load(gzip.open(f)):
        for seed in {p["agent_0_seed"], p["agent_1_seed"]}:
            per[p["pair_type"]][seed] += [e["team_return"] for e in p["agent_reward_episodes"]]
    return {t: np.array([np.mean(v) for v in d.values()]) for t, d in per.items()}


def ci95(x):
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


oracle = json.load(open(os.path.join(HERE, "oracle_plans_general.json")))
fig, axes = plt.subplots(len(CONDS), 1, figsize=(7.03, 1.9 * len(CONDS) + 0.4), sharex=True, sharey=True)
w = 0.26
for ax, (c, cname) in zip(axes, CONDS.items()):
    for i, (s, _) in enumerate(SETS):
        for j, (m, (label, col, where)) in enumerate(MODELS.items()):
            f = os.path.join(CACHE, *where(c, s), "agent_reward_episodes.json.gz")
            if not os.path.exists(f):
                continue
            v = scores(f); x = i + (j - 1) * w
            for t in ("SP", "XP"):
                sp = t == "SP"
                ax.bar(x, v[t].mean(), w * (0.92 if sp else 0.6), color="white" if sp else col, edgecolor=col, lw=0.8,
                       hatch="//" if sp else None, zorder=2 if sp else 3)
                ax.errorbar(x + (-0.2 if sp else 0.2) * w, v[t].mean(), yerr=ci95(v[t]), fmt="none", ecolor="#30343B",
                            elinewidth=0.6, capsize=1.5, zorder=4)
            print(c, s, m, "SP %.1f XP %.1f" % (v["SP"].mean(), v["XP"].mean()))
        ax.plot([i - 1.6 * w, i + 1.6 * w], [oracle["test"][s]["total"]] * 2, color="black", lw=1.2, zorder=5)
    ax.set_ylabel(f"{cname}\nepisode return")
    ax.grid(axis="y", color="#DDE2E7", lw=0.65, zorder=0); ax.spines[["top", "right"]].set_visible(False)
axes[-1].set_xticks(range(len(SETS)), [n for _, n in SETS])
h = [plt.Rectangle((0, 0), 1, 1, color=col) for _, col, _ in MODELS.values()]
h += [plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="#5F6368", hatch="//"),
      plt.Rectangle((0, 0), 1, 1, color="#5F6368"), plt.Line2D([0], [0], color="black", lw=1.2)]
fig.legend(h, [l for l, _, _ in MODELS.values()] + ["SP", "XP", "Oracle"], ncol=3, loc="upper center",
           bbox_to_anchor=(0.5, 1.08), frameon=False)
fig.text(0.01, 1.11, "Test plan: A F G F G F / A G F G F G", fontsize=7.5, color="#30343B")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "paper_testonly_three.png"), dpi=300, bbox_inches="tight"); plt.close(fig)
