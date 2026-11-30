"""ZSC-Eval candidates so far (11-19): each trained candidate's final sparse return per set (the biased agent with its
partner, full pool), with ZSC-Eval's exclusion line (return <= 10). Status figure while the candidates train.
    PYTHONPATH=. python results/family_sets_1103/scripts/plot_zsc_candidates.py"""
import collections, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import wandb
from jaxmarl._env import load_project_env

load_project_env()
SETS = [("split_2_family", "Partition 1"), ("split_3_family", "Partition 2"), ("outage_2_family", "Blackout 1"),
        ("outage_3_family", "Blackout 2"), ("distance_2_family", "Inversion 1"), ("distance_3_family", "Inversion 2")]
TOTAL = {"outage_2_family": 52}
plt.rcParams.update({"font.family": "Linux Libertine O", "font.size": 7.2, "axes.labelsize": 7.2, "xtick.labelsize": 6.9,
                     "ytick.labelsize": 6.9, "legend.fontsize": 7.5})
sw = wandb.Api(timeout=180).sweep("cilab-overcooked/overcooked-v3-palette-1103-alert-20-zsceval-train/w86u31ib")
ret = collections.defaultdict(list)
for r in sw.runs:
    v = next((r.summary.get(k) for k in ("returned_episode_returns", "train/episode_return", "sparse_episode_return")
              if isinstance(r.summary.get(k), (int, float))), None)
    if r.state == "finished" and v is not None and "job" in r.config:
        ret[r.config["job"].split(":")[1]].append(float(v))
fig, ax = plt.subplots(figsize=(3.349, 2.0))
rng = np.random.default_rng(0)
for i, (s, name) in enumerate(SETS):
    v = np.array(ret.get(s, []))
    ax.scatter(i + rng.uniform(-0.22, 0.22, len(v)), v, s=5, color="0.25", linewidths=0)
    n_tot = TOTAL.get(s, 54)
    ax.text(i, ax.get_ylim()[1] if False else 255, f"{len(v)}/{n_tot}", ha="center", va="bottom", fontsize=6.0)
ax.axhline(10, color="0.5", lw=0.8, ls="--")
ax.set_xticks(range(len(SETS)), [n for _, n in SETS], rotation=25, ha="right")
ax.set_ylabel("Final return of the pair")
ax.set_ylim(-5, 270)
ax.text(5.45, 12, "excluded ≤ 10", ha="right", va="bottom", fontsize=6.0, color="0.4")
fig.tight_layout()
out = "results/family_sets_1103/zsceval/candidates_progress.png"
fig.savefig(out, dpi=200)
print(out, {s: (len(ret.get(s, [])), int(sum(x <= 10 for x in ret.get(s, [])))) for s, _ in SETS})
