"""FCP against IPPO-RNN, alert 20 (11-11): per set and plan (train_test, test) the episode return of
  RNN SP (a seed with itself) and RNN XP (two RNN seeds),
  FCP SP and FCP x FCP across the two population halves (split-population pilot: zero-shot between best responses),
  FCP x RNN (a best response with an RNN model it never met, both seats),
95 % CI over the 10 seeds (for FCP x RNN over the FCP seeds), ORACLE (oracle_plans_general.json) as a black tick.
Evaluations still running are left out. Reads the matrices of ...-alert-20-eval, ...-fcp-split-eval and
...-fcp-rnn-eval (cached under data/eval_cache/{alert-20,fcp_split/alert-20,fcp_rnn/alert-20}/<plan>/<set>/).
    python results/family_sets_1103/scripts/plot_fcp_rnn.py"""
import gzip, json, os
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import wandb

HERE = "results/family_sets_1103"; CACHE = os.path.join(HERE, "data", "eval_cache"); OUT = os.path.join(HERE, "fcp")
SETS = [("split_2_family", "Partition 1"), ("split_3_family", "Partition 2"), ("outage_2_family", "Blackout 1"),
        ("distance_2_family", "Inversion 1"), ("distance_3_family", "Inversion 2")]
PLANS = {"train_test": "Train + test (F, G 3rd and 5th)", "test": "Test (F, G only)"}
# bar -> (colour, hatched)
BARS = {"RNN SP": ("#2a78d6", True), "RNN XP": ("#2a78d6", False), "FCP SP": ("#eb6834", True),
        "FCP x FCP": ("#eb6834", False), "FCP x RNN": ("#7B61C4", False)}
plt.rcParams.update({"font.family": "serif", "font.serif": ["Linux Libertine O", "Libertinus Serif", "DejaVu Serif"],
                     "font.size": 7.2, "axes.labelsize": 7.2, "xtick.labelsize": 6.9, "ytick.labelsize": 6.9,
                     "legend.fontsize": 7.5, "axes.edgecolor": "#98A1AA", "xtick.color": "#98A1AA", "ytick.color": "#98A1AA",
                     "xtick.labelcolor": "#30343B", "ytick.labelcolor": "#30343B", "hatch.linewidth": 0.5,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5})


def fetch(project, sub):
    """Cache the crossplay matrix of every finished run of a project under data/eval_cache/<sub>/<plan>/<set>/."""
    for r in wandb.Api(timeout=120).runs(f"cilab-overcooked/{project}"):
        plan = r.config.get("run_label"); s = (r.config.get("source_config") or {}).get("ENV_KWARGS.pool_maps")
        if r.state != "finished" or plan not in PLANS or not s:
            continue
        f = os.path.join(CACHE, sub, plan, s, "agent_reward_episodes.json.gz")
        if not os.path.exists(f):
            next(a for a in r.logged_artifacts() if a.name.startswith("crossplay-matrix")).download(root=os.path.dirname(f))


def pairs(sub, plan, s):
    f = os.path.join(CACHE, sub, plan, s, "agent_reward_episodes.json.gz")
    return json.load(gzip.open(f)) if os.path.exists(f) else None


def per_seed(ps, keep, seat_of=None):
    """Mean return per seed over the pairs keep() accepts; seat_of picks whose seed counts (default: both seats)."""
    d = defaultdict(list)
    for p in ps:
        if keep(p):
            ret = [e["team_return"] for e in p["agent_reward_episodes"]]
            for seed in (seat_of(p) if seat_of else {p["agent_0_seed"], p["agent_1_seed"]}):
                d[seed].extend(ret)
    return np.array([np.mean(v) for v in d.values()]) if d else None


def ci95(x):
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if x is not None and len(x) > 1 else 0.0


fetch("overcooked-v3-palette-1103-alert-20-fcp-split-eval", "fcp_split/alert-20")
fetch("overcooked-v3-palette-1103-alert-20-fcp-rnn-eval", "fcp_rnn/alert-20")
oracle = json.load(open(os.path.join(HERE, "oracle_plans_general.json")))
os.makedirs(OUT, exist_ok=True)
fig, axes = plt.subplots(1, 2, figsize=(7.03, 2.4), sharey=True)
w = 0.16
for ax, (plan, title) in zip(axes, PLANS.items()):
    for i, (s, _) in enumerate(SETS):
        rnn, fcp, mix = pairs("alert-20", plan, s), pairs("fcp_split/alert-20", plan, s), pairs("fcp_rnn/alert-20", plan, s)
        same = lambda p: p["agent_0_seed"] == p["agent_1_seed"]
        vals = {
            "RNN SP": rnn and per_seed(rnn, lambda p: p["pair_type"] == "SP"),
            "RNN XP": rnn and per_seed(rnn, lambda p: p["pair_type"] == "XP"),
            "FCP SP": fcp and per_seed(fcp, same),
            "FCP x FCP": fcp and per_seed(fcp, lambda p: (p["agent_0_seed"] < 5) != (p["agent_1_seed"] < 5)),
            # the FCP seat's seed: its model id names the FCP training project
            "FCP x RNN": mix and per_seed(mix, lambda p: True, lambda p: {p["agent_0_seed"] if "-fcp-train/" in p["agent_0_model_id"]
                                                                          else p["agent_1_seed"]}),
        }
        for j, (name, (col, hatched)) in enumerate(BARS.items()):
            v = vals[name]
            if v is None:
                continue
            x = i + (j - 2) * w
            ax.bar(x, v.mean(), w * 0.92, color="white" if hatched else col, edgecolor=col, lw=0.8,
                   hatch="//" if hatched else None, zorder=2)
            ax.errorbar(x, v.mean(), yerr=ci95(v), fmt="none", ecolor="#30343B", elinewidth=0.6, capsize=1.5, zorder=3)
            print(plan, s, name, round(float(v.mean()), 1))
        ax.plot([i - 2.6 * w, i + 2.6 * w], [oracle[plan][s]["total"]] * 2, color="black", lw=1.4, zorder=4)
    ax.set_xticks(range(len(SETS)), [n for _, n in SETS])
    ax.set_title(title, fontsize=7.5, color="#30343B", loc="left")
    ax.grid(axis="y", color="#DDE2E7", lw=0.65, zorder=0); ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Episode return (alert 20)")
h = [plt.Rectangle((0, 0), 1, 1, facecolor="white" if hat else c, edgecolor=c, hatch="//" if hat else None)
     for c, hat in BARS.values()] + [plt.Line2D([0], [0], color="black", lw=1.4)]
fig.legend(h, list(BARS) + ["ORACLE"], ncol=6, loc="upper center", bbox_to_anchor=(0.5, 1.08), frameon=False,
           handlelength=1.4, columnspacing=1.0)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fcp_rnn_a20.png"), dpi=300, bbox_inches="tight"); plt.close(fig)
