"""The two Blackout sets by method (11-10): IPPO-RNN trained on A + B-E, FCP (4-map pool) and the full-pool RNN
(palette_pool_all), SP hatched behind XP solid, 95 % CI over the 10 seeds, ORACLE (oracle_plans_general.json) as a black tick.
  blackout1_alert_methods  -- Blackout 1, one panel per evaluation (train / train_test / test), the alert conditions side by side
  blackout_a20_methods     -- alert 20: Blackout 1, Blackout 2 and the Blackout 2 map tests (train_test and test plans)
  blackout1_stretch_a20    -- Blackout 1, alert 20: team points per 75-step stretch, XP solid / SP dashed, one line per method
Only evaluations that have finished are drawn (FCP and the full pool are still running for some conditions).
Reads the eval artifacts of overcooked-v3-palette-1103-<condition>-{eval,fcp-eval,eval_full} (cached under data/eval_cache/,
FCP under fcp/, the full pool under full/) and data/eval_cache/maptest/.
    python results/family_sets_1103/scripts/plot_blackout.py"""
import gzip, json, os
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import wandb

HERE = "results/family_sets_1103"; CACHE = os.path.join(HERE, "data", "eval_cache"); OUT = os.path.join(HERE, "blackout")
CONDS = ["alert-00", "alert-05", "alert-10", "alert-15", "alert-20", "alert-rd"]
COND_NAMES = ["No alert", "5", "10", "15", "20", "Random\n5-20"]
PLANS = {"train": "Train (A + B-E)", "train_test": "Train + test (F, G 3rd and 5th)", "test": "Test (F, G only)"}
# method -> (project suffix, cache folder, colour)
METHODS = {"IPPO-RNN": ("eval", "", "#2a78d6"), "FCP": ("fcp-eval", "fcp", "#eb6834"),
           "Full pool": ("eval_full", "full", "#34A853")}
B2 = [("outage_2_family", "Blackout 1"), ("outage_3_family", "Blackout 2"), ("outage_3_maptest", "Map test"),
      ("outage_3_maptest_swap", "Map test,\nC/F swapped")]
plt.rcParams.update({"font.family": "serif", "font.serif": ["Linux Libertine O", "Libertinus Serif", "DejaVu Serif"],
                     "font.size": 7.2, "axes.labelsize": 7.2, "xtick.labelsize": 6.9, "ytick.labelsize": 6.9,
                     "legend.fontsize": 7.5, "axes.edgecolor": "#98A1AA", "xtick.color": "#98A1AA", "ytick.color": "#98A1AA",
                     "xtick.labelcolor": "#30343B", "ytick.labelcolor": "#30343B", "hatch.linewidth": 0.5,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5})


def path(method, cond, plan, set_):
    if set_ not in ("outage_2_family", "outage_3_family") and method == "IPPO-RNN":
        return os.path.join(CACHE, "maptest", plan, set_, "agent_reward_episodes.json.gz")
    return os.path.join(CACHE, METHODS[method][1], cond, plan, set_, "agent_reward_episodes.json.gz")


def fetch():
    """Download the artifacts of every finished FCP / full-pool evaluation of the two Blackout sets not cached yet."""
    api = wandb.Api(timeout=120)
    for method in ("FCP", "Full pool"):
        for cond in CONDS:
            try:
                runs = list(api.runs(f"cilab-overcooked/overcooked-v3-palette-1103-{cond}-{METHODS[method][0]}", per_page=100))
            except Exception:
                continue
            for run in runs:
                set_ = (run.config.get("source_config") or {}).get("ENV_KWARGS.pool_maps")
                plan = run.config.get("run_label")
                if run.state != "finished" or plan not in PLANS or set_ not in ("outage_2_family", "outage_3_family"):
                    continue
                f = path(method, cond, plan, set_)
                if not os.path.exists(f):
                    art = next(a for a in run.logged_artifacts() if a.name.startswith("crossplay-matrix"))
                    art.download(root=os.path.dirname(f))


def load(f):
    """Per seed mean return ({'SP'|'XP': array}) and mean points per 75-step stretch ({'SP'|'XP': (6,)})."""
    per = {"SP": defaultdict(list), "XP": defaultdict(list)}; stretch = {"SP": [], "XP": []}
    for p in json.load(gzip.open(f)):
        t = p["pair_type"]
        for e in p["agent_reward_episodes"]:
            for seed in {p["agent_0_seed"], p["agent_1_seed"]}:
                per[t][seed].append(e["team_return"])
            stretch[t].append(np.asarray(e["team_rewards"][:450], float).reshape(6, 75).sum(1))
    return {t: np.array([np.mean(v) for v in d.values()]) for t, d in per.items()}, {t: np.mean(v, 0) for t, v in stretch.items()}


def ci95(x):
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


def style(ax):
    ax.grid(axis="y", color="#DDE2E7", lw=0.65, zorder=0); ax.spines[["top", "right"]].set_visible(False)


def bars(ax, x, w, v, c):
    """SP hatched behind, XP solid in front, CI whiskers."""
    for t in ("SP", "XP"):
        sp = t == "SP"; m = v[t].mean()
        ax.bar(x, m, w * (1 if sp else 0.62), color="white" if sp else c, edgecolor=c, lw=0.8,
               hatch="//" if sp else None, zorder=2 if sp else 3)
        ax.errorbar(x + (-0.22 if sp else 0.22) * w, m, yerr=ci95(v[t]), fmt="none", ecolor="#30343B", elinewidth=0.6,
                    capsize=1.5, zorder=4)


def legend(fig, methods, y):
    h = [plt.Rectangle((0, 0), 1, 1, color=METHODS[m][2]) for m in methods]
    h += [plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="#5F6368", hatch="//"),
          plt.Rectangle((0, 0), 1, 1, color="#5F6368"), plt.Line2D([0], [0], color="black", lw=1.4)]
    fig.legend(h, list(methods) + ["SP (self-play)", "XP (cross-play)", "ORACLE"], ncol=len(h), loc="upper center",
               bbox_to_anchor=(0.5, y), frameon=False, handlelength=1.4, columnspacing=1.0)


fetch()
oracle = json.load(open(os.path.join(HERE, "oracle_plans_general.json")))
D = {}
for m in METHODS:
    for c in CONDS:
        for p in PLANS:
            for s, _ in B2:
                f = path(m, c, p, s)
                if os.path.exists(f) and (s in ("outage_2_family", "outage_3_family") or c == "alert-20"):
                    D[(m, c, p, s)] = load(f)
os.makedirs(OUT, exist_ok=True)

# 1. Blackout 1 across the alert conditions
fig, axes = plt.subplots(1, 3, figsize=(7.03, 2.2), sharey=True)
w = 0.27
for ax, (plan, title) in zip(axes, PLANS.items()):
    for i, c in enumerate(CONDS):
        for j, m in enumerate(METHODS):
            v = D.get((m, c, plan, "outage_2_family"))
            if v:
                bars(ax, i + (j - 1) * w, w, v[0], METHODS[m][2])
                print("B1", plan, c, m, "SP %.1f XP %.1f" % (v[0]["SP"].mean(), v[0]["XP"].mean()))
    ax.axhline(oracle[plan]["outage_2_family"]["total"], color="black", lw=1.0, zorder=1)
    ax.set_xticks(range(len(CONDS)), COND_NAMES); ax.set_title(title, fontsize=7.5, color="#30343B", loc="left"); style(ax)
axes[1].set_xlabel("Alert length (steps)")
axes[0].set_ylabel("Blackout 1\nepisode return ↑")
legend(fig, METHODS, 1.1)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "blackout1_alert_methods.png"), dpi=300, bbox_inches="tight"); plt.close(fig)

# 2. alert 20: Blackout 1, Blackout 2 and its map tests
fig, axes = plt.subplots(1, 2, figsize=(7.03, 2.3), sharey=True)
for ax, plan in zip(axes, ("train_test", "test")):
    for i, (s, _) in enumerate(B2):
        for j, m in enumerate(METHODS):
            v = D.get((m, "alert-20", plan, s))
            if v:
                bars(ax, i + (j - 1) * w, w, v[0], METHODS[m][2])
                print("a20", plan, s, m, "SP %.1f XP %.1f" % (v[0]["SP"].mean(), v[0]["XP"].mean()))
        if s in oracle[plan]:
            ax.plot([i - 1.6 * w, i + 1.6 * w], [oracle[plan][s]["total"]] * 2, color="black", lw=1.4, zorder=5)
    ax.axvline(1.5, color="#98A1AA", lw=0.6, ls=":")
    ax.set_xticks(range(len(B2)), [n for _, n in B2], rotation=25, ha="right")
    ax.set_title(PLANS[plan], fontsize=7.5, color="#30343B", loc="left"); style(ax)
axes[0].set_ylabel("Episode return ↑ (alert 20)")
legend(fig, METHODS, 1.1)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "blackout_a20_methods.png"), dpi=300, bbox_inches="tight"); plt.close(fig)

# 3. Blackout 1, alert 20: points per stretch
STEP_X = 37.5 + 75 * np.arange(6)
fig, axes = plt.subplots(1, 3, figsize=(7.03, 1.9), sharey=True)
for ax, (plan, title) in zip(axes, PLANS.items()):
    for m in METHODS:
        v = D.get((m, "alert-20", plan, "outage_2_family"))
        if v:
            ax.plot(STEP_X, v[1]["XP"], "-", color=METHODS[m][2], marker="o", ms=2.2, lw=1.0)
            ax.plot(STEP_X, v[1]["SP"], "--", color=METHODS[m][2], marker="o", ms=2.2, lw=1.0, mfc="white")
    if plan != "train":
        for k in ((2, 4) if plan == "train_test" else range(1, 6)):
            ax.axvspan(75 * k, 75 * (k + 1), color="#F2E6D9", zorder=0, lw=0)
    ax.set_xticks(range(0, 451, 150)); ax.set_xticks(range(0, 451, 75), minor=True); ax.set_xlim(0, 450)
    ax.grid(which="minor", axis="x", color="#DDE2E7", lw=0.65); ax.grid(color="#DDE2E7", lw=0.65); ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False); ax.set_title(title, fontsize=7.5, color="#30343B", loc="left")
axes[0].set_ylabel("Blackout 1 team points\nper 75-step stretch")
axes[1].set_xlabel("Step of the episode (shaded: test kitchens F, G)")
h = [plt.Line2D([0], [0], color=METHODS[m][2], lw=1.2) for m in METHODS]
h += [plt.Line2D([0], [0], color="#5F6368", lw=1.0), plt.Line2D([0], [0], color="#5F6368", lw=1.0, ls="--")]
fig.legend(h, list(METHODS) + ["XP", "SP"], ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.1), frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "blackout1_stretch_a20.png"), dpi=300, bbox_inches="tight"); plt.close(fig)
