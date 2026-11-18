"""The test plan at alert 20 only (11-11): the models trained on A + B-E against those trained on A + F, G (test only), in
the forms of the alert-sweep figures. Written to alert20/:
  paper_a20_testonly_stretch  -- team points per 75-step stretch, per set and their mean: XP solid / SP dashed,
                                 A + B-E blue, test only purple, ORACLE in grey behind
Reads data/eval_cache/alert-20/{test,testonly_test}/<set>/ and oracle_plans_general.json.
    python results/family_sets_1103/scripts/plot_testonly_a20.py"""
import gzip, json, os
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = "results/family_sets_1103"; CACHE = os.path.join(HERE, "data", "eval_cache", "alert-20"); OUT = os.path.join(HERE, "alert20")
SETS = [("split_2_family", "Partition 1"), ("split_3_family", "Partition 2"), ("outage_2_family", "Blackout 1"),
        ("outage_3_family", "Blackout 2"), ("distance_2_family", "Inversion 1"), ("distance_3_family", "Inversion 2")]
MODELS = {"test": ("Trained on A + B-E", "#2a78d6"), "testonly_test": ("Trained on A + F, G (test only)", "#54278F")}
STEP_X = 37.5 + 75 * np.arange(6)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Linux Libertine O", "Libertinus Serif", "DejaVu Serif"],
                     "font.size": 7.2, "axes.labelsize": 7.2, "xtick.labelsize": 6.9, "ytick.labelsize": 6.9,
                     "legend.fontsize": 7.5, "axes.edgecolor": "#98A1AA", "xtick.color": "#98A1AA", "ytick.color": "#98A1AA",
                     "xtick.labelcolor": "#30343B", "ytick.labelcolor": "#30343B", "hatch.linewidth": 0.5,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5})


def load(f):
    per = {"SP": defaultdict(list), "XP": defaultdict(list)}; st = {"SP": [], "XP": []}
    for p in json.load(gzip.open(f)):
        for e in p["agent_reward_episodes"]:
            for seed in {p["agent_0_seed"], p["agent_1_seed"]}:
                per[p["pair_type"]][seed].append(e["team_return"])
            st[p["pair_type"]].append(np.asarray(e["team_rewards"][:450], float).reshape(6, 75).sum(1))
    return {t: {k: np.mean(v) for k, v in d.items()} for t, d in per.items()}, {t: np.mean(v, 0) for t, v in st.items()}


def ci95(x):
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


D = {(m, s): load(os.path.join(CACHE, m, s, "agent_reward_episodes.json.gz")) for m in MODELS for s, _ in SETS}
oracle = json.load(open(os.path.join(HERE, "oracle_plans_general.json")))["test"]
os.makedirs(OUT, exist_ok=True)

# stretch: six sets and their mean
fig, axes = plt.subplots(1, 7, figsize=(7.03, 1.6), sharey=True)
for k, ax in enumerate(axes):
    sel = SETS if k == 6 else [SETS[k]]
    ax.plot(STEP_X, np.mean([oracle[s]["stretch"] for s, _ in sel], 0), "-", color="#B8BEC6", marker="o", ms=2.2, lw=1.0,
            zorder=1.5, label="Oracle")
    for m, (label, col) in MODELS.items():
        for t, ls in (("XP", "-"), ("SP", "--")):
            ax.plot(STEP_X, np.mean([D[(m, s)][1][t] for s, _ in sel], 0), ls, color=col, marker="o", ms=2.2, lw=1.0,
                    mfc="white" if t == "SP" else None, zorder=2.5, label=f"{label} {t}")
    ax.axvspan(75, 450, color="#F2E6D9", zorder=0, lw=0)
    ax.set_title("Mean" if k == 6 else SETS[k][1], fontsize=7.2, pad=3)
    ax.set_xticks(range(0, 451, 150), ["0" if k == 0 else "", "150", "300", "450" if k == 6 else ""])
    ax.set_xticks(range(0, 451, 75), minor=True); ax.set_xlim(0, 450)
    ax.grid(which="minor", axis="x", color="#DDE2E7", lw=0.65); ax.grid(color="#DDE2E7", lw=0.65); ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Team points")
axes[3].set_xlabel("Step of the episode (points per 75-step stretch; shaded: test kitchens F, G)")
hs, ls_ = axes[0].get_legend_handles_labels()
fig.legend(hs[1:] + hs[:1], ["A + B-E, cross-play (XP)", "A + B-E, self-play (SP)", "Test only, cross-play (XP)",
                             "Test only, self-play (SP)", "Oracle"], loc="upper center", ncol=5, frameon=False,
           bbox_to_anchor=(0.5, 1.1), fontsize=6.8)
fig.suptitle("Test: A F G F G F / A G F G F G, alert 20", fontsize=7.5, color="#30343B", x=0.01, ha="left", y=1.16)
fig.tight_layout(pad=0.3); fig.savefig(os.path.join(OUT, "paper_a20_testonly_stretch.png"), dpi=300, bbox_inches="tight")
plt.close(fig)
