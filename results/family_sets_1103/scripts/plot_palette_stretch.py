"""Team points per 75-step stretch of the palette 1103 models trained on A + B-E (11-05): cross-play (and self-play, *_sp), mean over the
six family sets, one panel per evaluation (train / train_test / test), one line per alert condition, the ORACLE of the
same plan dashed. In train_test the 3rd and 5th stretches are the test kitchens F, G; in test every stretch after A.
Reads the eval artifacts cached by plot_palette_main.py (data/eval_cache/) and oracle_plans.json. Text width 7.03 in.
    python results/family_sets_1103/scripts/plot_palette_stretch.py
"""
import gzip
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = "results/family_sets_1103"
CACHE = os.path.join(HERE, "data", "eval_cache")
OUT = os.path.join(HERE, "alert_sweep")
CONDS = ["alert-00", "alert-05", "alert-10", "alert-15", "alert-20", "alert-rd"]
COND_NAMES = ["No alert", "5 steps", "10 steps", "15 steps", "20 steps", "Random 5-20"]
COLORS = ["#C6DBEF", "#9ECAE1", "#6BAED6", "#3182BD", "#08519C", "#E6550D"]
PLANS = ["train", "train_test", "test"]
PLAN_NAMES = ["Train: A B C D E B", "Train + test: A x F y G z", "Test: A F G F G F / A G F G F G"]
SETS = ["split_2_family", "split_3_family", "outage_2_family", "outage_3_family", "distance_2_family", "distance_3_family"]
STEP_X = 37.5 + 75 * np.arange(6)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Linux Libertine O", "Libertinus Serif", "DejaVu Serif"],
                     "pdf.fonttype": 42, "font.size": 7.2, "axes.labelsize": 7.2, "xtick.labelsize": 6.9,
                     "ytick.labelsize": 6.9, "legend.fontsize": 7.5, "axes.edgecolor": "#98A1AA",
                     "axes.linewidth": 0.6, "xtick.color": "#98A1AA", "ytick.color": "#98A1AA",
                     "xtick.labelcolor": "#30343B", "ytick.labelcolor": "#30343B", "xtick.major.size": 2.5,
                     "ytick.major.size": 2.5})


def stretch_scores(path):
    """{'XP'|'SP': mean team points per 75-step stretch}."""
    rows = {"XP": [], "SP": []}
    for pair in json.load(gzip.open(path)):
        for ep in pair["agent_reward_episodes"]:
            rows[pair["pair_type"]].append(np.asarray(ep["team_rewards"][:450], dtype=float).reshape(6, 75).sum(1))
    return {k: np.mean(v, 0) for k, v in rows.items()}


# every cached file read once: (cond, plan, set) -> {'XP', 'SP'}
STRETCH = {}
for cond in CONDS:
    for plan in PLANS:
        for set_ in SETS:
            f = os.path.join(CACHE, cond, plan, set_, "agent_reward_episodes.json.gz")
            if os.path.exists(f):
                STRETCH[(cond, plan, set_)] = stretch_scores(f)


oracle = json.load(open(os.path.join(HERE, "oracle_plans.json")))
SET_NAMES = ["Partition 1", "Partition 2", "Blackout 1", "Blackout 2", "Inversion 1", "Inversion 2"]
# XP and, 11-05 (user), SP too (files *_sp)
for kind, suffix in (("XP", ""), ("SP", "_sp")):
    fig, axes = plt.subplots(1, 3, figsize=(7.03, 2.0), sharey=True)
    for ax, plan, name in zip(axes, PLANS, PLAN_NAMES):
        for cond, cname, color in zip(CONDS, COND_NAMES, COLORS):
            if all((cond, plan, s) in STRETCH for s in SETS):
                y = np.mean([STRETCH[(cond, plan, s)][kind] for s in SETS], 0)
                ax.plot(STEP_X, y, "-o", color=color, ms=2.2, lw=1.0, label=cname)
        ax.plot(STEP_X, np.mean([oracle[plan][s]["stretch"] for s in SETS], 0), "--", color="#30343B", lw=0.9,
                label="Oracle")
        if plan == "train_test":
            for k in (2, 4):
                ax.axvspan(75 * k, 75 * (k + 1), color="#F2E6D9", zorder=0, lw=0)
        if plan == "test":
            ax.axvspan(75, 450, color="#F2E6D9", zorder=0, lw=0)
        ax.set_title(name, fontsize=7.2, pad=3)
        ax.set_xticks(range(0, 451, 150)); ax.set_xticks(range(0, 451, 75), minor=True); ax.set_xlim(0, 450)
        ax.grid(which="both", axis="x", color="#DDE2E7", lw=0.65); ax.grid(axis="y", color="#DDE2E7", lw=0.65)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel(f"Team points per 75 steps ({kind})")
    axes[1].set_xlabel("Step of the episode (shaded: test kitchens F, G)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=len(labels), loc="upper center", bbox_to_anchor=(0.5, 1.15), frameon=False,
               handlelength=1.6, columnspacing=1.0)
    fig.tight_layout(pad=0.3, w_pad=0.6)
    for ext in ("png",):
        fig.savefig(os.path.join(OUT, f"paper_alert_stretch{suffix}.{ext}"), dpi=300, bbox_inches="tight")
    print(os.path.join(OUT, f"paper_alert_stretch{suffix}.png"))

    # 11-05 (user): the same per set -- rows the three evaluations, columns the six family sets.
    fig, axes = plt.subplots(3, 6, figsize=(7.03, 4.3), sharey=True, sharex=True)
    for r, (plan, name) in enumerate(zip(PLANS, PLAN_NAMES)):
        for c, (set_, sname) in enumerate(zip(SETS, SET_NAMES)):
            ax = axes[r, c]
            for cond, cname, color in zip(CONDS, COND_NAMES, COLORS):
                if (cond, plan, set_) in STRETCH:
                    ax.plot(STEP_X, STRETCH[(cond, plan, set_)][kind], "-o", color=color, ms=1.6, lw=0.8, label=cname)
            ax.plot(STEP_X, oracle[plan][set_]["stretch"], "--", color="#30343B", lw=0.8, label="Oracle")
            if plan == "train_test":
                for k in (2, 4):
                    ax.axvspan(75 * k, 75 * (k + 1), color="#F2E6D9", zorder=0, lw=0)
            if plan == "test":
                ax.axvspan(75, 450, color="#F2E6D9", zorder=0, lw=0)
            ax.set_xticks(range(0, 451, 150), ["0", "150", "300", "450"]); ax.set_xticks(range(0, 451, 75), minor=True)
            ax.set_xlim(0, 450)
            ax.grid(which="both", axis="x", color="#DDE2E7", lw=0.5); ax.grid(axis="y", color="#DDE2E7", lw=0.5)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=6.0)
            if r == 0:
                ax.set_title(sname, fontsize=7.2, pad=3)
            if c == 0:
                ax.set_ylabel(name.split(":")[0], fontsize=7.2)
    fig.supylabel(f"Team points per 75 steps ({kind})", fontsize=7.2, x=0.0)
    fig.supxlabel("Step of the episode (shaded: test kitchens F, G)", fontsize=7.2, y=0.0)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=len(labels), loc="upper center", bbox_to_anchor=(0.5, 1.04), frameon=False,
               handlelength=1.6, columnspacing=1.0)
    fig.tight_layout(pad=0.4, w_pad=0.3, h_pad=0.5)
    for ext in ("png",):
        fig.savefig(os.path.join(OUT, f"paper_alert_stretch_sets{suffix}.{ext}"), dpi=300, bbox_inches="tight")
    print(os.path.join(OUT, f"paper_alert_stretch_sets{suffix}.png"))

# 11-11 (user): the test plan of the test-only models (A + F, G; testonly_test) in the same form, their own colours
# (a purple ramp, random 5-20 in dark orange), beside the A + B-E models on the same plan: paper_alert_stretch_testonly
# (mean over the six sets) and paper_alert_stretch_sets_testonly (per set), XP and *_sp.
COLORS_TO = ["#DADAEB", "#BCBDDC", "#9E9AC8", "#807DBA", "#54278F", "#A63603"]
for cond in CONDS:
    for set_ in SETS:
        f = os.path.join(CACHE, cond, "testonly_test", set_, "agent_reward_episodes.json.gz")
        if os.path.exists(f):
            STRETCH[(cond, "testonly_test", set_)] = stretch_scores(f)
VIEWS = [("test", "Test, trained on A + B-E", COLORS), ("testonly_test", "Test, trained on A + F, G (test only)", COLORS_TO)]
for kind, suffix in (("XP", ""), ("SP", "_sp")):
    fig, axes = plt.subplots(1, 2, figsize=(7.03, 2.0), sharey=True)
    for ax, (plan, name, colors) in zip(axes, VIEWS):
        for cond, cname, color in zip(CONDS, COND_NAMES, colors):
            if all((cond, plan, s) in STRETCH for s in SETS):
                ax.plot(STEP_X, np.mean([STRETCH[(cond, plan, s)][kind] for s in SETS], 0), "-o", color=color, ms=2.2,
                        lw=1.0, label=cname)
        ax.plot(STEP_X, np.mean([oracle["test"][s]["stretch"] for s in SETS], 0), "--", color="#30343B", lw=0.9,
                label="Oracle")
        ax.axvspan(75, 450, color="#F2E6D9", zorder=0, lw=0)
        ax.set_title(name, fontsize=7.2, pad=2)
        ax.set_xticks(range(0, 451, 150)); ax.set_xticks(range(0, 451, 75), minor=True); ax.set_xlim(0, 450)
        ax.grid(which="both", axis="x", color="#DDE2E7", lw=0.65); ax.grid(axis="y", color="#DDE2E7", lw=0.65)
        ax.set_axisbelow(True); ax.spines[["top", "right"]].set_visible(False)
        ax.legend(ncol=4, fontsize=6.3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.5), handlelength=1.4,
                  columnspacing=0.8)
    axes[0].set_ylabel(f"Team points per 75 steps ({kind})")
    fig.supxlabel("Step of the episode (test plan A F G F G F / A G F G F G; shaded: F, G)", fontsize=7.2, y=0.02)
    fig.tight_layout(pad=0.3, w_pad=0.6)
    fig.savefig(os.path.join(OUT, f"paper_alert_stretch_testonly{suffix}.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(2, 6, figsize=(7.03, 3.0), sharey=True, sharex=True)
    for r, (plan, name, colors) in enumerate(VIEWS):
        for c, (set_, sname) in enumerate(zip(SETS, SET_NAMES)):
            ax = axes[r, c]
            for cond, cname, color in zip(CONDS, COND_NAMES, colors):
                if (cond, plan, set_) in STRETCH:
                    ax.plot(STEP_X, STRETCH[(cond, plan, set_)][kind], "-o", color=color, ms=1.6, lw=0.8, label=cname)
            ax.plot(STEP_X, oracle["test"][set_]["stretch"], "--", color="#30343B", lw=0.8, label="Oracle")
            ax.axvspan(75, 450, color="#F2E6D9", zorder=0, lw=0)
            ax.set_xticks(range(0, 451, 150), ["0", "150", "300", "450"]); ax.set_xticks(range(0, 451, 75), minor=True)
            ax.set_xlim(0, 450)
            ax.grid(which="both", axis="x", color="#DDE2E7", lw=0.5); ax.grid(axis="y", color="#DDE2E7", lw=0.5)
            ax.set_axisbelow(True); ax.spines[["top", "right"]].set_visible(False); ax.tick_params(labelsize=6.0)
            if r == 0:
                ax.set_title(sname, fontsize=7.2, pad=3)
            if c == 0:
                ax.set_ylabel("A + B-E" if plan == "test" else "Test only", fontsize=7.2)
    fig.supylabel(f"Team points per 75 steps ({kind})", fontsize=7.2, x=0.0)
    fig.supxlabel("Step of the episode (test plan; shaded: F, G)", fontsize=7.2, y=0.0)
    h0, l0 = axes[0, 0].get_legend_handles_labels(); h1, _ = axes[1, 0].get_legend_handles_labels()
    fig.legend(h0[:-1] + h1, [f"{x} (A + B-E)" for x in l0[:-1]] + [f"{x} (test only)" for x in l0[:-1]] + ["Oracle"],
               ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.12), frameon=False, handlelength=1.6, columnspacing=1.0,
               fontsize=6.6)
    fig.tight_layout(pad=0.4, w_pad=0.3, h_pad=0.5)
    fig.savefig(os.path.join(OUT, f"paper_alert_stretch_sets_testonly{suffix}.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
print("testonly stretch figures written")
