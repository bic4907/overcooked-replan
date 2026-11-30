"""Figures for the 11-24 summary page (user: "지금까지 한 거를 정리해줘라, 그래프도"): the six-set partner predictor
(results/partner_pred/runs/sets_h0_s*.json), the HighLevel option evaluation (results/highlevel_1120/eval/option/),
and the HighLevel training results from W&B (hl_option_* success, hl_prep_* gain over IPPO in the alert windows).
Writes results/report_1124/*.png and numbers.json.
    PYTHONPATH=. python results/report_1124/make_figures.py"""
import collections
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
import wandb

OUT = "results/report_1124"
SETS = ["split_2_family", "split_3_family", "outage_2_family", "outage_3_family", "distance_2_family", "distance_3_family"]
SET_NAME = dict(zip(SETS, ["Partition 1", "Partition 2", "Blackout 1", "Blackout 2", "Inversion 1", "Inversion 2"]))
TYPES = ["onion_pile", "plate_pile", "into_pot", "soup_from_pot", "serve", "put_counter", "take_counter"]
TYPE_NAME = ["Onion pile", "Plate pile", "Into pot", "Soup from pot", "Serve", "Put on counter\n(partner reach)", "Take from counter"]
KIT = {"A": ("A (start)", "#9AA0A6"), "B-E": ("B–E (seen)", "#2a78d6"), "F": ("F (unseen)", "#eb6834"), "G": ("G (unseen)", "#1A9E77")}
plt.rcParams.update({"font.family": "serif", "font.serif": ["Linux Libertine O", "Libertinus Serif", "DejaVu Serif"],
                     "font.size": 7.2, "axes.labelsize": 7.2, "xtick.labelsize": 6.9, "ytick.labelsize": 6.9,
                     "legend.fontsize": 7.0, "axes.edgecolor": "#98A1AA", "axes.linewidth": 0.6,
                     "xtick.color": "#98A1AA", "ytick.color": "#98A1AA", "xtick.labelcolor": "#30343B",
                     "ytick.labelcolor": "#30343B"})
numbers = {}


def style(ax):
    ax.grid(axis="y", color="#DADCE0", lw=0.5)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


# 1. six-set partner predictor (h0, three predictor seeds)
R = [json.load(open(f"results/partner_pred/runs/sets_h0_s{s}.json"))["sets"] for s in range(3)]
groups = [("Held-out IPPO", {"seen": "rnn_seen", "F": "rnn_F", "G": "rnn_G"})] + [
    (n, {"seen": f"{m}_B", "F": f"{m}_F", "G": f"{m}_G"})
    for m, n in [("fcppaper", "FCP"), ("e3t", "E3T"), ("upd", "UPD"), ("pbt", "PBT"), ("mep", "MEP")]]
fig, axes = plt.subplots(1, 2, figsize=(7.03, 2.3), gridspec_kw={"width_ratios": [1.6, 1]})
w = 0.26
for j, (k, (lab, col)) in enumerate([("seen", ("Seen kitchens", "#2a78d6")), ("F", ("Unseen F", "#eb6834")),
                                     ("G", ("Unseen G", "#1A9E77"))]):
    # 11-24 (user: train / test kept apart): the steps after the change only, i.e. in the target kitchen
    vals = [np.mean([r[f"{g[k]}/all"]["next_type"]["acc_after_no_none"] for r in R]) for _, g in groups]
    numbers[f"pred/{k}"] = dict(zip([n for n, _ in groups], np.round(vals, 3).tolist()))
    axes[0].bar(np.arange(len(groups)) + (j - 1) * w, vals, w, color=col, label=lab)
axes[0].set_xticks(range(len(groups)), [n for n, _ in groups])
axes[0].set_ylabel("Next-interaction accuracy")
axes[0].set_ylim(0, 1)
axes[0].set_title("Partner tested (never seen in training)", fontsize=7.2, pad=2)
axes[0].legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.36))
style(axes[0])
bins = list(R[0]["rnn_seen/all"]["next_type"]["by_gap_after"])
ticks = [b.split("-")[0] if b.split("-")[0] == b.split("-")[1] else (b.split("-")[0] + "+" if int(b.split("-")[1]) > 1000 else b) for b in bins]
for k, (lab, col) in [("rnn_seen", ("Seen", "#2a78d6")), ("rnn_F", ("Unseen F", "#eb6834")), ("rnn_G", ("Unseen G", "#1A9E77"))]:
    a = np.array([[r[f"{k}/all"]["next_type"]["by_gap_after"][b]["acc"] for b in bins] for r in R])
    axes[1].plot(range(len(bins)), a.mean(0), color=col, marker="o", ms=2.5, lw=1.2, label=lab)
axes[1].set_xticks(range(len(bins)), ticks)
axes[1].set_xlabel("Steps until the partner completes it")
axes[1].set_ylim(0, 1)
axes[1].set_title("Held-out IPPO, by steps left", fontsize=7.2)
style(axes[1])
fig.tight_layout()
fig.savefig(f"{OUT}/partner_pred_sets.png", dpi=220, bbox_inches="tight")
plt.close(fig)

# 2. option evaluation: success rate and mean steps to success per type x kitchen, pooled over the 30 runs and three
# plans (11-24 user: the steps taken too); per run, seen (A + B-E) vs unseen (F, G) with paired t-tests
agg = collections.defaultdict(lambda: np.zeros(3))
per_run = collections.defaultdict(lambda: collections.defaultdict(lambda: np.zeros(3)))
for f in glob.glob("results/highlevel_1120/eval/option/ippo/*/*.json"):
    run = os.path.basename(f).split("__")[0]
    for kit, v in json.load(open(f))["sums"]["draw"].items():
        for i, t in enumerate(TYPES):
            s_, att = v["success"][i], v["success"][i] + v["wrong"][i] + v["timeout"][i]
            agg[(kit, t)] += [s_, att, v["success_steps"][i]]
            per_run[run]["unseen" if kit in ("F", "G") else "seen"] += [s_, att, v["success_steps"][i]]
fig, axes = plt.subplots(2, 1, figsize=(7.03, 3.6), sharex=True)
w = 0.2
for j, (kit, (lab, col)) in enumerate(KIT.items()):
    rate = [agg[(kit, t)][0] / agg[(kit, t)][1] for t in TYPES]
    steps = [agg[(kit, t)][2] / max(agg[(kit, t)][0], 1) for t in TYPES]
    numbers[f"option/{kit}"] = dict(zip(TYPES, np.round(rate, 3).tolist()))
    numbers[f"option_steps/{kit}"] = dict(zip(TYPES, np.round(steps, 2).tolist()))
    axes[0].bar(np.arange(len(TYPES)) + (j - 1.5) * w, rate, w, color=col, label=lab)
    axes[1].bar(np.arange(len(TYPES)) + (j - 1.5) * w, steps, w, color=col)
sr = np.array([[v["seen"][0] / v["seen"][1], v["unseen"][0] / v["unseen"][1]] for v in per_run.values()])
st = np.array([[v["seen"][2] / v["seen"][0], v["unseen"][2] / v["unseen"][0]] for v in per_run.values()])
numbers["option/test_rate"] = {"seen": float(sr[:, 0].mean()), "unseen": float(sr[:, 1].mean()),
                               "p": float(stats.ttest_rel(sr[:, 0], sr[:, 1]).pvalue), "n": len(sr)}
numbers["option/test_steps"] = {"seen": float(st[:, 0].mean()), "unseen": float(st[:, 1].mean()),
                                "p": float(stats.ttest_rel(st[:, 0], st[:, 1]).pvalue), "n": len(st)}
axes[1].set_xticks(range(len(TYPES)), TYPE_NAME)
axes[0].set_ylim(0.6, 1.0)
axes[0].set_ylabel("Success rate")
axes[1].set_ylabel("Steps to success")
axes[0].legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.25))
for ax in axes:
    style(ax)
fig.tight_layout()
fig.savefig(f"{OUT}/option_eval.png", dpi=220, bbox_inches="tight")
plt.close(fig)

# 3. training results from W&B: option success per set, prep gain per set (short runs)
api = wandb.Api(timeout=180)
runs = [r for r in api.runs("cilab-overcooked/overcooked-v3-palette-1103-alert-20-hl-train", per_page=300) if r.state == "finished"]
opt = collections.defaultdict(list)
prep = collections.defaultdict(list)
prep_long = collections.defaultdict(list)
for r in runs:
    st = r.config.get("SET")
    if r.name.startswith("hl_option_"):
        opt[st].append(r.summary.get("option/all/success_rate"))
    elif r.name.startswith("hl_prep_"):
        g = r.summary.get("prep/gain")
        (prep_long if r.name.endswith("_long") else prep)[st].append(g)
numbers["train/option_success"] = {s: [round(x, 3) for x in opt[s] if x is not None] for s in SETS}
numbers["train/prep_gain"] = {s: [round(x, 2) for x in prep[s] if x is not None] for s in SETS}
numbers["train/prep_long_gain"] = {s: [round(x, 2) for x in prep_long[s] if x is not None] for s in SETS}
allg = [x for s in SETS for x in prep[s] if x is not None]
numbers["train/prep_gain_test"] = {"mean": float(np.mean(allg)), "n": len(allg),
                                   "t": float(stats.ttest_1samp(allg, 0).statistic), "p": float(stats.ttest_1samp(allg, 0).pvalue)}
fig, axes = plt.subplots(1, 2, figsize=(7.03, 2.2))
for i, s in enumerate(SETS):
    v = [x for x in opt[s] if x is not None]
    axes[0].scatter(np.full(len(v), i) + np.random.default_rng(i).uniform(-0.12, 0.12, len(v)), v, s=9, color="#2a78d6")
    v = [x for x in prep[s] if x is not None]
    axes[1].scatter(np.full(len(v), i) + np.random.default_rng(i).uniform(-0.12, 0.12, len(v)), v, s=9, color="#eb6834",
                    label="2e7 steps" if i == 0 else None)
    v = [x for x in prep_long[s] if x is not None]
    if v:
        axes[1].scatter(np.full(len(v), i) + 0.25, v, s=9, color="#7B4FB8", marker="D", label="2e8 steps" if not axes[1].get_legend_handles_labels()[1].count("2e8 steps") else None)
for ax, title, yl in ((axes[0], "Option policy: goal success at the end of training", "Success rate (A + B–E)"),
                      (axes[1], "Preparation policy: gain over IPPO in the windows", "Team points after a change\n(prep − IPPO, per window)")):
    ax.set_xticks(range(len(SETS)), [SET_NAME[s] for s in SETS], rotation=25, ha="right")
    ax.set_title(title, fontsize=7.2)
    ax.set_ylabel(yl)
    style(ax)
axes[1].axhline(0, color="#30343B", lw=0.6)
axes[1].legend(frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig(f"{OUT}/hl_training.png", dpi=220, bbox_inches="tight")
plt.close(fig)
json.dump(numbers, open(f"{OUT}/numbers.json", "w"), indent=1)
print(json.dumps(numbers, indent=0)[:3000])
