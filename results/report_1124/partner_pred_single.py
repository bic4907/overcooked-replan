"""The six-set partner predictor as one panel (11-24, user: "1개짜리도"): next-interaction accuracy of the h0 predictor
for partners never seen in training (held-out IPPO seeds, FCP, E3T, UPD, PBT, MEP), seen kitchens vs unseen F, G;
mean over the three predictor seeds (11-24 user: no majority-class mark). Column width 3.349 in. Writes partner_pred_single.png.
    python results/report_1124/partner_pred_single.py"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = [json.load(open(f"results/partner_pred/runs/sets_h0_s{s}.json"))["sets"] for s in range(3)]
GROUPS = [("IPPO", "rnn_seen", "rnn_F", "rnn_G")] + [
    (n, f"{m}_B", f"{m}_F", f"{m}_G") for m, n in
    [("fcppaper", "FCP"), ("e3t", "E3T"), ("upd", "UPD"), ("pbt", "PBT"), ("mep", "MEP")]]
plt.rcParams.update({"font.family": "serif", "font.serif": ["Linux Libertine O", "Libertinus Serif", "DejaVu Serif"],
                     "font.size": 7.2, "axes.labelsize": 7.2, "xtick.labelsize": 6.9, "ytick.labelsize": 6.9,
                     "legend.fontsize": 7.0, "axes.edgecolor": "#98A1AA", "axes.linewidth": 0.6,
                     "xtick.color": "#98A1AA", "ytick.color": "#98A1AA", "xtick.labelcolor": "#30343B",
                     "ytick.labelcolor": "#30343B"})
fig, ax = plt.subplots(figsize=(3.349, 2.1))
w = 0.27
for j, (lab, col) in enumerate([("Seen", "#2a78d6"), ("Unseen F", "#eb6834"), ("Unseen G", "#1A9E77")]):
    vals = [np.mean([r[f"{g[j + 1]}/all"]["next_type"]["acc_after_no_none"] for r in R]) for g in GROUPS]
    ax.bar(np.arange(len(GROUPS)) + (j - 1) * w, vals, w * 0.95, color=col, label=lab, zorder=2)
ax.set_xticks(range(len(GROUPS)), [g[0] for g in GROUPS])
ax.set_ylim(0, 1)
ax.set_ylabel("Accuracy")
ax.grid(axis="y", color="#DADCE0", lw=0.5, zorder=0)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.18), handlelength=1.2, columnspacing=0.9)
fig.tight_layout()
fig.savefig("results/report_1124/partner_pred_single.png", dpi=300, bbox_inches="tight")
print("wrote results/report_1124/partner_pred_single.png")
