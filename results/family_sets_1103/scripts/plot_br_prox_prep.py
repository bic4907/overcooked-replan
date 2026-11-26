"""BR-Prox with the original and the extended evaluation population (ledger 3, 11-25): the extended population adds the
preparation candidates (zone claiming, stockpiling events; 11-20 user) to ZSC-Eval's candidate pool before the k-DPP
selection, so 1-4 of each set's 10 selected candidates are preparation candidates. Left: each method's BR-Prox (IQM)
averaged over the six sets, original vs extended; right: the 48 method x set cells, extended against original.
Train + test plan. Writes zsceval/br_prox_prep_compare.png. Text width 7.03 in.
    python results/family_sets_1103/scripts/plot_br_prox_prep.py"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

sys.path.insert(0, os.path.dirname(__file__))
from plot_baselines_1117 import SETS  # noqa: E402

# methods, colours and score keys as plot_zsceval_sets.py (not imported: it draws its figures on import)
METH = [("rnn", "IPPO", "#2a78d6", "rnn"), ("fcp", "FCP", "#eb6834", "fcppaper"), ("e3t", "E3T", "#1A9E77", "e3t"),
        ("upd", "UPD", "#7B4FB8", "upd"), ("pbt", "PBT", "#C2378B", "pbt"), ("mep", "MEP", "#B08900", "mep"),
        ("br", "BR (heuristic)", "#3C4043", "br_planner"), ("h0", "H0", "#9AA0A6", "h0")]
plt.rcParams.update({"font.family": "serif", "font.serif": ["Linux Libertine O", "Libertinus Serif", "DejaVu Serif"],
                     "pdf.fonttype": 42, "font.size": 7.2, "axes.labelsize": 7.2, "xtick.labelsize": 6.9,
                     "ytick.labelsize": 6.9, "legend.fontsize": 7.5, "axes.edgecolor": "#98A1AA",
                     "axes.linewidth": 0.6, "xtick.color": "#98A1AA", "ytick.color": "#98A1AA",
                     "xtick.labelcolor": "#30343B", "ytick.labelcolor": "#30343B", "hatch.linewidth": 0.5,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5})

Z = "results/family_sets_1103/zsceval"
orig = json.load(open(os.path.join(Z, "br_prox_train_test.json")))
ext = json.load(open(os.path.join(Z, "br_prox_prep_train_test.json")))
fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.03, 2.5), gridspec_kw={"width_ratios": [2.2, 1]})
w = 0.38
for i, (_, label, col, key) in enumerate(METH):
    for j, (d, hatch) in enumerate(((orig, None), (ext, "////"))):
        v = np.array([d[key][s]["iqm"] for s, _ in SETS])
        x = i + (j - 0.5) * w
        ax.bar(x, v.mean(), w * 0.92, color="white" if hatch else col, edgecolor=col, lw=0.8, hatch=hatch, zorder=2)
        ax.errorbar(x, v.mean(), yerr=v.std(ddof=1) / np.sqrt(len(v)), fmt="none", ecolor="#30343B", elinewidth=0.6,
                    capsize=1.2, zorder=3)
    bx.scatter([orig[key][s]["iqm"] for s, _ in SETS], [ext[key][s]["iqm"] for s, _ in SETS], s=9, color=col,
               edgecolor="none", zorder=3, label=label)
ax.set_xticks(range(len(METH)), [label for _, label, _, _ in METH], rotation=25, ha="right")
ax.set_ylabel("BR-Prox")
ax.set_ylim(0, 1)
ax.legend(handles=[Patch(facecolor="#5F6368", edgecolor="#5F6368", label="Original"),
                   Patch(facecolor="white", edgecolor="#5F6368", hatch="////", label="Extended")],
          ncol=2, loc="upper left", frameon=False)
bx.plot([0, 1], [0, 1], color="#98A1AA", lw=0.6, ls="--", zorder=1)
bx.set_xlim(0, 1)
bx.set_ylim(0, 1)
bx.set_xlabel("Original")
bx.set_ylabel("Extended")
bx.set_aspect("equal")
for a in (ax, bx):
    a.spines[["top", "right"]].set_visible(False)
    a.grid(axis="y", color="#DADCE0", lw=0.5, zorder=0)
    a.set_axisbelow(True)
fig.tight_layout()
out = os.path.join(Z, "br_prox_prep_compare.png")
fig.savefig(out, dpi=300, bbox_inches="tight")
print("wrote", out)
