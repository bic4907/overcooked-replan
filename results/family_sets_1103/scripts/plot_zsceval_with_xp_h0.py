"""ZSC-Eval BR-Prox set against SP / XP / with-H0 (11-24, user: "zsc-eval 결과는 with h0이나 xp 옆에 붙여서";
then "sp도 두고, br-prox 결과 따로 보여주는걸로, 대신 대조가 되도록"): one row per evaluation plan (train / train + test /
test); left panel the team points per 450-step episode -- SP (with itself; hatched), XP (same method, other seeds;
solid), with H0 (light, dotted edge) -- and right panel, on its own 0-1 axis, BR-Prox (IQM of
min(1, J(ego, partner) / J(BR, partner))), the methods in the same order and colours on both sides so a row reads
across. Mean over the six sets; 95 % CI over the 10 seeds (SP / XP / H0: t-interval of plot_baselines_1117.py;
BR-Prox: bootstrap over the seeds). BR (heuristic) and H0 are one policy each: no XP and no CI; H0's SP is H0 x H0.
Reads data/baselines_1117.json and zsceval/br_prox_<plan>.json. Writes zsceval/xp_h0_brprox.png. Text width 7.03 in.
    python results/family_sets_1103/scripts/plot_zsceval_with_xp_h0.py"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

HERE = "results/family_sets_1103"
PLANS = {"train": "Train", "train_test": "Train + test", "test": "Test"}
# order and colours of plot_baselines_1117.py; key in br_prox_<plan>.json
METH = [("rnn", "IPPO", "#2a78d6", "rnn"), ("fcp", "FCP", "#eb6834", "fcppaper"), ("e3t", "E3T", "#1A9E77", "e3t"),
        ("upd", "UPD", "#7B4FB8", "upd"), ("pbt", "PBT", "#C2378B", "pbt"), ("mep", "MEP", "#B08900", "mep"),
        ("br", "BR (heuristic)", "#3C4043", "br_planner"), ("h0", "H0", "#9AA0A6", "h0")]
plt.rcParams.update({"font.family": "serif", "font.serif": ["Linux Libertine O", "Libertinus Serif", "DejaVu Serif"],
                     "pdf.fonttype": 42, "font.size": 7.2, "axes.labelsize": 7.2, "xtick.labelsize": 6.9,
                     "ytick.labelsize": 6.9, "legend.fontsize": 7.5, "axes.edgecolor": "#98A1AA",
                     "axes.linewidth": 0.6, "xtick.color": "#98A1AA", "ytick.color": "#98A1AA",
                     "xtick.labelcolor": "#30343B", "ytick.labelcolor": "#30343B", "hatch.linewidth": 0.5,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5})

base = json.load(open(os.path.join(HERE, "data", "baselines_1117.json")))
w = 0.26
fig, axes = plt.subplots(3, 2, figsize=(7.03, 6.6), gridspec_kw={"width_ratios": [2.4, 1]}, sharex="col")
summary = {}
for (ax, bx), (plan, title) in zip(axes, PLANS.items()):
    bp = json.load(open(os.path.join(HERE, "zsceval", f"br_prox_{plan}.json")))
    for i, (m, label, col, key) in enumerate(METH):
        row = {}
        for j, (kind, sty) in enumerate((("SP", "hatch"), ("XP", "solid"), ("H0", "dot"))):
            v = base.get(f"{m}|{kind}|{plan}")
            if v is None or (kind == "XP" and m in ("br", "h0")):
                continue
            x = i + (j - 1) * w
            ax.bar(x, v["mean"], w * 0.92, color="white" if sty == "hatch" else col, edgecolor=col, lw=0.8,
                   hatch="////" if sty == "hatch" else None, ls=":" if sty == "dot" else "-",
                   alpha=0.4 if sty == "dot" else 1, zorder=2)
            if v["n"] > 1:
                ax.errorbar(x, v["mean"], yerr=v["ci95"], fmt="none", ecolor="#30343B", elinewidth=0.6, capsize=1.5, zorder=3)
            row[kind] = round(v["mean"], 1)
        r = bp[key]["mean"]
        lo, hi = r["ci95"]
        bx.bar(i, r["iqm"], 0.62, color=col, edgecolor=col, lw=0.8, zorder=2)
        if key not in ("br_planner", "h0"):
            bx.errorbar(i, r["iqm"], yerr=[[r["iqm"] - lo], [hi - r["iqm"]]], fmt="none", ecolor="#30343B",
                        elinewidth=0.6, capsize=1.5, zorder=3)
        row["BR-Prox"] = round(r["iqm"], 3)
        summary[f"{plan}/{m}"] = row
    ax.set_ylim(0, 190)
    bx.set_ylim(0, 1)
    ax.set_ylabel(title)
    bx.set_ylabel("")
    for a in (ax, bx):
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", color="#DADCE0", lw=0.5, zorder=0)
        a.set_axisbelow(True)
axes[0][0].set_title("Score", fontsize=7.2, color="#30343B")
axes[0][1].set_title("BR-Prox", fontsize=7.2, color="#30343B")
labels = [label for _, label, _, _ in METH]
axes[-1][0].set_xticks(range(len(METH)), labels, rotation=25, ha="right")
axes[-1][1].set_xticks(range(len(METH)), labels, rotation=35, ha="right")
legend = [Patch(facecolor="white", edgecolor="#5F6368", hatch="////", label="SP"),
          Patch(facecolor="#5F6368", edgecolor="#5F6368", label="XP"),
          Patch(facecolor="#5F6368", alpha=0.4, edgecolor="#5F6368", ls=":", label="H0")]
fig.legend(handles=legend, ncol=3, loc="upper left", bbox_to_anchor=(0.06, 1.025), frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "zsceval", "xp_h0_brprox.png"), dpi=300, bbox_inches="tight")
json.dump(summary, open(os.path.join(HERE, "zsceval", "xp_h0_brprox.json"), "w"), indent=1)
print("wrote", os.path.join(HERE, "zsceval", "xp_h0_brprox.png"))
