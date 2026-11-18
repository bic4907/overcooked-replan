"""The baselines beside IPPO-RNN (11-16), written to baselines/:
  zoo_a20_mean     alert 20, mean over the five FCP sets: per method SP (hatched), XP (solid) and the score with the
                   RNN models it never met (x RNN, dotted edge) -- RNN, CNN, E3T, FCP (paper) and FCP on the zoo
                   population; stars: Welch vs RNN XP over the 10 seeds, Holm within the panel; ORACLE dashed
  zoo_a20_sets     the same per set, zero-shot score only (XP for RNN / CNN / E3T, x RNN for the FCPs), SP as a tick
  random_a20       the score with a uniformly random partner (both seats), RNN vs FCP, per set and their mean
  fcp_alert_sweep  per alert condition, mean over the five FCP sets: RNN and FCP, SP and XP
95 % CI over the 10 seeds; a seed's value is its mean over the sets. Reads data/eval_cache/{<cond>,fcp/<cond>,fcp_rnn,
zoo}/ (FCP matrices fetched from ...-<cond>-fcp-eval when missing) and data/partner_eval/random/.
    python results/family_sets_1103/scripts/plot_baselines.py"""
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(__file__))
from summarize_zoo import fetch, holm, over_sets, scores  # noqa: E402

HERE = "results/family_sets_1103"; OUT = os.path.join(HERE, "baselines")
P = "cilab-overcooked/overcooked-v3-palette-1103"
FIVE = [("split_2_family", "Partition 1"), ("split_3_family", "Partition 2"), ("outage_2_family", "Blackout 1"),
        ("distance_2_family", "Inversion 1"), ("distance_3_family", "Inversion 2")]
SETS = [s for s, _ in FIVE]
PLANS = {"train": "Train (A, B-E)", "train_test": "Train + test (F, G 3rd and 5th)", "test": "Test (F, G only)"}
CONDS = {"alert-00": "0", "alert-05": "5", "alert-10": "10", "alert-15": "15", "alert-20": "20", "alert-rd": "5-20"}
# method -> (label, colour)
METH = {"rnn": ("IPPO-RNN", "#2a78d6"), "cnn": ("IPPO-CNN", "#8C6D31"), "e3t": ("E3T", "#1A9E77"),
        "fcp": ("FCP", "#eb6834"), "fcpzoo": ("FCP (zoo)", "#B3261E")}
plt.rcParams.update({"font.family": "serif", "font.serif": ["Linux Libertine O", "Libertinus Serif", "DejaVu Serif"],
                     "font.size": 7.2, "axes.labelsize": 7.2, "xtick.labelsize": 6.9, "ytick.labelsize": 6.9,
                     "legend.fontsize": 7.5, "axes.edgecolor": "#98A1AA", "xtick.color": "#98A1AA", "ytick.color": "#98A1AA",
                     "xtick.labelcolor": "#30343B", "ytick.labelcolor": "#30343B", "hatch.linewidth": 0.5,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5})


def ci95(x):
    return 1.96 * np.std(x, ddof=1) / np.sqrt(len(x)) if x is not None and len(x) > 1 else 0.0


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


def style(ax):
    ax.grid(axis="y", color="#DDE2E7", lw=0.65, zorder=0); ax.spines[["top", "right"]].set_visible(False)


def per_set(sub, plan, kind, label=None):
    """{set: {seed: v}} of SP / XP (kind) or of the x RNN score (label = the method's ALGORITHM)."""
    out = {}
    for s in SETS:
        v = scores(sub, plan, s, label)
        if v:
            out[s] = v["xRNN" if label else kind]
    return out


def vec(d, sets=None):
    d = {s: v for s, v in d.items() if sets is None or s in sets}
    return over_sets(d) if len(d) else None


def collect(plan):
    """method -> {SP, XP, xRNN: per-set dicts} at alert 20."""
    subs = {"rnn": "alert-20", "cnn": "zoo/cnn", "e3t": "zoo/e3t", "fcp": "fcp/alert-20", "fcpzoo": "zoo/fcpzoo"}
    xsub = {"e3t": ("zoo/e3t-rnn", "E3T"), "fcp": ("fcp_rnn/alert-20", "FCP"), "fcpzoo": ("zoo/fcpzoo-rnn", "FCP")}
    d = {}
    for m, sub in subs.items():
        d[m] = {"SP": per_set(sub, plan, "SP"), "XP": per_set(sub, plan, "XP")}
        if m in xsub and plan != "train":
            d[m]["xRNN"] = per_set(xsub[m][0], plan, None, xsub[m][1])
    return d


def zoo_mean(data):
    fig, axes = plt.subplots(1, 3, figsize=(7.03, 2.3), sharey=True)
    oracle = json.load(open(os.path.join(HERE, "oracle_plans_general.json")))
    w = 0.26
    for ax, (plan, title) in zip(axes, PLANS.items()):
        d = data[plan]; sets = set.intersection(*[set(d[m]["XP"]) for m in METH])
        ref = vec(d["rnn"]["XP"], sets); tests = []
        for i, (m, (label, col)) in enumerate(METH.items()):
            for j, (k, sty) in enumerate((("SP", "hatch"), ("XP", "solid"), ("xRNN", "dot"))):
                v = vec(d[m].get(k, {}), sets) if k in d[m] else None
                if v is None:
                    continue
                x = i + (j - 1) * w
                ax.bar(x, v.mean(), w * 0.9, color="white" if sty == "hatch" else col, edgecolor=col, lw=0.8,
                       hatch="//" if sty == "hatch" else None, ls=":" if sty == "dot" else "-",
                       alpha=0.75 if sty == "dot" else 1, zorder=2)
                ax.errorbar(x, v.mean(), yerr=ci95(v), fmt="none", ecolor="#30343B", elinewidth=0.6, capsize=1.5, zorder=3)
                if k != "SP" and not (m == "rnn" and k == "XP"):
                    t = stats.ttest_ind(v, ref, equal_var=False); tests.append((x, v.mean() + ci95(v), t.pvalue))
        for (x, y, _), p in zip(tests, holm(np.array([t[2] for t in tests]))):
            ax.text(x, y + 2, stars(p), ha="center", va="bottom", fontsize=5.5, color="#30343B", rotation=90)
        ax.axhline(np.mean([oracle[plan][s]["total"] for s in sets]), color="#5F6368", ls="--", lw=0.8, zorder=1)
        ax.set_xticks(range(len(METH)), [l for l, _ in METH.values()], rotation=25, ha="right")
        ax.set_title(title, fontsize=7.2, color="#30343B", loc="left"); style(ax)
    axes[0].set_ylabel("Episode return (alert 20)")
    h = [plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="#5F6368", hatch="//"),
         plt.Rectangle((0, 0), 1, 1, color="#5F6368"),
         plt.Rectangle((0, 0), 1, 1, facecolor="#5F6368", edgecolor="#5F6368", ls=":", alpha=0.75),
         plt.Line2D([0], [0], color="#5F6368", ls="--", lw=0.8)]
    fig.legend(h, ["SP", "XP (same method, other seeds)", "x IPPO-RNN (partners never met)", "Oracle"], ncol=4,
               loc="upper center", bbox_to_anchor=(0.5, 1.08), frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "zoo_a20_mean.png"), dpi=300, bbox_inches="tight"); plt.close(fig)


def zoo_sets(data):
    fig, axes = plt.subplots(2, 1, figsize=(7.03, 3.9), sharex=True, sharey=True)
    oracle = json.load(open(os.path.join(HERE, "oracle_plans_general.json")))
    w = 0.16
    zs = {"rnn": "XP", "cnn": "XP", "e3t": "XP", "fcp": "xRNN", "fcpzoo": "xRNN"}
    for ax, plan in zip(axes, ["train_test", "test"]):
        d = data[plan]
        for i, s in enumerate(SETS):
            for j, (m, (label, col)) in enumerate(METH.items()):
                v = d[m].get(zs[m], {}).get(s); sp = d[m]["SP"].get(s)
                if v is None:
                    continue
                v = np.array(list(v.values())); x = i + (j - 2) * w
                ax.bar(x, v.mean(), w * 0.9, color=col, zorder=2)
                ax.errorbar(x, v.mean(), yerr=ci95(v), fmt="none", ecolor="#30343B", elinewidth=0.6, capsize=1.2, zorder=3)
                if sp is not None:
                    ax.plot([x - w * 0.45, x + w * 0.45], [np.mean(list(sp.values()))] * 2, color="#30343B", lw=0.9, zorder=4)
            ax.plot([i - 2.6 * w, i + 2.6 * w], [oracle[plan][s]["total"]] * 2, color="#5F6368", ls="--", lw=0.8, zorder=1)
        ax.set_ylabel(f"{PLANS[plan].split(' (')[0]}\nepisode return"); style(ax)
    axes[-1].set_xticks(range(len(SETS)), [n for _, n in FIVE])
    h = [plt.Rectangle((0, 0), 1, 1, color=c) for _, c in METH.values()]
    h += [plt.Line2D([0], [0], color="#30343B", lw=0.9), plt.Line2D([0], [0], color="#5F6368", ls="--", lw=0.8)]
    fig.legend(h, ["IPPO-RNN XP", "IPPO-CNN XP", "E3T XP", "FCP x IPPO-RNN", "FCP (zoo) x IPPO-RNN", "SP", "Oracle"],
               ncol=7, loc="upper center", bbox_to_anchor=(0.5, 1.04), frameon=False, handlelength=1.3, columnspacing=0.9)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "zoo_a20_sets.png"), dpi=300, bbox_inches="tight"); plt.close(fig)


def random_partner():
    def load(method, plan):
        out = {}
        for s, _ in FIVE + [("outage_3_family", "Blackout 2")]:
            f = os.path.join(HERE, "data", "partner_eval", "random", method, "alert-20", plan, f"{s}.json")
            if os.path.exists(f):
                r = json.load(open(f))["returns"]; seeds = sorted({int(k.split("/")[0]) for k in r})
                out[s] = {k: float(np.mean(r[f"{k}/0"] + r[f"{k}/1"])) for k in seeds}
        return out
    cols = {"rnn": METH["rnn"], "fcp": METH["fcp"]}
    fig, axes = plt.subplots(1, 3, figsize=(7.03, 2.2), sharey=True)
    w = 0.36
    for ax, (plan, title) in zip(axes, PLANS.items()):
        d = {m: load(m, plan) for m in cols}; sets = [s for s in SETS if all(s in d[m] for m in cols)]
        names = dict(FIVE)
        for i, s in enumerate(sets + ["mean"]):
            vs = {}
            for j, (m, (label, col)) in enumerate(cols.items()):
                v = over_sets({k: d[m][k] for k in sets}) if s == "mean" else np.array(list(d[m][s].values()))
                vs[m] = v; x = i + (j - 0.5) * w
                ax.bar(x, v.mean(), w * 0.9, color=col, zorder=2)
                ax.errorbar(x, v.mean(), yerr=ci95(v), fmt="none", ecolor="#30343B", elinewidth=0.6, capsize=1.2, zorder=3)
            if s == "mean":
                p = stats.ttest_ind(vs["fcp"], vs["rnn"], equal_var=False).pvalue
                ax.text(i, max(v.mean() + ci95(v) for v in vs.values()) + 2, stars(p), ha="center", fontsize=6)
        ax.set_xticks(range(len(sets) + 1), [names[s].replace("ition ", ".").replace("out ", ".").replace("ersion ", ".")
                                              for s in sets] + ["Mean"], rotation=30, ha="right")
        ax.set_title(title, fontsize=7.2, color="#30343B", loc="left"); style(ax)
    axes[0].set_ylabel("Return with a random partner")
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for _, c in cols.values()], [l for l, _ in cols.values()], ncol=2,
               loc="upper center", bbox_to_anchor=(0.5, 1.08), frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "random_a20.png"), dpi=300, bbox_inches="tight"); plt.close(fig)


def fcp_sweep():
    for c in CONDS:
        fetch(f"{P}-{c}-fcp-eval", f"fcp/{c}")
    fig, axes = plt.subplots(1, 3, figsize=(7.03, 2.2), sharey=True)
    x = np.arange(len(CONDS))
    for ax, (plan, title) in zip(axes, PLANS.items()):
        for m, sub in (("rnn", "{c}"), ("fcp", "fcp/{c}")):
            label, col = METH[m]
            for k, ls, mfc in (("XP", "-", None), ("SP", "--", "white")):
                ys, es = [], []
                for c in CONDS:
                    v = vec(per_set(sub.format(c=c), plan, k), set(SETS))
                    ys.append(np.nan if v is None else v.mean()); es.append(0 if v is None else ci95(v))
                ax.errorbar(x, ys, yerr=es, color=col, ls=ls, marker="o", ms=2.5, mfc=mfc, lw=1.0, elinewidth=0.6,
                            capsize=1.5, label=f"{label} {k}")
        ax.set_xticks(x, list(CONDS.values())); ax.set_title(title, fontsize=7.2, color="#30343B", loc="left"); style(ax)
    axes[1].set_xlabel("Alert length (steps before the change)")
    axes[0].set_ylabel("Episode return (5 sets)")
    hs, ls_ = axes[0].get_legend_handles_labels()
    fig.legend(hs, ls_, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.08), frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fcp_alert_sweep.png"), dpi=300, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fetch(f"{P}-alert-20-fcp-eval", "fcp/alert-20")
    data = {plan: collect(plan) for plan in PLANS}
    zoo_mean(data); zoo_sets(data); random_partner(); fcp_sweep()
    print("wrote", sorted(os.listdir(OUT)))
