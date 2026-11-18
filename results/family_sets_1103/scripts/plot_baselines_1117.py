"""The baselines at alert 20 on the six sets (11-17, user: summary with figures), from the per-method evaluation
projects (overcooked-v3-palette-1103-eval-<m>, runs <m>_selfplay_<set>_<plan>) and the partner JSONs
(data/partner_eval/{random,h0}/). Methods: IPPO-RNN, IPPO-CNN, E3T, FCP (paper), UPD; PBT where evaluated.
Per seed: SP (with itself), XP (with the other seeds), random partner and H0 (both seats); a seed's value is its mean
over the six sets (n = 10 seeds; UPD / PBT 6). 95 % CI over the seeds; Welch vs IPPO-RNN, Holm within a panel.
Writes baselines/summary_1117_mean[_train|_test].png (mean over the sets), summary_1117_sets[...].png (the six sets): SP, XP and with H0 in one graph, BR (heuristic) and H0 beside the methods, ORACLE
dashed; no suffix = the train + test plan (11-17 user) and data/baselines_1117.json.
    python results/family_sets_1103/scripts/plot_baselines_1117.py"""
import gzip, json, os, sys
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
import wandb

sys.path.insert(0, os.path.dirname(__file__))
from summarize_zoo import holm, per_seed  # noqa: E402

HERE = "results/family_sets_1103"; OUT = os.path.join(HERE, "baselines"); CACHE = os.path.join(HERE, "data", "eval_cache", "v1117")
E = "cilab-overcooked"; P = "overcooked-v3-palette-1103-eval-"
SETS = [("split_2_family", "Partition 1"), ("split_3_family", "Partition 2"), ("outage_2_family", "Blackout 1"),
        ("outage_3_family", "Blackout 2"), ("distance_2_family", "Inversion 1"), ("distance_3_family", "Inversion 2")]
PLANS = {"train": "Train kitchens", "train_test": "Train + test", "test": "Test kitchens"}
# method -> (label, colour, partner-JSON key)
# 11-17 (user): the baselines IPPO, FCP, E3T, UPD, PBT (as Carroll et al. 2019 ran it for Overcooked), MEP -- in this
# order; IPPO-CNN dropped. BR (heuristic) and H0 drawn beside them.
METH = {"rnn": ("IPPO", "#2a78d6", "rnn"), "fcp": ("FCP", "#eb6834", "fcppaper"), "e3t": ("E3T", "#1A9E77", "e3t"),
        "upd": ("UPD", "#7B4FB8", "upd"), "pbt": ("PBT", "#C2378B", "pbt"), "mep": ("MEP", "#B08900", "mep"),
        # the scripted partners (one policy each, no CI): BR = the GREEDY planner (round 2 of 11-16), H0 = it staying
        # with p 0.5; SP = paired with itself, with H0 = paired with H0
        "br": ("BR (heuristic)", "#3C4043", "br"), "h0": ("H0", "#9AA0A6", "h0")}
plt.rcParams.update({"font.family": "serif", "font.serif": ["Linux Libertine O", "Libertinus Serif", "DejaVu Serif"],
                     "font.size": 7.2, "axes.labelsize": 7.2, "xtick.labelsize": 6.9, "ytick.labelsize": 6.9,
                     "legend.fontsize": 7.5, "axes.edgecolor": "#98A1AA", "xtick.color": "#98A1AA", "ytick.color": "#98A1AA",
                     "xtick.labelcolor": "#30343B", "ytick.labelcolor": "#30343B", "hatch.linewidth": 0.5,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5})


def fetch(m):
    """Each finished <m>_selfplay_<set>_<plan> run's pair episodes into CACHE/<m>/<plan>/<set>/ (the copy of the result
    artifact logged into the method's own project)."""
    project = P + m
    try:
        runs = list(wandb.Api(timeout=180).runs(f"{E}/{project}", per_page=300))
    except ValueError:  # no evaluation project yet (e.g. MEP before its first evaluation)
        return
    for r in runs:
        parts = r.name.split("_selfplay_")
        if r.state != "finished" or len(parts) != 2 or parts[0] != m:
            continue
        plan = r.config.get("run_label") or r.config.get("run-label")
        s = (r.config.get("source_config") or {}).get("ENV_KWARGS.pool_maps")
        f = os.path.join(CACHE, m, plan or "", s or "", "agent_reward_episodes.json.gz")
        if plan not in PLANS or not s or os.path.exists(f):
            continue
        arts = [a for a in r.logged_artifacts() if a.type == "crossplay-evaluation" and f"/{project}/" in a.qualified_name]
        if arts:
            arts[-1].download(root=os.path.dirname(f))


def selfplay(m, plan, s):
    f = os.path.join(CACHE, m, plan, s, "agent_reward_episodes.json.gz")
    if not os.path.exists(f):
        return None
    ps = json.load(gzip.open(f))
    return {"SP": per_seed(ps, lambda p: p["agent_0_seed"] == p["agent_1_seed"]),
            "XP": per_seed(ps, lambda p: p["agent_0_seed"] != p["agent_1_seed"])}


def partner(m, who, plan, s):
    f = os.path.join(HERE, "data", "partner_eval", who, METH[m][2], "alert-20", plan, f"{s}.json")
    if not os.path.exists(f):
        return None
    d = json.load(open(f)); per = defaultdict(list)
    for k, v in d["returns"].items():
        per[k.split("/")[0]].extend(v)
    # policy keys name the seed (".._seed<k>.." or "s<k>"); fall back to the order
    out = {}
    for i, (k, v) in enumerate(sorted(per.items())):
        digits = "".join(ch if ch.isdigit() else " " for ch in k.split("seed")[-1]).split()
        out[int(digits[0]) if digits else i] = float(np.mean(v))
    return out


def over_sets(per_set):
    """{set: {seed: v}} over all six sets -> per-seed means (seeds present in every set); None if a set is missing."""
    if len(per_set) < len(SETS) or any(v is None for v in per_set.values()):
        return None
    seeds = sorted(set.intersection(*[set(d) for d in per_set.values()]))
    return np.array([np.mean([per_set[s][k] for s in per_set]) for k in seeds]) if seeds else None


def ci95(x):
    return 1.96 * np.std(x, ddof=1) / np.sqrt(len(x)) if x is not None and len(x) > 1 else 0.0


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


def style(ax):
    ax.grid(axis="y", color="#DDE2E7", lw=0.65, zorder=0); ax.spines[["top", "right"]].set_visible(False)


def main():
    for m in METH:
        if m not in ("br", "h0"):
            fetch(m)
    sets = [s for s, _ in SETS]
    data = {}   # (m, kind, plan) -> per-seed over-set array;  per-set means kept for the set figure
    per_set_means = defaultdict(dict)
    for m in [m for m in METH if m not in ("br", "h0")]:
        for plan in PLANS:
            sp = {s: selfplay(m, plan, s) for s in sets}
            for kind in ("SP", "XP"):
                d = {s: (v[kind] if v else None) for s, v in sp.items()}
                data[(m, kind, plan)] = over_sets(d)
                per_set_means[(m, kind, plan)] = {s: float(np.mean(list(v.values()))) for s, v in d.items() if v}
            d = {s: partner(m, "random", plan, s) for s in sets}
            data[(m, "random", plan)] = over_sets(d)
            per_set_means[(m, "random", plan)] = {s: float(np.mean(list(v.values()))) for s, v in d.items() if v}
        d = {s: partner(m, "h0", "train_test", s) for s in sets}
        data[(m, "H0", "train_test")] = over_sets(d)
        per_set_means[(m, "H0", "train_test")] = {s: float(np.mean(list(v.values()))) for s, v in d.items() if v}
    ref = {}
    for who in ("h0", "br"):
        f = lambda s: os.path.join(HERE, "data", "partner_eval", "h0", who, "alert-20", "train_test", f"{s}.json")
        vals = [np.mean([x for v in json.load(open(f(s)))["returns"].values() for x in v]) for s in sets if os.path.exists(f(s))]
        ref[who] = float(np.mean(vals)) if len(vals) == len(sets) else None

    def test_row(kind, plan, methods):
        base = data[("rnn", kind, plan)]; ps, ms = [], []
        for m in methods:
            x = data[(m, kind, plan)]
            if m != "rnn" and x is not None and base is not None:
                ps.append(stats.ttest_ind(x, base, equal_var=False).pvalue); ms.append(m)
        return dict(zip(ms, holm(np.array(ps)))) if ps else {}

    # scripted partners per set: BR x BR from the GREEDY round-2 cells (every plan), BR x H0 and H0 x H0 from the H0
    # JSONs (train + test only, where H0 was evaluated)
    g2 = json.load(open("outputs/oracle/improve_1116_greedy_r2_tests.json"))["cells"]
    cells = json.load(open("outputs/oracle/improve_1116_sel_tg.json"))["cells"]   # the 11-16 improved ORACLE
    pal = {"split_2_family": "partition_1", "split_3_family": "partition_2", "outage_2_family": "blackout_1",
           "outage_3_family": "blackout_2", "distance_2_family": "inversion_1", "distance_3_family": "inversion_2"}

    def scripted(who, s, plan):
        f = os.path.join(HERE, "data", "partner_eval", "h0", who, "alert-20", plan, f"{s}.json")
        return float(np.mean([x for v in json.load(open(f))["returns"].values() for x in v])) if os.path.exists(f) else None
    SCRIPTED = {}
    for plan in PLANS:
        SCRIPTED[("br", "SP", plan)] = {s: g2[f"plan_{plan}:palette_{pal[s]}"]["after"] for s in sets}
        SCRIPTED[("br", "H0", plan)] = {s: scripted("br", s, plan) for s in sets}
        SCRIPTED[("h0", "SP", plan)] = {s: scripted("h0", s, plan) for s in sets}
        SCRIPTED[("h0", "H0", plan)] = {s: scripted("h0", s, plan) for s in sets}
    for key, d in SCRIPTED.items():
        if all(v is not None for v in d.values()):
            data[key] = np.array([np.mean(list(d.values()))])
    os.makedirs(OUT, exist_ok=True)
    # 11-17 (user): SP, XP and with H0 in one graph, as zoo_a20_mean drew them (SP hatched, XP solid, the third dotted),
    # ORACLE dashed, no significance stars, no PBT for now, BR (heuristic) and H0 beside the methods; the train + test
    # plan first, then train only and test only (H0 was evaluated on train + test only)
    DRAWN = list(METH)  # PBT / MEP appear once their six sets are evaluated (11-17, user: PBT not drawn for now)
    DRAWN = [m for m in DRAWN if m not in ("pbt", "mep") or all(per_set_means[(m, "XP", "train_test")].get(s) for s in sets)]
    KINDS = (("SP", "hatch"), ("XP", "solid"), ("H0", "dot"))
    w = 0.26
    PLAN_NAME = {"train_test": "train + test", "train": "train only", "test": "test only"}

    def draw(ax, ms, get):
        """Per method the SP / XP / with-H0 bars with 95 % CI (none for the one-policy scripted partners)."""
        for i, m in enumerate(ms):
            col = METH[m][1]
            for j, (k, sty) in enumerate(KINDS):
                v = get(m, k)
                if v is None:
                    continue
                x = i + (j - 1) * w
                ax.bar(x, v.mean(), w * 0.9, color="white" if sty == "hatch" else col, edgecolor=col, lw=0.8,
                       hatch="//" if sty == "hatch" else None, ls=":" if sty == "dot" else "-",
                       alpha=0.75 if sty == "dot" else 1, zorder=2)
                if len(v) > 1:
                    ax.errorbar(x, v.mean(), yerr=ci95(v), fmt="none", ecolor="#30343B", elinewidth=0.6, capsize=1.5, zorder=3)
        ax.set_xticks(range(len(ms)), [METH[m][0] for m in ms], rotation=25, ha="right"); style(ax)

    legend = [plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="#5F6368", hatch="//"),
              plt.Rectangle((0, 0), 1, 1, color="#5F6368"),
              plt.Rectangle((0, 0), 1, 1, facecolor="#5F6368", edgecolor="#5F6368", ls=":", alpha=0.75),
              plt.Line2D([0], [0], color="#5F6368", ls="--", lw=0.8)]
    # with H0 = the mean of the two seats (11-17, user; not written in the figure)
    names = ["SP (with itself)", "XP (same method, other seeds)", "With H0", "Oracle"]
    for old in os.listdir(OUT):
        if old.startswith("summary_1117_"):
            os.remove(os.path.join(OUT, old))
    oracle_by_plan = {}
    for plan in ("train_test", "train", "test"):
        oracle = {s: cells[f"plan_{plan}:palette_{pal[s]}"]["mean"] for s in sets}; oracle_by_plan[plan] = oracle
        suffix = "" if plan == "train_test" else f"_{plan}"

        def set_vec(m, k, s, plan=plan):
            if m in ("br", "h0"):
                v = SCRIPTED.get((m, k, plan), {}).get(s)
                return None if v is None else np.array([v])
            if k in ("SP", "XP"):
                v = selfplay(m, plan, s); v = v[k] if v else None
            else:
                v = partner(m, "h0", plan, s)
            return np.array(list(v.values())) if v else None

        # 1. all methods, mean over the six sets
        ms = [m for m in DRAWN if any(data.get((m, k, plan)) is not None for k in ("SP", "XP", "H0"))]
        fig, ax = plt.subplots(figsize=(7.03, 2.4))
        draw(ax, ms, lambda m, k: data.get((m, k, plan)))
        ax.axhline(np.mean(list(oracle.values())), color="#5F6368", ls="--", lw=0.8, zorder=1.8)
        ax.set_ylabel(f"Episode return, {PLAN_NAME[plan]}\n(alert 20, mean over the six sets)")
        fig.legend(legend, names, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.07), frameon=False)
        fig.tight_layout(); fig.savefig(os.path.join(OUT, f"summary_1117_mean{suffix}.png"), dpi=300, bbox_inches="tight")
        plt.close(fig)
        # 2. the six sets in one figure, and 3. each set on its own, drawn as the mean graph
        allm = [m for m in DRAWN if any(set_vec(m, k, s) is not None for k in ("SP", "XP", "H0") for s in sets)]
        # 11-17 (user): three rows, one family per row (Partition, Blackout, Inversion)
        fig, axes = plt.subplots(3, 2, figsize=(7.03, 6.6), sharey=True)
        for ax, (s, name) in zip(axes.flat, SETS):
            draw(ax, allm, lambda m, k: set_vec(m, k, s))
            ax.axhline(oracle[s], color="#5F6368", ls="--", lw=0.8, zorder=1.8)
            ax.set_title(name, fontsize=7.2, color="#30343B", loc="left")
        for ax in axes[:, 0]:
            ax.set_ylabel(f"Episode return ({PLAN_NAME[plan]})")
        fig.legend(legend, names, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.02), frameon=False)
        fig.tight_layout(); fig.savefig(os.path.join(OUT, f"summary_1117_sets{suffix}.png"), dpi=300, bbox_inches="tight")
        plt.close(fig)
        # (11-17, user: no separate figure per set)
    ref["oracle"] = oracle_by_plan
    methods = [m for m in METH if m not in ("br", "h0", "pbt")]

    summary = {f"{m}|{k}|{p}": (None if v is None else {"mean": float(v.mean()), "ci95": float(ci95(v)), "n": int(len(v))})
               for (m, k, p), v in data.items()}
    summary["ref"] = ref
    summary["per_set"] = {f"{m}|{k}|{p}": v for (m, k, p), v in per_set_means.items()}
    summary["tests_vs_rnn"] = {f"{k}|{p}": {m: float(q) for m, q in test_row(k, p, methods).items()}
                               for k in ("XP", "SP", "random") for p in PLANS} | {"H0|train_test": {m: float(q) for m, q in test_row("H0", "train_test", methods).items()}}
    json.dump(summary, open(os.path.join(HERE, "data", "baselines_1117.json"), "w"), indent=1)
    for k, v in summary.items():
        if "|" in k and isinstance(v, dict) and "mean" in v:
            print(k, f"{v['mean']:.1f} +-{v['ci95']:.1f} n={v['n']}")
    print("ref", ref); print("tests", json.dumps(summary["tests_vs_rnn"]))


if __name__ == "__main__":
    from jaxmarl._env import load_project_env

    load_project_env()
    main()
