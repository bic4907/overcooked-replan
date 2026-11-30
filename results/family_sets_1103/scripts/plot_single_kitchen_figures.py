"""Single-kitchen specialists against the same method trained on the same kitchens, A + B-G (11-26, user: method by
method, SP / XP / SK in three figures). Plan "all" (11-26, user: A, then five of B-G, each kitchen 20 times in the 24
episodes -- train_test weighs F and G), alert 20, six sets.
A method is drawn once its single-kitchen results exist (11-27, user: E3T too, before its all-kitchen runs): SK then,
and SP / XP (and H0) once the all-kitchen evaluation exists too (absent bars otherwise):
  all-kitchen evaluation  data/eval_cache/single_kitchen/<prefix>/<plan>/<set>/agent_reward_episodes.json[.gz]: the
                          output of eval_crossplay_overcooked_v3.py --output-dir there (IPPO on "all":
                          outputs/monitor_scripts/sk_all_eval_1126.sh), or fetched from W&B project ALL[m][0], runs
                          <ALL[m][1]>_selfplay_<set>_<plan> (their crossplay-evaluation artifact)
  single-kitchen results  single_kitchen_30m/<m>/<plan>/<set>.json (single_kitchen_eval.py --budget 30m-rooms)
Per seed, whole-episode score: SP with itself and XP with the other seeds (summarize_zoo.per_seed, both seats), SK the
specialists of one seed in both seats (in each stretch the one of its kitchen); a seed's value is its mean over the six
sets; 95 % CI over seeds (1.96 s / sqrt n, as plot_baselines_1117.py).
H0 (11-26, user: back as in summary_1117): the all-kitchen runs with the H0 scripted partner (the GREEDY planner staying
with p 0.5), both seats -- data/partner_eval/h0/<prefix>/alert-20/<plan>/<set>.json (planner_eval.py --method rnn-full;
outputs/monitor_scripts/w06_h0_all_1126.sh); drawn where all six sets exist. The specialists with H0 (SK-H0,
single_kitchen_h0.py, data/partner_eval/h0/<single records name>/...) are printed and stored, not drawn.
Writes single_kitchen_figures/score/{mean,sets}.png (the layout of baselines/summary_1117_mean / _sets: per method the
bars SK, SP, XP, H0; Oracle dashed where the plan has one -- not "all") and data/single_kitchen_compare.json: per method
the scores and Welch tests SK vs SP and SK vs XP over seeds (and SK-H0 vs H0), and the behaviour metrics
(behavior_metrics.py "per_pair" of the records plot_behavior.py SINGLE_KITCHEN=1 draws) split / stock / handoff / stay,
SK vs SP / XP over pairs.
    PYTHONPATH=. python results/family_sets_1103/scripts/plot_single_kitchen_figures.py"""
import gzip, json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(__file__))
from summarize_zoo import per_seed  # noqa: E402

HERE = "results/family_sets_1103"; OUT = os.path.join(HERE, "single_kitchen_figures", "score")
CACHE = os.path.join(HERE, "data", "eval_cache", "single_kitchen"); BEH = os.path.join(HERE, "data", "behavior")
E = "cilab-overcooked"; PLAN = os.environ.get("PLAN", "all")  # 11-26: PLAN=train_test draws the earlier plan
SETS = [("split_2_family", "Partition 1"), ("split_3_family", "Partition 2"), ("outage_2_family", "Blackout 1"),
        ("outage_3_family", "Blackout 2"), ("distance_2_family", "Inversion 1"), ("distance_3_family", "Inversion 2")]
# method -> (label, colour of plot_baselines_1117.py, all-kitchen evaluation (project, run-name prefix), behaviour
# records (all-kitchen, single-kitchen) under data/behavior/alert-20/). IPPO's all-kitchen runs are the pall runs
# (...-alert-20-train_full); the others' all-kitchen runs (fpopall / pe3all / pudall / pbtall / mppall) are evaluated
# under these names once trained -- change the prefix here if their evaluation runs are named otherwise.
ALL = {"ippo": ("IPPO", "#2a78d6", ("overcooked-v3-palette-1103-eval-rnn", "rnn-full"), ("full", "single_ippo")),
       "fcp": ("FCP", "#eb6834", ("overcooked-v3-palette-1103-eval-fcp", "fcp-full"), ("fcp_full", "single_fcp")),
       "e3t": ("E3T", "#1A9E77", ("overcooked-v3-palette-1103-eval-e3t", "e3t-full"), ("e3t_full", "single_e3t")),
       "upd": ("UPD", "#7B4FB8", ("overcooked-v3-palette-1103-eval-upd", "upd-full"), ("upd_full", "single_upd")),
       "pbt": ("PBT", "#C2378B", ("overcooked-v3-palette-1103-eval-pbt", "pbt-full"), ("pbt_full", "single_pbt")),
       "mep": ("MEP", "#B08900", ("overcooked-v3-palette-1103-eval-mep", "mep-full"), ("mep_full", "single_mep"))}
# 11-27 (user: "일단 그거로 임시 결과만 피규어로", "b-e로 평가한걸 그려야지", "fullseen ... 통일"): until a method's
# all-kitchen runs are evaluated, its SP / XP / H0 bars come from the same method trained on A + B-E, evaluated on the
# kitchens it was trained on -- the plan "train" (A, then B-E) of the 11-17 evaluation (10 seeds) -- as SK on "all" is on
# kitchens the specialists were trained on (11-27 user: no "*" or note on the figure for it).
# method -> (evaluation cache of its A + B-E runs, their plan, H0 folder)
INTERIM = {"e3t": (os.path.join(HERE, "data", "eval_cache", "v1117", "e3t"), "train", "e3t")}
# figure -> (legend label, bar style): SP hatched, XP solid and H0 dotted as in summary_1117, SK cross-hatched
KINDS = {"sp": ("SP", "hatch"), "xp": ("XP", "solid"), "sk": ("SK", "cross"), "h0": ("H0", "dot")}
METRICS = {"split": SETS[:2], "stock": SETS[2:4], "handoff": SETS, "stay": SETS}
PAL = {"split_2_family": "partition_1", "split_3_family": "partition_2", "outage_2_family": "blackout_1",
       "outage_3_family": "blackout_2", "distance_2_family": "inversion_1", "distance_3_family": "inversion_2"}
plt.rcParams.update({"font.family": "serif", "font.serif": ["Linux Libertine O", "Libertinus Serif", "DejaVu Serif"],
                     "font.size": 7.2, "axes.labelsize": 7.2, "xtick.labelsize": 6.9, "ytick.labelsize": 6.9,
                     "legend.fontsize": 7.5, "axes.edgecolor": "#98A1AA", "xtick.color": "#98A1AA", "ytick.color": "#98A1AA",
                     "xtick.labelcolor": "#30343B", "ytick.labelcolor": "#30343B", "hatch.linewidth": 0.5,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5})


def fetch(m):
    """The all-kitchen evaluation's pair episodes of each set into CACHE/<prefix>/<plan>/<set>/ (once)."""
    project, prefix = ALL[m][2]
    import wandb

    try:
        runs = list(wandb.Api(timeout=180).runs(f"{E}/{project}", per_page=300))
    except ValueError:  # no such project yet
        return
    for r in runs:
        if r.state != "finished" or not r.name.startswith(f"{prefix}_selfplay_") or not r.name.endswith(f"_{PLAN}"):
            continue
        s = (r.config.get("source_config") or {}).get("ENV_KWARGS.pool_maps")
        plan = r.config.get("run_label") or r.config.get("run-label")
        f = os.path.join(CACHE, prefix, PLAN, s or "", "agent_reward_episodes.json.gz")
        if plan != PLAN or not s or os.path.exists(f) or os.path.exists(f[:-3]):
            continue
        arts = [a for a in r.logged_artifacts() if a.type == "crossplay-evaluation" and f"/{project}/" in a.qualified_name]
        if arts:
            arts[-1].download(root=os.path.dirname(f))


def all_kitchen(m, s, root=None, plan=None):
    """{"sp": {seed: v}, "xp": {seed: v}} of the all-kitchen runs on one set (or of the cache root / plan), or None."""
    f = os.path.join(root or os.path.join(CACHE, ALL[m][2][1]), plan or PLAN, s, "agent_reward_episodes.json")
    if os.path.exists(f + ".gz"):
        ps = json.load(gzip.open(f + ".gz"))
    elif os.path.exists(f):  # a local evaluation (--output-dir) keeps it uncompressed
        ps = json.load(open(f))
    else:
        return None
    return {"sp": per_seed(ps, lambda p: p["agent_0_seed"] == p["agent_1_seed"]),
            "xp": per_seed(ps, lambda p: p["agent_0_seed"] != p["agent_1_seed"])}


def single_kitchen(m, s):
    """{seed: v} of the single-kitchen specialists, a seed's specialists in both seats (SK), or None."""
    f = os.path.join(HERE, "single_kitchen_30m", m, PLAN, f"{s}.json")
    if not os.path.exists(f):
        return None
    return {int(p.split("-")[0]): float(np.sum(d["stretch_scores"], axis=1).mean())
            for p, d in json.load(open(f))["pairs"].items() if p.split("-")[0] == p.split("-")[1]}


def with_h0(folder, s, plan=None):
    """11-26: {seed: v} of one set with the H0 partner (mean of the two seats' episodes), or None."""
    f = os.path.join(HERE, "data", "partner_eval", "h0", folder, "alert-20", plan or PLAN, f"{s}.json")
    if not os.path.exists(f):
        return None
    per = {}
    for k, v in json.load(open(f))["returns"].items():  # "<seed>/<seat>"
        per.setdefault(int(k.split("/")[0]), []).extend(v)
    return {k: float(np.mean(v)) for k, v in sorted(per.items())}


def over_sets(per_set):
    """{set: {seed: v}} -> per-seed means over the six sets (seeds present in every set)."""
    seeds = sorted(set.intersection(*[set(d) for d in per_set.values()]))
    return np.array([np.mean([d[k] for d in per_set.values()]) for k in seeds])


def ci95(x):
    return 1.96 * np.std(x, ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


def welch(a, b):
    return float(stats.ttest_ind(a, b, equal_var=False).pvalue) if len(a) > 1 and len(b) > 1 else float("nan")


def style(ax):
    ax.grid(axis="y", color="#DDE2E7", lw=0.65); ax.spines[["top", "right"]].set_visible(False)


def bar(ax, x, v, col, sty, w):
    ax.bar(x, v.mean(), w * 0.9, color="white" if sty in ("hatch", "cross") else col, edgecolor=col, lw=0.8,
           hatch="//" if sty == "hatch" else "xx" if sty == "cross" else None, ls=":" if sty == "dot" else "-",
           alpha=0.75 if sty == "dot" else 1, zorder=2)
    if len(v) > 1:
        ax.errorbar(x, v.mean(), yerr=ci95(v), fmt="none", ecolor="#30343B", elinewidth=0.6, capsize=1.5, zorder=3)


def behaviour(m):
    """Per metric: SK / SP / XP per pair (mean over each set's changes, then over the sets), with Welch tests."""
    M = json.load(open(os.path.join(BEH, "metrics.json"))); full, single = ALL[m][3]
    out = {}
    for key, sets in METRICS.items():
        groups = {}
        for name, folder, typ in (("sk", single, "SP"), ("sp", full, "SP"), ("xp", full, "XP")):
            entries = [M.get(f"{folder}/alert-20/{PLAN}/{s}") for s, _ in sets]
            if any(e is None for e in entries):
                continue  # 11-27: no all-kitchen records yet (SK alone)
            per = [{p: v[0] for p, v in e.get("per_pair", {}).get(key, {}).items()
                    if (p.split("-")[0] == p.split("-")[1]) == (typ == "SP")} for e in entries]
            common = sorted(set.intersection(*[set(d) for d in per]))
            x = np.array([np.mean([d[p] for d in per]) for p in common])
            groups[name] = {"mean": float(x.mean()), "ci95": float(ci95(x)), "n_pairs": len(x),
                            "n_changes": int(sum(e.get(typ, {}).get(key, (0, 0))[1] for e in entries)), "_x": x}
        if "sk" in groups:
            out[key] = {"sets": [s for s, _ in sets],
                        **{f"p_sk_vs_{g}": welch(groups["sk"]["_x"], groups[g]["_x"]) if g in groups else None for g in ("sp", "xp")},
                        **{g: {k: v for k, v in d.items() if k != "_x"} for g, d in groups.items()}}
    return out


def main():
    sets = [s for s, _ in SETS]
    per = {}  # (m, kind) -> {set: {seed: v}}
    sk_h0 = {}  # m -> {set: {seed: v}}: the specialists with H0 (not drawn)
    interim = set()  # 11-27: methods whose SP / XP / H0 are the A + B-E runs' (INTERIM)
    for m in ALL:
        if not all(os.path.exists(os.path.join(HERE, "single_kitchen_30m", m, PLAN, f"{s}.json")) for s in sets):
            continue  # no specialists yet: not drawn, nothing to fetch
        fetch(m)
        per[(m, "sk")] = {s: single_kitchen(m, s) for s in sets}
        a = {s: all_kitchen(m, s) for s in sets}; h0_folder, h0_plan = ALL[m][2][1], PLAN
        if any(v is None for v in a.values()) and m in INTERIM:
            a = {s: all_kitchen(m, s, INTERIM[m][0], INTERIM[m][1]) for s in sets}; h0_folder, h0_plan = INTERIM[m][2], INTERIM[m][1]
            if all(v is not None for v in a.values()):
                interim.add(m)
        if all(v is not None for v in a.values()):
            per[(m, "sp")] = {s: v["sp"] for s, v in a.items()}; per[(m, "xp")] = {s: v["xp"] for s, v in a.items()}
            # 11-26: H0 with the all-kitchen runs (drawn) and with the specialists (stored only), where all six sets exist
            h = {s: with_h0(h0_folder, s, h0_plan) for s in sets}
            if all(v is not None for v in h.values()):
                per[(m, "h0")] = h
        h = {s: with_h0(ALL[m][3][1], s) for s in sets}
        if all(v is not None for v in h.values()):
            sk_h0[m] = h
    ms = [m for m in ALL if (m, "sk") in per]
    cells = json.load(open("outputs/oracle/improve_1116_sel_tg.json"))["cells"]
    oracle = {s: cells[f"plan_{PLAN}:palette_{PAL[s]}"]["mean"] for s in sets if f"plan_{PLAN}:palette_{PAL[s]}" in cells}
    os.makedirs(OUT, exist_ok=True)
    mean = {k: v for k, v in ((key, over_sets(d)) for key, d in per.items())}
    # one y axis for the three figures (mean and per set apart): the highest bar + interval or Oracle line
    top_mean = 1.05 * max([np.mean(list(oracle.values())) if oracle else 0] + [v.mean() + ci95(v) for v in mean.values()])
    vec = lambda m, kind, s: np.array(list(per[(m, kind)][s].values()))
    top_sets = 1.05 * max(list(oracle.values()) + [vec(m, k, s).mean() + ci95(vec(m, k, s)) for (m, k) in per for s in sets])
    w = 0.2; ylabel = {"all": "Score (all kitchens)", "train_test": "Score (train + test)"}.get(PLAN, f"Score ({PLAN})")
    # 11-26 (user: "따로 그리는건 behavior만이고 score는 기존과 같은 방식으로"): one figure as summary_1117_mean / _sets,
    # each method a group of bars, SK first (leftmost), then SP, XP of the same method trained on every kitchen
    # (11-26, user: and H0, that method with the H0 partner, dotted as in summary_1117; absent without its data)
    order = ("sk", "sp", "xp", "h0")
    legend = [plt.Rectangle((0, 0), 1, 1, facecolor="white" if KINDS[k][1] in ("hatch", "cross") else "#5F6368",
                            edgecolor="#5F6368", hatch="//" if KINDS[k][1] == "hatch" else "xx" if KINDS[k][1] == "cross" else None,
                            ls=":" if KINDS[k][1] == "dot" else "-", alpha=0.75 if KINDS[k][1] == "dot" else 1) for k in order]
    names = [KINDS[k][0] for k in order]
    if oracle:
        legend.append(plt.Line2D([0], [0], color="#5F6368", ls="--", lw=0.8)); names.append("Oracle")

    ticks = [ALL[m][0] for m in ms]

    def group(ax, i, m, value):
        for j, kind in enumerate(order):
            if (m, kind) in per:
                bar(ax, i + (j - (len(order) - 1) / 2) * w, value(m, kind), ALL[m][1], KINDS[kind][1], w)

    # 1. mean over the six sets, as summary_1117_mean
    fig, ax = plt.subplots(figsize=(7.03, 2.4))
    for i, m in enumerate(ms):
        group(ax, i, m, lambda m, kind: mean[(m, kind)])
    if oracle:
        ax.axhline(np.mean(list(oracle.values())), color="#5F6368", ls="--", lw=0.8, zorder=1.8)
    ax.set_xticks(range(len(ms)), ticks, rotation=25, ha="right"); ax.set_xlim(-0.8, len(ms) - 0.2)
    ax.set_ylim(0, top_mean); style(ax); ax.set_ylabel(ylabel)
    fig.legend(legend, names, ncol=len(names), loc="upper center", bbox_to_anchor=(0.5, 1.07), frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "mean.png"), dpi=300, bbox_inches="tight"); plt.close(fig)
    # 2. the six sets, as summary_1117_sets (one family per row)
    fig, axes = plt.subplots(3, 2, figsize=(7.03, 6.6), sharey=True)
    for ax, (s, sname) in zip(axes.flat, SETS):
        for i, m in enumerate(ms):
            group(ax, i, m, lambda m, kind: vec(m, kind, s))
        if s in oracle:
            ax.axhline(oracle[s], color="#5F6368", ls="--", lw=0.8, zorder=1.8)
        ax.set_xticks(range(len(ms)), ticks, rotation=25, ha="right"); ax.set_xlim(-0.8, len(ms) - 0.2)
        ax.set_ylim(0, top_sets); style(ax); ax.set_title(sname, fontsize=7.2, color="#30343B", loc="left")
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    fig.legend(legend, names, ncol=len(names), loc="upper center", bbox_to_anchor=(0.5, 1.02), frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "sets.png"), dpi=300, bbox_inches="tight"); plt.close(fig)
    report = {}
    for m in ms:
        sk, sp, xp = mean[(m, "sk")], mean.get((m, "sp")), mean.get((m, "xp"))  # 11-27: SP / XP absent before the all-kitchen runs
        # 11-26: H0 (all-kitchen runs with H0) and SK-H0 (the specialists with H0) where evaluated
        h0 = mean.get((m, "h0")); skh = over_sets(sk_h0[m]) if m in sk_h0 else None
        kinds = (("sk", sk, per[(m, "sk")]),) + tuple((k, mean[(m, k)], per[(m, k)]) for k in ("sp", "xp") if (m, k) in per)
        extra = ((("h0", h0, per[(m, "h0")]),) if h0 is not None else ()) + ((("sk_h0", skh, sk_h0[m]),) if skh is not None else ())
        kinds += extra
        report[m] = {"score": {k: {"mean": float(v.mean()), "ci95": float(ci95(v)), "n_seeds": len(v),
                                   "per_set": {s: float(np.mean(list(d[s].values()))) for s in sets}}
                               for k, v, d in kinds},
                     "p_sk_vs_sp": welch(sk, sp) if sp is not None else None, "p_sk_vs_xp": welch(sk, xp) if xp is not None else None,
                     "p_sk_h0_vs_h0": welch(skh, h0) if h0 is not None and skh is not None else None,
                     "behaviour": behaviour(m), "interim_a_be": m in interim}
        r = report[m]
        if sp is None:
            print(f"== {ALL[m][0]}: score SK {sk.mean():.1f} +-{ci95(sk):.1f} (n {len(sk)})  (no all-kitchen evaluation yet)  per set "
                  + " ".join(f"{np.mean(list(per[(m, 'sk')][s].values())):.1f}" for s in sets))
        else:
            print(f"== {ALL[m][0]}{' (SP / XP / H0 interim: trained on A + B-E)' if m in interim else ''}: score SK {sk.mean():.1f} +-{ci95(sk):.1f} (n {len(sk)})  SP {sp.mean():.1f} +-{ci95(sp):.1f} "
                  f"(n {len(sp)})  XP {xp.mean():.1f} +-{ci95(xp):.1f} (n {len(xp)})  Welch SK-SP p {r['p_sk_vs_sp']:.2g}, "
                  f"SK-XP p {r['p_sk_vs_xp']:.2g}")
        for k, v, d in extra:
            print(f"   {k.upper()} {v.mean():.1f} +-{ci95(v):.1f} (n {len(v)})  per set "
                  + " ".join(f"{np.mean(list(d[s].values())):.1f}" for s in sets))
        if r["p_sk_h0_vs_h0"] is not None:
            print(f"   Welch SK_H0-H0 p {r['p_sk_h0_vs_h0']:.2g}")
        for key, b in r["behaviour"].items():
            print(f"   {key:8s} " + "  ".join(f"{g.upper()} {b[g]['mean']:.3f} +-{b[g]['ci95']:.3f} (pairs {b[g]['n_pairs']}, "
                                              f"changes {b[g]['n_changes']})" for g in ("sk", "sp", "xp") if g in b)
                  + (f"  Welch SK-SP p {b['p_sk_vs_sp']:.2g}, SK-XP p {b['p_sk_vs_xp']:.2g}" if "sp" in b else ""))
    missing = [m for m in ALL if m not in ms]
    print("not drawn (no single-kitchen results):", missing, " SK only (no all-kitchen evaluation):",
          [m for m in ms if (m, "sp") not in per])
    json.dump(report, open(os.path.join(HERE, "data", "single_kitchen_compare.json"), "w"), indent=1)


if __name__ == "__main__":
    from jaxmarl._env import load_project_env

    load_project_env()
    main()
