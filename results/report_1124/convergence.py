"""Convergence check of the training runs behind the 11-24 results (user 11-24: "각 결과들에 대해, 수렴하는지 체크").
Read-only: fetches sampled W&B histories (train/episode_return = sparse episode return; option/all/success_rate;
prep/score, prep/gain) of finished runs, caches them in results/report_1124/convergence_cache.pkl, and writes
results/report_1124/convergence.json and convergence.png.

Criterion per run (x = env step as a fraction of the run's last logged step, y = the metric):
  * delta  = (mean of the last 10% of steps - mean of the preceding 10%) / |mean of the last 10%|
  * slope  = OLS slope of y on x over the last 20%, as the change per 10% of training relative to the final value,
             with a 95% CI (t distribution)
  * converged  if |delta| < 2% or the slope CI includes 0 (the user's rule); otherwise "rising" / "falling" by sign
  * collapse   if the final value is < 80% of the peak of the smoothed curve (rolling mean of 5 points)
  * dead seed  if the final value is < 25% of the set's median final value
Per group x set: n, fraction converged, median final value, median delta, CV of final over seeds; per group a Wilcoxon
signed-rank test of delta over all runs (is there a common upward drift left?).
Figure: per set, the mean and min-max over seeds of the smoothed curve divided by the set's mean final value.
    PYTHONPATH=. python results/report_1124/convergence.py [--refetch]"""
import collections
import concurrent.futures as cf
import json
import os
import pickle
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

OUT = "results/report_1124"
CACHE = f"{OUT}/convergence_cache.pkl"
E = "cilab-overcooked/"
P = E + "overcooked-v3-palette-1103-alert-20-"
SETS = ["split_2_family", "split_3_family", "outage_2_family", "outage_3_family", "distance_2_family", "distance_3_family"]
SET_NAME = dict(zip(SETS, ["Partition 1", "Partition 2", "Blackout 1", "Blackout 2", "Inversion 1", "Inversion 2"]))
SET_NAME.update({"solo_split": "Solo Partition", "solo_outage": "Solo Blackout", "solo_distance": "Solo Inversion"})
SET_COLOR = dict(zip(SETS, ["#2a78d6", "#7fb2ea", "#eb6834", "#f3a77f", "#1A9E77", "#7fcdb3"]))
SET_COLOR.update({"solo_split": "#2a78d6", "solo_outage": "#eb6834", "solo_distance": "#1A9E77"})
RET = ["train/episode_return"]
SETRE = r"((?:split|outage|distance)_\d_family|solo_(?:split|outage|distance))"
# group: (label, project, name regex with the set as group 1, metric keys (first = primary), candidate sample per set)
GROUPS = collections.OrderedDict([
    ("ippo", ("IPPO", P + "train", rf"^ippo_rnn_palette_pool_{SETRE}_seed\d+$", RET, None)),
    ("ippo_testonly", ("IPPO test-only", P + "train", rf"^ippo_rnn_palette_pool_unseen_{SETRE}_seed\d+$", RET, None)),
    ("ippo_all", ("IPPO all kitchens", P + "train_full", rf"^ippo_rnn_palette_pool_all_{SETRE}_seed\d+$", RET, None)),
    ("fcp_br", ("FCP BR", P + "fcp-train", rf"^fcp_rnn_palette_pool_{SETRE}_seed\d+$", RET, None)),
    ("fcp_pop", ("FCP partners", P + "fcp-train", rf"^ippo_rnn_palette_pool_{SETRE}_seed\d+$", RET, None)),
    ("e3t", ("E3T", P + "e3t-train", rf"^e3t_rnn_palette_pool_{SETRE}_seed\d+$", RET, None)),
    ("upd", ("UPD", P + "upd-train", rf"^upd_rnn_palette_pool_{SETRE}_seed\d+$", RET, None)),
    ("pbt", ("PBT", P + "pbt-train", rf"^pp_rnn_palette_pool_{SETRE}_seed\d+$", RET, None)),
    ("mep_br", ("MEP BR", P + "mep-train", rf"^fcp-mep_rnn_palette_pool_{SETRE}_seed\d+$", RET, None)),
    ("mep_pop", ("MEP population", P + "mep-train", rf"^pp_rnn_palette_pool_{SETRE}_seed\d+$", RET, None)),
    ("zsc_br", ("ZSC mid BR", P + "zsceval-train", rf"^fcp-zsc_br_rnn_{SETRE}_cand\d+$", RET, None)),
    ("zsc_br_prep", ("ZSC prep BR", P + "zsceval-train", rf"^fcp-zsc_br_prep_rnn_{SETRE}_cand\d+$", RET, None)),
    ("zsc_cand", ("ZSC candidates", P + "zsceval-train", rf"^pp_rnn_palette_pool_all_{SETRE}_seed\d+$", RET, 10)),
    ("zsc_prep_cand", ("ZSC prep cand.", P + "zsceval-train", rf"^zsc_prep_rnn_{SETRE}_cand\d+$", RET, 10)),
    ("hl_option", ("HL option", P + "hl-train", rf"^hl_option_{SETRE}_seed\d+$", ["option/all/success_rate"], None)),
    ("hl_prep", ("HL prep 2e7", P + "hl-train", rf"^hl_prep_{SETRE}_seed\d+$", ["prep/score", "prep/gain"], None)),
    ("hl_prep_long", ("HL prep 2e8", P + "hl-train", rf"^hl_prep_{SETRE}_seed\d+_long$", ["prep/score", "prep/gain"], None)),
    ("solo", ("Solo PPO", E + "overcooked-v3-solo-1120-alert-20-train", rf"^ippo_rnn_solo_pool_{SETRE}_seed\d+$", RET, None)),
])


def fetch():
    from jaxmarl._env import load_project_env
    load_project_env()
    import wandb
    api = wandb.Api(timeout=180)
    by_proj = {}
    jobs = []
    for g, (_, proj, rx, keys, sample) in GROUPS.items():
        if proj not in by_proj:
            by_proj[proj] = [r for r in api.runs(proj, per_page=500) if r.state == "finished"]
        latest = {}
        for r in by_proj[proj]:
            m = re.match(rx, r.name)
            if m and (r.name not in latest or r.created_at > latest[r.name].created_at):
                latest[r.name] = r
        runs = sorted(latest.values(), key=lambda r: r.name)
        if sample:
            per = collections.defaultdict(list)
            for r in runs:
                per[re.match(rx, r.name).group(1)].append(r)
            runs = [x for v in per.values() for x in [v[i] for i in np.linspace(0, len(v) - 1, min(sample, len(v))).round().astype(int)]]
        jobs += [(g, re.match(rx, r.name).group(1), r, keys) for r in runs]
    print(len(jobs), "runs", flush=True)

    def one(job):
        g, st, r, keys = job
        out = {}
        for k in keys:
            h = r.history(keys=[k, "train/env_step"], samples=300, pandas=False)
            if not h:  # metric logged without env_step: fall back to the W&B step
                h = [{"train/env_step": x["_step"], k: x[k]} for x in r.history(keys=[k], samples=300, pandas=False)]
            h = sorted((float(x["train/env_step"]), float(x[k])) for x in h if x.get(k) is not None)
            out[k] = np.array(h).reshape(-1, 2)
        return dict(group=g, set=st, name=r.name, id=r.id, total=r.config.get("TOTAL_TIMESTEPS"), hist=out)

    res = []
    with cf.ThreadPoolExecutor(6) as ex:
        for i, x in enumerate(ex.map(one, jobs)):
            res.append(x)
            if i % 100 == 0:
                print(i, flush=True)
    pickle.dump(res, open(CACHE, "wb"))
    return res


def analyse(h):
    x, y = h[:, 0], h[:, 1]
    x = x / x.max()
    last, prev = y[x > 0.9], y[(x > 0.8) & (x <= 0.9)]
    final = float(last.mean())
    scale = max(abs(final), 1e-9)
    delta = (final - prev.mean()) / scale if len(prev) else np.nan
    w = x > 0.8
    lr = stats.linregress(x[w], y[w])
    t = stats.t.ppf(0.975, w.sum() - 2)
    lo, hi = (lr.slope - t * lr.stderr) * 0.1 / scale, (lr.slope + t * lr.stderr) * 0.1 / scale
    sm = np.convolve(y, np.ones(5) / 5, mode="valid") if len(y) >= 5 else y
    peak = float(sm.max())
    conv = bool(abs(delta) < 0.02 or lo <= 0 <= hi)
    status = "converged" if conv else ("rising" if delta > 0 else "falling")
    return dict(final=final, delta=float(delta), slope10=float(lr.slope * 0.1 / scale), slope10_ci=[float(lo), float(hi)],
                status=status, collapse=bool(peak > 0 and final < 0.8 * peak), peak=peak, n_points=int(len(y)),
                last_step=float(h[:, 0].max()))


def main():
    res = pickle.load(open(CACHE, "rb")) if os.path.exists(CACHE) and "--refetch" not in sys.argv else fetch()
    per = collections.defaultdict(list)
    for r in res:
        k = GROUPS[r["group"]][3][0]
        h = r["hist"].get(k)
        if h is None or len(h) < 20:
            print("skip", r["name"], None if h is None else len(h))
            continue
        a = analyse(h)
        if "prep/gain" in r["hist"] and len(r["hist"]["prep/gain"]) >= 20:
            g = r["hist"]["prep/gain"]
            gx = g[:, 0] / g[:, 0].max()
            a["gain_last10"] = float(g[gx > 0.9, 1].mean())
            a["gain_prev10"] = float(g[(gx > 0.8) & (gx <= 0.9), 1].mean())
            lr = stats.linregress(gx[gx > 0.8], g[gx > 0.8, 1])
            a["gain_slope_p"] = float(lr.pvalue)
        a.update(name=r["name"], id=r["id"])
        per[(r["group"], r["set"])].append((a, h))

    out = {"criterion": ("per run, x = env step / last step; delta = (mean last 10% - mean preceding 10%) / |mean last 10%|; "
                         "slope10 = OLS slope over the last 20% x 0.1 / |final| with 95% CI; converged if |delta| < 2% "
                         "or slope CI includes 0, else rising/falling; collapse if final < 0.8 x peak of 5-pt rolling mean"),
           "metric": {g: v[3][0] for g, v in GROUPS.items()}, "groups": {}}
    for g, (lab, *_rest) in GROUPS.items():
        rows = {}
        for (gg, st), lst in sorted(per.items()):
            if gg != g:
                continue
            A = [a for a, _ in lst]
            fin = np.array([a["final"] for a in A])
            rows[st] = dict(n=len(A), frac_converged=float(np.mean([a["status"] == "converged" for a in A])),
                            n_rising=sum(a["status"] == "rising" for a in A), n_falling=sum(a["status"] == "falling" for a in A),
                            n_collapse=sum(a["collapse"] for a in A), frac_abs_delta_lt2=float(np.mean([abs(a["delta"]) < 0.02 for a in A])),
                            median_final=float(np.median(fin)), median_delta=float(np.median([a["delta"] for a in A])),
                            median_slope10=float(np.median([a["slope10"] for a in A])),
                            cv_final=float(fin.std(ddof=1) / abs(fin.mean())) if len(fin) > 1 and fin.mean() else None,
                            last_step=float(np.median([a["last_step"] for a in A])),
                            dead=[a["name"] for a in A if a["final"] < 0.25 * np.median(fin)],
                            runs=A)
            if "gain_last10" in A[0]:
                rows[st]["median_gain_last10"] = float(np.median([a["gain_last10"] for a in A if "gain_last10" in a]))
                rows[st]["median_gain_change"] = float(np.median([a["gain_last10"] - a["gain_prev10"] for a in A if "gain_last10" in a]))
        allA = [a for (gg, _), lst in per.items() if gg == g for a, _ in lst]
        if not allA:
            continue
        out["groups"][g] = dict(label=lab, n=len(allA), frac_converged=float(np.mean([a["status"] == "converged" for a in allA])),
                                n_rising=sum(a["status"] == "rising" for a in allA), n_falling=sum(a["status"] == "falling" for a in allA),
                                n_collapse=sum(a["collapse"] for a in allA),
                                median_delta=float(np.median([a["delta"] for a in allA])),
                                median_slope10=float(np.median([a["slope10"] for a in allA])),
                                frac_delta_pos=float(np.mean([a["delta"] > 0 for a in allA])),
                                wilcoxon_delta_p=float(stats.wilcoxon([a["delta"] for a in allA]).pvalue) if len(allA) > 5 else None,
                                n_dead=sum(len(r["dead"]) for r in rows.values()), sets=rows)
    json.dump(out, open(f"{OUT}/convergence.json", "w"), indent=1)

    # summary print
    for g, v in out["groups"].items():
        print(f"{v['label']:<18} n={v['n']:>3} conv={v['frac_converged']:.2f} rise={v['n_rising']:>2} fall={v['n_falling']:>2} "
              f"coll={v['n_collapse']:>2} dead={v['n_dead']} wilcoxon p={v['wilcoxon_delta_p']} medΔ={100 * v['median_delta']:+.1f}% medslope={100 * v['median_slope10']:+.1f}%")
        for st, r in v["sets"].items():
            extra = f" gain={r['median_gain_last10']:+.2f} dgain={r['median_gain_change']:+.2f}" if "median_gain_last10" in r else ""
            print(f"    {SET_NAME.get(st, st):<15} n={r['n']:>2} conv={r['frac_converged']:.2f} rise={r['n_rising']} fall={r['n_falling']} "
                  f"coll={r['n_collapse']} final={r['median_final']:.3g} Δ={100 * r['median_delta']:+.1f}% "
                  f"cv={r['cv_final'] if r['cv_final'] is None else round(r['cv_final'], 2)}{extra}")

    # figure: one panel per group, per set the mean (line) and range (band) over seeds of the curve / final value
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Linux Libertine O", "Libertinus Serif", "DejaVu Serif"],
                         "font.size": 7.2, "axes.labelsize": 7.2, "xtick.labelsize": 6.9, "ytick.labelsize": 6.9,
                         "legend.fontsize": 7.0, "axes.edgecolor": "#98A1AA", "axes.linewidth": 0.6,
                         "xtick.color": "#98A1AA", "ytick.color": "#98A1AA", "xtick.labelcolor": "#30343B",
                         "ytick.labelcolor": "#30343B"})
    gs = list(out["groups"])
    ncol = 6
    nrow = int(np.ceil(len(gs) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.03, 1.25 * nrow + 0.35), sharex=True)
    grid = np.linspace(0, 1, 101)
    for ax, g in zip(axes.flat, gs):
        for (gg, st), lst in sorted(per.items()):
            if gg != g:
                continue
            C = []
            norm = max(abs(np.mean([a["final"] for a, _ in lst])), 1e-9)
            for a, h in lst:
                x = h[:, 0] / h[:, 0].max()
                y = np.convolve(h[:, 1], np.ones(5) / 5, mode="valid") / norm
                C.append(np.interp(grid, x[2:-2], y))
            C = np.array(C)
            ax.fill_between(grid, C.min(0), C.max(0), color=SET_COLOR[st], alpha=0.15, lw=0)
            ax.plot(grid, C.mean(0), color=SET_COLOR[st], lw=0.9)
        v = out["groups"][g]
        ax.set_title(f"{v['label']} ({round(100 * v['frac_converged'])}%)", fontsize=7.2, pad=2)
        ax.axhline(1, color="#30343B", lw=0.4, ls=":")
        ax.axvspan(0.8, 1.0, color="#DADCE0", alpha=0.5, lw=0)
        ax.set_ylim(0, 1.6)
        ax.grid(axis="y", color="#DADCE0", lw=0.5)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes.flat[len(gs):]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel("Return / set mean final")
    for ax in axes[-1]:
        ax.set_xlabel("Training progress")
    hs = [plt.Line2D([], [], color=SET_COLOR[s], lw=1.2) for s in SETS]
    fig.legend(hs, [SET_NAME[s] for s in SETS], frameon=False, ncol=6, loc="upper center", bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(f"{OUT}/convergence.png", dpi=220, bbox_inches="tight")


if __name__ == "__main__":
    main()
