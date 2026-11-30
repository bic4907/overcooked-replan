"""Option policy: extra steps over the optimal number per successful attempt (11-24, user: "how far from the optimal
number of steps"; refined: the headline is actual - optimal, drawn downward from 0, 0 = optimal), per type x kitchen
(A, B-E seen, F, G unseen), from baselines/HighLevel/option_efficiency.py's attempts
(results/highlevel_1120/eval/option_eff/ippo/<plan>/*.json; method in that file's docstring).

Pooled over the three plans, the IPPO partner seeds 7-9 and both seats. Attempts that run over a kitchen change are
left out. soup_from_pot (its optimum includes waiting for the soup) is drawn but kept out of the pooled "six types"
numbers and the test. Test: per run (30 = 6 sets x 5 seeds) mean extra steps on seen (A + B-E) vs unseen (F + G),
paired t-test over runs, twice -- pooled over the attempts of the six types, and type-balanced (the mean over the
types a run completed in both groups of its per-type means). optimal / actual is in the json only (secondary).
soup_from_pot_wait (11-24, user: why soup_from_pot is long): its steps against the cook time left at the goal's start.
    PYTHONPATH=. python results/report_1124/option_efficiency.py
Writes results/report_1124/option_efficiency.png and option_efficiency.json."""
import collections
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

OUT = "results/report_1124"
SRC = "results/highlevel_1120/eval/option_eff/ippo"
TYPES = ["onion_pile", "plate_pile", "into_pot", "soup_from_pot", "serve", "put_counter", "take_counter"]
TYPE_NAME = ["Onion pile", "Plate pile", "Into pot", "Soup from pot", "Serve",
             "Put on counter", "Take from counter"]
SOUP = TYPES.index("soup_from_pot")
KITS = ["A", "B-E", "F", "G"]
PERIOD = 75  # the palette plans' kitchen change period (schedule_period)
KIT = {"A": ("A (start)", "#9AA0A6"), "B-E": ("B–E (seen)", "#2a78d6"), "F": ("F (unseen)", "#eb6834"),
       "G": ("G (unseen)", "#1A9E77")}
plt.rcParams.update({"font.family": "serif", "font.serif": ["Linux Libertine O", "Libertinus Serif", "DejaVu Serif"],
                     "font.size": 7.2, "axes.labelsize": 7.2, "xtick.labelsize": 6.9, "ytick.labelsize": 6.9,
                     "legend.fontsize": 7.0, "axes.edgecolor": "#98A1AA", "axes.linewidth": 0.6,
                     "xtick.color": "#98A1AA", "ytick.color": "#98A1AA", "xtick.labelcolor": "#30343B",
                     "ytick.labelcolor": "#30343B"})


def style(ax):
    ax.grid(axis="y", color="#DADCE0", lw=0.5)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "bottom"]].set_visible(False)


def load():
    """{run: columns concatenated over the plans} (numpy)."""
    runs = collections.defaultdict(lambda: collections.defaultdict(list))
    meta = collections.defaultdict(dict)
    for f in sorted(glob.glob(f"{SRC}/*/*.json")):
        d = json.load(open(f))
        run = os.path.basename(f).split("__")[0]
        for k, v in d["columns"].items():
            runs[run][k].extend(v)
        runs[run]["plan"].extend([d["plan"]] * len(d["columns"]["env"]))
        meta[run][d["plan"]] = {"checks": d["checks"], "seconds": d["seconds"]}
    runs = {r: {k: np.asarray(v) for k, v in c.items()} for r, c in runs.items()}
    for c in runs.values():
        # an attempt completed on a stretch's last step spans the change too (its transition lands in the next kitchen;
        # option_efficiency.py counts it so since 11-24): last step = start + actual - 1
        c["spanning"] = c["spanning"] | (c["start"] // PERIOD != (c["start"] + c["actual"]) // PERIOD)
    return runs, meta


def cell(c, mask):
    x = c["actual"][mask] - c["optimal"][mask]
    return {"n": int(mask.sum()), "extra_mean": float(x.mean()) if mask.any() else float("nan"),
            "extra_median": float(np.median(x)) if mask.any() else float("nan"),
            "optimal_share": float((x == 0).mean()) if mask.any() else float("nan"),
            "ratio_mean": float((c["optimal"][mask] / c["actual"][mask]).mean()) if mask.any() else float("nan"),
            "actual_mean": float(c["actual"][mask].mean()) if mask.any() else float("nan"),
            "optimal_mean": float(c["optimal"][mask].mean()) if mask.any() else float("nan")}


def main():
    runs, meta = load()
    allc = {k: np.concatenate([c[k] for c in runs.values()]) for k in next(iter(runs.values()))}
    out = {"runs": sorted(runs), "n_runs": len(runs), "plans": sorted({p for m in meta.values() for p in m})}
    extra_all = allc["actual"] - allc["optimal"]
    keep = ~allc["spanning"]
    out["checks"] = {"successes": int(len(extra_all)), "spanning_excluded": int(allc["spanning"].sum()),
                     "violations_actual_lt_optimal": int((extra_all[keep] < 0).sum()),
                     "new_target_used": int(allc["new_target"][keep].sum()),
                     "steps_mismatch": int(sum(m[p]["checks"]["steps_mismatch"] for m in meta.values() for p in m)),
                     "trace_vs_rollout_successes": {
                         mode: [int(sum(m[p]["checks"]["traced_successes"].get(mode, 0) for m in meta.values() for p in m)),
                                int(sum(m[p]["checks"]["rollout_successes"].get(mode, 0) for m in meta.values() for p in m))]
                         for mode in ("draw", "forced")},
                     "seconds_total": float(sum(m[p]["seconds"] for m in meta.values() for p in m))}
    modes = [("draw", allc["mode"] < 0)] + ([("forced", allc["mode"] >= 0)] if (allc["mode"] >= 0).any() else [])
    for mode, mm in modes:
        tab = {}
        for b, kit in enumerate(KITS):
            for i, t in enumerate(TYPES):
                tab[f"{t}/{kit}"] = cell(allc, mm & keep & (allc["bucket"] == b) & (allc["goal"] == i))
            tab[f"six_types/{kit}"] = cell(allc, mm & keep & (allc["bucket"] == b) & (allc["goal"] != SOUP))
        out[mode] = tab
        # per run, seen (A + B-E) vs unseen (F + G), mean extra steps, six types
        pooled, balanced, per_run_cells = [], [], {}
        for r, c in runs.items():
            ok = ((c["mode"] < 0) if mode == "draw" else (c["mode"] >= 0)) & ~c["spanning"] & (c["goal"] != SOUP)
            x = c["actual"] - c["optimal"]
            seen, unseen = ok & (c["bucket"] <= 1), ok & (c["bucket"] >= 2)
            pooled.append([x[seen].mean(), x[unseen].mean()])
            ts = [i for i in range(len(TYPES)) if i != SOUP and (seen & (c["goal"] == i)).any()
                  and (unseen & (c["goal"] == i)).any()]
            balanced.append([np.mean([x[seen & (c["goal"] == i)].mean() for i in ts]),
                             np.mean([x[unseen & (c["goal"] == i)].mean() for i in ts])])
            per_run_cells[r] = {"seen": float(x[seen].mean()), "unseen": float(x[unseen].mean()),
                                "n_seen": int(seen.sum()), "n_unseen": int(unseen.sum())}
        for name, arr in (("test_pooled", np.asarray(pooled)), ("test_type_balanced", np.asarray(balanced))):
            t = stats.ttest_rel(arr[:, 1], arr[:, 0])
            d = arr[:, 1] - arr[:, 0]
            half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
            out[mode][name] = {"seen": float(arr[:, 0].mean()), "unseen": float(arr[:, 1].mean()),
                               "unseen_minus_seen": float(d.mean()), "ci95": [float(d.mean() - half), float(d.mean() + half)],
                               "t": float(t.statistic), "p": float(t.pvalue), "n_runs": len(arr)}
        out[mode]["per_run"] = per_run_cells
        # 11-24 (user: "why is soup_from_pot so long?"): it is drawn while its pot still cooks (POT_COOK_TIME 20), so
        # its steps hold the wait. Per kitchen: actual steps, the least cook time left over the reachable pots at the
        # goal's start (0 = done), the fewest steps to face a pot + interact, and the waste beyond the unavoidable
        # wait, actual - max(travel + 1, cook_left + 1); the attempts split by the pot state at the start.
        soup = {}
        for b, kit in enumerate(KITS + ["all"]):
            m = mm & keep & (allc["goal"] == SOUP) & ((allc["bucket"] == b) if kit != "all" else True)
            if not m.any():
                soup[kit] = {"n": 0}
                continue
            act, left, trav = allc["actual"][m], allc["cook_left"][m], allc["travel"][m] + 1
            waste = act - np.maximum(trav, left + 1)
            done = left == 0
            soup[kit] = {"n": int(m.sum()), "actual_mean": float(act.mean()), "cook_left_mean": float(left.mean()),
                         "travel_plus_interact_mean": float(trav.mean()), "waste_mean": float(waste.mean()),
                         "extra_vs_optimal_mean": float((act - allc["optimal"][m]).mean()),
                         "share_pot_done": float(done.mean()), "share_pot_cooking": float((~done).mean()),
                         "actual_mean_done": float(act[done].mean()) if done.any() else float("nan"),
                         "actual_mean_cooking": float(act[~done].mean()) if (~done).any() else float("nan"),
                         "waste_mean_done": float(waste[done].mean()) if done.any() else float("nan"),
                         "waste_mean_cooking": float(waste[~done].mean()) if (~done).any() else float("nan")}
        out[mode]["soup_from_pot_wait"] = soup

    # figure: per mode a row, bars = -(mean extra steps) per type x kitchen, error bar = 95% CI over runs
    fig, axes = plt.subplots(len(modes), 1, figsize=(7.03, 1.9 * len(modes) + 0.3), sharex=True, squeeze=False)
    w = 0.2
    for ax, (mode, mm) in zip(axes[:, 0], modes):
        for j, kit in enumerate(KITS):
            lab, col = KIT[kit]
            means, errs = [], []
            for i in range(len(TYPES)):
                per = []
                for c in runs.values():
                    m = (((c["mode"] < 0) if mode == "draw" else (c["mode"] >= 0)) & ~c["spanning"]
                         & (c["bucket"] == j) & (c["goal"] == i))
                    if m.any():
                        per.append((c["actual"][m] - c["optimal"][m]).mean())
                means.append(out[mode][f"{TYPES[i]}/{kit}"]["extra_mean"])
                errs.append(stats.t.ppf(0.975, len(per) - 1) * np.std(per, ddof=1) / np.sqrt(len(per))
                            if len(per) > 1 else 0.0)
            ax.bar(np.arange(len(TYPES)) + (j - 1.5) * w, -np.asarray(means), w, color=col, label=lab,
                   yerr=errs, error_kw={"lw": 0.5, "capsize": 0, "ecolor": "#30343B"})
        ax.axhline(0, color="#30343B", lw=0.6)
        ax.axvspan(SOUP - 0.5, SOUP + 0.5, color="#F1F3F4", zorder=0, lw=0)
        ax.set_ylabel("Extra steps")
        tp = out[mode]["test_pooled"]
        ax.set_title("Drawn goals" if mode == "draw" else "Forced at stretch start", fontsize=7.2, pad=2)  # 11-24 user: short
        style(ax)
    axes[-1, 0].set_xticks(range(len(TYPES)), TYPE_NAME)
    axes[0, 0].legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.3 if len(modes) > 1 else 1.25))
    fig.tight_layout()
    fig.savefig(f"{OUT}/option_efficiency.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    json.dump(out, open(f"{OUT}/option_efficiency.json", "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("n_runs", "plans", "checks")}, indent=1))
    for mode, _ in modes:
        print(mode, {k: v for k, v in out[mode].items() if k.startswith("test")})
        for k, v in out[mode]["soup_from_pot_wait"].items():
            print(f"  soup {k:4s}", {a_: round(b_, 2) for a_, b_ in v.items()})
        for t in TYPES + ["six_types"]:
            print(f"  {t:14s}" + "".join(f"{out[mode][f'{t}/{k}']['extra_mean']:7.2f} (n={out[mode][f'{t}/{k}']['n']:5d})"
                                         for k in KITS))


if __name__ == "__main__":
    main()
