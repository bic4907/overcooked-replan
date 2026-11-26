"""Is the non-convergence at 3e7 steps a reward-shaping effect? (11-25, user: "3천만스텝이면 수렴 안하는 예시가 생기는거야?
그게 REWARD SHAPING 문제일 수 있잖아").
Read-only, on convergence.py's cache (sampled W&B histories of the sparse episode return, train/episode_return). The
shaped reward (pot placement 3, cooking start 5, plate 3, dish 5 a soup; delivery 20 sparse) is annealed linearly from
1 to 0 over REW_SHAPING_HORIZON = 1.5e7 of the 3e7 steps (ippo_overcooked_v3 / fcp_overcooked_v3 rew_shaping_anneal),
so the second half is sparse reward only. Per run of 3e7 steps:
  pre / post   mean sparse return in [1.2e7, 1.5e7) / [1.5e7, 1.8e7): the change when the shaping runs out
  at_end       mean in [1.35e7, 1.65e7); final = mean of the last 10 % (convergence.py)
  frac_after   (final - at_end) / (final - first 5 %): the share of the run's gain made after the shaping is gone
  slope ratio  OLS slope over [1.5e7, 2.0e7) / slope over [1.0e7, 1.5e7)
Compared between the runs convergence.py calls still rising and the converged ones (Mann-Whitney U), per group.
    PYTHONPATH=. python results/report_1124/shaping_check.py"""
import collections
import json
import pickle

import numpy as np
from scipy import stats

from convergence import CACHE, GROUPS, analyse

HORIZON, TOTAL = 1.5e7, 3e7


def window(h, lo, hi):
    w = (h[:, 0] >= lo) & (h[:, 0] < hi)
    return h[w, 1].mean() if w.sum() else np.nan


def slope(h, lo, hi):
    w = (h[:, 0] >= lo) & (h[:, 0] < hi)
    return stats.linregress(h[w, 0], h[w, 1]).slope if w.sum() >= 3 else np.nan


def main():
    res = pickle.load(open(CACHE, "rb"))
    rows = []
    for r in res:
        k = GROUPS[r["group"]][3][0]
        h = r["hist"].get(k)
        if k != "train/episode_return" or h is None or len(h) < 20 or abs((r["total"] or 0) - TOTAL) > 1:
            continue
        a = analyse(h)
        first = h[h[:, 0] <= 0.05 * h[:, 0].max(), 1].mean()
        at_end = window(h, 1.35e7, 1.65e7)
        gain = a["final"] - first
        rows.append(dict(group=r["group"], set=r["set"], name=r["name"], status=a["status"], final=a["final"],
                         pre=window(h, 1.2e7, HORIZON), post=window(h, HORIZON, 1.8e7), at_end=at_end,
                         frac_after=(a["final"] - at_end) / gain if gain > 1 else np.nan,
                         slope_ratio=slope(h, HORIZON, 2.0e7) / s if (s := slope(h, 1.0e7, HORIZON)) and s > 0 else np.nan))
    out = {"n_runs": len(rows), "groups": {}}
    for g in GROUPS:
        rs = [x for x in rows if x["group"] == g]
        if not rs:
            continue
        rise = [x for x in rs if x["status"] == "rising"]
        conv = [x for x in rs if x["status"] == "converged"]
        drop = np.array([x["post"] - x["pre"] for x in rs])
        fa_r = [x["frac_after"] for x in rise if np.isfinite(x["frac_after"])]
        fa_c = [x["frac_after"] for x in conv if np.isfinite(x["frac_after"])]
        out["groups"][g] = dict(
            label=GROUPS[g][0], n=len(rs), n_rising=len(rise),
            dip_median=float(np.median(drop)), dip_rel_median=float(np.median(drop / np.maximum([x["pre"] for x in rs], 1))),
            n_dip_over_5pct=int(sum(x["post"] < 0.95 * x["pre"] for x in rs)),
            frac_after_median_rising=float(np.median(fa_r)) if fa_r else None,
            frac_after_median_converged=float(np.median(fa_c)) if fa_c else None,
            mwu_p=float(stats.mannwhitneyu(fa_r, fa_c).pvalue) if len(fa_r) >= 3 and len(fa_c) >= 3 else None,
            slope_ratio_median=float(np.nanmedian([x["slope_ratio"] for x in rs])),
            rising=[(x["set"], x["name"], round(x["final"], 1), round(x["frac_after"], 2)) for x in rise])
    allr = [x for x in rows if x["status"] == "rising" and np.isfinite(x["frac_after"])]
    allc = [x for x in rows if x["status"] == "converged" and np.isfinite(x["frac_after"])]
    out["all"] = dict(n_rising=len(allr), n_converged=len(allc),
                      frac_after_rising=float(np.median([x["frac_after"] for x in allr])),
                      frac_after_converged=float(np.median([x["frac_after"] for x in allc])),
                      mwu_p=float(stats.mannwhitneyu([x["frac_after"] for x in allr], [x["frac_after"] for x in allc]).pvalue),
                      dip_wilcoxon_p=float(stats.wilcoxon([x["post"] - x["pre"] for x in rows]).pvalue),
                      dip_median=float(np.median([x["post"] - x["pre"] for x in rows])),
                      n_dip_over_5pct=int(sum(x["post"] < 0.95 * x["pre"] for x in rows)))
    per_set = collections.defaultdict(lambda: [0, 0])
    for x in rows:
        per_set[x["set"]][0] += x["status"] == "rising"
        per_set[x["set"]][1] += 1
    out["rising_by_set"] = {s: f"{a}/{b}" for s, (a, b) in per_set.items()}
    json.dump(out, open("results/report_1124/shaping_check.json", "w"), indent=1)
    print(json.dumps(out["all"], indent=1))
    print(json.dumps(out["rising_by_set"]))
    for g, d in out["groups"].items():
        print(f"{d['label']:16s} n={d['n']:3d} rising={d['n_rising']:2d} dip_med={d['dip_median']:+6.1f} "
              f"dip>5%={d['n_dip_over_5pct']:2d} frac_after rising={d['frac_after_median_rising']} "
              f"conv={d['frac_after_median_converged']} p={d['mwu_p']} slope_ratio={d['slope_ratio_median']:.2f}")


if __name__ == "__main__":
    main()
