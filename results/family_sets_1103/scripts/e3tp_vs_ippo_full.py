"""The original E3T (partner prediction, both seats) at each epsilon vs IPPO, both trained on every kitchen (11-28, user:
"e3t 결과 먼저"): the sampled cross-play on the plan "all" (e3tp_eval_chain_1128b.sh,
data/eval_cache/single_kitchen/<m>-full/all_sampled/<set>/, 24 episodes, 10 seeds, both seat orders). Per method: SP and
XP, the per-seed mean over the sets every method shown has (all six once done), 95 % CI; Welch t-test of each epsilon
against IPPO over seeds (n 10 each), overall and per set. Writes data/e3tp_vs_ippo_full.json.
    PYTHONPATH=. python results/family_sets_1103/scripts/e3tp_vs_ippo_full.py"""
import json, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from plot_single_kitchen_figures import SETS, all_kitchen, ci95, over_sets, welch  # noqa: E402

HERE = "results/family_sets_1103"
ROOT = os.path.join(HERE, "data", "eval_cache", "single_kitchen")
METHODS = {"rnn": "IPPO", "e3tp03": "E3T e0.3", "e3tp05": "E3T e0.5", "e3tp01": "E3T e0.1", "e3tp00": "E3T e0"}


def main():
    res = {m: {s: all_kitchen(None, s, os.path.join(ROOT, f"{m}-full"), "all_sampled") for s, _ in SETS} for m in METHODS}
    names = dict(SETS)
    out = {}
    # each epsilon against IPPO on the sets both have (all six once done)
    for m in METHODS:
        sets = [s for s, _ in SETS if res[m][s] is not None and res["rnn"][s] is not None]
        if m == "rnn" or not sets:
            continue
        print(f"== {METHODS[m]} vs IPPO, {len(sets)}/6 sets: {', '.join(names[s] for s in sets)}")
        o = out[METHODS[m]] = {"sets": sets}
        for kind in ("sp", "xp"):
            a = over_sets({s: res[m][s][kind] for s in sets}); b = over_sets({s: res["rnn"][s][kind] for s in sets})
            o[kind.upper()] = {"e3t": float(a.mean()), "e3t_ci95": float(ci95(a)), "ippo": float(b.mean()),
                               "ippo_ci95": float(ci95(b)), "diff": float(a.mean() - b.mean()), "p_welch": welch(a, b),
                               "n": [len(a), len(b)]}
            print(f"  {kind.upper()}  E3T {a.mean():6.1f} ±{ci95(a):4.1f}   IPPO {b.mean():6.1f} ±{ci95(b):4.1f}   "
                  f"diff {a.mean() - b.mean():+6.1f}  Welch p {welch(a, b):.2g}  (n {len(a)}/{len(b)})")
        for s in sets:
            r = []
            for kind in ("sp", "xp"):
                a = np.array(list(res[m][s][kind].values())); b = np.array(list(res["rnn"][s][kind].values()))
                r.append(f"{kind.upper()} {a.mean():5.1f} vs {b.mean():5.1f} (p {welch(a, b):.2g})")
            print(f"    {names[s]:12s} " + "   ".join(r))
    json.dump(out, open(os.path.join(HERE, "data", "e3tp_vs_ippo_full.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
