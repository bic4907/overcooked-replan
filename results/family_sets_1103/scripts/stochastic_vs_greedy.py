"""Greedy vs sampled actions (11-27, user: E3T's collapse on open kitchens -- the E3T paper's code samples actions):
the baselines trained on A + B-E on the plan train, the same evaluation (24 episodes, 10 seeds, both seat orders)
once with greedy actions (the 11-17 evaluation, data/eval_cache/v1117/<m>/train) and once sampled
(eval_stochastic_1127.sh, data/eval_cache/stochastic/<m>/train). Per method and mode: SP and XP, the per-seed mean over
the six sets (summarize_zoo.per_seed), 95 % CI; paired t-test sampled vs greedy over seeds, Welch E3T vs IPPO.
Writes data/stochastic_vs_greedy.json.
    PYTHONPATH=. python results/family_sets_1103/scripts/stochastic_vs_greedy.py"""
import json, os, sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(__file__))
from plot_single_kitchen_figures import SETS, all_kitchen, ci95, over_sets  # noqa: E402

HERE = "results/family_sets_1103"
ROOTS = {"greedy": os.path.join(HERE, "data", "eval_cache", "v1117"), "sampled": os.path.join(HERE, "data", "eval_cache", "stochastic")}
METHODS = {"rnn": "IPPO", "e3t": "E3T"}


def main():
    sets = [s for s, _ in SETS]
    out, vec = {}, {}
    for m, label in METHODS.items():
        for mode, root in ROOTS.items():
            a = {s: all_kitchen(None, s, os.path.join(root, m), "train") for s in sets}
            if any(v is None for v in a.values()):
                print(f"{label} {mode}: missing sets {[s for s, v in a.items() if v is None]}")
                continue
            for kind in ("sp", "xp"):
                per = {s: v[kind] for s, v in a.items()}
                x = over_sets(per); vec[(m, mode, kind)] = x
                out[f"{label} {mode} {kind.upper()}"] = {"mean": float(x.mean()), "ci95": float(ci95(x)), "n": len(x),
                                                       "per_set": {s: float(np.mean(list(per[s].values()))) for s in sets}}
    for m, label in METHODS.items():
        for kind in ("sp", "xp"):
            g, s_ = vec.get((m, "greedy", kind)), vec.get((m, "sampled", kind))
            if g is None or s_ is None:
                continue
            p = float(stats.ttest_rel(s_, g).pvalue)
            out[f"{label} {kind.upper()} sampled vs greedy"] = {"diff": float((s_ - g).mean()), "p_paired": p}
            print(f"{label:5s} {kind.upper()}  greedy {g.mean():6.1f} ±{ci95(g):4.1f}  sampled {s_.mean():6.1f} ±{ci95(s_):4.1f}"
                  f"  diff {(s_ - g).mean():+6.1f}  paired t p {p:.2g}  (n {len(g)})")
    for mode in ROOTS:
        for kind in ("sp", "xp"):
            a, b = vec.get(("e3t", mode, kind)), vec.get(("rnn", mode, kind))
            if a is not None and b is not None:
                p = float(stats.ttest_ind(a, b, equal_var=False).pvalue)
                out[f"E3T vs IPPO {mode} {kind.upper()}"] = {"diff": float(a.mean() - b.mean()), "p_welch": p}
                print(f"E3T - IPPO {mode:7s} {kind.upper()}: {a.mean() - b.mean():+6.1f}  Welch p {p:.2g}")
    print("per set (SP / XP):")
    for s, name in SETS:
        print(f"  {name:12s} " + "  ".join(f"{lab} {md[:1]} {out[f'{lab} {md} SP']['per_set'][s]:5.0f}/{out[f'{lab} {md} XP']['per_set'][s]:5.0f}"
                                         for lab in METHODS.values() for md in ROOTS if f"{lab} {md} SP" in out))
    json.dump(out, open(os.path.join(HERE, "data", "stochastic_vs_greedy.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
