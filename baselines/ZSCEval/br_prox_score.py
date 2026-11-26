"""ZSC-Eval's BR-Prox score from the br_prox.py games (11-20), as its extract_results.py computes it: per ego seed,
partner and ego seat, ratio = min(1, J(ego, partner) / J(BR, partner)) with the mean episode returns, 1 when the BR
scores 0 or less; the denominator of a final partner is its own w1 partner (pair_eval, the w1 partner in the ego's
seat), of a mid partner its trained best response (br_prox.py --method br). The score is the interquartile mean
(scipy trim_mean 0.25) of all ratios of a method on a set; with a 95 % bootstrap CI over the ego seeds (2000
resamples, seeds drawn with replacement). Across the sets: the mean of the per-set scores, its CI from the same
seed resamples. Partners whose denominator is not there yet are left out (counted in "partners").
    python baselines/ZSCEval/br_prox_score.py [--plan train_test]
Writes results/family_sets_1103/zsceval/br_prox_<plan>.json.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import trim_mean

ROOT = Path("results/family_sets_1103/zsceval")
SETS = ("split_2_family", "split_3_family", "outage_2_family", "outage_3_family", "distance_2_family", "distance_3_family")
METHODS = ("rnn", "fcppaper", "e3t", "upd", "pbt", "mep", "br_planner", "h0")  # 11-20: the scripted players (one policy, no CI)


POP = "orig"  # 11-24: "prep" reads pair_eval_prep/ and br_prox_prep/ (the extended population; partner names by stem)


def denominators(plan, set_):
    """{(partner, ego seat): J(BR, partner)}."""
    out = {}
    pair = "pair_eval_prep" if POP == "prep" else "pair_eval"
    for f in (ROOT / pair / plan / set_).glob("*.json" if POP == "prep" else "cand*.json"):
        r = json.loads(f.read_text())
        name = f.stem if POP == "prep" else r["candidate"]
        for seat in (0, 1):  # the ego takes the w1 partner's seat, the biased agent the other one
            out[(f"{name}_final", seat)] = float(np.mean(r["seats"][f"biased{1 - seat}"]["returns"]))
    br = ROOT / ("br_prox_prep" if POP == "prep" else "br_prox") / plan / "br" / f"{set_}.json"
    if br.exists():
        for key, rets in json.loads(br.read_text())["returns"].items():
            _, partner, seat = key.split("/")
            out[(partner, int(seat))] = float(np.mean(rets))
    return out


def ratios(plan, method, set_):
    """{seed: [ratio per partner and seat]}, partners used."""
    f = ROOT / ("br_prox_prep" if POP == "prep" else "br_prox") / plan / method / f"{set_}.json"
    if not f.exists():
        return None, 0
    den = denominators(plan, set_)
    per_seed, used = defaultdict(list), set()
    for key, rets in json.loads(f.read_text())["returns"].items():
        seed, partner, seat = key.split("/")
        d = den.get((partner, int(seat)))
        if d is None:
            continue
        used.add(partner)
        per_seed[seed].append(1.0 if d <= 0 else min(1.0, float(np.mean(rets)) / d))
    return dict(per_seed), len(used)


def iqm(per_seed, seeds):
    return float(trim_mean(np.concatenate([per_seed[s] for s in seeds]), 0.25))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default="train_test")
    ap.add_argument("--population", default="orig", choices=["orig", "prep"])
    a = ap.parse_args()
    global POP
    POP = a.population
    rng = np.random.default_rng(0)
    out = {}
    for method in METHODS:
        per_set = {s: ratios(a.plan, method, s) for s in SETS}
        done = {s: v for s, (v, _) in per_set.items() if v}
        if not done:
            continue
        seeds = sorted(set.intersection(*(set(v) for v in done.values())))
        boots = [rng.choice(seeds, len(seeds)) for _ in range(2000)]
        row = {}
        for s, v in done.items():
            b = [iqm(v, bs) for bs in boots]
            row[s] = {"iqm": iqm(v, seeds), "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))],
                      "partners": per_set[s][1], "seeds": len(seeds)}
        if len(done) == len(SETS):
            b = [np.mean([iqm(v, bs) for v in done.values()]) for bs in boots]
            row["mean"] = {"iqm": float(np.mean([r["iqm"] for s, r in row.items() if s in SETS])),
                           "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]}
        out[method] = row
        print(method, {s: round(r["iqm"], 3) for s, r in row.items()}, flush=True)
    path = ROOT / (f"br_prox_prep_{a.plan}.json" if POP == "prep" else f"br_prox_{a.plan}.json")
    path.write_text(json.dumps(out, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
