"""ZSC-Eval's selection of the evaluation partners (11-20), as its select_bias_agent_br.py does it:
  * a candidate whose pair scores 10 or less (mean sparse return over both seat orders) is dropped;
  * each other candidate is described by its partner's (w1) mean event counts, per seat of the biased agent, for the
    onion-only layouts' event list below (the shaped events, STAY and the sparse reward), each column divided by its
    maximum over the candidates (+1e-3);
  * L = M M^T; of N = 100 000 exact k-DPP samples (seeds 0..N-1) the K-subset with the largest det(L_S) is kept, or
    every K-subset when there are fewer than N.
The original samples with dppy (FiniteDPP.sample_exact_k_dpp); here the same exact k-DPP sampler (Kulesza & Taskar
2012, alg. 1 with the k-DPP eigenvector step) is written out in numpy. K = 10 per set (user 11-18); each selected
candidate gives two partners, its final and mid checkpoints.
    python baselines/ZSCEval/select_partners.py [--plan train_test] [--k 10]
Reads results/family_sets_1103/zsceval/pair_eval/<plan>/<set>/cand*.json, writes .../selection/<plan>/<set>.json.
"""

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path("results/family_sets_1103/zsceval")
SETS = ("split_2_family", "split_3_family", "outage_2_family", "outage_3_family", "distance_2_family", "distance_3_family")
# select_bias_agent_br.py, overcooked_version "old" (MOVEMENT, IDLE_MOVEMENT and the idle interacts left out there)
EVENT_TYPES = ("put_onion_on_X", "put_dish_on_X", "put_soup_on_X", "pickup_onion_from_X", "pickup_onion_from_O",
               "pickup_dish_from_X", "pickup_dish_from_D", "pickup_soup_from_X", "USEFUL_DISH_PICKUP", "SOUP_PICKUP",
               "PLACEMENT_IN_POT", "delivery", "STAY", "sparse")
# 11-20 (the preparation extension): the two preparation events before the sparse reward
PREP_EVENT_TYPES = EVENT_TYPES[:-1] + ("PREP_ZONE", "PREP_STOCK", "sparse")
THRESHOLD = 10.0


def elementary_symmetric(lam, k):
    """E[l, n] = e_l(lam_1..lam_n), l = 0..k."""
    n = len(lam)
    E = np.zeros((k + 1, n + 1))
    E[0, :] = 1.0
    for l in range(1, k + 1):
        for m in range(1, n + 1):
            E[l, m] = E[l, m - 1] + lam[m - 1] * E[l - 1, m - 1]
    return E


def sample_k_dpp(lam, vecs, k, rng):
    """One exact k-DPP sample from L = vecs diag(lam) vecs^T."""
    E = elementary_symmetric(lam, k)
    chosen, l = [], k
    for m in range(len(lam), 0, -1):
        if l == 0:
            break
        if rng.random() < lam[m - 1] * E[l - 1, m - 1] / E[l, m]:
            chosen.append(m - 1)
            l -= 1
    V = vecs[:, chosen]
    items = []
    while V.shape[1] > 0:
        p = (V ** 2).sum(1)
        i = rng.choice(len(p), p=p / p.sum())
        items.append(i)
        j = np.argmax(np.abs(V[i]))
        Vj = V[:, j]
        V = np.delete(V - np.outer(Vj, V[i] / Vj[i]), j, axis=1)
        if V.shape[1] > 0:
            V, _ = np.linalg.qr(V)
    return sorted(items)


def select(features, k, n_samples):
    L = features @ features.T
    if math.comb(len(L), k) < n_samples:
        subsets = itertools.combinations(range(len(L)), k)
    else:
        lam, vecs = np.linalg.eigh(L)
        lam = np.clip(lam, 0.0, None)
        subsets = (sample_k_dpp(lam, vecs, k, np.random.RandomState(i)) for i in range(n_samples))
    best, best_det = None, -1.0
    for s in subsets:
        s = list(s)
        det = np.linalg.det(L[np.ix_(s, s)])
        if det > best_det:
            best, best_det = s, det
    return best, float(best_det)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default="train_test")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--n", type=int, default=100_000)
    ap.add_argument("--sets", nargs="*", default=list(SETS))
    # 11-20: the extended population, from the original and the preparation candidates of pair_eval.py --prep, on the
    # events with PREP_ZONE / PREP_STOCK; candidates are named by their file stem (cand<k> / prep<k>) and the result
    # goes to selection_prep/
    ap.add_argument("--prep", action="store_true")
    a = ap.parse_args()
    for set_ in a.sets:
        if a.prep:
            files = sorted((ROOT / "pair_eval_prep" / a.plan / set_).glob("*.json"),
                           key=lambda p: (p.stem[:4], int(p.stem[4:])))
            results = [json.loads(p.read_text()) | {"candidate": p.stem} for p in files]
        else:
            files = sorted((ROOT / "pair_eval" / a.plan / set_).glob("cand*.json"), key=lambda p: int(p.stem[4:]))
            results = [json.loads(p.read_text()) for p in files]
        kept = [r for r in results if r["mean_return"] > THRESHOLD]
        excluded = sorted(r["candidate"] for r in results if r["mean_return"] <= THRESHOLD)
        names = results[0]["event_names"]
        cols = [names.index(e) for e in (PREP_EVENT_TYPES if a.prep else EVENT_TYPES)]
        # per seat of the biased agent: the partner's events
        M = np.array([[r["seats"][seat]["partner_events"][c] for seat in ("biased0", "biased1") for c in cols]
                      for r in kept])
        M = M / (M.max(axis=0) + 1e-3)
        k = min(a.k, len(kept))
        chosen, det = select(M, k, a.n)
        out = ROOT / ("selection_prep" if a.prep else "selection") / a.plan / f"{set_}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        selected = sorted(kept[i]["candidate"] for i in chosen)
        out.write_text(json.dumps({"set": set_, "plan": a.plan, "k": k, "det": det, "selected": selected,
                                   "excluded": excluded, "candidates": len(results),
                                   "returns": {r["candidate"]: r["mean_return"] for r in results}}, indent=1))
        print(f"{set_}: {len(results)} candidates, {len(excluded)} excluded, selected {selected} (det {det:.3g})",
              flush=True)


if __name__ == "__main__":
    main()
