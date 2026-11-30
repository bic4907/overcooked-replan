"""Random search over the planner's options per palette set, on tuning episodes.

    JAX_PLATFORMS=cpu PYTHONPATH=. python -m baselines.Planner.v2.pool_tune --mode oracle --trials 25 \\
        --episodes 6 --workers 8 --tag pal_t1

Every trial draws one option set (trial 0: ``--base-param`` alone) and plays it on each
set's tuning episodes of ``pal_all`` (every change of the set), reset from
PRNGKey(5000 + i) -- never the PRNGKey(1000 + i) the results are reported on. One JSON
line per (trial, set) goes to ``outputs/oracle/tune_palette.jsonl``; the best set of
options per set is printed at the end.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import random
import time
from pathlib import Path

import numpy as np

from baselines.Planner.v2.eval import parse_params

SPACE = {
    "width": ("choice", [24, 32, 48, 64]),
    "horizon": ("choice", [40, 50, 60]),
    "gamma": ("float", 0.97, 0.995),
    "w_ing_held": ("float", 0.25, 1.5),
    "w_ing_pot": ("float", 1.5, 3.5),
    "w_full_bonus": ("float", 1.0, 4.0),
    "w_plate": ("float", 0.25, 2.0),
    "w_dish": ("float", 12.0, 18.0),
    "w_handoff": ("float", 0.0, 1.5),
    "keep_bonus": ("float", 0.0, 0.6),
    "next_batch": ("choice", [0, 1]),
    "staging": ("choice", [0, 1]),
    "zone_margin": ("choice", [0, 1, 2, 3, 4]),
    "relay_turns": ("choice", [0, 1]),
    "bank": ("choice", [0, 1]),
    "ing_stock": ("choice", [0, 2, 3, 4, 6]),
    "w_stock_ing": ("float", 0.5, 4.0),
    "stock_plates": ("choice", [2, 3, 4, 5, 6]),
    "w_stock": ("float", 0.5, 3.0),
    "pre": ("choice", ["none", "hedge", "last"]),
    "w_churn_ing": ("choice", [0.0, 0.02, 0.05]),
    "staging_radius": ("choice", [0, 2, 3]),
    "plate_lead": ("choice", [-1, 0, 4, 8]),
    "w_conc": ("float", 0.0, 1.0),
}


def sample(rng, keys):
    out = {}
    for k in keys:
        kind, *a = SPACE[k]
        out[k] = round(rng.uniform(a[0], a[1]), 3) if kind == "float" else rng.choice(a[0])
    return out


def run_job(job):
    trial, set_name, i, mode, params, setting, base = job
    from baselines.Planner.v2.pool import play_episode_retry

    t0 = time.time()
    r = play_episode_retry((set_name, setting, i, base, mode, None, params, "none", False))
    return trial, set_name, i, params, r["score"], r["stretches"], time.time() - t0


def main(argv=None):
    from baselines.Planner.v2.settings import PALETTE_MAPS

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["oracle", "greedy"], default="oracle")
    p.add_argument("--maps", nargs="+", default=PALETTE_MAPS)
    p.add_argument("--setting", default="pal_all")
    p.add_argument("--trials", type=int, default=25)
    p.add_argument("--episodes", type=int, default=6)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--keys", nargs="*", default=None)
    p.add_argument("--base-param", nargs="*", default=[])
    p.add_argument("--sweep", nargs="*", default=None, help="one-at-a-time: key=JSON1;JSON2 ... on top of the base")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="pal_tune")
    p.add_argument("--start", type=int, default=0, help="skip the trials before this one (resume a run)")
    p.add_argument("--key-base", type=int, default=5000, help="episodes reset from PRNGKey(key_base + i) (3000: validation)")
    p.add_argument("--trial-file", default=None, help="JSON list of option sets to play (instead of sampling)")
    p.add_argument("--out-file", default="tune_palette.jsonl", help="rows go to outputs/oracle/<this>")
    args = p.parse_args(argv)
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    base = parse_params(args.base_param)
    rng = random.Random(args.seed)
    trials = [dict(base)]
    if args.trial_file:
        trials = json.loads(Path(args.trial_file).read_text())
    elif args.sweep:
        for item in args.sweep:
            key, values = item.split("=", 1)
            for v in values.split(";"):
                trials.append({**base, key: json.loads(v)})
    else:
        for _ in range(args.trials - 1):
            trials.append({**base, **sample(rng, args.keys or list(SPACE))})
    # an option set may name the maps it is for ("_maps"; trial files of per-set candidates) and carry
    # a label ("_name", written to its rows); keys starting with "_" are not options
    jobs = [(t, m, i, args.mode, {k: v for k, v in prm.items() if not k.startswith("_")}, args.setting,
             args.key_base)
            for t, prm in enumerate(trials) if t >= args.start
            for m in args.maps if m in prm.get("_maps", [m]) for i in range(args.episodes)]
    counts = {}
    for t, m, *_ in jobs:
        counts[(t, m)] = counts.get((t, m), 0) + 1
    out = Path("outputs/oracle")
    out.mkdir(parents=True, exist_ok=True)
    acc, best = {}, {}
    ctx = mp.get_context("spawn")
    with ctx.Pool(max(1, min(args.workers, 8)), maxtasksperchild=6) as pool:  # workers grow ~1 GB per episode
        for trial, m, i, prm, score, per, secs in pool.imap_unordered(run_job, jobs):
            acc.setdefault((trial, m), []).append((i, score, per))
            if len(acc[(trial, m)]) < counts[(trial, m)]:
                continue
            eps = sorted(acc[(trial, m)])
            scores = [e[1] for e in eps]
            rates = {}
            for _, _, per in eps:
                for name, n in per:
                    rates.setdefault(name.split(":")[-1], []).append(n)
            rates = {k: round(float(np.mean(v)), 2) for k, v in sorted(rates.items())}
            mean = float(np.mean(scores))
            extra = {"variant": trials[trial]["_name"]} if "_name" in trials[trial] else {}
            with (out / args.out_file).open("a") as fh:
                fh.write(json.dumps(dict(tag=args.tag, mode=args.mode, trial=trial, map=m, setting=args.setting,
                                         key_base=args.key_base, **extra,
                                         params=prm, scores=scores, mean=mean, per_stretch=rates)) + "\n")
            mark = ""
            if m not in best or mean > best[m][0]:
                best[m] = (mean, trial, prm)
                mark = " *"
            print(f"  trial {trial:3d} {m:20s} {mean:6.1f} {rates}{mark}", flush=True)
    for m, (mean, trial, prm) in sorted(best.items()):
        print(f"BEST {m}: {mean:.1f} trial {trial}\n     {json.dumps(prm)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
