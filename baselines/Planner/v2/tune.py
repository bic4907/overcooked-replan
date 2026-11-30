"""Random search over a controller's options, per map, on tuning episodes.

    JAX_PLATFORMS=cpu PYTHONPATH=. python -m baselines.Planner.v2.tune --maps split_1 distance_0 \\
        --trials 40 --workers 4 --tag t1

Every trial draws one option set and plays it on each map's tuning episodes:
p100 (one episode: the schedule is fixed) and episodes of the other settings
reset from PRNGKey(5000 + i) -- never the PRNGKey(1000 + i) the results are
reported on. Trial 0 is the defaults (plus ``--base-param``). One JSON line per
(trial, map) goes to ``outputs/oracle/tune.jsonl``; the best set per map is
printed at the end.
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
    "w_ing_held": ("float", 0.25, 1.5),
    "w_ing_pot": ("float", 1.5, 3.5),
    "w_full_bonus": ("float", 1.0, 4.0),
    "w_plate": ("float", 0.25, 2.0),
    "w_dish": ("float", 12.0, 18.0),
    "w_handoff": ("float", 0.0, 1.5),
    "w_conc": ("float", 0.0, 1.0),
    "next_batch": ("choice", [0, 1]),
    "staging": ("choice", [0, 1]),
    "w_stock": ("float", 0.5, 3.0),
    "stock_plates": ("choice", [2, 3, 4, 5, 6]),
    "stock_cells": ("choice", [4, 6, 8, 10]),
    "width": ("choice", [16, 24, 32]),
    "horizon": ("choice", [30, 40, 50, 60]),
    "gamma": ("float", 0.97, 0.995),
    "keep_bonus": ("float", 0.0, 0.6),
    "zone_margin": ("choice", [0, 1, 2, 3, 4]),
    "rho": ("float", 0.0, 0.4),
    "plate_lead": ("choice", [-1, 0, 3, 6, 10]),
    "excursion": ("choice", [0, 4, 8, 12]),
    "compat": ("choice", [0.0, 0.3, 0.6, 0.9]),
    "roles": ("roles",),
    "preposition": ("choice", [0, 1]),
    "w_idle": ("choice", [0.0, 0.02, 0.05, 0.1, 0.2]),
}

ROLE_PAIRS = [("all", "all"), ("loader", "server"), ("server", "loader"), ("all", "loader"),
              ("all", "server"), ("loader", "all"), ("server", "all")]

#: setting -> number of tuning episodes
TUNE_EPISODES = {"p100": 1, "p01": 2, "p10": 1}


def sample(rng, keys):
    out = {}
    for k in keys:
        kind, *a = SPACE[k]
        if kind == "float":
            out[k] = round(rng.uniform(a[0], a[1]), 3)
        elif kind == "roles":
            out[k] = {str(ph): list(rng.choice(ROLE_PAIRS)) for ph in (0, 1)}
        else:
            out[k] = rng.choice(a[0])
    return out


def run_job(job):
    trial, layout, params, controller, episodes = job
    import jax

    from baselines.Planner.v2.controllers import build
    from baselines.Planner.v2.eval import play_python
    from baselines.Planner.v2.settings import make_env
    from baselines.Planner.v2.sim import Sim

    t0 = time.time()
    scores = {}
    for setting, n in episodes.items():
        env = make_env(layout, setting)
        sim = Sim(env)
        reset = jax.jit(env.reset)
        vals = []
        for i in range(n):
            _, js = reset(jax.random.PRNGKey(5000 + i))
            vals.append(play_python(sim, build(controller, sim, **params), sim.from_jax(js)))
        scores[setting] = float(np.mean(vals))
    return trial, layout, params, scores, time.time() - t0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--maps", nargs="+", required=True)
    parser.add_argument("--controller", default="oracle")
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--keys", nargs="*", default=None, help="options to vary (default: all of SPACE)")
    parser.add_argument("--base-param", nargs="*", default=[], help="fixed key=value options")
    parser.add_argument("--base-config", default=None, help="per-map base options from configs.CONFIGS")
    parser.add_argument("--settings", nargs="*", default=None, help="setting:n pairs (default p100:1 p01:2 p10:1)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sweep", nargs="*", default=None,
                        help="one-at-a-time: key=JSON1;JSON2 ... (each value is one trial on top of the base)")
    parser.add_argument("--tag", default="tune")
    args = parser.parse_args(argv)
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    episodes = dict(TUNE_EPISODES)
    if args.settings:
        episodes = {s.split(":")[0]: int(s.split(":")[1]) for s in args.settings}
    base = parse_params(args.base_param)
    keys = args.keys or list(SPACE)
    rng = random.Random(args.seed)
    trials = [dict(base)]
    if args.sweep:
        for item in args.sweep:
            key, values = item.split("=", 1)
            for v in values.split(";"):
                trials.append({**base, key: json.loads(v)})
    else:
        for _ in range(args.trials - 1):
            p = dict(base)
            p.update(sample(rng, keys))
            trials.append(p)
    from baselines.Planner.v2.configs import options

    def with_base(m, p):
        if not args.base_config:
            return p
        return {**options(args.base_config, m, ""), **p}

    jobs = [(t, m, with_base(m, p), args.controller, episodes) for t, p in enumerate(trials) for m in args.maps]
    out = Path("outputs/oracle")
    out.mkdir(parents=True, exist_ok=True)
    best = {}
    ctx = mp.get_context("spawn")
    with ctx.Pool(min(4, args.workers)) as pool:
        for trial, layout, params, scores, secs in pool.imap_unordered(run_job, jobs):
            mean = float(np.mean(list(scores.values())))
            with (out / "tune.jsonl").open("a") as fh:
                fh.write(json.dumps(dict(tag=args.tag, controller=args.controller, trial=trial, map=layout,
                                         params=params, scores=scores, mean=mean)) + "\n")
            mark = ""
            if layout not in best or mean > best[layout][0]:
                best[layout] = (mean, trial, params, scores)
                mark = " *"
            print(f"  trial {trial:3d} {layout:11s} {mean:6.1f} {scores} ({secs:.0f}s){mark}", flush=True)
    for layout, (mean, trial, params, scores) in best.items():
        print(f"BEST {layout}: {mean:.1f} trial {trial} {scores}\n     {json.dumps(params)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
