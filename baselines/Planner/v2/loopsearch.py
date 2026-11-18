"""Search loop policies (``loops.py``) for one map, by simulated episodes.

    JAX_PLATFORMS=cpu PYTHONPATH=. python -m baselines.Planner.v2.loopsearch --maps outage_1 \\
        --settings p100:1 --iters 400 --tag L1

Hill climbing with restarts: mutate one cook's loop in one phase (replace,
insert, delete, swap or copy a chain), keep the candidate if its mean return
on the tuning episodes (reset keys 5000+, never the reported 1000+) is at
least as good. The best loops per map are appended to
``outputs/oracle/loops.jsonl``.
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

OUT = Path("outputs/oracle")


def to_json(loops):
    return {k: [[list(c) for c in loop] for loop in v] for k, v in loops.items()}


def from_json(d):
    return {k: [[tuple(c) for c in loop] for loop in v] for k, v in d.items()}


class Evaluator:
    def __init__(self, layout, episodes, patience=40):
        import jax

        from baselines.Planner.v2.settings import make_env
        from baselines.Planner.v2.sim import Sim

        self.cases = []
        for setting, n in episodes.items():
            env = make_env(layout, setting)
            sim = Sim(env)
            reset = jax.jit(env.reset)
            for i in range(n):
                _, js = reset(jax.random.PRNGKey(5000 + i))
                self.cases.append((sim, sim.from_jax(js)))
        self.patience = patience

    def __call__(self, loops):
        from baselines.Planner.v2.eval import play_python
        from baselines.Planner.v2.loops import LoopController

        vals = []
        for sim, s0 in self.cases:
            ctrl = LoopController(sim, loops=loops, patience=self.patience)
            vals.append(play_python(sim, ctrl, s0.copy()))
        return float(np.mean(vals))


def seed_loops(info, kinds, style="all"):
    """Starting points: everyone does everything, or one loads and one serves."""
    loops = {}
    for k in range(2):
        load = [("ing", kk, "*", "*") for kk in kinds[k]]
        serve = [("plate", "*", "*", "goal") if info[k].ph.plate_piles else ("plate", "stock", "*", "goal")]
        if style == "all":
            loops[str(k)] = [load + serve, load + serve]
        elif style == "ls":
            loops[str(k)] = [load, serve]
        else:
            loops[str(k)] = [serve, load]
    return loops


def mutate(rng, loops, vocab, max_len=8):
    new = {k: [list(l) for l in v] for k, v in loops.items()}
    ph = rng.choice([k for k in new if vocab[k]])
    who = rng.randrange(2)
    loop = new[ph][who]
    op = rng.random()
    if op < 0.3 and loop:
        loop[rng.randrange(len(loop))] = rng.choice(vocab[ph])
    elif op < 0.55 and len(loop) < max_len:
        loop.insert(rng.randrange(len(loop) + 1), rng.choice(vocab[ph]))
    elif op < 0.7 and len(loop) > 1:
        del loop[rng.randrange(len(loop))]
    elif op < 0.85 and len(loop) > 1:
        a, b = rng.randrange(len(loop)), rng.randrange(len(loop))
        loop[a], loop[b] = loop[b], loop[a]
    elif op < 0.93:
        other = new[ph][1 - who]
        if other:
            loop.insert(rng.randrange(len(loop) + 1), rng.choice(other))
    else:
        new[ph][who] = [rng.choice(vocab[ph]) for _ in range(rng.randint(1, 4))]
    return new


def search(job):
    layout, episodes, iters, seed, init, patience = job
    import jax

    from baselines.Planner.v2.kitchen import Kitchen
    from baselines.Planner.v2.loops import PhaseInfo, recipe_kinds
    from baselines.Planner.v2.settings import make_env
    from baselines.Planner.v2.sim import Sim

    env = make_env(layout, "p100")
    sim = Sim(env)
    _, js = env.reset(jax.random.PRNGKey(0))
    kitchen = Kitchen(sim)
    info = [PhaseInfo(kitchen, k) for k in range(2)]
    r0 = int(js.recipe)
    kinds = [recipe_kinds(kitchen, k, r0) for k in range(2)]
    vocab = {str(k): [tuple(c) for c in info[k].vocabulary(kinds[k])] for k in range(2)}
    ev = Evaluator(layout, episodes, patience)
    rng = random.Random(seed)
    if init:
        cur = from_json(init)
        cur_v = ev(cur)
    else:
        cur, cur_v = None, -1.0
        for style in ("all", "ls", "sl"):
            c = seed_loops(info, kinds, style)
            v = ev(c)
            if v > cur_v:
                cur, cur_v = c, v
    cur = {k: [[tuple(c) for c in l] for l in v] for k, v in cur.items()}
    best, best_v = cur, cur_v
    t0 = time.time()
    stale = 0
    for it in range(iters):
        cand = mutate(rng, cur, vocab)
        v = ev(cand)
        if v >= cur_v:
            if v > cur_v:
                stale = 0
            cur, cur_v = cand, v
        else:
            stale += 1
        if cur_v > best_v:
            best, best_v = cur, cur_v
        if stale > iters // 4:  # restart from the best with a kick
            cur, cur_v = best, best_v
            for _ in range(3):
                cur = mutate(rng, cur, vocab)
            cur_v = ev(cur)
            stale = 0
    return layout, seed, best_v, to_json(best), time.time() - t0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--maps", nargs="+", required=True)
    p.add_argument("--settings", nargs="+", default=["p100:1"])
    p.add_argument("--iters", type=int, default=300)
    p.add_argument("--seeds", type=int, default=1, help="independent searches per map")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--init", default=None, help="tag in loops.jsonl to start from (best per map)")
    p.add_argument("--patience", type=int, default=40)
    p.add_argument("--tag", default="loops")
    args = p.parse_args(argv)
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    episodes = {s.split(":")[0]: int(s.split(":")[1]) for s in args.settings}
    inits = {}
    if args.init:
        for line in (OUT / "loops.jsonl").read_text().splitlines():
            r = json.loads(line)
            if r["tag"] == args.init and (r["map"] not in inits or r["value"] > inits[r["map"]][0]):
                inits[r["map"]] = (r["value"], r["loops"])
    jobs = [(m, episodes, args.iters, s, inits.get(m, (None, None))[1], args.patience)
            for m in args.maps for s in range(args.seeds)]
    OUT.mkdir(parents=True, exist_ok=True)
    with mp.get_context("spawn").Pool(min(4, args.workers, len(jobs))) as pool:
        for layout, seed, v, loops, secs in pool.imap_unordered(search, jobs):
            print(f"{layout:11s} seed {seed} value {v:.1f} ({secs:.0f}s)\n   {json.dumps(loops)}", flush=True)
            with (OUT / "loops.jsonl").open("a") as fh:
                fh.write(json.dumps(dict(tag=args.tag, map=layout, seed=seed, value=v, episodes=episodes,
                                         patience=args.patience, loops=loops)) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
