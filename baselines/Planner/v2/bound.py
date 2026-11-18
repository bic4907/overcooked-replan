"""Optimistic throughput bounds per kitchen phase, from the chain model.

    JAX_PLATFORMS=cpu PYTHONPATH=. python -m baselines.Planner.v2.bound --maps outage_1 --phase 0 --steps 300

Simulated annealing over chain plans (``chainplan.py``) for both cooks from the
start of a kitchen that never changes, scored by deliveries within ``steps``
in the event model. The model ignores the cooks getting in each other's way,
so the result is optimistic: an upper reference for what any controller
could deliver in that kitchen, to compare with what the oracle delivers there.
"""

from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import os
import random


def run(job):
    layout, phase, steps, iters, seed = job
    import jax
    import jaxmarl
    import numpy as np

    from baselines.Planner.v2.chainplan import evaluate
    from baselines.Planner.v2.controllers import build
    from baselines.Planner.v2.settings import env_kwargs
    from baselines.Planner.v2.sim import Sim

    kw = env_kwargs(layout, "p01")
    kw["schedule_change_prob"] = 1e-9
    env = jaxmarl.make("overcooked_v3", **kw)
    sim = Sim(env)
    _, js = env.reset(jax.random.PRNGKey(0))
    s = sim.from_jax(js)
    s.ends = np.array([-1 if phase else 10**9, 10**9])
    if phase:
        sim._change_layout(s, 1)
    c = build("chains", sim, iters=0, stock_plates=0, seed=seed)
    obs = sim.observe(s)
    c.reset(obs)
    c.act(obs)  # sets world, stations, cells each cook may use
    c.ok_cells = [set(c.kitchen.of(phase).spots) & cells for cells in c.ok_cells]
    ph = c.kitchen.of(phase)
    cooks = [(ph.pose(obs.pos[i][0], obs.pos[i][1], obs.dir[i]), 0) for i in range(2)]
    pots = {p: [0, None, 0] for p in ph.pots}
    counters_cells = c.world.counters
    rng = random.Random(seed)
    c.rng = rng

    def score(plan):
        return evaluate(c.world, plan, cooks, pots, {}, 0, steps, 1.0, -1, terminal=False, skip=True)

    # start: the beam's opening plan repeated, padded with random chains
    plan = [list(c.plan[0]), list(c.plan[1])]
    for i in range(2):
        while len(plan[i]) < 6:
            ch = c.random_chain(ph, counters_cells, who=i)
            if ch is not None:
                plan[i].append(ch)
    cur, cur_v = plan, score(plan)[0]
    best, best_v = cur, cur_v
    T0 = 20.0
    for it in range(iters):
        T = T0 * (1 - it / iters) + 0.1
        cand = cur
        for _ in range(1 + int(rng.random() * 3)):
            cand = c.mutate(cand, ph, counters_cells, [0, 0])
            for i in range(2):
                if len(cand[i]) < 40 and rng.random() < 0.3:
                    ch = c.random_chain(ph, counters_cells, who=i)
                    if ch is not None:
                        cand[i].append(ch)
        if not c._consistent(cand, [0, 0]):
            continue
        v = score(cand)[0]
        if v >= cur_v or rng.random() < math.exp((v - cur_v) / T):
            cur, cur_v = cand, v
            if v > best_v:
                best, best_v = cand, v
    return layout, phase, seed, best_v, best


def run_cycles(job):
    """Best pair of short cycles (one per cook), repeated, by deliveries in the
    event model over ``steps``: a playbook for the phase and an optimistic
    bound for cyclic play in it."""
    layout, phase, steps, iters, seed = job
    import itertools

    import jax
    import jaxmarl
    import numpy as np

    from baselines.Planner.v2.chainplan import evaluate
    from baselines.Planner.v2.controllers import build
    from baselines.Planner.v2.settings import env_kwargs
    from baselines.Planner.v2.sim import Sim

    kw = env_kwargs(layout, "p01")
    kw["schedule_change_prob"] = 1e-9
    env = jaxmarl.make("overcooked_v3", **kw)
    sim = Sim(env)
    _, js = env.reset(jax.random.PRNGKey(0))
    s = sim.from_jax(js)
    s.ends = np.array([-1 if phase else 10**9, 10**9])
    if phase:
        sim._change_layout(s, 1)
    c = build("chains", sim, iters=0, stock_plates=0, seed=seed)
    obs = sim.observe(s)
    c.reset(obs)
    c.act(obs)
    ph = c.kitchen.of(phase)
    cooks = [(ph.pose(obs.pos[i][0], obs.pos[i][1], obs.dir[i]), 0) for i in range(2)]
    pots = {p: [0, None, 0] for p in ph.pots}
    counters_cells = c.world.counters
    rng = random.Random(seed)
    c.rng = rng
    # every chain each cook could run
    vocab = []
    for i in range(2):
        seen = set()
        for _ in range(4000):
            ch = c.random_chain(ph, counters_cells, who=i)
            if ch is not None:
                seen.add(ch)
        vocab.append(sorted(seen, key=str))

    def plans_of(cyc):
        return [list(itertools.islice(itertools.cycle(cyc[i]), 60)) if cyc[i] else [] for i in range(2)]

    def score(cyc):
        return evaluate(c.world, plans_of(cyc), cooks, pots, {}, 0, steps, 1.0, -1, terminal=False, skip=True)[0]

    best, best_v = None, -1.0
    for restart in range(max(1, iters // 2000)):
        cur = [[rng.choice(vocab[i]) for _ in range(rng.randint(1, 3))] if vocab[i] else [] for i in range(2)]
        cur_v = score(cur)
        for it in range(2000):
            cand = [list(cur[0]), list(cur[1])]
            i = rng.randrange(2)
            if not vocab[i]:
                continue
            op = rng.random()
            cy = cand[i]
            if op < 0.4 and cy:
                cy[rng.randrange(len(cy))] = rng.choice(vocab[i])
            elif op < 0.65 and len(cy) < 6:
                cy.insert(rng.randrange(len(cy) + 1), rng.choice(vocab[i]))
            elif op < 0.85 and len(cy) > 1:
                del cy[rng.randrange(len(cy))]
            elif len(cy) > 1:
                a, b = rng.randrange(len(cy)), rng.randrange(len(cy))
                cy[a], cy[b] = cy[b], cy[a]
            v = score(cand)
            if v >= cur_v:
                cur, cur_v = cand, v
        if cur_v > best_v:
            best, best_v = cur, cur_v
    return layout, phase, seed, best_v, best


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--maps", nargs="+", required=True)
    p.add_argument("--phase", type=int, nargs="+", default=[0, 1])
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--iters", type=int, default=20000)
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--cycles", action="store_true", help="search short repeated cycles (playbook)")
    args = p.parse_args(argv)
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    jobs = [(m, ph, args.steps, args.iters, s) for m in args.maps for ph in args.phase for s in range(args.seeds)]
    with mp.get_context("spawn").Pool(min(4, args.workers, len(jobs))) as pool:
        for layout, phase, seed, v, plan in pool.imap_unordered(run_cycles if args.cycles else run, jobs):
            print(f"{layout:11s} phase {phase} seed {seed}: {v:.0f} in {args.steps} steps", flush=True)
            print(f"   cook0 {plan[0][:12]}\n   cook1 {plan[1][:12]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
