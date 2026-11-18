"""Score a controller on every (setting, map), on fixed reset keys.

    JAX_PLATFORMS=cpu PYTHONPATH=. python -m baselines.Planner.v2.eval \\
        --controller oracle --settings p01 p02 p04 p10 p100 --maps split_0 ... \\
        --episodes 20 --workers 4 --name v1

``--controller greedy`` is the repo's GreedyPlanner in both seats with the
change time hidden (``greedy_baseline.py``), run as one vectorised JAX scan.
Every other controller is a Python class (``controllers.py``) played on the
exact Python copy of the env (``sim.py``); ``--jax-env`` plays it on the JAX
env itself instead, which must give identical scores.

Episode i of every cell is reset from ``PRNGKey(1000 + i)``, so the change
steps are the same for every version. One JSON line per cell is appended to
``outputs/oracle/results.jsonl``.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np

from baselines.Planner.v2.settings import MAPS, SETTINGS, SP_TARGETS

OUT = Path("outputs/oracle")


def parse_params(items):
    params = {}
    for item in items or []:
        key, value = item.split("=", 1)
        try:
            params[key] = json.loads(value)
        except json.JSONDecodeError:
            params[key] = value
    return params


def run_greedy(layout, setting, episodes, base):
    import jax

    from baselines.Planner.v2.greedy_baseline import SafeGreedy
    from baselines.Planner.v2.settings import make_env

    env = make_env(layout, setting)
    policy = SafeGreedy(env)

    def episode(key):
        _, state = env.reset(key)
        carry = policy.initial_carry(state)

        def body(c, k):
            carry, state = c
            plan_key, step_key = jax.random.split(k)
            carry, actions = policy.actions(carry, state, plan_key)
            _, state, reward, _, _ = env.step_env(
                step_key, state, {a: actions[i] for i, a in enumerate(env.agents)}
            )
            return (carry, state), reward["agent_0"]

        keys = jax.random.split(jax.random.fold_in(key, 7), env.max_steps)
        _, rewards = jax.lax.scan(body, (carry, state), keys)
        return rewards.sum()

    keys = jax.numpy.stack([jax.random.PRNGKey(base + i) for i in range(episodes)])
    return [float(x) for x in jax.jit(jax.vmap(episode))(keys)]


def play_python(sim, ctrl, state, trace=None):
    obs = sim.observe(state)
    ctrl.reset(obs)
    total = 0.0
    for _ in range(sim.max_steps):
        acts = ctrl.act(obs)
        r = sim.step(state, acts)
        total += r
        if trace is not None:
            trace.append((state.step, list(acts), r))
        obs = sim.observe(state)
    return total


def run_python(layout, setting, episodes, base, controller, params, jax_env=False):
    import jax

    from baselines.Planner.v2.controllers import build
    from baselines.Planner.v2.settings import make_env
    from baselines.Planner.v2.sim import Sim

    env = make_env(layout, setting)
    sim = Sim(env)
    reset = jax.jit(env.reset)
    scores = []
    for i in range(episodes):
        _, js = reset(jax.random.PRNGKey(base + i))
        ctrl = build(controller, sim, **params)
        if not jax_env:
            scores.append(play_python(sim, ctrl, sim.from_jax(js)))
            continue
        step = jax.jit(env.step_env)
        obs = sim.observe(sim.from_jax(js))
        ctrl.reset(obs)
        total = 0.0
        for t in range(env.max_steps):
            acts = ctrl.act(obs)
            _, js, r, _, _ = step(jax.random.PRNGKey(t), js, {"agent_0": int(acts[0]), "agent_1": int(acts[1])})
            total += float(r["agent_0"])
            obs = sim.observe(sim.from_jax(js))
        scores.append(total)
    return scores


def run_cell(job):
    layout, setting, episodes, base, controller, params, jax_env, config = job
    from baselines.Planner.v2.configs import options

    params = {**options(config, layout, setting), **params}
    t0 = time.time()
    if controller == "greedy":
        scores = run_greedy(layout, setting, episodes, base)
    else:
        scores = run_python(layout, setting, episodes, base, controller, params, jax_env)
    return layout, setting, scores, time.time() - t0


def table(results, settings, maps, ref=None):
    lines = []
    head = f"{'setting':8s}" + "".join(f"{m:>17s}" for m in maps) + f"{'mean':>9s}"
    lines.append(head)
    for s in settings:
        row = f"{s:8s}"
        vals = []
        for m in maps:
            sc = results.get((s, m))
            if sc is None:
                row += f"{'-':>17s}"
                continue
            mean = float(np.mean(sc))
            vals.append(mean)
            sp = SP_TARGETS.get(s, {}).get(m)
            extra = f" ({mean - sp:+.0f})" if sp is not None else ""
            row += f"{mean:9.1f}{extra:>8s}"
        row += f"{np.mean(vals):9.1f}" if vals else ""
        lines.append(row)
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--controller", default="oracle")
    parser.add_argument("--settings", nargs="+", default=list(SETTINGS))
    parser.add_argument("--maps", nargs="+", default=MAPS)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--base", type=int, default=1000, help="reset keys are PRNGKey(base + i)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--param", nargs="*", default=[], help="key=value controller options (JSON values)")
    parser.add_argument("--name", default=None)
    parser.add_argument("--jax-env", action="store_true")
    parser.add_argument("--config", default=None, help="name in configs.CONFIGS (per-map tuned options)")
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args(argv)
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    params = parse_params(args.param)
    jobs = [(m, s, args.episodes, args.base, args.controller, params, args.jax_env, args.config)
            for s in args.settings for m in args.maps]
    results = {}
    OUT.mkdir(parents=True, exist_ok=True)
    workers = max(1, min(args.workers, 4, len(jobs)))
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers) as pool:
        for layout, setting, scores, secs in pool.imap_unordered(run_cell, jobs):
            results[(setting, layout)] = scores
            print(f"  {setting:5s} {layout:11s} mean {np.mean(scores):7.1f} std {np.std(scores):6.1f} "
                  f"min {min(scores):5.0f} n {len(scores)}  ({secs:.0f}s)", flush=True)
            if not args.no_save:
                with (OUT / "results.jsonl").open("a") as fh:
                    fh.write(json.dumps(dict(
                        name=args.name or args.controller, controller=args.controller, params=params,
                        config=args.config,
                        setting=setting, map=layout, episodes=len(scores), base=args.base,
                        mean=float(np.mean(scores)), std=float(np.std(scores)), scores=scores,
                        jax_env=args.jax_env, time=time.strftime("%Y-%m-%d %H:%M:%S"),
                    )) + "\n")
    print(table(results, args.settings, args.maps))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
