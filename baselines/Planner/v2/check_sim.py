"""Check the Python simulator against the JAX env, step by step.

    JAX_PLATFORMS=cpu python -m baselines.Planner.v2.check_sim --episodes 2

Plays random joint actions (or a controller's, with ``--controller``) in both
and compares positions, directions, hands, the grid, recipes and rewards
after every step.
"""

from __future__ import annotations

import argparse

import jax
import numpy as np

from baselines.Planner.v2.settings import MAPS, SETTINGS, make_env, reset_keys
from baselines.Planner.v2.sim import Sim


def compare(sim_state, jstate, reward_sim, reward_jax):
    s = jax.device_get(jstate)
    grid = np.asarray(s.grid)
    problems = []
    if [list(map(int, p)) for p in zip(np.asarray(s.agents.pos.x), np.asarray(s.agents.pos.y))] != sim_state.pos:
        problems.append("pos")
    if list(map(int, np.asarray(s.agents.dir))) != sim_state.dir:
        problems.append("dir")
    if list(map(int, np.asarray(s.agents.inventory))) != sim_state.inv:
        problems.append("inv")
    for k, arr in enumerate((sim_state.static, sim_state.items, sim_state.timer)):
        if not np.array_equal(grid[:, :, k], arr):
            problems.append(f"grid{k}")
    if int(s.recipe) != sim_state.recipe or int(s.previous_recipe) != sim_state.previous_recipe:
        problems.append("recipe")
    if int(s.legacy_recipe_deliveries_remaining) != sim_state.legacy:
        problems.append("legacy")
    if int(s.layout_index) != sim_state.layout_index or int(s.step) != sim_state.step:
        problems.append("index/step")
    if abs(reward_sim - reward_jax) > 1e-6:
        problems.append("reward")
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--maps", nargs="+", default=MAPS)
    parser.add_argument("--settings", nargs="+", default=["p100", "p01"])
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--controller", default=None, help="name in baselines.Planner.v2.controllers")
    parser.add_argument("--config", default=None, help="configs.CONFIGS entry for the controller")
    args = parser.parse_args(argv)
    rng = np.random.default_rng(0)
    bad = 0
    for setting in args.settings:
        for layout in args.maps:
            env = make_env(layout, setting)
            sim = Sim(env)
            step = jax.jit(env.step_env)
            for key in reset_keys(args.episodes):
                _, js = env.reset(key)
                ss = sim.from_jax(js)
                ctrl = None
                if args.controller:
                    from baselines.Planner.v2.controllers import build

                    from baselines.Planner.v2.configs import options

                    ctrl = build(args.controller, sim, **options(args.config, layout, setting))
                    ctrl.reset(sim.observe(ss))
                total = 0.0
                for t in range(env.max_steps):
                    if ctrl is not None:
                        acts = ctrl.act(sim.observe(ss))
                    else:
                        acts = rng.choice(6, size=2, p=[0.15, 0.15, 0.15, 0.15, 0.05, 0.35])
                    _, js, r, _, _ = step(jax.random.PRNGKey(t), js, {"agent_0": int(acts[0]), "agent_1": int(acts[1])})
                    rs = sim.step(ss, acts)
                    total += rs
                    probs = compare(ss, js, rs, float(r["agent_0"]))
                    if probs:
                        bad += 1
                        print(f"MISMATCH {setting} {layout} step {t}: {probs}")
                        ss = sim.from_jax(js)
                print(f"{setting} {layout}: ok through {env.max_steps} steps, return {total}")
    print("mismatching steps:", bad)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
