"""Replay recorded pool episodes in the JAX env (on the GPU when one is visible) and compare returns.

    PYTHONPATH=. XLA_PYTHON_CLIENT_PREALLOCATE=false python -m baselines.Planner.v2.replay_jax --name py_oracle_fs_cur

The planners play in ``sim.Sim`` (a Python copy of the env step). This takes the joint actions a
``pool.py --record`` run kept (outputs/oracle/pool_actions/<name>/<set>_<setting>.json), plays them
from the same reset keys in the env the experiments build (``settings.make_env``: jaxmarl.make with
the eval script's kwargs), all episodes of a cell at once (vmap over a lax.scan), and checks that the
env's return equals the recorded score episode for episode. Rows of results.jsonl are not changed;
one line per cell is printed and a summary written to outputs/oracle/replay_jax.jsonl.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

OUT = Path("outputs/oracle")


def replay_cell(set_name, setting, actions, base):
    import jax
    import jax.numpy as jnp

    from baselines.Planner.v2.settings import episode_of, make_env

    env = make_env(set_name, setting)
    acts = jnp.asarray(actions, dtype=jnp.int32)  # (episodes, steps, 2)
    keys = jnp.stack([jax.random.PRNGKey(base + i) for i in range(acts.shape[0])])
    plan = episode_of(setting, 0) is not None  # plan_* settings: reset(key, episode=i)
    eps = jnp.arange(acts.shape[0], dtype=jnp.int32)

    def episode(key, k, ep_acts):
        _, state = env.reset(key, episode=k) if plan else env.reset(key)

        def body(carry, xs):
            state, total = carry
            t, a = xs
            _, state, r, _, _ = env.step_env(jax.random.PRNGKey(t), state, {"agent_0": a[0], "agent_1": a[1]})
            return (state, total + r["agent_0"]), r["agent_0"]

        (_, total), rs = jax.lax.scan(body, (state, jnp.float32(0.0)), (jnp.arange(ep_acts.shape[0]), ep_acts))
        return total, rs

    totals, rs = jax.jit(jax.vmap(episode))(keys, eps, acts)
    replay_cell.last_rewards = [[float(x) for x in row] for row in rs]  # (episodes, steps) team reward per step
    return [float(x) for x in totals], jax.default_backend()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", nargs="+", required=True, help="results.jsonl row names (recorded with pool.py --record)")
    args = p.parse_args(argv)
    rows = [json.loads(line) for line in (OUT / "results.jsonl").open()]
    bad = total = 0
    for name in args.name:
        for r in rows:
            if r.get("name") != name:
                continue
            path = OUT / "pool_actions" / name / f"{r['map']}_{r['setting']}.json"
            if not path.exists():
                print(f"  no actions for {name} {r['setting']} {r['map']}")
                continue
            t0 = time.time()
            got, backend = replay_cell(r["map"], r["setting"], json.loads(path.read_text()), r["base"])
            same = all(abs(a - b) < 1e-6 for a, b in zip(got, r["scores"])) and len(got) == len(r["scores"])
            # team points per 75-step stretch (mean over episodes), checked against the sim's when the row has them
            period = 75
            rw = replay_cell.last_rewards
            n_str = -(-len(rw[0]) // period)
            stretch = [sum(sum(e[k * period:(k + 1) * period]) for e in rw) / len(rw) for k in range(n_str)]
            if r.get("stretch_points") is not None and len(r["stretch_points"]) == n_str:
                same = same and all(abs(a - b) < 1e-6 for a, b in zip(stretch, r["stretch_points"]))
            total += 1
            bad += not same
            print(f"  {name} {r['setting']:10s} {r['map']:20s} jax({backend}) mean {sum(got) / len(got):6.1f} "
                  f"sim mean {r['mean']:6.1f} {'EQUAL' if same else 'DIFF'} ({time.time() - t0:.0f}s)", flush=True)
            with (OUT / "replay_jax.jsonl").open("a") as fh:
                fh.write(json.dumps(dict(name=name, setting=r["setting"], map=r["map"], backend=backend, scores=got, stretch=stretch,
                                         equal=same, time=time.strftime("%Y-%m-%d %H:%M:%S"))) + "\n")
    print(f"{total - bad}/{total} cells equal")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
