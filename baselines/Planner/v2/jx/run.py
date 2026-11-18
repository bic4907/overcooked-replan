"""Evaluate the JAX oracle (ORACLE or GREEDY mode) on the test keys, batched.

    XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=. python -m baselines.Planner.v2.jx.run \\
        --mode oracle --config final2 --settings p01 --maps split_0 --episodes 20 --name jx_oracle

Episodes i = 0..N-1 reset from PRNGKey(base + i) as the Python evaluator does;
one JSON line per cell goes to outputs/oracle/results.jsonl (``jax=True``).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["oracle", "greedy"], default="oracle")
    p.add_argument("--config", default="final2")
    p.add_argument("--settings", nargs="+", default=["p01", "p02", "p04", "p10", "p100"])
    p.add_argument("--maps", nargs="+", default=None)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--base", type=int, default=1000)
    p.add_argument("--batch", type=int, default=20, help="episodes run in parallel")
    p.add_argument("--param", nargs="*", default=[])
    p.add_argument("--name", default=None)
    p.add_argument("--no-save", action="store_true")
    p.add_argument("--x64", action="store_true",
                   help="float64 planner scores like the Python reference (host loop over steps; exact reproduction)")
    p.add_argument("--trap", action="store_true",
                   help="replay the actions on the Python sim and add trap statistics (trap.py) to the line")
    args = p.parse_args(argv)
    import jax
    import jax.experimental

    # the env's module-level constants must be created before x64 is switched on
    import jaxmarl  # noqa: F401
    import jaxmarl.environments.overcooked_v3.common  # noqa: F401
    import jaxmarl.environments.overcooked_v3.dynamic_overcooked  # noqa: F401
    import jaxmarl.environments.overcooked_v3.overcooked  # noqa: F401

    # default: 32-bit throughout, one lax.scan per episode (the env is not written for x64, and
    # mixing the two inside one jit breaks); planner scores are then float32 where the reference
    # uses float64, so near-ties may break differently. --x64: float64 scores, host loop.
    if args.x64:
        jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    from baselines.Planner.v2.configs import options
    from baselines.Planner.v2.eval import parse_params
    from baselines.Planner.v2.jx import ctrl as JC
    from baselines.Planner.v2.jx import plan as JP
    from baselines.Planner.v2.jx.tables import build as build_tables
    from baselines.Planner.v2.settings import MAPS, make_env
    from baselines.Planner.v2.sim import Sim

    F = jnp.float64 if args.x64 else jnp.float32
    maps = args.maps or MAPS
    extra = parse_params(args.param)
    out = Path("outputs/oracle")
    for layout in maps:
        for setting in args.settings:
            opts = {**options(args.config, layout, setting), **extra}
            with jax.experimental.disable_x64():
                env = make_env(layout, setting)
            sim = Sim(env)
            tab, _ = build_tables(sim, staging=opts.get("staging", 1), stock_cells=int(opts.get("stock_cells", 6)),
                                  park_cells=int(opts.get("park_cells", 4)),
                                  door_relay=int(opts.get("door_relay", 0)))
            st = JC.make_static(tab)
            width = int(opts.get("width", 24))
            w = JP.make_weights(opts, F)
            op = JC.make_opts(env, opts, F)
            # compiled per cell: the runner closes over this setting's env (H, p) and tables
            if args.x64:
                fn = JC.make_split_runner(env, st, width, args.mode, F)
            else:
                fn = jax.jit(jax.vmap(JC.make_runner(env, st, width, args.mode, F), in_axes=(0, 0, None, None)))
            t0 = time.time()
            scores = []
            stretches = []
            for b0 in range(0, args.episodes, args.batch):
                n = min(args.batch, args.episodes - b0)
                keys = jnp.stack([jax.random.PRNGKey(args.base + b0 + i) for i in range(n)])
                seeds = jnp.zeros(n, jnp.int32)  # GREEDY draws: seed 0, as the Python evaluator
                tot, acts = fn(keys, seeds, op, w)
                scores += [float(x) for x in np.asarray(tot)]
                if args.trap:
                    from baselines.Planner.v2.trap import replay

                    acts = np.asarray(acts)
                    with jax.experimental.disable_x64():
                        reset = jax.jit(env.reset)
                        for i in range(n):
                            _, js = reset(keys[i].astype(jnp.uint32))
                            r_tot, ss = replay(sim, js, acts[i])
                            if abs(r_tot - scores[b0 + i]) > 1e-6:
                                print(f"  WARNING replay {r_tot} != {scores[b0 + i]} (episode {b0 + i})")
                            stretches.append(ss)
            secs = time.time() - t0
            trap = None
            if args.trap:
                from baselines.Planner.v2.trap import summarize

                trap = summarize(stretches)
            print(f"  {setting:5s} {layout:11s} {args.mode:6s} mean {np.mean(scores):7.1f} std {np.std(scores):6.1f} "
                  f"n {len(scores)} ({secs:.0f}s)" + (f" trap {trap}" if trap else ""), flush=True)
            if not args.no_save:
                with (out / "results.jsonl").open("a") as fh:
                    fh.write(json.dumps(dict(name=args.name or f"jx_{args.mode}", controller=f"jx_{args.mode}",
                                             config=args.config, params=extra, setting=setting, map=layout,
                                             episodes=len(scores), base=args.base, mean=float(np.mean(scores)),
                                             std=float(np.std(scores)), scores=scores, jax=True,
                                             x64=bool(args.x64), **({"trap": trap} if trap else {}),
                                             device=str(jax.devices()[0]),
                                             time=time.strftime("%Y-%m-%d %H:%M:%S"))) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
