"""Text view of an episode, for reading what the controller does.

    JAX_PLATFORMS=cpu PYTHONPATH=. python -m baselines.Planner.v2.render split_0 p100 \\
        --episode 0 --from 0 --to 120 [--param key=value ...]
"""

from __future__ import annotations

import argparse

from baselines.Planner.v2.sim import (
    BLOCKER,
    COOKED,
    EMPTY,
    GOAL,
    ING_BASE,
    PLATE,
    PLATE_PILE,
    POT,
    RECIPE_INDICATOR,
    WALL,
    counts,
)

ARROW = "^v><"


def item_str(it):
    if it == 0:
        return "."
    if it == PLATE:
        return "p"
    c = counts(it)
    s = "o" * c[0] + "t" * c[1]
    if it & COOKED:
        s = "S" + s
    if it & PLATE:
        s = "D" + s
    return s


def render(obs, tasks=None):
    H, W = obs.static.shape
    rows = []
    for y in range(H):
        row = ""
        for x in range(W):
            agent = [i for i in range(2) if obs.pos[i] == [x, y]]
            if agent:
                i = agent[0]
                row += f"{i}{ARROW[obs.dir[i]]}"
                continue
            o = obs.static[y, x]
            it = obs.items[y, x]
            if o == EMPTY:
                row += "  "
            elif o == WALL:
                row += "W " if it == 0 else (item_str(it)[0] + item_str(it)[-1])
            elif o == BLOCKER:
                row += "##"
            elif o == POT:
                row += "P" + (str(len(item_str(it)) - (1 if it & COOKED else 0)) if it else "_")
            elif o == GOAL:
                row += "X "
            elif o == PLATE_PILE:
                row += "B "
            elif o == RECIPE_INDICATOR:
                row += "R "
            elif o >= ING_BASE:
                row += "O " if o == ING_BASE else "T "
        rows.append(row)
    info = f"step {obs.step} L{obs.layout_index} alert {int(obs.alert)} recipe {item_str(obs.recipe)}"
    info += f" hands {item_str(obs.inv[0])}/{item_str(obs.inv[1])}"
    pots = []
    for y in range(H):
        for x in range(W):
            if obs.static[y, x] == POT:
                pots.append(f"({x},{y}):{item_str(obs.items[y, x])}/{obs.timer[y, x]}")
    info += " pots " + " ".join(pots)
    if tasks:
        info += " | tasks " + " ; ".join(
            f"{t.kind}@{t.cell}" if t is not None else "-" for t in tasks)
    return info + "\n" + "\n".join(rows)


def main(argv=None):
    import jax

    from baselines.Planner.v2.controllers import build
    from baselines.Planner.v2.eval import parse_params
    from baselines.Planner.v2.settings import make_env
    from baselines.Planner.v2.sim import Sim

    parser = argparse.ArgumentParser()
    parser.add_argument("layout")
    parser.add_argument("setting")
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--from", dest="start", type=int, default=0)
    parser.add_argument("--to", type=int, default=100)
    parser.add_argument("--controller", default="oracle")
    parser.add_argument("--param", nargs="*", default=[])
    parser.add_argument("--compact", action="store_true", help="one line per step")
    args = parser.parse_args(argv)
    env = make_env(args.layout, args.setting)
    sim = Sim(env)
    _, js = env.reset(jax.random.PRNGKey(1000 + args.episode))
    s = sim.from_jax(js)
    ctrl = build(args.controller, sim, **parse_params(args.param))
    obs = sim.observe(s)
    ctrl.reset(obs)
    total = 0.0
    print("ends", [int(e) for e in s.ends if e < 600])
    for t in range(sim.max_steps):
        acts = ctrl.act(obs)
        if args.start <= t < args.to:
            tasks = getattr(ctrl, "tasks", None)
            if args.compact:
                print(render(obs, tasks).split("\n")[0], "acts", list(acts), "total", total)
            else:
                print(render(obs, tasks), "acts", list(acts), "total", total)
        total += sim.step(s, acts)
        obs = sim.observe(s)
    print("return", total)


if __name__ == "__main__":
    raise SystemExit(main())
