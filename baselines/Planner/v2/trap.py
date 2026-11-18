"""Trap statistics of played episodes, on maps whose other phase splits the floor.

A *closing* is a change into the phase with more rooms (Partition: the doorway
becomes a counter). Right after it the pair is *trapped* if both cooks are in
one room of the new kitchen -- the bays cannot pass anything then, so nothing
is delivered until the kitchen opens again. For every closed stretch (closing
to the next change, or to the end of the episode) the deliveries are counted;
open stretches are counted too.

``replay`` plays a recorded action sequence on the Python copy of the env
(``sim.py``) from the episode's reset state, so the numbers can be read off a
JAX run's actions without touching the controller.
"""

from __future__ import annotations

import numpy as np

from baselines.Planner.v2.kitchen import Kitchen


def replay(sim, js, actions, kitchen=None):
    """Episode stats of ``actions`` [T, 2] played from the JAX reset state ``js``."""
    k = kitchen or Kitchen(sim)
    st = sim.from_jax(js)
    split = k.split_phase
    stretches = []  # dicts: closed (bool), trapped (bool|None), steps, deliveries
    cur = None

    def start(state):
        closed = split is not None and state.layout_index % 2 == split
        trapped = None
        if closed:
            ph = k.of(state.layout_index)
            rooms = [ph.room_of(*state.pos[i]) for i in range(2)]
            trapped = bool(rooms[0] == rooms[1])
        return dict(closed=closed, trapped=trapped, steps=0, deliveries=0, start=int(state.step))

    cur = start(st)
    cur["initial"] = True
    total = 0.0
    for t in range(len(actions)):
        li = st.layout_index
        r = sim.step(st, [int(actions[t][0]), int(actions[t][1])])
        total += r
        cur["steps"] += 1
        cur["deliveries"] += int(round(r / 20.0))
        if st.layout_index != li:
            stretches.append(cur)
            cur = start(st)
    stretches.append(cur)
    return total, stretches


def summarize(per_episode):
    """Aggregate a list of stretch lists into trap rate and rates per 100 steps."""
    closings = [s for eps in per_episode for s in eps if s["closed"] and not s.get("initial")]
    trapped = [s for s in closings if s["trapped"]]
    split = [s for s in closings if not s["trapped"]]
    opened = [s for eps in per_episode for s in eps if not s["closed"]]

    def rate(ss):
        n = sum(s["steps"] for s in ss)
        return round(100.0 * sum(s["deliveries"] for s in ss) / n, 2) if n else None

    def pts(ss):
        # points per closed stretch (stretches cut by the episode end included)
        return round(20.0 * float(np.mean([s["deliveries"] for s in ss])), 1) if ss else None

    return dict(closings=len(closings), trapped=len(trapped),
                trap_rate=round(len(trapped) / len(closings), 3) if closings else None,
                per100_trapped=rate(trapped), per100_split=rate(split), per100_open=rate(opened),
                pts_trapped=pts(trapped), pts_split=pts(split))
