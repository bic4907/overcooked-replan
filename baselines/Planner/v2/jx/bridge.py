"""Glue between the Python reference and the JAX planner (for tests).

``ctx_from_oracle`` builds a JAX ``Ctx`` from a Python ``Oracle`` whose
``strategy`` has just run; ``node_from_py`` converts a Python ``Node``.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from baselines.Planner.v2.jx.plan import NEG, Ctx, Node
from baselines.Planner.v2.sim import COOKED, PLATE, counts


def node_from_py(n, tab, k, F=jnp.float64):
    NP = tab.pots.shape[1]
    pc = np.zeros(NP, np.int32)
    pr = np.full(NP, -1, np.int32)
    pf = np.zeros(NP, np.int32)
    pl = np.zeros(NP, np.int32)
    for p in range(NP):
        st = tab.pots[k, p]
        if st < 0:
            continue
        cell = tuple(int(v) for v in tab.station_xy[st])
        v = n.pots[cell]
        pc[p], pr[p], pf[p], pl[p] = v[0], (-1 if v[1] is None else v[1]), v[2], v[3]
    it = np.zeros(tab.NC, np.int32)
    av = np.full(tab.NC, NEG, np.int32)
    sid = {tuple(int(v) for v in xy): i for i, xy in enumerate(tab.station_xy)}
    for cell, (item, frm) in n.counters.items():
        it[sid[cell]], av[sid[cell]] = item, frm
    ck = np.array(n.cooks, np.int32)
    i32 = lambda a: jnp.asarray(a, jnp.int32)
    return Node(i32(pc), i32(pr), i32(pf), i32(pl), i32(it), i32(av), i32(ck[:, 0]), i32(ck[:, 1]),
                i32(ck[:, 2]), i32(ck[:, 3]), jnp.zeros((), F), jnp.zeros((), F), i32([-1, -1]), i32([-1, -1]),
                i32([-1, -1]), i32([-1, -1]), i32([0, 0]))


def ctx_from_oracle(o, obs, tab, k, extra, legacy, keep_s=(-2, -2), keep_k=(-1, -1), active=(True, True), F=jnp.float64):
    kit = o.kitchen
    zone_on = bool(kit.zone is not None and k != kit.split_phase)
    nr = kit.recipes[1 - k]
    has_next = nr is not None and nr != obs.recipe
    i32 = lambda a: jnp.asarray(a, jnp.int32)
    return Ctx(
        D=i32(tab.D[k]), cost_to=i32(tab.cost_to[k]), best_spot=i32(tab.best_spot[k]), spots=i32(tab.spots[k]),
        has=jnp.asarray(tab.spots[k, :, 0] >= 0), pots=i32(tab.pots[k]), goals=i32(tab.goals[k]),
        plates=i32(tab.plates[k]), piles=i32(tab.piles[k]), kind_order=i32(tab.kind_order[k]),
        counters=i32(tab.counters[k]), cc=i32(tab.counter_cells[k]), cc_handoff=jnp.asarray(tab.cc_handoff[k]),
        cc_staging=jnp.asarray(tab.cc_staging[k]), is_handoff=jnp.asarray(tab.is_handoff),
        zone_on=jnp.bool_(zone_on), zone=i32(tab.zone), to_zone=i32(tab.to_zone[k]),
        home=i32([max(h, -1) for h in o.home]), earliest=i32(o.earliest_change(obs)),
        margin=i32(o.opts.get("zone_margin", 2)), recipe=i32(obs.recipe),
        legacy_dish=i32(-1 if legacy is None else legacy), next_want=i32(counts(nr if nr is not None else 0)),
        has_next=jnp.bool_(has_next), compat_risk=jnp.asarray(o.compat_risk, F), extra=i32(extra),
        now=i32(obs.step), keep_s=i32(keep_s), keep_k=i32(keep_k), active=jnp.asarray(active),
        cc_park=jnp.asarray(tab.cc_park[k]), park_on=jnp.bool_(bool(getattr(o, "park", ()))))
