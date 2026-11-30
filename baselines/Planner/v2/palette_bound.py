"""An upper bound on a palette episode's deliveries: a labour/pot relaxation solved as a MILP.

    JAX_PLATFORMS=cpu PYTHONPATH=. python -m baselines.Planner.v2.palette_bound --settings pal_seen pal_all pal_unseen \\
        --episodes 20

The episode's kitchens (A, X1, A, X2, ... -- 8 stretches of 75 steps) are known to the
bound (it is a bound, not a controller). Every delivery needs events -- 3 onions picked
at a pile and put into the pot, a plate picked and the soup taken with it, the dish
delivered -- and, if items are passed on, a put and a pick at a counter. Each cook's
stretch is a chain of events; between two events it walks at least the pose distance
between the two stations (nearest working poses, in that kitchen, in its room) and
interacts once. Relaxed:

* a cook's chain in a stretch is free to start and end anywhere (one start and one end
  per cook and stretch), its walk to the first station is free, and it costs at most 75
  actions; stretches of the same kitchen are pooled;
* the order of events is not enforced beyond the hand state (what a cook may do next
  given what it holds), item balances (onions picked = put, every counter: puts = picks of
  each item, per pot: 3 onions per soup) hold over the whole episode, not in time;
* a pot gives a soup at most every 21 steps: the third onion goes in at least one step
  after the last pick-up (that step only the other cook can put one), and 20 steps of
  cooking follow -- at most 4 per stretch and 28 per episode;
* collisions, the episode's start and end, and the order of the stretches are ignored;
* which room a cook is in during a stretch is chosen freely among the rooms it can be in
  (its start room of A when A is split, any room otherwise), one choice per kitchen.

The maximum of the deliveries over the relaxation is an upper bound on what any pair of
cooks can deliver in that episode (the true optimum also has to sequence the events in
time and keep the cooks apart). Reported as 20 x deliveries, mean over the same test
episodes (PRNGKey(1000 + i)) as the planners.
"""

from __future__ import annotations

import argparse
import json
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from baselines.Planner.v2.kitchen import INF

PERIOD = 75
POT_GAP = 21
MAX_STEPS = 600
HOLD = {"PO": 0, "CPICK0": 0, "PP": 1, "CPICK1": 1, "SOUP": 2, "CPICK2": 2}  # held after (0 onion, 1 plate, 2 dish)
NEED = {"PUT": 0, "CPUT0": 0, "SOUP": 1, "CPUT1": 1, "DEL": 2, "CPUT2": 2}  # held before
PICKS = ("PO", "PP", "CPICK0", "CPICK1", "CPICK2")


def events_of(ph):
    """(type, station) events a kitchen offers."""
    ev = []
    for c in ph.piles.get(0, []):
        ev.append(("PO", c))
    for c in ph.plate_piles:
        ev.append(("PP", c))
    for c in ph.pots:
        ev.append(("PUT", c))
        ev.append(("SOUP", c))
    for c in ph.goals:
        ev.append(("DEL", c))
    for c in ph.counters:
        for i in range(3):
            ev.append((f"CPUT{i}", c))
            ev.append((f"CPICK{i}", c))
    return ev


def hand_after(t):
    return HOLD.get(t, -1)  # -1: empty


def hand_before(t):
    return NEED.get(t, -1) if t not in PICKS else -1


def room_costs(ph, ev, room):
    """Transitions u -> v a cook in ``room`` can make, with their least cost (walk + interact)."""
    spots = {}
    for k, (t, c) in enumerate(ev):
        sp = [s for s in ph.spots[c] if ph.room[s // 4] == room]
        if sp:
            spots[k] = sp
    D = ph.D
    out = []
    for u, su in spots.items():
        hu = hand_after(ev[u][0])
        for v, sv in spots.items():
            if hand_before(ev[v][0]) != hu:
                continue
            d = int(D[np.ix_(su, sv)].min())
            if d >= INF:
                continue
            out.append((u, v, d + 1))
    return sorted(spots), out


def solve(kitchens, counts, regions):
    """kitchens: list of PhaseKitchen (distinct), counts: stretches of each, regions[i][k]: rooms
    cook i may be in during kitchen k. Returns the maximal deliveries."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix

    cols = 0
    cost, integ, lo, hi = [], [], [], []
    rows_eq, rows_ub = [], []  # (dict col->coef, rhs) ; ub rows are <= rhs
    deliveries = []
    item_terms = {0: {}, 1: {}, 2: {}}  # global item balance: picks - puts
    counter_terms = {}
    pot_terms = {}
    pot_total = {}

    def new(n=1, integer=False, ub=np.inf):
        nonlocal cols
        idx = list(range(cols, cols + n))
        cols += n
        cost.extend([0.0] * n)
        integ.extend([1 if integer else 0] * n)
        lo.extend([0.0] * n)
        hi.extend([ub] * n)
        return idx

    for k, (ph, m) in enumerate(zip(kitchens, counts)):
        ev = events_of(ph)
        rooms = range(ph.n_rooms)
        # z[i][r]: cook i in room r during this kitchen
        z = {}
        for i in range(2):
            allowed = [r for r in rooms if r in regions[i][k]]
            zi = new(len(allowed), integer=True, ub=1)
            z[i] = dict(zip(allowed, zi))
            rows_eq.append(({c: 1.0 for c in zi}, 1.0))
        soup_terms = {}
        for r in rooms:
            nodes, trans = room_costs(ph, ev, r)
            if not nodes:
                continue
            f = new(len(trans))
            a = dict(zip(nodes, new(len(nodes))))  # chain ends at
            b = dict(zip(nodes, new(len(nodes))))  # chain starts at
            n_ev = dict(zip(nodes, new(len(nodes))))
            inflow = {u: {} for u in nodes}
            outflow = {u: {} for u in nodes}
            labour = {}
            for col, (u, v, c) in zip(f, trans):
                outflow[u][col] = 1.0
                inflow[v][col] = 1.0
                labour[col] = float(c)
            ys = {z[i][r]: 1.0 for i in range(2) if r in z[i]}
            # labour within the room <= 75 per cook there per stretch
            row = dict(labour)
            for zc in ys:
                row[zc] = row.get(zc, 0.0) - PERIOD * m
            rows_ub.append((row, 0.0))
            # one chain start / end per cook and stretch
            for d in (a, b):
                row = {c: 1.0 for c in d.values()}
                for zc in ys:
                    row[zc] = row.get(zc, 0.0) - m
                rows_ub.append((row, 0.0))
            for u in nodes:
                # n = in + starts = out + ends
                row = {n_ev[u]: 1.0, b[u]: -1.0}
                for col in inflow[u]:
                    row[col] = row.get(col, 0.0) - 1.0
                rows_eq.append((row, 0.0))
                row = {n_ev[u]: 1.0, a[u]: -1.0}
                for col in outflow[u]:
                    row[col] = row.get(col, 0.0) - 1.0
                rows_eq.append((row, 0.0))
                t, c = ev[u]
                col = n_ev[u]
                if t == "DEL":
                    deliveries.append(col)
                if t in ("PO", "CPICK0"):
                    item_terms[0][col] = 1.0
                if t in ("PUT", "CPUT0"):
                    item_terms[0][col] = -1.0
                if t in ("PP", "CPICK1"):
                    item_terms[1][col] = 1.0
                if t in ("SOUP", "CPUT1"):
                    item_terms[1][col] = -1.0
                if t in ("SOUP", "CPICK2"):
                    item_terms[2][col] = item_terms[2].get(col, 0.0) + 1.0
                if t in ("DEL", "CPUT2"):
                    item_terms[2][col] = -1.0
                if t.startswith("CPUT") or t.startswith("CPICK"):
                    key = (int(t[-1]), c)
                    counter_terms.setdefault(key, {})[col] = 1.0 if t.startswith("CPUT") else -1.0
                if t == "PUT":
                    pot_terms.setdefault(c, {})[col] = 1.0
                if t == "SOUP":
                    pot_terms.setdefault(c, {})[col] = -3.0
                    soup_terms.setdefault(c, {})[col] = 1.0
        for c, row in soup_terms.items():
            rows_ub.append((row, m * (PERIOD // POT_GAP + 1)))
            for col, v in row.items():
                pot_total.setdefault(c, {})[col] = v
    for i in range(3):
        if item_terms[i]:
            # picks of an item = its puts (+ at most the two held at the end)
            rows_ub.append((dict(item_terms[i]), 2.0))
            rows_ub.append(({c: -v for c, v in item_terms[i].items()}, 0.0))
    for row in pot_total.values():
        # over the episode: the first soup is taken at step 21 at the earliest, then one per 21
        rows_ub.append((row, float(1 + (MAX_STEPS - 1 - POT_GAP) // POT_GAP)))
    for row in counter_terms.values():
        # picks off a counter <= puts on it (what is left there at the end is free)
        rows_ub.append(({c: -v for c, v in row.items()}, 0.0))
    for row in pot_terms.values():
        # 3 onions put per soup taken (up to 3 more left in the pot)
        rows_ub.append(({c: -v for c, v in row.items()}, 0.0))
        rows_ub.append((dict(row), 3.0))
    if not deliveries:
        return 0.0
    c = np.zeros(cols)
    c[deliveries] = -1.0

    def mat(rows):
        r_, c_, v_ = [], [], []
        for i, (row, _) in enumerate(rows):
            for col, val in row.items():
                r_.append(i)
                c_.append(col)
                v_.append(val)
        return coo_matrix((v_, (r_, c_)), shape=(len(rows), cols)).tocsr(), np.array([b for _, b in rows])

    A_eq, b_eq = mat(rows_eq)
    A_ub, b_ub = mat(rows_ub)
    cons = [LinearConstraint(A_eq, b_eq, b_eq), LinearConstraint(A_ub, -np.inf, b_ub)]
    res = milp(c, constraints=cons, integrality=np.array(integ), bounds=Bounds(np.array(lo), np.array(hi)))
    if res.status != 0:
        raise RuntimeError(f"bound MILP: {res.message}")
    return float(-res.fun)


@lru_cache(maxsize=None)
def _set_kitchens(set_name, setting):
    from baselines.Planner.v2.kitchen import Kitchen
    from baselines.Planner.v2.pool import PairView, PoolSim
    from baselines.Planner.v2.settings import make_env

    env = make_env(set_name, setting)
    sim = PoolSim(env)
    A = sim.phases[sim.a_index]
    phs = {}
    for x in [sim.a_index] + sim.changes:
        k = Kitchen(PairView(A, sim.phases[x], sim.H, sim.p, sim.max_steps))
        phs[x] = k.phase[1]
    # where each cook may be: its start room of A if A is split, else anywhere
    pa = phs[sim.a_index]
    starts = A.spawn
    regions = {}
    for x, ph in phs.items():
        per = []
        for i in range(2):
            if pa.n_rooms >= 2:
                ra = pa.room_of(*starts[i])
                cells = {c for ci, c in enumerate(pa.cells) if pa.room[ci] == ra}
                rooms = {ph.room[ph.cell_index[c]] for c in cells if ph.room[ph.cell_index[c]] >= 0}
            else:
                rooms = set(range(ph.n_rooms))
            per.append(rooms)
        regions[x] = per
    return env, sim, phs, regions


def episode_bound(set_name, setting, key_index, base=1000):
    import jax

    env, sim, phs, regions = _set_kitchens(set_name, setting)
    _, js = jax.jit(env.reset)(jax.random.PRNGKey(base + key_index))
    seq = [int(v) for v in np.asarray(js.phase_sequence)[: sim.max_steps // PERIOD]]
    return 20.0 * _bound_counts(set_name, setting, tuple(sorted({x: seq.count(x) for x in seq}.items())))


@lru_cache(maxsize=None)
def _bound_counts(set_name, setting, counts):
    _, _, phs, regions = _set_kitchens(set_name, setting)
    ks = [x for x, _ in counts]
    reg = [[regions[x][i] for x in ks] for i in range(2)]
    return solve([phs[x] for x in ks], [m for _, m in counts], reg)


def main(argv=None):
    from baselines.Planner.v2.settings import PALETTE_MAPS, PALETTE_SETTINGS

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--settings", nargs="+", default=list(PALETTE_SETTINGS))
    p.add_argument("--maps", nargs="+", default=PALETTE_MAPS)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--base", type=int, default=1000)
    p.add_argument("--no-save", action="store_true")
    args = p.parse_args(argv)
    out = Path("outputs/oracle")
    for s in args.settings:
        for m in args.maps:
            t0 = time.time()
            scores = [episode_bound(m, s, i, args.base) for i in range(args.episodes)]
            print(f"  {s:10s} {m:20s} bound mean {np.mean(scores):6.1f} min {min(scores):5.1f} "
                  f"max {max(scores):5.1f} ({time.time() - t0:.0f}s)", flush=True)
            if not args.no_save:
                with (out / "results.jsonl").open("a") as fh:
                    fh.write(json.dumps(dict(name="palette_bound_milp2", controller="bound", setting=s, map=m,
                                             episodes=len(scores), base=args.base, mean=float(np.mean(scores)),
                                             std=float(np.std(scores)), scores=scores, timed=True,
                                             time=time.strftime("%Y-%m-%d %H:%M:%S"))) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
