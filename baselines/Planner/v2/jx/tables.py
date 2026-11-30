"""Static tables of a map (both phases) as numpy arrays, built from ``kitchen.Kitchen``.

Stations get one index for the whole map (row-major over the union of both
phases' stations); per-phase lists (pots, counters, ...) keep the Python
reference's row-major order, so candidates are generated in the same order.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from baselines.Planner.v2.kitchen import INF, Kitchen
from baselines.Planner.v2.sim import GOAL, ING_BASE, PLATE_PILE, POT, WALL


def _pad(lst, n, fill=-1):
    out = np.full(n, fill, dtype=np.int32)
    out[: len(lst)] = lst
    return out


@dataclass
class Tables:
    S: int
    NC: int
    floor: np.ndarray  # [2, ncell]
    nxt: np.ndarray  # [2, S, 4]
    D: np.ndarray  # [2, S, S]
    cell_of: np.ndarray  # [H, W] -> cell index or -1
    station_of: np.ndarray  # [H, W] -> station index or -1
    station_xy: np.ndarray  # [NC, 2]
    obj: np.ndarray  # [2, NC] static object in that phase
    spots: np.ndarray  # [2, NC, 4] working poses (-1 pad)
    cost_to: np.ndarray  # [2, NC, S]
    best_spot: np.ndarray  # [2, NC, S]
    pots: np.ndarray  # [2, NP]
    goals: np.ndarray  # [2, NG]
    plates: np.ndarray  # [2, NPL]
    piles: np.ndarray  # [2, 3, NPI]
    kind_order: np.ndarray  # [2, 3] ingredient kinds in the reference's dict order (-1 pad)
    counters: np.ndarray  # [2, NK]
    counter_cells: np.ndarray  # [2, NCC] where items may be put for the other cook / staged
    cc_handoff: np.ndarray  # [2, NCC] bool: that cell counts as a hand-over (potential bonus)
    cc_staging: np.ndarray  # [2, NCC] bool
    cc_park: np.ndarray  # [2, NCC] bool: parking cells (appended after the others)
    is_handoff: np.ndarray  # [NC] bool: a hand-over counter in either phase (churn exempt)
    room: np.ndarray  # [2, ncell]
    n_rooms: np.ndarray  # [2]
    has_zone: bool
    split_phase: int
    zone: np.ndarray  # [ncell]
    to_zone: np.ndarray  # [2, 2, S]
    stock_cells: np.ndarray  # [2, NST]
    recipes: np.ndarray  # [2] (-1: no phase recipe)
    close_zone: np.ndarray  # [S] zone a cook is in right after the floor splits (-1 none)
    door: np.ndarray  # [NC] bool: a door counter (option door_relay)
    uz_plate: np.ndarray  # [2] bool: zone z works the pots (where plates go)
    uz_dish: np.ndarray  # [2] bool: zone z works the windows (where dishes go)


def build(sim, staging=1, stock_cells=6, park_cells=4, door_relay=0):
    k = Kitchen(sim)
    if door_relay and k.zone is not None:
        k.add_door_handoffs()
    cells = k.cells
    ncell = len(cells)
    S = 4 * ncell
    H, W = k.phase[0].H, k.phase[0].W
    stations = sorted({c for ph in k.phase for c in ph.spots}, key=lambda c: (c[1], c[0]))
    sidx = {c: i for i, c in enumerate(stations)}
    NC = len(stations)
    cell_of = np.full((H, W), -1, dtype=np.int32)
    for i, (x, y) in enumerate(cells):
        cell_of[y, x] = i
    station_of = np.full((H, W), -1, dtype=np.int32)
    for c, i in sidx.items():
        station_of[c[1], c[0]] = i
    floor = np.array([[ph.floor[i] for i in range(ncell)] for ph in k.phase])
    nxt = np.stack([ph.nxt for ph in k.phase]).astype(np.int32)
    D = np.stack([ph.D for ph in k.phase]).astype(np.int32)
    obj = np.zeros((2, NC), dtype=np.int32)
    spots = np.full((2, NC, 4), -1, dtype=np.int32)
    cost_to = np.full((2, NC, S), INF, dtype=np.int32)
    best_spot = np.zeros((2, NC, S), dtype=np.int32)
    for p, ph in enumerate(k.phase):
        for c, i in sidx.items():
            obj[p, i] = ph.static[c[1], c[0]]
            if c in ph.spots:
                sp = ph.spots[c]
                spots[p, i, : len(sp)] = sp
                cost_to[p, i] = np.minimum(np.asarray(ph.cost_to[c]), INF)
                best_spot[p, i] = ph.best_spot[c]
    NP = max(1, max(len(ph.pots) for ph in k.phase))
    NG = max(1, max(len(ph.goals) for ph in k.phase))
    NPL = max(1, max(len(ph.plate_piles) for ph in k.phase))
    NPI = max(1, max((len(v) for ph in k.phase for v in ph.piles.values()), default=1))
    NK = max(1, max(len(ph.counters) for ph in k.phase))
    pots = np.stack([_pad([sidx[c] for c in ph.pots], NP) for ph in k.phase])
    goals = np.stack([_pad([sidx[c] for c in ph.goals], NG) for ph in k.phase])
    plates = np.stack([_pad([sidx[c] for c in ph.plate_piles], NPL) for ph in k.phase])
    piles = np.full((2, 3, NPI), -1, dtype=np.int32)
    kind_order = np.full((2, 3), -1, dtype=np.int32)
    for p, ph in enumerate(k.phase):
        for j, (kind, cs) in enumerate(ph.piles.items()):
            piles[p, kind, : len(cs)] = [sidx[c] for c in cs]
            kind_order[p, j] = kind
    counters = np.stack([_pad([sidx[c] for c in ph.counters], NK) for ph in k.phase])
    # the reference's counter_cells (set_context): hand-overs of this phase, then staging, then stock
    cc_lists, cc_h, cc_s, cc_p = [], [], [], []
    for p, ph in enumerate(k.phase):
        cc = [c for c in k.handoff if c in ph.spots and ph.static[c[1], c[0]] == WALL]
        if staging:
            cc += [c for c in ph.staging if c not in cc]
        cc += [c for c in k.stock_cells[p][:stock_cells] if c not in cc]
        n_base = len(cc)
        cc += [c for c in k.park_cells[p][:park_cells] if c not in cc]
        cc_lists.append([sidx[c] for c in cc])
        cc_h.append([c in k.handoff and j < n_base for j, c in enumerate(cc)])
        cc_s.append([c not in k.handoff and j < n_base for j, c in enumerate(cc)])
        cc_p.append([j >= n_base for j in range(len(cc))])
    NCC = max(1, max(len(l) for l in cc_lists))
    counter_cells = np.stack([_pad(l, NCC) for l in cc_lists])
    cc_handoff = np.stack([_pad(np.array(l, dtype=np.int32), NCC, 0) for l in cc_h]).astype(bool)
    cc_staging = np.stack([_pad(np.array(l, dtype=np.int32), NCC, 0) for l in cc_s]).astype(bool)
    cc_park = np.stack([_pad(np.array(l, dtype=np.int32), NCC, 0) for l in cc_p]).astype(bool)
    is_handoff = np.array([c in k.handoff for c in stations])
    room = np.array([ph.room for ph in k.phase], dtype=np.int32)
    n_rooms = np.array([ph.n_rooms for ph in k.phase], dtype=np.int32)
    has_zone = k.zone is not None
    zone = np.array(k.zone if has_zone else [-1] * ncell, dtype=np.int32)
    to_zone = np.full((2, 2, S), INF, dtype=np.int32)
    if has_zone:
        for p in range(2):
            for z in range(min(2, len(k.to_zone[p]))):
                to_zone[p, z] = k.to_zone[p][z]
    NST = max(1, max(len(s) for s in k.stock_cells))
    stock = np.stack([_pad([sidx[c] for c in k.stock_cells[p]], NST) for p in range(2)])
    recipes = np.array([-1 if r is None else r for r in k.recipes], dtype=np.int32)
    close_zone = np.array(k.close_zone if k.close_zone is not None else [-1] * S, dtype=np.int32)
    door = np.array([c in k.door_set for c in stations])
    uz = k.use_zones or {"plate": set(), "dish": set()}
    uz_plate = np.array([z in uz["plate"] for z in range(2)])
    uz_dish = np.array([z in uz["dish"] for z in range(2)])
    return Tables(S, NC, floor, nxt, D, cell_of, station_of, np.array(stations, dtype=np.int32), obj, spots,
                  cost_to, best_spot, pots, goals, plates, piles, kind_order, counters, counter_cells, cc_handoff,
                  cc_staging, cc_park, is_handoff, room, n_rooms, has_zone, -1 if k.split_phase is None else k.split_phase,
                  zone, to_zone, stock, recipes, close_zone, door, uz_plate, uz_dish), k
