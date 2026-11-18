"""What can be read off a kitchen's static layout: floor, rooms, where each
station is worked from, and how many actions any pose is from any other.

A pose is a floor cell and a facing. A move action turns the cook to its
direction and steps if the cell ahead is floor; otherwise it only turns. A
station is worked from a floor cell next to it, facing it. Both phases of a
map share one pose numbering (the union of their floors), so a pose keeps its
index across a change.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from baselines.Planner.v2.sim import (
    BLOCKER,
    DIR_VEC,
    EMPTY,
    GOAL,
    ING_BASE,
    PLATE_PILE,
    POT,
    WALL,
)

INF = 10_000


class PhaseKitchen:
    def __init__(self, static: np.ndarray, cells: list, cell_index: dict):
        self.static = static
        H, W = static.shape
        self.H, self.W = H, W
        self.cells = cells
        self.cell_index = cell_index
        n = len(cells)
        self.S = 4 * n
        self.floor = [static[y, x] == EMPTY for (x, y) in cells]
        # transitions: nxt[s][d] for a move in direction d
        nxt = np.zeros((self.S, 4), dtype=np.int64)
        for ci, (x, y) in enumerate(cells):
            for d0 in range(4):
                s = 4 * ci + d0
                for d, (dx, dy) in enumerate(DIR_VEC):
                    tx, ty = x + dx, y + dy
                    tj = cell_index.get((tx, ty))
                    if tj is not None and self.floor[tj]:
                        nxt[s, d] = 4 * tj + d
                    else:
                        nxt[s, d] = 4 * ci + d
        self.nxt = nxt
        self.nxt_list = nxt.tolist()
        # all-pairs action distances (only from floor poses)
        D = np.full((self.S, self.S), INF, dtype=np.int32)
        for s in range(self.S):
            if not self.floor[s // 4]:
                continue
            dist = D[s]
            dist[s] = 0
            q = deque([s])
            while q:
                u = q.popleft()
                du = dist[u] + 1
                for v in nxt[u]:
                    if dist[v] > du:
                        dist[v] = du
                        q.append(v)
        self.D = D
        self.Dl = D.tolist()
        # rooms: connected floor components
        room = [-1] * n
        r = 0
        for ci in range(n):
            if not self.floor[ci] or room[ci] >= 0:
                continue
            room[ci] = r
            q = deque([ci])
            while q:
                u = q.popleft()
                x, y = cells[u]
                for dx, dy in DIR_VEC:
                    v = cell_index.get((x + dx, y + dy))
                    if v is not None and self.floor[v] and room[v] < 0:
                        room[v] = r
                        q.append(v)
            r += 1
        self.room = room
        self.n_rooms = r
        # stations and the poses they are worked from
        self.spots = {}
        for y in range(H):
            for x in range(W):
                obj = static[y, x]
                if obj == EMPTY or obj == BLOCKER:
                    continue
                if obj not in (WALL, POT, GOAL, PLATE_PILE) and obj < ING_BASE:
                    continue
                poses = []
                for d, (dx, dy) in enumerate(DIR_VEC):
                    # stand at (x - dx, y - dy) facing d
                    j = cell_index.get((x - dx, y - dy))
                    if j is not None and self.floor[j]:
                        poses.append(4 * j + d)
                if poses:
                    self.spots[(x, y)] = poses
        # cost to reach a working pose of each station, and which pose
        self.cost_to = {}
        self.best_spot = {}
        for c, poses in self.spots.items():
            sub = D[:, poses]
            self.cost_to[c] = sub.min(axis=1).tolist()
            self.best_spot[c] = [poses[k] for k in sub.argmin(axis=1)]
        self.pots = [c for c in self.spots if static[c[1], c[0]] == POT]
        self.goals = [c for c in self.spots if static[c[1], c[0]] == GOAL]
        self.plate_piles = [c for c in self.spots if static[c[1], c[0]] == PLATE_PILE]
        self.piles = {}
        for c in self.spots:
            obj = static[c[1], c[0]]
            if obj >= ING_BASE:
                self.piles.setdefault(int(obj - ING_BASE), []).append(c)
        self.counters = [c for c in self.spots if static[c[1], c[0]] == WALL]
        # counters next to where a pot is worked from: where the next batch waits
        pot_cells = {s // 4 for c in self.pots for s in self.spots[c]}
        self.staging = []
        for c in self.counters:
            if any(s // 4 in pot_cells for s in self.spots[c]):
                self.staging.append(c)
        # counters within r moves of a pot's working pose, nearest first
        pot_poses = [s for c in self.pots for s in self.spots[c]]
        self.staging_by_radius = {}
        for r in (1, 2, 3):
            near = []
            for c in self.counters:
                d = min((D[a, b] for a in pot_poses for b in self.spots[c]), default=INF)
                if d <= r:
                    near.append((d, c))
            near.sort()
            self.staging_by_radius[r] = [c for _, c in near]
        # rooms each station can be worked from
        self.station_rooms = {c: {room[s // 4] for s in poses} for c, poses in self.spots.items()}

    def pose(self, x, y, d):
        return 4 * self.cell_index[(x, y)] + d

    def pose_xy(self, s):
        return self.cells[s // 4]

    def room_of(self, x, y):
        ci = self.cell_index.get((x, y))
        return -1 if ci is None else self.room[ci]


class Kitchen:
    """Both phases of a map (A at even layout indices, B at odd)."""

    def __init__(self, sim):
        statics = [sim.phases[0].static, sim.phases[1].static]
        H, W = statics[0].shape
        cells = [(x, y) for y in range(H) for x in range(W) if any(st[y, x] == EMPTY for st in statics)]
        cell_index = {c: i for i, c in enumerate(cells)}
        self.cells = cells
        self.cell_index = cell_index
        self.phase = [PhaseKitchen(st, cells, cell_index) for st in statics]
        self.recipes = [sim.phases[0].recipe, sim.phases[1].recipe]
        # counters where something can be handed between two rooms (of either phase)
        self.handoff = []
        for k, ph in enumerate(self.phase):
            for c in ph.counters:
                if len(ph.station_rooms[c]) >= 2 and c not in self.handoff:
                    self.handoff.append(c)
        self.handoff_by_phase = [
            [c for c in self.handoff if c in ph.spots and len(ph.station_rooms[c]) >= 2] for ph in self.phase
        ]
        # Zones: the rooms of a phase that divides a floor the other phase joins.
        # A cook should be in the right one when the kitchen splits.
        n0, n1 = self.phase[0].n_rooms, self.phase[1].n_rooms
        self.split_phase = None
        self.zone = None
        if n0 != n1:
            k = 0 if n0 > n1 else 1
            self.split_phase = k
            self.zone = list(self.phase[k].room)  # per cell index, -1 off its floor
        if getattr(sim, "zone_next", False) and n0 >= 2 and n1 >= 2 \
                and list(self.phase[0].room) != list(self.phase[1].room):
            # option zones_split (palette, first-only schedule, 10-29): a pair (X, Y) of two
            # kitchens that both divide the floor (built in X from the change mask): the zones
            # are Y's rooms, where each cook has to be when the kitchen changes
            self.split_phase = 1
            self.zone = list(self.phase[1].room)
        # distance from every pose (in each phase) to the nearest pose of each zone
        self.to_zone = None
        if self.zone is not None:
            nz = self.phase[self.split_phase].n_rooms
            self.to_zone = []
            for ph in self.phase:
                rows = []
                for z in range(nz):
                    targets = [s for s in range(ph.S) if self.zone[s // 4] == z and ph.floor[s // 4]]
                    rows.append(ph.D[:, targets].min(axis=1).tolist() if targets else [INF] * ph.S)
                self.to_zone.append(rows)
        # Where a cook ends up when the floor splits: per pose (cell x facing), the zone it is in
        # right after the change -- its cell's zone, or, on a cell that stops being floor (a
        # doorway), the zone of the cell the env moves it to (``sim._relocate``: the cell behind
        # it first, then clockwise; the partner's cell is not taken into account). -1: none.
        # Door counters: counters of the joined phase worked only from such vanishing cells --
        # in a kitchen whose bays share no counter while joined, the one place to leave something
        # for the other bay without walking into it. Both are read only by the trap-risk options.
        self.close_zone = None
        self.use_zones = None
        self.door_cells = [[], []]
        self.door_set = set()  # filled by add_door_handoffs
        if self.zone is not None:
            sp = self.phase[self.split_phase]
            opposite, clockwise = (1, 0, 3, 2), (2, 3, 1, 0)
            cz = []
            for ci, (x, y) in enumerate(cells):
                for d0 in range(4):
                    if sp.floor[ci]:
                        cz.append(self.zone[ci])
                        continue
                    order = [opposite[d0]]
                    for _ in range(3):
                        order.append(clockwise[order[-1]])
                    z = -1
                    for d in order:
                        dx, dy = DIR_VEC[d]
                        j = cell_index.get((x + dx, y + dy))
                        if j is not None and sp.floor[j]:
                            z = self.zone[j]
                            break
                    cz.append(z)
            self.close_zone = cz
            # the parts where a plate goes next (the pots are worked there) and a dish (windows)
            sp_ = self.phase[self.split_phase]
            self.use_zones = {
                "plate": {self.zone[s // 4] for c in sp_.pots for s in sp_.spots[c]},
                "dish": {self.zone[s // 4] for c in sp_.goals for s in sp_.spots[c]},
            }
            k_open = 1 - self.split_phase
            ph = self.phase[k_open]
            for c in ph.counters:
                if all(self.zone[s // 4] < 0 for s in ph.spots[c]):
                    self.door_cells[k_open].append(c)
        # Plate stock: counters that stay counters into a phase with no plate pile,
        # nearest the pots of that phase first.
        self.stock_cells = []
        for k in range(2):
            ph, nxt = self.phase[k], self.phase[1 - k]
            cells = []
            if ph.plate_piles and not nxt.plate_piles:
                pot_poses = [s for c in nxt.pots for s in nxt.spots[c]]
                for c in ph.counters:
                    if c not in nxt.spots or nxt.static[c[1], c[0]] != WALL:
                        continue
                    d = min(min(nxt.D[a, b] for b in nxt.spots[c]) for a in pot_poses) if pot_poses else INF
                    if d < INF:
                        cells.append((d, c))
                cells.sort()
            self.stock_cells.append([c for _, c in cells])
        # Parking: counters that keep their item into the next phase and from which the
        # next phase delivers much sooner than this one -- where dishes can wait for it.
        self.park_cells = []
        self.park_gain = 6
        for k in range(2):
            ph, nxt = self.phase[k], self.phase[1 - k]
            cells = []
            if ph.goals and nxt.goals:
                for c in ph.counters:
                    if c not in nxt.spots or nxt.static[c[1], c[0]] != WALL:
                        continue
                    d_now = min(min(ph.cost_to[g][s] for g in ph.goals) for s in ph.spots[c])
                    d_next = min(min(nxt.cost_to[g][s] for g in nxt.goals) for s in nxt.spots[c])
                    if d_next < INF and d_now - d_next >= self.park_gain:
                        cells.append((d_next, c))
                cells.sort()
            self.park_cells.append([c for _, c in cells])

        # Palette options (10-28; read only by the options ``ing_stock`` and ``bank``):
        # ingredient stock -- counters that stay counters into a phase without a pile of some
        # ingredient this phase has, nearest that phase's pots first (``ing_stock_kinds``: those
        # kinds); bank cells -- when this phase has no window and the next one has, counters that
        # keep their item into it, nearest its windows first (where dishes wait for it).
        self.ing_stock_cells, self.ing_stock_kinds, self.bank_cells = [], [], []
        for k in range(2):
            ph, nxt = self.phase[k], self.phase[1 - k]
            kinds = sorted(kd for kd in ph.piles if kd not in nxt.piles)
            cells = []
            if kinds:
                pot_poses = [s for c in nxt.pots for s in nxt.spots[c]]
                for c in ph.counters:
                    if c not in nxt.spots or nxt.static[c[1], c[0]] != WALL:
                        continue
                    d = min(min(nxt.D[a, b] for b in nxt.spots[c]) for a in pot_poses) if pot_poses else INF
                    if d < INF:
                        cells.append((d, c))
                cells.sort()
            self.ing_stock_kinds.append(kinds)
            self.ing_stock_cells.append([c for _, c in cells])
            cells = []
            if not ph.goals and nxt.goals:
                for c in ph.counters:
                    if c not in nxt.spots or nxt.static[c[1], c[0]] != WALL:
                        continue
                    d = min(min(nxt.cost_to[g][s] for g in nxt.goals) for s in nxt.spots[c])
                    if d < INF:
                        cells.append((d, c))
                cells.sort()
            self.bank_cells.append([c for _, c in cells])

    def add_door_handoffs(self):
        """Count the door counters as hand-over counters (option ``door_relay``)."""
        for cells in self.door_cells:
            for c in cells:
                if c not in self.handoff:
                    self.handoff.append(c)
                self.door_set.add(c)

    def zone_of(self, x, y):
        if self.zone is None:
            return -1
        ci = self.cell_index.get((x, y))
        return -1 if ci is None else self.zone[ci]

    def of(self, layout_index):
        return self.phase[layout_index % 2]
