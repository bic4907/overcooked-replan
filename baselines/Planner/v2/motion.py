"""Turn two goal poses into one joint action without the cooks colliding.

The cook nearer its goal moves first along a shortest path (around the other
cook if that costs little). The other plans in space-time against that path
-- no stepping onto the cell the first one will be on, no swapping -- so it
gives way in a corridor by stepping ahead of the first or into a side cell.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from baselines.Planner.v2.kitchen import INF
from baselines.Planner.v2.sim import A_INTERACT, A_STAY, DIR_ACTION


class Motion:
    def __init__(self, kitchen, horizon=16, detour=3, hysteresis=4):
        self.kitchen = kitchen
        self.horizon = horizon
        self.detour = detour
        self.hysteresis = hysteresis
        # option ``unblock`` (palette, 10-28): when nobody can get by because an idle cook
        # stands on the other's only way (a one-wide dead end), the idle one walks off the
        # way and the other steps aside to let it out (0: both stand, as before)
        self.unblock = 0
        self.turn_first = 0
        self._field_cache = {}

    def field(self, ph, goals):
        """Distance from every pose to the nearest goal pose (free kitchen)."""
        key = (id(ph), goals)
        f = self._field_cache.get(key)
        if f is None:
            f = ph.D[:, list(goals)].min(axis=1).tolist()
            self._field_cache[key] = f
        return f

    def field_blocked(self, ph, goals, blocked_cell):
        """Distance to the goals with one cell treated as a wall (reverse BFS)."""
        S = ph.S
        dist = [INF] * S
        q = deque()
        for g in goals:
            if g // 4 != blocked_cell:
                dist[g] = 0
                q.append(g)
        # reverse edges
        rev = self._reverse(ph)
        while q:
            v = q.popleft()
            dv = dist[v] + 1
            for u in rev[v]:
                if u // 4 == blocked_cell:
                    continue
                if dist[u] > dv:
                    dist[u] = dv
                    q.append(u)
        return dist

    def _reverse(self, ph):
        rev = getattr(ph, "_rev", None)
        if rev is None:
            rev = [[] for _ in range(ph.S)]
            for u in range(ph.S):
                if not ph.floor[u // 4]:
                    continue
                for v in set(ph.nxt_list[u]):
                    if v != u:
                        rev[v].append(u)
            ph._rev = rev
        return rev

    def _predicted(self, ph, s, field, length, next_field=None, dwell=1):
        """Where a cook will be: down ``field`` to its goal, ``dwell`` steps
        there, then down ``next_field`` (if any)."""
        traj = [s]
        waited = 0
        for _ in range(length):
            if field[s] == 0:
                if next_field is not None and waited >= dwell:
                    field = next_field
                    next_field = None
                    if field[s] == 0:
                        traj.append(s)
                        continue
                else:
                    waited += 1
                    traj.append(s)
                    continue
            best, bd = s, field[s]
            for d in range(4):
                v = ph.nxt_list[s][d]
                if field[v] < bd:
                    best, bd = v, field[v]
            s = best
            traj.append(s)
        return traj

    def _greedy_path(self, ph, s, field, length):
        traj = [s]
        for _ in range(length):
            if field[s] == 0:
                traj.append(s)
                continue
            best, bd = s, field[s]
            for d in range(4):
                v = ph.nxt_list[s][d]
                if field[v] < bd:
                    best, bd = v, field[v]
            s = best
            traj.append(s)
        return traj

    def _first_action(self, ph, s, t):
        if s == t:
            return A_STAY
        for d in range(4):
            if ph.nxt_list[s][d] == t:
                return DIR_ACTION[d]
        return A_STAY

    def act(self, ph, poses, goals, interact, priority=None, next_goals=None, waits=None):
        """poses: current pose of each cook; goals: frozenset of goal poses or None
        (stay); interact: whether each cook should interact if at a goal pose.

        Both orders of way are tried -- either cook first -- and the one with
        the smaller summed distance-to-goal over the horizon is taken; an
        order in which the second cook cannot keep clear of the first is out.
        The order used last step is kept unless the other is clearly better,
        so two cooks in a corridor do not take turns giving way forever."""
        acts = [A_STAY, A_STAY]
        fields = []
        for i in range(2):
            fields.append(None if goals[i] is None else self.field(ph, goals[i]))
        at_goal = [goals[i] is not None and poses[i] in goals[i] for i in range(2)]
        active = [goals[i] is not None and not at_goal[i] for i in range(2)]
        for i in range(2):
            if at_goal[i] and interact[i]:
                acts[i] = A_INTERACT
        if not any(active):
            return acts
        cells = [poses[0] // 4, poses[1] // 4]
        nfields = [None, None]
        if next_goals is not None:
            for i in range(2):
                if next_goals[i] is not None and goals[i] is not None:
                    nfields[i] = self.field(ph, next_goals[i])
        options = []
        for P in (0, 1):
            Q = 1 - P
            if not active[P]:
                # a cook waiting at its station keeps the right of way, if we know
                # where it goes next: the other plans around its stay and exit
                if nfields[P] is None or not active[Q] or goals[P] is None or waits is None or waits[P] is None:
                    continue
                dwell = max(1, waits[P])
                trajP = self._predicted(ph, poses[P], fields[P], self.horizon, nfields[P], dwell)
                o = list(acts)
                o[Q], costQ = self._space_time(ph, poses[Q], fields[Q], trajP)
                options.append((costQ, P, o))
                continue
            fP = fields[P]
            fb = self.field_blocked(ph, goals[P], cells[Q])
            if fb[poses[P]] <= fP[poses[P]] + self.detour:
                fP = fb
            if nfields[P] is not None:
                dwell = 1 if waits is None or waits[P] is None else max(1, waits[P])
                trajP = self._predicted(ph, poses[P], fP, self.horizon, nfields[P], dwell)
            else:
                trajP = self._greedy_path(ph, poses[P], fP, self.horizon)
            costP = 0
            for t in trajP[1:]:
                if fields[P][t] == 0:
                    break
                costP += fields[P][t]
            o = list(acts)
            o[P] = self._first_action(ph, poses[P], trajP[1])
            costQ = 0
            if active[Q]:
                o[Q], costQ = self._space_time(ph, poses[Q], fields[Q], trajP)
            elif acts[Q] == A_INTERACT:
                # it finishes this step and moves on: just do not walk into it
                if trajP[1] // 4 == cells[Q]:
                    o[P] = A_STAY
            elif any(t // 4 == cells[Q] for t in trajP[1:]):
                field = fields[Q] if fields[Q] is not None else self._away(ph, trajP)
                o[Q], costQ = self._space_time(ph, poses[Q], field, trajP)
            options.append((costP + costQ, P, o))
        if priority is not None and any(o[1] == priority for o in options):
            # this cook has the right of way, whatever it costs the other (used when the
            # other is a partner we do not control: we plan around its predicted walk)
            options = [o for o in options if o[1] == priority]
        if not options:
            return acts
        if self.turn_first:
            # option turn_first (11-06, found on a map test kitchen A: a cook holding a dish one turn from the window it stands at was
            # walked eight steps round by the partner coming for the pot): a cook that only has to turn where it
            # stands goes first, if the other can keep clear
            for i in (0, 1):
                if active[i] and fields[i][poses[i]] <= 1 and any(g // 4 == cells[i] for g in goals[i]):
                    first = [o for o in options if o[1] == i and o[0] < INF]
                    if first:
                        self.prev_first = i
                        return first[0][2]
        options.sort(key=lambda x: x[0])
        best = options[0]
        prev = getattr(self, "prev_first", None)
        for opt in options:
            if opt[1] == prev and opt[0] < INF and opt[0] <= best[0] + self.hysteresis:
                best = opt
                break
        self.prev_first = best[1]
        if best[0] >= INF:
            if self.unblock:
                alt = self._unblock(ph, poses, goals, fields, active, acts)
                if alt is not None:
                    return alt
            # nobody can get by: each waits for the other to move off
            out = list(acts)
            for i in range(2):
                if active[i]:
                    fb = self.field_blocked(ph, goals[i], cells[1 - i])
                    if fb[poses[i]] < INF:
                        traj = self._greedy_path(ph, poses[i], fb, 1)
                        out[i] = self._first_action(ph, poses[i], traj[1])
            return out
        return best[2]

    def _space_time(self, ph, s0, field, trajP):
        """First action of the path that keeps clear of ``trajP`` and spends
        the least summed distance-to-goal over the horizon, and that cost
        (INF if no such path exists)."""
        H = self.horizon
        layer = {s0: (0, None)}  # pose -> (cost, first pose)
        nxt = ph.nxt_list
        for t in range(H):
            pc_now = trajP[t] // 4
            pc_next = trajP[t + 1] // 4
            new_layer = {}
            for s, (cost, first) in layer.items():
                c = s // 4
                for v in (s, nxt[s][0], nxt[s][1], nxt[s][2], nxt[s][3]):
                    vc = v // 4
                    if vc == pc_next:
                        continue
                    if vc == pc_now and c == pc_next and vc != c:
                        continue  # swap
                    nc = cost + field[v]
                    f = v if first is None else first
                    old = new_layer.get(v)
                    if old is None or nc < old[0]:
                        new_layer[v] = (nc, f)
            if not new_layer:
                return A_STAY, INF
            layer = new_layer
        best = min(layer.items(), key=lambda kv: (kv[1][0], field[kv[0]]))
        first = best[1][1]
        if first is None:
            return A_STAY, best[1][0]
        return self._first_action(ph, s0, first), best[1][0]

    def _unblock(self, ph, poses, goals, fields, active, acts):
        """Option ``unblock``: an idle cook Q on active cook P's way walks to the nearest pose
        off P's shortest path (through P's cell if it must), and P keeps clear of that walk."""
        for P in (0, 1):
            Q = 1 - P
            if not active[P] or active[Q] or acts[Q] == A_INTERACT:
                continue
            trajP = self._greedy_path(ph, poses[P], fields[P], self.horizon)
            bad = {t // 4 for t in trajP}
            if poses[Q] // 4 not in bad:
                continue
            targets = frozenset(s for s in range(ph.S) if ph.floor[s // 4] and s // 4 not in bad)
            if not targets:
                continue
            fQ = self.field(ph, targets)
            if fQ[poses[Q]] >= INF:
                continue
            trajQ = self._greedy_path(ph, poses[Q], fQ, self.horizon)
            o = list(acts)
            o[Q] = self._first_action(ph, poses[Q], trajQ[1])
            o[P], cost = self._space_time(ph, poses[P], fields[P], trajQ)
            if cost < INF:
                return o
        return None

    def _away(self, ph, trajP):
        bad = {t // 4 for t in trajP}
        return [0 if (u // 4) not in bad else 1 for u in range(ph.S)]
