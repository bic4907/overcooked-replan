"""Other two-cook motion planners, behind the interface of ``motion.Motion``.

All plan in the pose graph (floor cell x facing; a move turns the cook and
steps if the cell ahead is free) under the env's collision rules: two cooks
may not end a step on the same cell, nor swap cells. A cook that should
interact this step (it is at its goal and the interaction is possible)
stays put for that step.

Cost of a joint plan, per step: 1 for every cook still on its way to its
goal; ``w_off`` for a cook that has no way to go (no goal, or waiting at its
goal for something to happen) and is off the cell it holds. So the cook that
is waiting steps aside only when that saves the other more than it costs.

* ``JointAStar`` -- A* over the joint state (pose, pose, reached flags) with
  the sum of single-cook distances as heuristic: optimal for that cost.
* ``CBS`` -- conflict-based search: each cook plans alone in space-time
  (A*), the first conflict between the two plans is resolved by forbidding
  it to one cook or the other, best-first on the summed cost. Optimal for the
  same cost as the joint A* (both cooks, horizon ``horizon``).
* ``WHCA`` -- windowed hierarchical cooperative A*: the cook farther from
  its goal plans first, the other plans in space-time against its reserved
  path within the window; if the second finds no path, the order is swapped.
"""

from __future__ import annotations

import heapq

from baselines.Planner.v2.kitchen import INF
from baselines.Planner.v2.motion import Motion
from baselines.Planner.v2.sim import A_INTERACT, A_STAY

W_OFF = 0.5


def _moves(ph, s):
    nx = ph.nxt_list[s]
    return (s, nx[0], nx[1], nx[2], nx[3])


class _Base(Motion):
    def _setup(self, ph, poses, goals, interact):
        acts = [A_STAY, A_STAY]
        fields, at_goal, active, hold = [], [], [], []
        for i in range(2):
            g = goals[i]
            f = None if g is None else self.field(ph, g)
            fields.append(f)
            at = g is not None and poses[i] in g
            at_goal.append(at)
            if at and interact[i]:
                acts[i] = A_INTERACT
            active.append(g is not None and not at and f[poses[i]] < INF)
            hold.append(poses[i] // 4)
        return acts, fields, active, hold

    def _action(self, ph, s, t):
        return self._first_action(ph, s, t)


class JointAStar(_Base):
    def __init__(self, kitchen, max_expand=20000, w_off=W_OFF, **kw):
        super().__init__(kitchen, **kw)
        self.max_expand = max_expand
        self.w_off = w_off

    def act(self, ph, poses, goals, interact, priority=None, next_goals=None, waits=None):
        acts, fields, active, hold = self._setup(ph, poses, goals, interact)
        if not any(active):
            # nobody is going anywhere: stand (or interact)
            return acts
        frozen = [acts[i] == A_INTERACT for i in range(2)]
        w_off = self.w_off

        def h(s0, s1, r0, r1):
            v = 0
            if active[0] and not r0:
                v += fields[0][s0]
            if active[1] and not r1:
                v += fields[1][s1]
            return v

        start = (poses[0], poses[1], False, False)
        g0 = {start: 0.0}
        parent = {start: None}
        heap = [(h(*start), 0.0, 0, start)]
        expanded = 0
        goal_state = None
        tie = 0
        while heap:
            f, g, depth, st = heapq.heappop(heap)
            if g > g0.get(st, INF):
                continue
            s0, s1, r0, r1 = st
            if (not active[0] or r0) and (not active[1] or r1):
                goal_state = st
                break
            expanded += 1
            if expanded > self.max_expand:
                break
            c0, c1 = s0 // 4, s1 // 4
            opts0 = (s0,) if (frozen[0] and depth == 0) else _moves(ph, s0)
            opts1 = (s1,) if (frozen[1] and depth == 0) else _moves(ph, s1)
            for n0 in opts0:
                for n1 in opts1:
                    d0, d1 = n0 // 4, n1 // 4
                    if d0 == d1:
                        continue
                    if d0 == c1 and d1 == c0 and d0 != c0:
                        continue
                    nr0 = r0 or (active[0] and n0 in goals[0])
                    nr1 = r1 or (active[1] and n1 in goals[1])
                    cost = 0.0
                    if active[0]:
                        cost += 0 if r0 else 1
                    elif d0 != hold[0]:
                        cost += w_off
                    if active[1]:
                        cost += 0 if r1 else 1
                    elif d1 != hold[1]:
                        cost += w_off
                    ns = (n0, n1, nr0, nr1)
                    ng = g + cost
                    if ng < g0.get(ns, INF):
                        g0[ns] = ng
                        parent[ns] = st
                        tie += 1
                        heapq.heappush(heap, (ng + h(*ns), ng, depth + 1, ns))
        if goal_state is None:
            return Motion.act(self, ph, poses, goals, interact)
        st = goal_state
        while parent[st] is not None and parent[st] != start:
            st = parent[st]
        if st == start:
            return acts
        for i in range(2):
            if acts[i] != A_INTERACT:
                acts[i] = self._action(ph, poses[i], st[i])
        return acts


class CBS(_Base):
    def __init__(self, kitchen, horizon=24, max_nodes=200, w_off=W_OFF, **kw):
        super().__init__(kitchen, **kw)
        self.cbs_horizon = horizon
        self.max_nodes = max_nodes
        self.w_off = w_off

    def _plan(self, ph, i, s0, field, goal, hold, vcons, econs, frozen):
        """Space-time A* for one cook; returns (cost, path of poses)."""
        H = self.cbs_horizon
        start = (s0, 0)
        best = {start: 0.0}
        parent = {start: None}
        heap = [((field[s0] if goal is not None else 0), 0.0, start)]
        while heap:
            f, g, (s, t) = heapq.heappop(heap)
            if g > best.get((s, t), INF):
                continue
            reached = goal is not None and s in goal
            last_c = max([tt for (_, tt) in vcons] + [tt + 1 for (_, _, tt) in econs] + [0])
            if ((goal is None or reached) and t >= last_c) or t >= H:
                path = []
                node = (s, t)
                while node is not None:
                    path.append(node[0])
                    node = parent[node]
                path.reverse()
                if goal is not None and not reached:
                    g += field[s]  # unfinished: what is left
                return g, path
            opts = (s,) if (frozen and t == 0) else _moves(ph, s)
            for n in opts:
                c, d = s // 4, n // 4
                if (d, t + 1) in vcons or (c, d, t) in econs:
                    continue
                if goal is not None and not (s in goal):
                    cost = 1.0
                elif goal is not None:
                    cost = 0.0 if d == c else self.w_off
                else:
                    cost = 0.0 if d == hold else self.w_off
                key = (n, t + 1)
                ng = g + cost
                if ng < best.get(key, INF):
                    best[key] = ng
                    parent[key] = (s, t)
                    hh = field[n] if (goal is not None and n not in goal) else 0
                    heapq.heappush(heap, (ng + hh, ng, key))
        return INF, [s0]

    def act(self, ph, poses, goals, interact, priority=None, next_goals=None, waits=None):
        acts, fields, active, hold = self._setup(ph, poses, goals, interact)
        if not any(active):
            return acts
        frozen = [acts[i] == A_INTERACT for i in range(2)]
        zero = [0] * ph.S
        F = [fields[i] if fields[i] is not None else zero for i in range(2)]
        G = [goals[i] if active[i] else None for i in range(2)]

        def plan(i, vc, ec):
            return self._plan(ph, i, poses[i], F[i], G[i], hold[i], vc, ec, frozen[i])

        root_c = [(set(), set()), (set(), set())]
        sols = [plan(0, *root_c[0]), plan(1, *root_c[1])]
        heap = [(sols[0][0] + sols[1][0], 0, root_c, sols)]
        tie = 1
        for _ in range(self.max_nodes):
            if not heap:
                break
            cost, _, cons, sols = heapq.heappop(heap)
            p0, p1 = sols[0][1], sols[1][1]
            T = max(len(p0), len(p1))
            conflict = None
            for t in range(1, T):
                a0 = p0[min(t, len(p0) - 1)] // 4
                a1 = p1[min(t, len(p1) - 1)] // 4
                b0 = p0[min(t - 1, len(p0) - 1)] // 4
                b1 = p1[min(t - 1, len(p1) - 1)] // 4
                if a0 == a1:
                    conflict = ("v", a0, t)
                    break
                if a0 == b1 and a1 == b0 and a0 != b0:
                    conflict = ("e", b0, a0, b1, a1, t - 1)
                    break
            if conflict is None:
                for i in range(2):
                    path = sols[i][1]
                    if acts[i] != A_INTERACT and len(path) > 1:
                        acts[i] = self._action(ph, poses[i], path[1])
                return acts
            for i in range(2):
                vc, ec = set(cons[i][0]), set(cons[i][1])
                if conflict[0] == "v":
                    vc.add((conflict[1], conflict[2]))
                else:
                    _, b0, a0, b1, a1, t = conflict
                    ec.add((b0, a0, t) if i == 0 else (b1, a1, t))
                new_cons = [cons[0], cons[1]]
                new_cons[i] = (vc, ec)
                new_sols = list(sols)
                new_sols[i] = plan(i, vc, ec)
                if new_sols[i][0] >= INF:
                    continue
                tie += 1
                heapq.heappush(heap, (new_sols[0][0] + new_sols[1][0], tie, new_cons, new_sols))
        return Motion.act(self, ph, poses, goals, interact)


class WHCA(_Base):
    def __init__(self, kitchen, window=8, **kw):
        super().__init__(kitchen, **kw)
        self.window = window

    def act(self, ph, poses, goals, interact, priority=None, next_goals=None, waits=None):
        acts, fields, active, hold = self._setup(ph, poses, goals, interact)
        if not any(active):
            return acts
        d = [fields[i][poses[i]] if active[i] else -1 for i in range(2)]
        first = 0 if d[0] >= d[1] else 1
        for order in ((first, 1 - first), (1 - first, first)):
            P, Q = order
            out = list(acts)
            if active[P]:
                trajP = self._greedy_path(ph, poses[P], fields[P], self.window)
                out[P] = self._first_action(ph, poses[P], trajP[1])
            else:
                trajP = [poses[P]] * (self.window + 1)
            hz, self.horizon = self.horizon, self.window
            if active[Q]:
                out[Q], cq = self._space_time(ph, poses[Q], fields[Q], trajP)
            elif any(t // 4 == poses[Q] // 4 for t in trajP[1:]) and acts[Q] != A_INTERACT:
                f = fields[Q] if fields[Q] is not None else self._away(ph, trajP)
                out[Q], cq = self._space_time(ph, poses[Q], f, trajP)
            else:
                cq = 0
            self.horizon = hz
            if cq < INF:
                return out
        return acts


PLANNERS = {"joint": JointAStar, "cbs": CBS, "whca": WHCA}
