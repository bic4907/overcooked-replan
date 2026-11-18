"""Chain-level joint plan search ("chains" controller).

A plan gives each cook a sequence of *chains*; a chain takes an item from a
source to a destination and leaves the hands empty:

    ("ing", k, src, dst)        ingredient k: src = pile or counter, dst = pot or counter
    ("soup", src, pot, dst)     plate from src (plate pile or counter), the soup of pot,
                                the dish to dst (goal or counter)
    ("plate", src, dst)         a plate onto a counter
    ("dish", src, dst)          a dish from a counter to dst (goal or counter)

``src`` None means the item is already in the cook's hands.

A pair of plans is scored by an event simulation of the abstract model:
each cook walks to its next station (pose distances, other cook ignored) and
interacts as soon as the interaction is possible -- a soup once cooked, a pot
once it accepts the ingredient, a counter once it holds (or is free for) the
item -- so hand-overs and waits are timed against the other cook's plan. The
score is the discounted deliveries within the horizon plus a small value for
what is left in progress. Every step the controller keeps its best plan,
re-seeds a candidate from the beam planner's plan, and tries a few hundred
chain-level edits (replace, insert, delete, swap, move to the other cook,
change one station).
"""

from __future__ import annotations

import random

from baselines.Planner.v2.controllers import Oracle
from baselines.Planner.v2.planner import Task
from baselines.Planner.v2.sim import COOK_TIME, COOKED, PLATE, count, counts, ingredient, is_ingredient

INF = 10**9


def chain_steps(ch):
    """The interactions of a chain: list of (kind, cell)."""
    t = ch[0]
    if t == "ing":
        out = [] if ch[2] is None else [("pick", ch[2])]
        out.append(("put", ch[3]))
        return out
    if t == "soup":
        out = [] if ch[1] is None else [("pick", ch[1])]
        if ch[2] is not None:
            out.append(("soup", ch[2]))
        out.append(("put", ch[3]))
        return out
    if t == "plate":
        return ([] if ch[1] is None else [("pick", ch[1])]) + [("put", ch[2])]
    if t == "dish":
        return ([] if ch[1] is None else [("pick", ch[1])]) + [("put", ch[2])]
    return []


class World:
    """Static facts the evaluator needs for one phase."""

    def __init__(self, ph, recipe, goals, counters):
        self.ph = ph
        self.recipe = recipe
        self.want = counts(recipe)
        self.size = count(recipe)
        self.dish = recipe | PLATE | COOKED
        self.goals = set(goals)
        self.pots = set(ph.pots)
        self.counters = list(counters)
        self.plate_piles = set(ph.plate_piles)
        self.piles = {c: k for k, cells in ph.piles.items() for c in cells}


def evaluate(world, plans, cooks, pots, counters, now, horizon, gamma, legacy=-1, terminal=True, trace=None,
             skip=False):
    """Score two plans from a state.

    cooks: [(pose, held), ...]; pots: {cell: [contents, ready or None]};
    counters: {cell: item}. Returns (score, deliveries, first step times)."""
    ph = world.ph
    cost_to = ph.cost_to
    best_spot = ph.best_spot
    pots = {c: list(v) for c, v in pots.items()}
    counters = dict(counters)
    avail = {}  # counter cell -> step from which its present state holds
    steps = []
    chain_end = []  # for each step, the index just past its chain
    for i in range(2):
        st, ce = [], []
        for ch in plans[i]:
            cs = chain_steps(ch)
            st.extend(cs)
            ce.extend([len(st)] * len(cs))
        steps.append(st)
        chain_end.append(ce)
    ptr = [0, 0]
    pose = [cooks[0][0], cooks[1][0]]
    held = [cooks[0][1], cooks[1][1]]
    free = [now, now]
    end = now + horizon
    score = 0.0
    n_del = 0
    want = world.want
    size = world.size
    recipe = world.recipe
    for _ in range(200):
        best_i, best_t, best_spot_i = -1, INF, None
        for i in range(2):
            if ptr[i] >= len(steps[i]):
                continue
            kind, cell = steps[i][ptr[i]]
            d = cost_to[cell][pose[i]] if cell in cost_to else INF
            if d >= 1000:
                continue
            t_arr = free[i] + d
            h = held[i]
            # when can it interact?
            if kind == "pick":
                if h != 0:
                    continue
                t = t_arr
                if cell in counters or (cell not in world.piles and cell not in world.plate_piles):
                    if not counters.get(cell):
                        continue
                    t = max(t, avail.get(cell, now))
            elif kind == "soup":
                if h != PLATE:
                    continue
                p = pots.get(cell)
                if p is None or p[1] is None:
                    continue  # nothing cooking there (yet)
                t = max(t_arr, p[1])
            elif kind == "put":
                if h == 0:
                    continue
                if cell in pots:
                    p = pots[cell]
                    if p[1] is not None or not is_ingredient(h):
                        continue
                    have = counts(p[0])
                    add = counts(h)
                    if count(p[0]) >= size or any(have[k] + add[k] > want[k] for k in range(3)):
                        continue
                    t = max(t_arr, p[2])
                elif cell in world.goals:
                    if not h & COOKED:
                        continue
                    t = t_arr
                else:
                    if counters.get(cell):
                        continue
                    t = max(t_arr, avail.get(cell, now))
            else:
                continue
            if t < best_t:
                best_i, best_t, best_spot_i = i, t, best_spot[cell][pose[i]]
        if best_i < 0:
            # nobody can do anything: drop what the first stuck cook holds and skip its chain
            stuck = [j for j in range(2) if ptr[j] < len(steps[j])]
            if not stuck or not skip:
                break
            j = stuck[0]
            ptr[j] = chain_end[j][ptr[j]]
            held[j] = 0
            free[j] += 1
            continue
        if best_t >= end:
            break
        i = best_i
        kind, cell = steps[i][ptr[i]]
        h = held[i]
        if trace is not None:
            trace.append((best_t, i, kind, cell, h))
        if kind == "pick":
            if cell in world.piles:
                held[i] = ingredient(world.piles[cell])
            elif cell in world.plate_piles:
                held[i] = PLATE
            else:
                held[i] = counters.pop(cell)
                avail[cell] = best_t + 1
        elif kind == "soup":
            p = pots[cell]
            held[i] = p[0] | COOKED | PLATE
            p[0], p[1], p[2] = 0, None, best_t + 1
        else:
            if cell in pots:
                p = pots[cell]
                p[0] += h
                if p[0] == recipe:
                    p[1] = best_t + COOK_TIME
            elif cell in world.goals:
                if h == world.dish or h == legacy:
                    score += 20.0 * gamma ** (best_t - now)
                    n_del += 1
            else:
                counters[cell] = h
                avail[cell] = best_t + 1
            held[i] = 0
        pose[i] = best_spot_i
        free[i] = best_t + 1
        ptr[i] += 1
    if terminal:
        g_end = gamma ** horizon
        for p in pots.values():
            if p[1] is not None:
                score += 12.0 * gamma ** max(0, p[1] + 8 - now)
            elif p[0]:
                have = counts(p[0])
                if all(have[k] <= want[k] for k in range(3)):
                    score += 2.5 * sum(have) * g_end
        for h in held + list(counters.values()):
            if h == world.dish:
                score += 17.0 * g_end
            elif h and is_ingredient(h):
                score += 0.5 * g_end
    return score, n_del


class _Restricted:
    """A phase kitchen seen through the stations one cook may use."""

    def __init__(self, ph, ok):
        self.pots = [c for c in ph.pots if c in ok]
        self.goals = [c for c in ph.goals if c in ok]
        self.plate_piles = [c for c in ph.plate_piles if c in ok]
        self.piles = {k: [c for c in v if c in ok] for k, v in ph.piles.items()}


class ChainOracle(Oracle):
    def __init__(self, sim, iters=200, c_horizon=100, c_gamma=0.99, reseed=1, seed=0, **kw):
        super().__init__(sim, **kw)
        self.iters = iters
        self.c_horizon = c_horizon
        self.c_gamma = c_gamma
        self.reseed = reseed
        self.rng = random.Random(seed)

    def reset(self, obs):
        super().reset(obs)
        self.plan = None
        self.prev_held = list(obs.inv)

    # -- vocabulary -----------------------------------------------------------

    def stations(self, ph, stock):
        k = self.kitchen
        counters = list(dict.fromkeys(
            [c for c in k.handoff if c in ph.spots and ph.static[c[1], c[0]] == 1]
            + ph.staging_by_radius[2][:6] + list(stock)))
        return counters

    def random_chain(self, ph, counters, held=None, held_item=0, who=None):
        rng = self.rng
        if who is not None and self.ok_cells is not None:
            ok = self.ok_cells[who]
            ph = _Restricted(ph, ok)
            counters = [c for c in counters if c in ok]
        kinds = [k for k in range(3) if self.world.want[k] > 0]
        if held_item:
            if is_ingredient(held_item):
                k = [k for k in range(3) if counts(held_item)[k]][0]
                dst = list(ph.pots) + counters
                return ("ing", k, None, rng.choice(dst)) if dst else None
            if held_item == PLATE:
                if rng.random() < 0.8 and ph.pots and (ph.goals or counters):
                    return ("soup", None, rng.choice(ph.pots), rng.choice(ph.goals or counters))
                if not counters:
                    return None
                return ("plate", None, rng.choice(counters))
            dst = ph.goals + counters
            return ("dish", None, rng.choice(dst)) if dst else None
        r = rng.random()
        if r < 0.5 and kinds:
            k = rng.choice(kinds)
            srcs = ph.piles.get(k, []) + counters
            dst = list(ph.pots) + counters
            if not srcs or not dst:
                return None
            return ("ing", k, rng.choice(srcs), rng.choice(dst))
        if r < 0.85:
            srcs = list(ph.plate_piles) + counters
            if not srcs or not ph.pots or not (ph.goals + counters):
                return None
            return ("soup", rng.choice(srcs), rng.choice(ph.pots), rng.choice(ph.goals + counters))
        if r < 0.93:
            srcs = list(ph.plate_piles) + counters
            if not srcs or not counters:
                return None
            return ("plate", rng.choice(srcs), rng.choice(counters))
        if not counters:
            return None
        return ("dish", rng.choice(counters), rng.choice(ph.goals + counters))

    def mutate(self, plans, ph, counters, held):
        rng = self.rng
        new = [list(plans[0]), list(plans[1])]
        i = rng.randrange(2)
        p = new[i]
        lo = 1 if (held[i] and p and p[0][1 if p[0][0] != "ing" else 2] is None) else 0
        op = rng.random()
        if op < 0.25 and len(p) > lo:
            j = rng.randrange(lo, len(p))
            c = self.random_chain(ph, counters, who=i)
            if c is not None:
                p[j] = c
        elif op < 0.45 and len(p) < 10:
            c = self.random_chain(ph, counters, who=i)
            if c is not None:
                p.insert(rng.randrange(lo, len(p) + 1), c)
        elif op < 0.6 and len(p) > lo:
            del p[rng.randrange(lo, len(p))]
        elif op < 0.72 and len(p) > lo + 1:
            a, b = rng.randrange(lo, len(p)), rng.randrange(lo, len(p))
            p[a], p[b] = p[b], p[a]
        elif op < 0.84 and len(p) > lo:
            j = rng.randrange(lo, len(p))
            c = p.pop(j)
            q = new[1 - i]
            lo2 = 1 if (held[1 - i] and q and q[0][1 if q[0][0] != "ing" else 2] is None) else 0
            q.insert(rng.randrange(lo2, len(q) + 1), c)
        elif len(p) > 0:
            # change one station of one chain
            j = rng.randrange(len(p))
            c = list(p[j])
            pos = rng.randrange(1, len(c))
            if c[pos] is None or (c[0] == "ing" and pos == 1):
                return new
            alt = self.random_chain(ph, counters, who=i)
            if alt is not None and alt[0] == c[0] and len(alt) == len(c):
                c[pos] = alt[pos]
                p[j] = tuple(c)
        return new

    # -- from the beam's plan -------------------------------------------------

    def chains_from_tasks(self, tasks, held):
        """Turn a cook's task sequence into chains (best effort)."""
        out = []
        cur = None  # partially built chain
        h = held
        if h:
            if is_ingredient(h):
                k = [k for k in range(3) if counts(h)[k]][0]
                cur = ["ing", k, None, None]
            elif h == PLATE:
                cur = ["soup", None, None, None]
            elif h & COOKED:
                cur = ["dish", None, None]
        for t in tasks:
            kind, cell = t.kind, t.cell
            if kind == "wait" or cell is None:
                continue
            if kind in ("pick_ing", "pick_plate", "pick_counter"):
                if cur is not None:
                    break
                item = t.item
                if is_ingredient(item):
                    k = [k for k in range(3) if counts(item)[k]][0]
                    cur = ["ing", k, cell, None]
                elif item == PLATE:
                    cur = ["soup", cell, None, None]
                elif item & COOKED:
                    cur = ["dish", cell, None]
                else:
                    break
            elif kind == "soup":
                if cur is None or cur[0] != "soup":
                    break
                cur[2] = cell
            elif kind in ("put_pot", "put_counter", "drop", "deliver"):
                if cur is None:
                    break
                if cur[0] == "soup" and cur[2] is None:
                    cur = ["plate", cur[1], cell]
                else:
                    cur[-1] = cell
                out.append(tuple(cur))
                cur = None
        return out

    # -- acting ---------------------------------------------------------------

    def act(self, obs):
        if obs.layout_index != self.last_index:
            self.last_change = obs.step
            self.last_index = obs.layout_index
            self.plan = None
        ph = self.kitchen.of(obs.layout_index)
        legacy = (obs.previous_recipe | PLATE | COOKED) if obs.legacy > 0 else -1
        allowed, extra, stock = self.strategy(obs, ph)
        counters_cells = self.stations(ph, stock)
        self.world = World(ph, obs.recipe, ph.goals, counters_cells)
        held = [int(obs.inv[0]), int(obs.inv[1])]
        # what the cooks did since last step
        if self.plan is not None:
            for i in range(2):
                p = self.plan[i]
                if not p:
                    continue
                if self.prev_held[i] != held[i]:
                    ch = list(p[0])
                    if held[i] == 0:
                        p.pop(0)  # chain done
                    elif self.prev_held[i] == 0:
                        # picked its item: the source is behind it
                        if ch[0] == "ing":
                            ch[2] = None
                        else:
                            ch[1] = None
                        p[0] = tuple(ch)
                    elif ch[0] == "soup" and held[i] & COOKED:
                        ch[1] = None
                        ch[2] = None
                        p[0] = tuple(ch)
        self.prev_held = held
        pots = {}
        for (x, y) in ph.pots:
            cont = int(obs.items[y, x])
            timer = int(obs.timer[y, x])
            ready = obs.step + timer if timer > 0 else (obs.step if cont & COOKED else None)
            pots[(x, y)] = [cont, ready, obs.step]
        counters = {}
        for (x, y) in ph.counters:
            it = int(obs.items[y, x])
            if it:
                counters[(x, y)] = it
        cooks = [(ph.pose(obs.pos[i][0], obs.pos[i][1], obs.dir[i]), held[i]) for i in range(2)]
        # stations each cook may use now (zones)
        self.ok_cells = []
        for i in range(2):
            pose = cooks[i][0]
            cells = set()
            for c in ph.spots:
                d = ph.cost_to[c][pose]
                if d < 1000 and (allowed is None or allowed(i, c, "use", ph.best_spot[c][pose], obs.step + d, 0)):
                    cells.add(c)
            self.ok_cells.append(cells)
        args = (cooks, pots, counters, obs.step, self.c_horizon, self.c_gamma, legacy)

        candidates = []
        if self.plan is not None and self._consistent(self.plan, held):
            candidates.append(self.plan)
        if self.reseed and (self.plan is None or obs.step % self.reseed == 0):
            best = self.planner.plan(self.root(obs, ph), obs.recipe, ph, obs.step, legacy_dish=None if legacy < 0
                                     else legacy, allowed=allowed, extra_plates=extra, stock_cells=stock,
                                     next_recipe=self.next_recipe, compat_risk=self.compat_risk)
            seq = [[t for j, t in best.plan if j == i] for i in range(2)]
            beam_plan = [self.chains_from_tasks(seq[i], held[i]) for i in range(2)]
            if self._consistent(beam_plan, held):
                candidates.append(beam_plan)
        if not candidates:
            start = []
            for i in range(2):
                self._who = i
                start.append(self._start(held[i]))
            candidates.append(start)
        scored = [(evaluate(self.world, c, *args)[0], c) for c in candidates]
        val, plan = max(scored, key=lambda x: x[0])
        self.debug = {"seed_values": [round(v, 2) for v, _ in scored]}
        for _ in range(self.iters):
            cand = self.mutate(plan, ph, counters_cells, held)
            if not self._consistent(cand, held):
                continue
            v = evaluate(self.world, cand, *args)[0]
            if v >= val:
                val, plan = v, cand
        self.debug["final"] = round(val, 2)
        self.debug["dels"] = evaluate(self.world, plan, *args)[1]
        self.plan = [list(plan[0]), list(plan[1])]
        # the next interaction of each cook
        self.tasks = [self._next_task(plan[i], held[i], ph) for i in range(2)]
        self.next_task = [None, None]
        return self.execute(obs, ph)

    def _start(self, h):
        if not h:
            return []
        c = None
        for _ in range(20):
            c = self.random_chain(self.world.ph, self.world.counters, held_item=h, who=self._who)
            if c is not None:
                break
        return [c] if c is not None else []

    def _consistent(self, plans, held):
        ok = self.ok_cells
        for i in range(2):
            p = plans[i]
            h = held[i]
            if ok is not None:
                for ch in p:
                    for _, cell in chain_steps(ch):
                        if cell not in ok[i]:
                            return False
            if h:
                if not p:
                    return False
                ch = p[0]
                src = ch[2] if ch[0] == "ing" else ch[1]
                if src is not None:
                    return False
                if is_ingredient(h) and (ch[0] != "ing" or ingredient(ch[1]) != h):
                    return False
                if h == PLATE and ch[0] not in ("soup", "plate"):
                    return False
                if h & COOKED and not (ch[0] == "dish" or (ch[0] == "soup" and ch[2] is None)):
                    return False
            for ch in p[1:] if h else p:
                src = ch[2] if ch[0] == "ing" else ch[1]
                if src is None:
                    return False
        return True

    def _next_task(self, plan, h, ph):
        if not plan:
            return None
        kind, cell = chain_steps(plan[0])[0]
        if kind == "pick":
            if cell in ph.plate_piles:
                k, item = "pick_plate", PLATE
            elif cell in self.world.piles:
                k, item = "pick_ing", ingredient(self.world.piles[cell])
            else:
                k, item = "pick_counter", 0
        elif kind == "soup":
            k, item = "soup", h
        elif cell in ph.pots:
            k, item = "put_pot", h
        elif cell in ph.goals:
            k, item = "deliver", h
        else:
            k, item = "put_counter", h
        return Task(cell, k, ph.best_spot[cell][0], 0, item)
