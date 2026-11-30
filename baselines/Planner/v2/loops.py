"""Loop policies: each cook repeats a short cycle of *chains*, run just in time.

A chain takes a cook from empty hands back to empty hands:

    ("ing", k, src, dst)      ingredient k from src to dst
    ("plate", src, pot, dst)  a plate from src; if pot is not None, the soup of
                              that pot ("*" = whichever is ready first) and the
                              dish to dst ("goal" or a counter group); with
                              pot None the plate itself goes to dst
    ("dish", src, dst)        a dish from a counter group to dst

Sources are a pile cell, a plate-pile cell, "*" (nearest pile of the kind) or
a counter group; destinations a pot cell, "*" (best accepting pot), "goal" or
a counter group. Counter groups (per phase): "stage" (counters by the pots),
"hand" (counters between two rooms), "stock" (counters that keep their item
into a phase without plate pile). A step that cannot be done yet is waited for
at its station (a soup to cook, a counter to fill); a cook stuck on a step for
``patience`` steps moves on to the next chain.

Loops are given per phase (layout index mod 2) and per cook identity (room
when the phase has two rooms, else zone, else seat), so a cook's job follows
the kitchen, never a clock. The controller reads only the current state.
"""

from __future__ import annotations

import random

from baselines.Planner.v2.kitchen import Kitchen
from baselines.Planner.v2.motion import Motion
from baselines.Planner.v2.sim import (
    A_INTERACT,
    COOKED,
    PLATE,
    count,
    counts,
    ingredient,
    is_ingredient,
)

GROUPS = ("stage", "hand", "stock", "any")


class PhaseInfo:
    """Counter groups and the chain vocabulary of one phase."""

    def __init__(self, kitchen: Kitchen, k: int):
        ph = kitchen.phase[k]
        self.ph = ph
        hand = [c for c in kitchen.handoff if c in ph.spots and ph.static[c[1], c[0]] == 1]
        stage = [c for c in ph.staging if c not in hand]
        # plates laid in during a phase with a plate pile are taken in the one without
        cells = kitchen.stock_cells[k] or [c for c in kitchen.stock_cells[1 - k] if c in ph.counters]
        stock = [c for c in cells[:8] if c not in hand and c not in stage]
        self.groups = {"stage": stage, "hand": hand, "stock": stock, "any": list(ph.counters)}
        recipe = kitchen.recipes[k]
        self.kinds = sorted(ph.piles)  # ingredient kinds with a pile here

    def vocabulary(self, recipe_kinds):
        g = [n for n in GROUPS if self.groups[n]]
        out = []
        for k in recipe_kinds:
            srcs = (["*"] if k in self.kinds else []) + g
            dsts = ["*"] + g
            for s in srcs:
                for d in dsts:
                    if s != d or s == "*":
                        out.append(("ing", k, s, d))
        psrcs = (["*"] if self.ph.plate_piles else []) + g
        for s in psrcs:
            for d in ["goal"] + [n for n in g if n != "stock"]:
                out.append(("plate", s, "*", d))
            for d in g:
                if d != s:
                    out.append(("plate", s, None, d))
        for s in g:
            out.append(("dish", s, "goal"))
        return out


class LoopController:
    """Plays given loops; ``loops = {"0": [[chain...], [chain...]], "1": ...}``."""

    def __init__(self, sim, loops=None, patience=40, **kw):
        self.kitchen = Kitchen(sim)
        self.motion = Motion(self.kitchen)
        self.info = [PhaseInfo(self.kitchen, k) for k in range(2)]
        self.loops = loops or {}
        self.patience = patience
        self.H = sim.H

    def reset(self, obs):
        self.last_index = obs.layout_index
        self.idx = [0, 0]  # chain index per cook
        self.stuck = [0, 0]
        self.prev = [None, None]
        self.tasks = [None, None]
        self.prev_inv = list(obs.inv)

    # -- identity and loops ------------------------------------------------

    def identity(self, obs, i):
        k = self.kitchen
        ph = k.of(obs.layout_index)
        x, y = obs.pos[i]
        if ph.n_rooms >= 2:
            r = ph.room_of(x, y)
            return r if r >= 0 else i
        if k.zone is not None:
            z = k.zone_of(x, y)
            return z if z >= 0 else i
        return i

    def loop_of(self, obs, i):
        table = self.loops.get(str(obs.layout_index % 2))
        if not table:
            return []
        ident = [self.identity(obs, j) for j in range(2)]
        if ident[0] == ident[1]:
            ident = [0, 1]
        return table[ident[i]] if ident[i] < len(table) else []

    # -- resolving a step against the current state -------------------------

    def pot_state(self, obs, c):
        x, y = c
        it, tm = int(obs.items[y, x]), int(obs.timer[y, x])
        return it, tm

    def accepts(self, obs, c, item):
        it, tm = self.pot_state(obs, c)
        if tm > 0 or it & COOKED:
            return False
        want = counts(obs.recipe)
        have = counts(it)
        add = counts(item)
        if count(it) >= count(obs.recipe):
            return False
        return all(have[k] + add[k] <= want[k] for k in range(3))

    def nearest(self, ph, cells, pose):
        best, bc = 10**9, None
        for c in cells:
            d = ph.cost_to[c][pose] if c in ph.cost_to else 10**9
            if d < best:
                best, bc = d, c
        return bc

    def resolve(self, obs, ph, info, pose, chain, held):
        """(cell, kind) of the next interaction of ``chain`` for a cook holding ``held``,
        or None if the chain has nothing to do with what it holds."""
        typ = chain[0]
        if held == 0:
            if typ == "ing":
                k, src = chain[1], chain[2]
                item = ingredient(k)
                if src == "*":
                    return self.nearest(ph, ph.piles.get(k, []), pose), "pick", item
                cells = [c for c in info.groups[src] if int(obs.items[c[1], c[0]]) == item]
                c = self.nearest(ph, cells, pose) or self.nearest(ph, info.groups[src], pose)
                return c, "pick", item
            if typ == "plate":
                src = chain[1]
                if src == "*":
                    return self.nearest(ph, ph.plate_piles, pose), "pick", PLATE
                cells = [c for c in info.groups[src] if int(obs.items[c[1], c[0]]) == PLATE]
                c = self.nearest(ph, cells, pose) or self.nearest(ph, info.groups[src], pose)
                return c, "pick", PLATE
            if typ == "dish":
                dish = obs.recipe | PLATE | COOKED
                cells = [c for c in info.groups[chain[1]] if int(obs.items[c[1], c[0]]) & COOKED]
                c = self.nearest(ph, cells, pose) or self.nearest(ph, info.groups[chain[1]], pose)
                return c, "pick", dish
            return None
        if is_ingredient(held):
            if typ != "ing" or ingredient(chain[1]) != held:
                return None
            return self.put_target(obs, ph, info, pose, chain[3], held)
        if held == PLATE:
            if typ != "plate":
                return None
            pot = chain[2]
            if pot is None:
                return self.put_target(obs, ph, info, pose, chain[3], held)
            return self.soup_target(obs, ph, pose), "soup", held
        if held & COOKED:
            dst = chain[3] if typ == "plate" else (chain[2] if typ == "dish" else None)
            if dst is None:
                return None
            if dst == "goal":
                return self.nearest(ph, ph.goals, pose), "deliver", held
            return self.put_target(obs, ph, info, pose, dst, held)
        return None

    def put_target(self, obs, ph, info, pose, dst, held):
        if dst == "*":
            ok = [c for c in ph.pots if self.accepts(obs, c, held)]
            if ok:
                # the fullest accepting pot, then the nearest
                best = max(ok, key=lambda c: (count(int(obs.items[c[1], c[0]])), -ph.cost_to[c][pose]))
                return best, "put_pot", held
            # nothing accepts now: wait at the pot that frees first
            busy = [c for c in ph.pots if ph.cost_to[c][pose] < 1000]
            if not busy:
                return None
            best = min(busy, key=lambda c: (self.pot_state(obs, c)[1] or 0, ph.cost_to[c][pose]))
            return best, "put_pot", held
        cells = [c for c in info.groups.get(dst, []) if int(obs.items[c[1], c[0]]) == 0]
        c = self.nearest(ph, cells, pose)
        if c is None:
            return None
        return c, "put", held

    def soup_target(self, obs, ph, pose):
        best, key = None, None
        for c in ph.pots:
            if ph.cost_to[c][pose] >= 1000:
                continue
            it, tm = self.pot_state(obs, c)
            if it & COOKED:
                k = (0, ph.cost_to[c][pose])
            elif tm > 0:
                k = (tm, ph.cost_to[c][pose])
            else:
                k = (100 + 20 * (3 - count(it)), ph.cost_to[c][pose])
            if key is None or k < key:
                best, key = c, k
        return best

    def valid_now(self, obs, i, cell, kind, item):
        held = obs.inv[i]
        x, y = cell
        it = int(obs.items[y, x])
        if kind == "pick":
            static = int(obs.static[y, x])
            if static == 1:  # counter
                return held == 0 and it != 0 and (it == item or (item & COOKED and it & COOKED))
            return held == 0
        if kind == "put":
            return held != 0 and it == 0
        if kind == "put_pot":
            return self.accepts(obs, cell, held)
        if kind == "soup":
            return held == PLATE and bool(it & COOKED)
        if kind == "deliver":
            return bool(held & COOKED)
        return False

    # -- acting -------------------------------------------------------------

    def act(self, obs):
        if obs.layout_index != self.last_index:
            self.last_index = obs.layout_index
            self.idx = [0, 0]
            self.stuck = [0, 0]
        ph = self.kitchen.of(obs.layout_index)
        info = self.info[obs.layout_index % 2]
        goals, inter = [], []
        for i in range(2):
            loop = self.loop_of(obs, i)
            held = obs.inv[i]
            pose = ph.pose(obs.pos[i][0], obs.pos[i][1], obs.dir[i])
            if held == 0 and self.prev_inv[i] != 0:
                # put something down or delivered: that chain is done
                self.idx[i] += 1
                self.stuck[i] = 0
            if held != self.prev_inv[i]:
                self.stuck[i] = 0
            target = None
            if loop:
                n = len(loop)
                for step in range(n):
                    chain = loop[(self.idx[i] + step) % n]
                    target = self.resolve(obs, ph, info, pose, chain, held)
                    if target is not None and target[0] is not None:
                        self.idx[i] = (self.idx[i] + step) % n
                        break
                    target = None
                    if held == 0:
                        continue
            if held != 0 and self.stuck[i] > self.patience:
                target = None  # stuck with it: put it down and get on with the loop
            if target is None and held != 0:
                # nothing in the loop takes it: put it down
                free = [c for c in ph.counters if int(obs.items[c[1], c[0]]) == 0]
                c = self.nearest(ph, free, pose)
                if c is not None:
                    target = (c, "put", held)
            self.stuck[i] += 1
            if self.stuck[i] > self.patience and loop and held == 0:
                self.idx[i] += 1
                self.stuck[i] = 0
            if target is None:
                goals.append(None)
                inter.append(False)
                self.tasks[i] = None
                continue
            cell, kind, item = target
            self.tasks[i] = _T(kind, cell)
            goals.append(frozenset(ph.spots[cell]))
            inter.append(self.valid_now(obs, i, cell, kind, item))
        self.prev_inv = list(obs.inv)
        poses = [ph.pose(obs.pos[i][0], obs.pos[i][1], obs.dir[i]) for i in range(2)]
        return self.motion.act(ph, poses, goals, inter)


class _T:
    """What render prints for a task."""

    def __init__(self, kind, cell):
        self.kind, self.cell = kind, cell


def recipe_kinds(kitchen, k, sim_recipe):
    r = kitchen.recipes[k] if kitchen.recipes[k] is not None else sim_recipe
    c = counts(r)
    return [i for i in range(3) if c[i] > 0]


def random_loop(rng: random.Random, vocab, max_len=5):
    return [rng.choice(vocab) for _ in range(rng.randint(1, max_len))]
