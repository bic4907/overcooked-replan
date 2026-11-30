"""A plain-Python copy of the Overcooked V3 step, for fast play and rollouts.

It reproduces ``OvercookedV3.step_env`` (``dynamic_overcooked.py`` on top of
``overcooked.py``) for the settings the oracle is scored on: no random reset,
no start-cooking interaction, no negative rewards, recipes fixed per phase.
``tests``-style agreement with the JAX env is checked by
``python -m baselines.Planner.v2.check_sim``.

The schedule (``ends``) lives in ``SimState`` because the simulator has to
change the kitchen at the right step; the controller never reads it. It gets
an ``Obs`` (``observe``) that has no schedule in it.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

import numpy as np

# Static objects
EMPTY, WALL, AGENT, SELF_AGENT, GOAL, POT, RECIPE_INDICATOR, BLOCKER, PLATE_PILE, ING_BASE = range(10)
# Dynamic object bits
PLATE, COOKED = 1, 2
COOK_TIME = 20
DELIVERY_REWARD = 20.0
NEVER = np.iinfo(np.int32).max

# Directions as the env numbers them, and their vectors (dx, dy).
UP, DOWN, RIGHT, LEFT = 0, 1, 2, 3
DIR_VEC = ((0, -1), (0, 1), (1, 0), (-1, 0))
# Actions as the env numbers them.
A_RIGHT, A_DOWN, A_LEFT, A_UP, A_STAY, A_INTERACT = range(6)
ACTION_DIR = {A_RIGHT: RIGHT, A_DOWN: DOWN, A_LEFT: LEFT, A_UP: UP}
DIR_ACTION = {RIGHT: A_RIGHT, DOWN: A_DOWN, LEFT: A_LEFT, UP: A_UP}


def ingredient(idx: int) -> int:
    return 4 << (2 * idx)


def count(obj: int) -> int:
    obj >>= 2
    total = 0
    while obj > 0:
        total += obj & 3
        obj >>= 2
    return total


_COUNTS = {}


def counts(obj: int, n: int = 3):
    # memoized (11-03, speed): the planners call it ~10^6 times per episode on a few dozen values
    key = (obj, n)
    out = _COUNTS.get(key)
    if out is None:
        obj = int(obj)
        out = _COUNTS[key] = tuple((obj >> (2 + 2 * i)) & 3 for i in range(n))
    return out


def is_ingredient(obj: int) -> bool:
    return (obj >> 2) != 0 and (obj & PLATE) == 0


def is_dish(obj: int) -> bool:
    return (obj & COOKED) != 0


@dataclass
class Phase:
    static: np.ndarray  # (H, W) int
    spawn: tuple  # ((x, y), (x, y))
    recipe: int | None


@dataclass
class SimState:
    step: int
    layout_index: int
    pos: list  # [[x, y], [x, y]]
    dir: list  # [d0, d1]
    inv: list  # [i0, i1]
    static: np.ndarray
    items: np.ndarray  # (H, W) dynamic objects
    timer: np.ndarray  # (H, W) cook timers
    recipe: int
    previous_recipe: int
    legacy: int
    ends: np.ndarray  # change steps, sorted, padded with NEVER (hidden from controllers)

    def copy(self):
        return SimState(
            self.step, self.layout_index, [list(p) for p in self.pos], list(self.dir), list(self.inv),
            self.static.copy(), self.items.copy(), self.timer.copy(), self.recipe, self.previous_recipe,
            self.legacy, self.ends,
        )


@dataclass
class Obs:
    """What a controller may see: the current state, without the schedule."""

    step: int
    layout_index: int
    pos: list
    dir: list
    inv: list
    static: np.ndarray
    items: np.ndarray
    timer: np.ndarray
    recipe: int
    previous_recipe: int
    legacy: int
    alert: bool  # the window alert exactly as the agents observe it


class Sim:
    """The env's dynamics for one dynamic layout."""

    def __init__(self, env):
        self.env = env
        self.height, self.width = env.height, env.width
        dl = env.dynamic_layout
        self.phases = []
        for phase in dl.phases:
            recipe = None
            if phase.recipe is not None:
                recipe = sum(ingredient(i) for i in phase.recipe)
            self.phases.append(Phase(np.asarray(phase.layout.static_objects, dtype=np.int64),
                                     tuple(tuple(p) for p in phase.agent_positions), recipe))
        self.n_phases = len(self.phases)
        self.max_steps = env.max_steps
        self.H = env.schedule_honeymoon_steps
        self.p = env.schedule_change_prob
        self.still_after = env.schedule_still_after_change
        self.honeymoon_end = env.honeymoon_end
        self.num_ingredients = env.layout.num_ingredients

    # -- schedule ---------------------------------------------------------

    def layout_index_at(self, step, ends):
        return int(np.sum(step >= ends)) % self.n_phases

    def alert(self, step, ends):
        if not self.still_after:
            return step >= self.honeymoon_end
        past = ends[ends <= step]
        last = int(past.max()) if past.size else 0
        return step >= last + self.H

    # -- reset ------------------------------------------------------------

    def from_jax(self, state) -> SimState:
        import jax

        s = jax.device_get(state)
        grid = np.asarray(s.grid, dtype=np.int64)
        return SimState(
            step=int(s.step),
            layout_index=int(s.layout_index),
            pos=[[int(x), int(y)] for x, y in zip(np.asarray(s.agents.pos.x), np.asarray(s.agents.pos.y))],
            dir=[int(d) for d in np.asarray(s.agents.dir)],
            inv=[int(i) for i in np.asarray(s.agents.inventory)],
            static=grid[:, :, 0].copy(),
            items=grid[:, :, 1].copy(),
            timer=grid[:, :, 2].copy(),
            recipe=int(s.recipe),
            previous_recipe=int(s.previous_recipe),
            legacy=int(s.legacy_recipe_deliveries_remaining),
            ends=np.asarray(s.schedule_ends, dtype=np.int64),
        )

    def observe(self, s: SimState) -> Obs:
        return Obs(s.step, s.layout_index, s.pos, s.dir, s.inv, s.static, s.items, s.timer,
                   s.recipe, s.previous_recipe, s.legacy, bool(self.alert(s.step, s.ends)))

    # -- step -------------------------------------------------------------

    def move_area(self, s: SimState):
        current = s.static == EMPTY
        nxt = self.layout_index_at(s.step + 1, s.ends)
        if nxt != s.layout_index:
            return current & (self.phases[nxt].static == EMPTY)
        return current

    def step(self, s: SimState, actions) -> float:
        """Advance ``s`` in place by one joint action; return the reward."""
        W, H = self.width, self.height
        area = self.move_area(s)
        old = [tuple(p) for p in s.pos]
        new = []
        new_dir = list(s.dir)
        for i in range(2):
            a = int(actions[i])
            if a in ACTION_DIR:
                d = ACTION_DIR[a]
                dx, dy = DIR_VEC[d]
                x = min(max(old[i][0] + dx, 0), W - 1)
                y = min(max(old[i][1] + dy, 0), H - 1)
                new.append((x, y) if area[y, x] else old[i])
                new_dir[i] = d
            else:
                new.append(old[i])
        # collisions: anyone landing on a shared cell stays put, until none do
        mask = [False, False]
        while True:
            cur = [old[i] if mask[i] else new[i] for i in range(2)]
            if cur[0] == cur[1]:
                changed = False
                for i in range(2):
                    if not mask[i]:
                        mask[i] = True
                        changed = True
                if not changed:
                    break
            else:
                break
        cur = [old[i] if mask[i] else new[i] for i in range(2)]
        # no swapping
        if cur[0] == old[1] and cur[1] == old[0] and cur[0] != cur[1]:
            cur = [old[0], old[1]]
        s.pos = [list(c) for c in cur]
        s.dir = new_dir

        reward = 0.0
        for i in range(2):
            if int(actions[i]) == A_INTERACT:
                reward += self._interact(s, i)

        # cooking
        cooking = (s.static == POT) & (s.timer > 0)
        if cooking.any():
            s.timer = np.where(cooking, s.timer - 1, s.timer)
            done = cooking & (s.timer == 0)
            s.items = np.where(done, s.items | COOKED, s.items)

        s.step += 1
        index = self.layout_index_at(s.step, s.ends)
        if index != s.layout_index:
            self._change_layout(s, index)
        return reward

    def _interact(self, s: SimState, i: int) -> float:
        x, y = s.pos[i]
        dx, dy = DIR_VEC[s.dir[i]]
        fx, fy = x + dx, y + dy
        obj = int(s.static[fy, fx])
        ing = int(s.items[fy, fx])
        extra = int(s.timer[fy, fx])
        inv = s.inv[i]
        recipe = s.recipe
        plated = recipe | PLATE | COOKED
        plated_prev = s.previous_recipe | PLATE | COOKED

        is_plate_pile = obj == PLATE_PILE
        is_ing_pile = obj >= ING_BASE
        is_pile = is_plate_pile or is_ing_pile
        is_pot = obj == POT
        is_goal = obj == GOAL
        is_wall = obj == WALL
        no_ing = ing == 0
        inv_empty = inv == 0
        inv_ing = is_ingredient(inv)
        inv_plate = inv == PLATE
        inv_dish = (inv & COOKED) != 0
        merged = ing + inv
        pot_cooking = is_pot and extra > 0
        pot_cooked = is_pot and (ing & COOKED) != 0
        pot_idle = is_pot and not pot_cooking and not pot_cooked

        dish_pickup = pot_cooked and inv_plate
        pickup = (is_pile and inv_empty) or dish_pickup or (is_wall and not no_ing and inv_empty)
        recipe_size = count(recipe)
        pot_full = count(ing) >= recipe_size
        pot_place = pot_idle and inv_ing and not pot_full
        drop = (is_wall and no_ing and not inv_empty) or pot_place
        delivery = is_goal and inv_dish
        no_effect = not pickup and not drop and not delivery

        pile_item = PLATE if is_plate_pile else (ingredient(obj - ING_BASE) if is_ing_pile else 0)
        if drop:
            new_ing = merged
        elif no_effect:
            new_ing = ing
        else:
            new_ing = 0
        auto_cook = pot_idle and count(new_ing) >= recipe_size and new_ing == recipe
        new_extra = COOK_TIME if auto_cook else extra
        s.items[fy, fx] = new_ing
        s.timer[fy, fx] = new_extra
        if pickup:
            s.inv[i] = pile_item + merged
        elif no_effect:
            s.inv[i] = inv
        else:
            s.inv[i] = 0

        legacy_available = s.legacy > 0
        current = inv == plated
        legacy = (not current) and legacy_available and inv == plated_prev
        reward = 0.0
        if delivery and (current or legacy):
            reward = DELIVERY_REWARD
        if delivery and legacy:
            s.legacy = max(0, s.legacy - 1)
        return reward

    def _change_layout(self, s: SimState, index: int):
        phase = self.phases[index]
        new_static = phase.static
        changed = s.static != new_static
        s.static = new_static.copy()
        s.items = np.where(changed, 0, s.items)
        s.timer = np.where(changed, 0, s.timer)
        next_recipe = phase.recipe if phase.recipe is not None else s.recipe
        if next_recipe != s.recipe:
            old_cooked = s.recipe | COOKED
            old_plated = old_cooked | PLATE
            pots = new_static == POT
            legacy = int(np.sum(pots & (s.items == s.recipe) & (s.timer > 0)))
            legacy += int(np.sum(pots & (s.items == old_cooked)))
            legacy += int(np.sum(s.items == old_plated))
            legacy += sum(1 for v in s.inv if v == old_plated)
            s.previous_recipe = s.recipe
            s.legacy = legacy
            s.recipe = next_recipe
        self._relocate(s, new_static, phase.spawn)
        s.layout_index = index

    def _relocate(self, s, static, spawn):
        opposite = (1, 0, 3, 2)
        clockwise = (2, 3, 1, 0)
        W, H = self.width, self.height
        for i in range(2):
            x, y = s.pos[i]
            if static[y, x] == EMPTY:
                continue
            occupied = {tuple(s.pos[j]) for j in range(2) if j != i}

            def available(cx, cy):
                return static[cy, cx] == EMPTY and (cx, cy) not in occupied

            first = opposite[s.dir[i]]
            order = [first]
            for _ in range(3):
                order.append(clockwise[order[-1]])
            target = None
            for d in order:
                dx, dy = DIR_VEC[d]
                cx, cy = x + dx, y + dy
                if 0 <= cx < W and 0 <= cy < H and available(cx, cy):
                    target = (cx, cy)
                    break
            if target is None:
                spawns = [spawn[(k + i) % 2] for k in range(2)]
                valid = [available(*sp) for sp in spawns]
                target = spawns[valid.index(True)] if any(valid) else spawns[0]
            s.pos[i] = [int(target[0]), int(target[1])]
