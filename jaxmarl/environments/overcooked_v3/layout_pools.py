"""Family pools of 10-22: several kitchens and several changes per family.

The user (10-22): "한 맵에서 여러 변환이 가능하고, 어떤 변환이 가능한지는
모르는거다." Per change family -- Partition (a wall splits the kitchen),
Blackout (a station goes dark), Inversion (which loop is cheap flips) -- one
policy trains on several maps at once, and every time the kitchen leaves its
phase A it turns into one of several changed kitchens of that family, drawn
at random. Generalisation is then scored on a map kept out of training (with
the same kinds of change) and on the training maps under a change kept out of
training.

Each map's changes are named by kind, the same across the maps of a family:

* T1 -- the change the map already had (its phase B, unchanged).
* T2 -- a second change of the same family, in training.
* T3 -- a third one, kept out of training (the unseen-transform test).

A change is either one of the source layout's phases or phase A with a few
cells rewritten. Every kitchen of a family is padded with walls on its right
and bottom to the family's grid, which also fits the held-out maps, so the
training and every evaluation pool of a family share one observation shape.
The padding lies outside each kitchen's own border and can never be reached.
"""

import itertools

import numpy as np

from jaxmarl.environments.overcooked_v3.common import StaticObject
from jaxmarl.environments.overcooked_v3.layouts import Layout

_SYMBOLS = {
    " ": StaticObject.EMPTY,
    "W": StaticObject.WALL,
    "X": StaticObject.GOAL,
    "P": StaticObject.POT,
    "R": StaticObject.RECIPE_INDICATOR,
    "N": StaticObject.BLOCKER,
    "B": StaticObject.PLATE_PILE,
}

# Grid (height, width) of every kitchen of a family, held-out maps included.
FAMILY_SHAPES = {
    "partition": (7, 11),
    "blackout": (5, 11),
    "inversion": (7, 13),
}

# Every map of a family plays the family's recipes. Inversion holds
# distance_0, which alternates two two-ingredient recipes; its other maps get
# the three-onion soup as an explicit phase recipe, the dish they always had.
FAMILY_RECIPES = {
    "partition": ((0, 0, 0),),
    "blackout": ((0, 0),),
    "inversion": ((0, 0, 1), (0, 1, 1), (0, 0, 0)),
}
_THREE_ONIONS = (0, 0, 0)


def _cells(symbol, *cells):
    return tuple((x, y, symbol) for x, y in cells)


# family -> map -> change name -> spec. A spec is
#   ("phase", i)               the source layout's phase i (i = 1: its B);
#   ("phase", i, recipe)       the same grid with another phase recipe;
#   ("edit", ((x, y, s), ...)) phase A with these cells rewritten.
TRANSFORMS = {
    # Partition: the kitchen is cut in two so that neither part has every
    # station and a dish crosses only over counters. T1 closes the doorway in
    # the middle of the dividing wall; T2 moves the cut into the bay with the
    # onions and pots; T3 (held out) into the bay with the plates and windows.
    "partition": {
        "split_0": {
            "T1": ("phase", 1),
            "T2": ("edit", _cells("W", (2, 2), (2, 3), (2, 4))),
            "T3": ("edit", _cells("W", (4, 2), (4, 3), (4, 4))),
        },
        "split_1": {
            "T1": ("phase", 1),
            "T2": ("edit", _cells("W", (3, 4), (3, 5))),
            "T3": ("edit", _cells("W", (5, 3), (6, 3), (7, 3))),
        },
        "split_2": {
            "T1": ("phase", 1),
            "T2": ("edit", _cells("W", (2, 2), (2, 3), (2, 4))),
            "T3": ("edit", _cells("W", (6, 2), (6, 3), (6, 4))),
        },
        # Held-out maps. split_thick_1 is split_1's floor with split_2's
        # three-thick wall, a recombination of two training maps; split_unseen
        # cuts across rather than along.
        "split_thick_1": {
            "T1": ("phase", 1),
            "T2": ("edit", _cells("W", (3, 4), (3, 5))),
        },
        "split_unseen": {
            "T1": ("phase", 1),
            "T2": ("edit", _cells("W", (4, 2), (5, 2), (6, 2))),
        },
    },
    # Blackout: a station the pair needs goes dark for the phase, so what it
    # gives has to be laid up before. T1 the plate pile (what every map
    # already did), T2 the serving window, T3 (held out) the onion piles.
    "blackout": {
        "outage_0": {
            "T1": ("phase", 1),
            "T2": ("edit", _cells("W", (4, 4))),
            "T3": ("edit", _cells("W", (8, 1), (8, 3))),
        },
        "outage_1": {
            "T1": ("phase", 1),
            "T2": ("edit", _cells("W", (5, 0))),
            "T3": ("edit", _cells("W", (10, 1))),
        },
        "outage_3": {
            "T1": ("phase", 1),
            "T2": ("edit", _cells("W", (10, 2))),
            "T3": ("edit", _cells("W", (4, 0), (6, 4))),
        },
        "outage_unseen": {
            "T1": ("phase", 1),
            "T2": ("edit", _cells("W", (0, 3))),
        },
    },
    # Inversion: the cheap loop changes cooks. T1 is each map's own change;
    # T2 flips the same roles another way, T3 (held out) a third way.
    "inversion": {
        # distance_0's own change moves the supplier to the other side and
        # flips the recipe's main ingredient (so the lane that matters). T2
        # moves only the supplier, T3 flips only the recipe.
        "distance_0": {
            "T1": ("phase", 1),
            "T2": ("phase", 1, (0, 0, 1)),
            "T3": ("phase", 0, (0, 1, 1)),
        },
        # distance_1's own change swaps the onions and windows on the top
        # row. T2 swaps the near ones and sends the far ones to the two lower
        # outer walls, T3 to the top wall's outer cells.
        "distance_1": {
            "T1": ("phase", 1),
            "T2": ("edit", (
                (0, 1, "W"), (5, 1, "0"), (7, 1, "X"), (12, 1, "W"),
                (0, 4, "X"), (12, 4, "0"),
            )),
            "T3": ("edit", (
                (0, 1, "W"), (5, 1, "0"), (7, 1, "X"), (12, 1, "W"),
                (1, 0, "X"), (11, 0, "0"),
            )),
        },
        # distance_2's own change opens the wall beside the window (a dish
        # 16-18 steps away comes within 4). T2 opens it from below, off the
        # bottom corridor; T3 from above, along the top row.
        "distance_2": {
            "T1": ("phase", 1),
            "T2": ("edit", _cells(" ", (5, 4))),
            "T3": ("edit", _cells(" ", (4, 1))),
        },
        "distance_unseen": {
            "T1": ("phase", 1),
            "T2": ("edit", (
                (5, 0, "X"), (0, 1, "W"), (10, 2, "0"),
                (5, 6, "0"), (0, 5, "W"), (10, 4, "X"),
            )),
        },
    },
}

SEEN_MAPS = {
    "partition": ("split_0", "split_1", "split_2"),
    "blackout": ("outage_0", "outage_1", "outage_3"),
    "inversion": ("distance_0", "distance_1", "distance_2"),
}
SEEN_TRANSFORMS = ("T1", "T2")
UNSEEN_TRANSFORMS = ("T3",)

# name -> (family, maps, changes). ``<family>_pool`` trains; the rest score.
LAYOUT_POOLS = {
    "partition_pool": ("partition", SEEN_MAPS["partition"], SEEN_TRANSFORMS),
    "partition_pool_unseen_map": ("partition", ("split_unseen",), SEEN_TRANSFORMS),
    "partition_pool_near_unseen_map": ("partition", ("split_thick_1",), SEEN_TRANSFORMS),
    "partition_pool_unseen_transform": ("partition", SEEN_MAPS["partition"], UNSEEN_TRANSFORMS),
    "blackout_pool": ("blackout", SEEN_MAPS["blackout"], SEEN_TRANSFORMS),
    "blackout_pool_unseen_map": ("blackout", ("outage_unseen",), SEEN_TRANSFORMS),
    "blackout_pool_unseen_transform": ("blackout", SEEN_MAPS["blackout"], UNSEEN_TRANSFORMS),
    "inversion_pool": ("inversion", SEEN_MAPS["inversion"], SEEN_TRANSFORMS),
    "inversion_pool_unseen_map": ("inversion", ("distance_unseen",), SEEN_TRANSFORMS),
    "inversion_pool_unseen_transform": ("inversion", SEEN_MAPS["inversion"], UNSEEN_TRANSFORMS),
}


def _symbol_code(symbol):
    if symbol.isdigit():
        return StaticObject.INGREDIENT_PILE_BASE + int(symbol)
    return _SYMBOLS[symbol]


def _padded(static_objects, shape, where):
    static_objects = np.asarray(static_objects)
    height, width = static_objects.shape
    if height > shape[0] or width > shape[1]:
        raise ValueError(f"{where}: {static_objects.shape} does not fit the family grid {shape}")
    border = np.ones_like(static_objects, dtype=bool)
    border[1:-1, 1:-1] = False
    if np.any(static_objects[border] == StaticObject.EMPTY):
        raise ValueError(f"{where}: floor on the kitchen's border would touch the padding")
    padded = np.full(shape, StaticObject.WALL, dtype=static_objects.dtype)
    padded[:height, :width] = static_objects
    return padded


def _off_edits(agent_positions, static_objects):
    """Move a starting cell an edit covered to the first free neighbour."""
    taken = set(agent_positions)
    moved = []
    for x, y in agent_positions:
        if static_objects[y, x] != StaticObject.EMPTY:
            for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
                nx, ny = x + dx, y + dy
                if (0 <= ny < static_objects.shape[0] and 0 <= nx < static_objects.shape[1]
                        and static_objects[ny, nx] == StaticObject.EMPTY and (nx, ny) not in taken):
                    taken.add((nx, ny))
                    x, y = nx, ny
                    break
            else:
                raise ValueError(f"No free cell next to the start {(x, y)} an edit covers")
        moved.append((x, y))
    return tuple(moved)


def family_num_ingredients(family, layouts):
    """Ingredients every kitchen of a family is observed with."""
    counts = [1 + max(i for recipe in FAMILY_RECIPES[family] for i in recipe)]
    for name in TRANSFORMS[family]:
        counts += [phase.layout.num_ingredients for phase in layouts[name].phases]
    return max(counts)


def _apply_spec(spec, phases):
    """A change spec on a source layout's phases: (static objects, starts, recipe)."""
    if spec[0] == "phase":
        source = phases[spec[1]]
        static_objects = np.array(source.layout.static_objects)
        agent_positions = tuple(source.agent_positions)
        recipe = spec[2] if len(spec) > 2 else source.recipe
    elif spec[0] == "edit":
        source = phases[0]
        static_objects = np.array(source.layout.static_objects)
        for x, y, symbol in spec[1]:
            static_objects[y, x] = _symbol_code(symbol)
        agent_positions = _off_edits(tuple(source.agent_positions), static_objects)
        recipe = source.recipe
    else:
        raise ValueError(f"Unknown change spec {spec!r}")
    return static_objects, agent_positions, recipe


def transform_phase(family, map_name, change, layouts, phase_class):
    """One kitchen of a pool: phase A (change None) or a named change."""
    phases = layouts[map_name].phases
    if change is None:
        spec = ("phase", 0)
    else:
        spec = TRANSFORMS[family][map_name][change]
    static_objects, agent_positions, recipe = _apply_spec(spec, phases)
    if family == "inversion" and recipe is None:
        recipe = _THREE_ONIONS
    where = f"{map_name} {change or 'A'}"
    layout = Layout(
        agent_positions=list(agent_positions),
        static_objects=_padded(static_objects, FAMILY_SHAPES[family], where),
        num_ingredients=family_num_ingredients(family, layouts),
        possible_recipes=[list(r) for r in FAMILY_RECIPES[family]],
    )
    return phase_class(
        layout=layout,
        agent_positions=agent_positions,
        steps=75,
        name=f"{map_name}:{change or 'A'}",
        recipe=recipe,
    )


def build_layout_pool(name, layouts):
    from jaxmarl.environments.overcooked_v3.dynamic_layouts import (
        DynamicLayoutPhase,
        DynamicLayoutPool,
    )

    family, maps, changes = LAYOUT_POOLS[name]
    phases = []
    for map_name in maps:
        kitchen_a = transform_phase(family, map_name, None, layouts, DynamicLayoutPhase)
        phases.append(kitchen_a)
        for change in changes:
            phase = transform_phase(family, map_name, change, layouts, DynamicLayoutPhase)
            if np.array_equal(phase.layout.static_objects, kitchen_a.layout.static_objects) and (
                phase.recipe == kitchen_a.recipe
            ):
                raise ValueError(f"{name}: {map_name} {change} does not change the kitchen")
            phases.append(phase)
    return DynamicLayoutPool(
        phases=tuple(phases),
        map_names=tuple(maps),
        map_transform_names=tuple(tuple(changes) for _ in maps),
        family=family,
    )


def register_layout_pools():
    """Add every pool to ``dynamic_layouts`` after the names already there."""
    from jaxmarl.environments.overcooked_v3.dynamic_layouts import dynamic_layouts

    for name in LAYOUT_POOLS:
        if name in dynamic_layouts:
            raise ValueError(f"Layout pool {name!r} would replace an existing layout")
        dynamic_layouts[name] = build_layout_pool(name, dynamic_layouts)
    return tuple(LAYOUT_POOLS)


# Leave one transform out (10-23, user): one map per family and five changes
# T1..T5 of that family on it. A fold trains on four of them (``pool_transforms``,
# e.g. "T2+T3+T4+T5") and is scored on the fifth, held out, and on the four it
# saw (``pool_transforms`` "T1"). T1-T3 are the family pools' changes of that
# map; T4 changes the form of the family's change and T5 where it happens. A
# LOTO pool keeps its map's own grid, ingredients and recipes (no family padding),
# so its observation is the map's own (31 channels for these onion-only maps).
LOTO_TRANSFORMS = {
    # Partition-0. T1 closes the doorway (three hand-over counters), T2 cuts
    # into the onion/pot bay, T3 into the plate/window bay. T4: the doorway
    # closes into the one hand-over counter, the two counters beside it on the
    # dividing line turn into blockers that hold nothing. T5: the cut runs
    # across the onion/pot bay between its two pots: the onions and the upper
    # pot on one side, the lower pot, plates and windows on the other.
    "split_0": (
        "partition",
        {
            "T1": TRANSFORMS["partition"]["split_0"]["T1"],
            "T2": TRANSFORMS["partition"]["split_0"]["T2"],
            "T3": TRANSFORMS["partition"]["split_0"]["T3"],
            "T4": ("edit", ((3, 2, "N"), (3, 3, "W"), (3, 4, "N"))),
            "T5": ("edit", _cells("W", (1, 2), (2, 2))),
        },
    ),
    # Blackout-0. T1 the plate pile, T2 the serving window, T3 both onion
    # piles. T4: a pot, the one on the onions' side (a kind no other change
    # touches). T5: the plate pile and the window at once (T1 and T2 together).
    "outage_0": (
        "blackout",
        {
            "T1": TRANSFORMS["blackout"]["outage_0"]["T1"],
            "T2": TRANSFORMS["blackout"]["outage_0"]["T2"],
            "T3": TRANSFORMS["blackout"]["outage_0"]["T3"],
            "T4": ("edit", _cells("W", (6, 4))),
            "T5": ("edit", _cells("W", (1, 2), (4, 4))),
        },
    ),
    # Inversion-1. A: the left cook's window and the right cook's onions are
    # the near ones. T1 swaps all four on the top row, T2/T3 swap the near pair
    # and send the far ones to the lower side walls / the top wall's corners.
    # T4: only the near pair swaps, the far ones stay, so the left half holds
    # both onion piles and the right both windows (the flip with fixed roles).
    # T5: the near pair swaps and the far ones move half way in, onto the top
    # wall above the third cell of each half.
    "distance_1": (
        "inversion",
        {
            "T1": TRANSFORMS["inversion"]["distance_1"]["T1"],
            "T2": TRANSFORMS["inversion"]["distance_1"]["T2"],
            "T3": TRANSFORMS["inversion"]["distance_1"]["T3"],
            "T4": ("edit", ((5, 1, "0"), (7, 1, "X"))),
            "T5": ("edit", (
                (0, 1, "W"), (5, 1, "0"), (7, 1, "X"), (12, 1, "W"),
                (3, 0, "X"), (9, 0, "0"),
            )),
        },
    ),
}
LOTO_CHANGES = ("T1", "T2", "T3", "T4", "T5")
LOTO_POOLS = {f"loto_{map_name}": map_name for map_name in LOTO_TRANSFORMS}


def loto_phase(map_name, change, layouts, phase_class):
    """One kitchen of a LOTO pool on the map's own grid: A (None) or Tk."""
    phases = layouts[map_name].phases
    spec = ("phase", 0) if change is None else LOTO_TRANSFORMS[map_name][1][change]
    static_objects, agent_positions, recipe = _apply_spec(spec, phases)
    source = phases[0].layout
    layout = Layout(
        agent_positions=list(agent_positions),
        static_objects=static_objects,
        num_ingredients=max(phase.layout.num_ingredients for phase in phases),
        possible_recipes=[list(r) for r in source.possible_recipes],
    )
    return phase_class(
        layout=layout,
        agent_positions=agent_positions,
        steps=75,
        name=f"{map_name}:{change or 'A'}",
        recipe=recipe,
    )


def build_loto_pool(name, layouts):
    from jaxmarl.environments.overcooked_v3.dynamic_layouts import (
        DynamicLayoutPhase,
        DynamicLayoutPool,
    )

    map_name = LOTO_POOLS[name]
    family, changes = LOTO_TRANSFORMS[map_name]
    if tuple(changes) != LOTO_CHANGES:
        raise ValueError(f"{name}: changes {tuple(changes)} are not {LOTO_CHANGES}")
    kitchen_a = loto_phase(map_name, None, layouts, DynamicLayoutPhase)
    phases = [kitchen_a]
    for change in changes:
        phase = loto_phase(map_name, change, layouts, DynamicLayoutPhase)
        if np.array_equal(phase.layout.static_objects, kitchen_a.layout.static_objects) and (
            phase.recipe == kitchen_a.recipe
        ):
            raise ValueError(f"{name}: {change} does not change the kitchen")
        for other in phases[1:]:
            if np.array_equal(phase.layout.static_objects, other.layout.static_objects) and (
                phase.recipe == other.recipe
            ):
                raise ValueError(f"{name}: {change} repeats {other.name}")
        phases.append(phase)
    return DynamicLayoutPool(
        phases=tuple(phases),
        map_names=(map_name,),
        map_transform_names=(tuple(changes),),
        family=family,
    )


def register_loto_pools():
    """Add the LOTO pools to ``dynamic_layouts`` after the names already there."""
    from jaxmarl.environments.overcooked_v3.dynamic_layouts import dynamic_layouts

    for name in LOTO_POOLS:
        if name in dynamic_layouts:
            raise ValueError(f"Layout pool {name!r} would replace an existing layout")
        dynamic_layouts[name] = build_loto_pool(name, dynamic_layouts)
    return tuple(LOTO_POOLS)


# The palette sets (10-27, user, ``palette_layout_data``): six kitchens A, one
# per set, each with its six changed kitchens B-G. One policy trains on all
# six sets: a set drawn per episode, then A and one of the set's training
# changes in turn (A-B-A-C..., repeats allowed). Two changes of every set,
# drawn once with a fixed seed, never appear in training. ``palette_pool``
# holds each set's four training changes, ``palette_pool_unseen`` the two held
# out and ``palette_pool_all`` all six, on one padded grid so a policy plays
# every one. Changes are named "<set>:<letter>".
# The six sets' kitchens were 7 rows, 7 or 11 wide (10-27, user: pad to fit
# just these for now); since inversion 2 became 7 x 7 (11-02) every kitchen is
# 7 x 7 and the padding is gone (user).
PALETTE_SHAPE = (7, 7)
PALETTE_RECIPE = (0, 0, 0)
# 11-03 (user): the palette parts every set's changes itself, B-E for training
# and F, G (below its line of slashes) for test; the held-out pair is no longer
# drawn (it was, with seed 1027, from 10-27 to 11-02).
PALETTE_TRAIN = ("B", "C", "D", "E")
PALETTE_TEST = ("F", "G")


def _palette_unseen():
    from jaxmarl.environments.overcooked_v3.palette_layout_data import palette_splits

    # 11-06: each set's own test changes (F, G for the six sets of 11-03).
    return {name: test for name, (_, test) in palette_splits().items()}


PALETTE_UNSEEN = _palette_unseen()

# The evaluation plans (11-03, user): fixed kitchen orders, the same in every
# evaluation, one per episode (24 episodes). "train": A then the four training
# changes in one of their 24 orders, the second again last (A B C D E B).
# "train_test": training changes 2nd, 4th and 6th, the 24 ordered picks of
# three, and the two test changes 3rd and 5th, F before G in half of them
# (A B F C G D). "test": the test changes only, A F G F G F and A G F G F G in
# turn. Under a drawn alert length the five alerts of each episode come from
# PALETTE_PLAN_SEED as well.
PALETTE_PLANS = ("train", "train_test", "test", "all")
PALETTE_PLAN_EPISODES = 24
PALETTE_PLAN_SEED = 1103


def palette_plan(plan, train=PALETTE_TRAIN, test=PALETTE_TEST):
    """The plan's 24 kitchen orders, each six letters, A first. 11-06: a set
    with three training changes (``train``) runs through its orders in turn
    until there are 24: train A x y z x y, train_test the 6 orders of x y z
    each with F before G and G before F, twice.
    11-26 (user: the A x F y G z orders weigh F and G; for policies trained on
    every kitchen, one evaluation that visits the kitchens evenly): "all" -- A,
    then five different kitchens of train + test in an order drawn once; with
    six kitchens each order leaves one out in turn, so each is visited 20 times."""
    if plan == "all":
        kitchens = list(train) + list(test)
        rng = np.random.default_rng(PALETTE_PLAN_SEED + 2)
        orders = []
        for e in range(PALETTE_PLAN_EPISODES):
            pick = [k for i, k in enumerate(kitchens) if len(kitchens) <= 5 or i != e % len(kitchens)]
            orders.append(("A", *(str(k) for k in rng.permutation(pick)[:5])))
        return tuple(orders)
    if len(train) == 3:
        orders = list(itertools.permutations(train))
        if plan == "train":
            return tuple(("A", *order, *order[:2]) for order in orders * 4)
        if plan == "train_test":
            f, g = test
            return tuple(("A", x, t1, y, t2, z) for (x, y, z) in orders for (t1, t2) in ((f, g), (g, f))) * 2
    orders = list(itertools.permutations(train))
    if plan == "train":
        return tuple(("A", *order, order[0]) for order in orders)
    if plan == "train_test":
        picks = list(itertools.permutations(train, 3))
        f_first = np.random.default_rng(PALETTE_PLAN_SEED).permutation(len(picks)) < len(picks) // 2
        tests = [test if first else test[::-1] for first in f_first]
        return tuple(("A", x, t1, y, t2, z) for (x, y, z), (t1, t2) in zip(picks, tests))
    if plan == "test":
        f, g = test
        return tuple(("A", f, g, f, g, f) if k % 2 == 0 else ("A", g, f, g, f, g)
                     for k in range(PALETTE_PLAN_EPISODES))
    raise ValueError(f"pool_episode_plan must be one of {PALETTE_PLANS}, got {plan!r}")


def palette_plan_warnings(low, high, changes=5):
    """Alert length before each change of the plan's episodes, drawn once from
    ``low`` .. ``high`` (both included): (24, changes)."""
    rng = np.random.default_rng(PALETTE_PLAN_SEED + 1)
    return rng.integers(low, high + 1, size=(PALETTE_PLAN_EPISODES, changes))


def _palette_static(rows, where):
    width = max(len(row) for row in rows)
    static_objects = np.zeros((len(rows), width), dtype=int)
    for y, row in enumerate(rows):
        for x, char in enumerate(row.ljust(width)):
            static_objects[y, x] = _symbol_code("0" if char == "O" else char)
    return _padded(static_objects, PALETTE_SHAPE, where)


def _palette_starts(static_objects):
    """Two starting cells of kitchen A: one in each of its two largest rooms,
    or in a single room the floor cells first and last in reading order."""
    height, width = static_objects.shape
    room = -np.ones((height, width), dtype=int)
    rooms = []
    for y in range(height):
        for x in range(width):
            if static_objects[y, x] != StaticObject.EMPTY or room[y, x] >= 0:
                continue
            cells, stack = [], [(x, y)]
            room[y, x] = len(rooms)
            while stack:
                cx, cy = stack.pop()
                cells.append((cx, cy))
                for nx, ny in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
                    if (0 <= nx < width and 0 <= ny < height and room[ny, nx] < 0
                            and static_objects[ny, nx] == StaticObject.EMPTY):
                        room[ny, nx] = len(rooms)
                        stack.append((nx, ny))
            rooms.append(sorted(cells, key=lambda cell: (cell[1], cell[0])))
    rooms.sort(key=len, reverse=True)
    if len(rooms) >= 2:
        return rooms[0][0], rooms[1][0]
    return rooms[0][0], rooms[0][-1]


def build_palette_pool(name, unseen=False, grids=None, held_out=None, starts=None, family="palette"):
    """The palette pool (default), or another set of kitchens in the same form: ``grids`` set -> {letter: rows},
    ``held_out`` set -> test letters, ``starts`` set -> the starting cells in A (11-20: the one-cook sets)."""
    from jaxmarl.environments.overcooked_v3.dynamic_layouts import (
        DynamicLayoutPhase,
        DynamicLayoutPool,
    )
    from jaxmarl.environments.overcooked_v3.palette_layout_data import palette_grids

    grids = palette_grids() if grids is None else grids
    held_out = PALETTE_UNSEEN if held_out is None else held_out
    phases, map_names, map_changes = [], [], []
    for set_name, kitchens in grids.items():
        kitchen_a = _palette_static(kitchens["A"], f"{set_name} A")
        set_starts = _palette_starts(kitchen_a) if starts is None else starts[set_name]
        changes = []
        for letter, rows in kitchens.items():
            if (letter != "A" and unseen is not None
                    and (letter in held_out[set_name]) != unseen):
                continue
            static_objects = _palette_static(rows, f"{set_name} {letter}")
            if letter != "A" and np.array_equal(static_objects, kitchen_a):
                raise ValueError(f"{name}: {set_name} {letter} does not change the kitchen")
            # Episodes start in A; a changed kitchen only needs valid starting
            # cells, so a start a change walls over moves to a free neighbour.
            phase_starts = set_starts if letter == "A" else _off_edits(set_starts, static_objects)
            layout = Layout(
                agent_positions=list(phase_starts),
                static_objects=static_objects,
                num_ingredients=1,
                possible_recipes=[list(PALETTE_RECIPE)],
            )
            phases.append(DynamicLayoutPhase(
                layout=layout,
                agent_positions=phase_starts,
                steps=75,
                name=f"{set_name}:{letter}",
                recipe=PALETTE_RECIPE,
            ))
            if letter != "A":
                changes.append(f"{set_name}:{letter}")
        map_names.append(set_name)
        map_changes.append(tuple(changes))
    return DynamicLayoutPool(
        phases=tuple(phases),
        map_names=tuple(map_names),
        map_transform_names=tuple(map_changes),
        family=family,
    )


# palette_pool_all (10-27, user): the six changes of every set, the four
# trained and the two held out, drawn alike -- play once unseen kitchens are
# part of the mix, scored beside the training pool.
PALETTE_POOLS = {"palette_pool": False, "palette_pool_unseen": True, "palette_pool_all": None}


def register_palette_pools():
    """Add the palette pools to ``dynamic_layouts`` after the names already there."""
    from jaxmarl.environments.overcooked_v3.dynamic_layouts import dynamic_layouts

    for name, unseen in PALETTE_POOLS.items():
        if name in dynamic_layouts:
            raise ValueError(f"Layout pool {name!r} would replace an existing layout")
        dynamic_layouts[name] = build_palette_pool(name, unseen)
    return tuple(PALETTE_POOLS)


# The one-cook sets (11-17 user, 11-20; ``solo_layout_data``): partition 1, blackout 1 and inversion 1 with one cook,
# B-E trained and F, G held out, in the palette's pool form (episode plans included).
SOLO_POOLS = {"solo_pool": False, "solo_pool_unseen": True, "solo_pool_all": None}


def build_solo_pool(name, unseen=False):
    from jaxmarl.environments.overcooked_v3.solo_layout_data import SOLO_STARTS, SOLO_TEST, solo_grids

    grids = solo_grids()
    return build_palette_pool(name, unseen, grids=grids, held_out={s: SOLO_TEST for s in grids},
                              starts={s: (cell,) for s, cell in SOLO_STARTS.items()}, family="solo")


def register_solo_pools():
    """Add the one-cook pools to ``dynamic_layouts`` after the names already there."""
    from jaxmarl.environments.overcooked_v3.dynamic_layouts import dynamic_layouts

    for name, unseen in SOLO_POOLS.items():
        if name in dynamic_layouts:
            raise ValueError(f"Layout pool {name!r} would replace an existing layout")
        dynamic_layouts[name] = build_solo_pool(name, unseen)
    return tuple(SOLO_POOLS)


__all__ = [
    "SOLO_POOLS",
    "build_solo_pool",
    "register_solo_pools",
    "PALETTE_PLANS",
    "PALETTE_POOLS",
    "PALETTE_TEST",
    "PALETTE_TRAIN",
    "palette_plan",
    "palette_plan_warnings",
    "PALETTE_UNSEEN",
    "build_palette_pool",
    "register_palette_pools",
    "FAMILY_RECIPES",
    "FAMILY_SHAPES",
    "LAYOUT_POOLS",
    "LOTO_CHANGES",
    "LOTO_POOLS",
    "LOTO_TRANSFORMS",
    "build_loto_pool",
    "loto_phase",
    "register_loto_pools",
    "SEEN_MAPS",
    "SEEN_TRANSFORMS",
    "TRANSFORMS",
    "UNSEEN_TRANSFORMS",
    "build_layout_pool",
    "register_layout_pools",
    "transform_phase",
]
