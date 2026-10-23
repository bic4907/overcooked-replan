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


def transform_phase(family, map_name, change, layouts, phase_class):
    """One kitchen of a pool: phase A (change None) or a named change."""
    phases = layouts[map_name].phases
    if change is None:
        spec = ("phase", 0)
    else:
        spec = TRANSFORMS[family][map_name][change]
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


__all__ = [
    "FAMILY_RECIPES",
    "FAMILY_SHAPES",
    "LAYOUT_POOLS",
    "SEEN_MAPS",
    "SEEN_TRANSFORMS",
    "TRANSFORMS",
    "UNSEEN_TRANSFORMS",
    "build_layout_pool",
    "register_layout_pools",
    "transform_phase",
]
