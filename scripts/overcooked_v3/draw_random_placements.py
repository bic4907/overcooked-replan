"""Draw random-placement controls for the six benchmark kitchens.

Each benchmark transition applies one operator at a designed spot. The control
keeps the kitchen, the operator and its size, and draws the spot at random:

    split_0, split_1       one floor cell becomes a wall
    outage_0, outage_1     one station is removed (becomes a wall); the three
                           draws take three different kinds of station
    distance_1             two pairs of stations of different kinds swap
    distance_0             three blockers inside the frame move to three floor cells

A draw that reproduces the designed phase B is rejected, and no two draws of a
kitchen are the same. Cells the cooks start on in any phase are never used.
Draws that leave the kitchen unable to make a soup are kept: the other phase
still can, so a team can plan around them.

    python scripts/overcooked_v3/draw_random_placements.py --seed 0

Prints the edits as a Python literal for random_placement_data.py.
"""

from __future__ import annotations

import argparse
import pprint

import numpy as np

from jaxmarl.environments.overcooked_v3.common import StaticObject
from jaxmarl.environments.overcooked_v3.dynamic_layouts import dynamic_layouts, phase_policy_sequence

DRAWS = 3
CHAR = {StaticObject.EMPTY: " ", StaticObject.WALL: "W", StaticObject.GOAL: "X",
        StaticObject.POT: "P", StaticObject.RECIPE_INDICATOR: "R",
        StaticObject.BLOCKER: "N", StaticObject.PLATE_PILE: "B"}
OPERATOR = {"split_0": "block", "split_1": "block", "outage_0": "remove", "outage_1": "remove",
            "distance_1": "swap", "distance_0": "move"}


def char(code):
    code = int(code)
    return str(code - StaticObject.INGREDIENT_PILE_BASE) if code >= StaticObject.INGREDIENT_PILE_BASE else CHAR[code]


def kind(code):
    code = int(code)
    if code >= StaticObject.INGREDIENT_PILE_BASE:
        return "ingredient"
    return {StaticObject.POT: "pot", StaticObject.GOAL: "serve", StaticObject.PLATE_PILE: "plate"}.get(code)


def phases_of(base):
    phases = dynamic_layouts[base].phases
    sequence = phase_policy_sequence(base)
    a = np.asarray(phases[sequence.index(0)].layout.static_objects)
    b = np.asarray(phases[sequence.index(1)].layout.static_objects)
    starts = {(int(x), int(y)) for phase in phases for x, y in phase.agent_positions}
    return a, b, starts


def draw(base, rng):
    a, designed, starts = phases_of(base)
    h, w = a.shape
    floor = [(y, x) for y in range(h) for x in range(w)
             if a[y, x] == StaticObject.EMPTY and (x, y) not in starts]
    stations = [(y, x) for y in range(h) for x in range(w) if kind(a[y, x])]
    op = OPERATOR[base]
    out, seen, kinds_used = {}, set(), set()
    for _ in range(10_000):
        edits = []
        if op == "block":
            y, x = floor[rng.integers(len(floor))]
            edits = [(y, x, "W")]
        elif op == "remove":
            y, x = stations[rng.integers(len(stations))]
            if kind(a[y, x]) in kinds_used:
                continue
            edits = [(y, x, "W")]
        elif op == "swap":
            picks = [stations[i] for i in rng.choice(len(stations), 4, replace=False)]
            pairs = [picks[:2], picks[2:]]
            if any(kind(a[p]) == kind(a[q]) for p, q in pairs):
                continue
            for p, q in pairs:
                edits += [(p[0], p[1], char(a[q])), (q[0], q[1], char(a[p]))]
        else:  # move
            # Only blockers inside the frame move, as the designed shift's do;
            # lifting one off the outer edge would open the kitchen's wall.
            blockers = [(y, x) for y in range(1, h - 1) for x in range(1, w - 1)
                        if a[y, x] == StaticObject.BLOCKER]
            origins = [blockers[i] for i in rng.choice(len(blockers), 3, replace=False)]
            targets = [floor[i] for i in rng.choice(len(floor), 3, replace=False)]
            edits = [(y, x, " ") for y, x in origins] + [(y, x, "N") for y, x in targets]
        grid = a.copy()
        for y, x, c in edits:
            grid[y, x] = (StaticObject.INGREDIENT_PILE_BASE + int(c)) if c.isdigit() else \
                {v: k for k, v in CHAR.items()}[c]
        key = grid.tobytes()
        if np.array_equal(grid, designed) or key in seen:
            continue
        seen.add(key)
        if op == "remove":
            kinds_used.add(kind(a[edits[0][0], edits[0][1]]))
            name = f"remove_{kind(a[edits[0][0], edits[0][1]])}"
        else:
            name = f"{op}{len(out)}"
        out[name] = tuple(edits)
        if len(out) == DRAWS:
            return out
    raise RuntimeError(f"{base}: could not draw {DRAWS} edits")


def ascii(grid):
    return "\n".join("".join(char(v) for v in row) for row in grid)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    result = {}
    for base in OPERATOR:
        result[base] = draw(base, rng)
        a, designed, _ = phases_of(base)
        print(f"# {base}: phase A, designed B, then each draw")
        print("\n".join("#   " + l for l in ascii(a).split("\n")))
        print("#   ---")
        print("\n".join("#   " + l for l in ascii(designed).split("\n")))
        for name, edits in result[base].items():
            g = a.copy()
            for y, x, c in edits:
                g[y, x] = (StaticObject.INGREDIENT_PILE_BASE + int(c)) if c.isdigit() else \
                    {v: k for k, v in CHAR.items()}[c]
            print(f"#   --- {name}: {edits}")
            print("\n".join("#   " + l for l in ascii(g).split("\n")))
    print("RANDOM_PLACEMENTS = " + pprint.pformat(result, width=100))


if __name__ == "__main__":
    main()
