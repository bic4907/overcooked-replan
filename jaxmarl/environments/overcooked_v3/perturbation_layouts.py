"""Twelve single-edit variants of the three benchmark kitchens.

Each family takes one benchmark kitchen and applies one edit of one kind at
four places, chosen so that two of the four touch the structure the pair's
work depends on and two do not:

    split_0     a wall cell is added in phase B. In the corridor it severs the
                floor (left = the benchmark's door, center = the cell right of
                it); off it, it only narrows (right = the corridor's dead end,
                up = inside the left room).
    outage_0    one station is removed in phase B. The only plate pile or the
                only window goes and that resource is gone; one of two onion
                piles or one of two pots goes and the other remains.
    distance_0  the far stations sit one row lower in each variant, from the
                top corner (7 steps from a usable pot) to beside the lower
                pot (4 steps), so the cost the role swap inverts shrinks.

``dynamic_layout_data`` registers every entry of ``build()`` under its name;
the family prefix of each name selects the recipe the loader gives it.
"""

PHASE_STEPS, FINAL_STEPS = 75, 1000


def alternating(a, b):
    return [[a, PHASE_STEPS], [b, PHASE_STEPS], [a, PHASE_STEPS],
            [b, PHASE_STEPS], [a, PHASE_STEPS], [b, FINAL_STEPS]]


def put(grid, x, y, char):
    rows = [list(r) for r in grid.strip("\n").splitlines()]
    rows[y][x] = char
    return "\n" + "\n".join("".join(r) for r in rows) + "\n"


# --- split_0: the phase-A kitchen with the door open ----------------------
SPLIT_A = """
WW0RBWW
P  N  X
WA W  W
W     W
P  W AB
WWWWWXW
"""
SPLIT_BLOCKS = {          # where the wall goes in phase B, and whether it severs
    # Named from the cell just right of the benchmark's door, so the door
    # itself is "left" of centre.
    "split_block_center": ((4, 3), True),   # one cell right of the door, still the corridor
    "split_block_left": ((3, 3), True),     # the benchmark's own door
    "split_block_right": ((5, 3), False),   # the corridor's right end, a dead end
    "split_block_up": ((2, 2), False),      # inside the left room
}

# --- outage_0: the nook kitchen with everything present -------------------
OUTAGE_A = """
WWWWWWWWW
WWWW    0
WB W    W
W A   A 0
WWPWXWPWW
"""
OUTAGE_DROPS = {          # which station phase B removes, and whether it is the last of its kind
    "outage_drop_plate": ((1, 2), True),    # the only plate pile (the benchmark)
    "outage_drop_serve": ((4, 4), True),    # the only window
    "outage_drop_onion": ((8, 3), False),   # one of two onion piles
    "outage_drop_pot": ((2, 4), False),     # one of two pots, the left one
}

# --- distance_0: the far stations one row lower each time -----------------
DISTANCE_BASE_A = """
WWWWWWWWWWWWW
W WWW P WWW W
W  W  W  W  W
W  W  W  W  W
W  A  P  A  W
WXWWWBWBWWW0W
"""
DISTANCE_BASE_B = """
WWWWWWWWWWWWW
W WWW P WWW W
W  W  W  W  W
W  W  W  W  W
W  A  P  A  W
W0WWWBWBWWWXW
"""
DISTANCE_ROWS = {"distance_far_1": 1, "distance_far_2": 2, "distance_far_3": 3, "distance_far_4": 4}


def build():
    """name -> (phases, recipes, note)."""
    out = {}
    for name, ((x, y), severs) in SPLIT_BLOCKS.items():
        out[name] = (alternating(SPLIT_A, put(SPLIT_A, x, y, "W")), [[0, 0, 0]],
                     f"wall at ({x},{y}) in B, {'severs' if severs else 'does not sever'}")
    for name, ((x, y), last) in OUTAGE_DROPS.items():
        out[name] = (alternating(OUTAGE_A, put(OUTAGE_A, x, y, "W")), [[0, 0]],
                     f"remove ({x},{y}) in B, {'last of its kind' if last else 'one of two'}")
    for name, y in DISTANCE_ROWS.items():
        a = put(put(DISTANCE_BASE_A, 0, y, "0"), 12, y, "X")
        b = put(put(DISTANCE_BASE_B, 0, y, "X"), 12, y, "0")
        out[name] = (alternating(a, b), [[0, 0, 0]], f"far stations on row {y}")
    return out
