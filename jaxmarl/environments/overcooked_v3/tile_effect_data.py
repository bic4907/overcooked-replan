"""Single-tile edits of three benchmark kitchens: where a change lands.

The question is how much the place a phase-B edit lands moves what advance
notice is worth. Each benchmark transition is cut down to one edit, and that
edit is put at every place of one family, so a family's cells differ only in
where their edit lands:

    split_0     one floor cell becomes a wall: each of the eight cells of the
                left room, and the passage the benchmark closes (r3c3).
    outage_0    one station becomes a wall: each of its six -- the plate pile
                the benchmark removes (r2c1), both onion piles, both pots and
                the window.
    distance_1  the benchmark's change swaps the onion pile and the window in
                each room (r1c0<->r1c5 on the left, r1c7<->r1c12 on the right).
                Its parts: each of the four tiles changed alone, and each
                room's swap alone. The whole change is the benchmark's own
                distance_1.

Phase A is the benchmark's own phase A; phase B is phase A with the edit. The
schedule, the recipes and the cooks' starting cells are the benchmark's. A
wall that lands where a cook stands moves the cook to a free neighbour, as for
the benchmark's own edit.

``random_shift_layouts.register_diagnostic_layouts`` registers each entry as
``te_v3_<base>_<name>``. Each edit is (row, column, new tile), in the codes of
``random_placement_data``.
"""

TILE_EFFECTS = {
    "split_0": {
        **{f"wall_r{row}c{col}": ((row, col, "W"),) for row in (1, 2, 3, 4) for col in (1, 2)},
        "wall_r3c3": ((3, 3, "W"),),            # the benchmark's own edit
    },
    "outage_0": {
        "drop_r2c1": ((2, 1, "W"),),            # the plate pile: the benchmark's own edit
        "drop_r1c8": ((1, 8, "W"),),            # upper onion pile
        "drop_r3c8": ((3, 8, "W"),),            # lower onion pile
        "drop_r4c2": ((4, 2, "W"),),            # left pot
        "drop_r4c6": ((4, 6, "W"),),            # right pot
        "drop_r4c4": ((4, 4, "W"),),            # the window
    },
    "distance_1": {
        "flip_r1c0": ((1, 0, "X"),),            # left onion pile becomes a window
        "flip_r1c5": ((1, 5, "0"),),            # left window becomes an onion pile
        "flip_r1c7": ((1, 7, "X"),),            # right onion pile becomes a window
        "flip_r1c12": ((1, 12, "0"),),          # right window becomes an onion pile
        "swap_left": ((1, 0, "X"), (1, 5, "0")),
        "swap_right": ((1, 7, "X"), (1, 12, "0")),
    },
}
