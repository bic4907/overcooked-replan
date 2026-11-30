"""Frozen random-placement controls for the six benchmark kitchens.

Each benchmark transition applies one operator at a designed spot. These cells
keep the kitchen, the operator and its size, and put the edit at a random spot
instead, so a comparison with the designed transition isolates where the
change lands:

    split_0, split_1       one floor cell becomes a wall
    outage_0, outage_1     one station is removed; the three edits take three
                           different kinds, since the plate pile the designed
                           transition removes is excluded
    distance_1             two pairs of stations of different kinds swap
    distance_0             three blockers inside the frame move to floor cells

Phase A is the benchmark's own phase A; phase B is phase A with the edit. The
schedule, the recipes and the cooks' starting cells are the benchmark's.

Drawn once by ``scripts/overcooked_v3/draw_random_placements.py --seed 0`` and
written out here, so changing the sampler cannot silently change the
experiment. A draw that reproduced the designed phase B was rejected. Draws
that leave phase B unable to make a soup (removing the only serving window)
are kept: phase A still can, so a team can plan around them.

Each edit is (row, column, new tile).
"""

RANDOM_PLACEMENTS = {'distance_0': {'move0': ((4, 8, ' '),
                          (3, 3, ' '),
                          (4, 2, ' '),
                          (4, 6, 'N'),
                          (5, 7, 'N'),
                          (5, 9, 'N')),
                'move1': ((4, 8, ' '),
                          (3, 3, ' '),
                          (3, 6, ' '),
                          (4, 1, 'N'),
                          (4, 7, 'N'),
                          (5, 2, 'N')),
                'move2': ((3, 4, ' '),
                          (3, 3, ' '),
                          (3, 8, ' '),
                          (5, 4, 'N'),
                          (3, 7, 'N'),
                          (2, 4, 'N'))},
 'distance_1': {'swap0': ((1, 5, 'P'), (4, 6, 'X'), (1, 12, '0'), (1, 0, 'X')),
                'swap1': ((4, 6, 'B'), (5, 7, 'P'), (1, 0, 'B'), (5, 5, '0')),
                'swap2': ((4, 6, 'X'), (1, 12, 'P'), (1, 7, 'P'), (2, 6, '0'))},
 'outage_0': {'remove_ingredient': ((1, 8, 'W'),),
              'remove_pot': ((4, 2, 'W'),),
              'remove_serve': ((4, 4, 'W'),)},
 'outage_1': {'remove_ingredient': ((1, 10, 'W'),),
              'remove_pot': ((1, 0, 'W'),),
              'remove_serve': ((0, 5, 'W'),)},
 'split_0': {'block0': ((4, 1, 'W'),), 'block1': ((3, 1, 'W'),), 'block2': ((2, 2, 'W'),)},
 'split_1': {'block0': ((2, 5, 'W'),), 'block1': ((1, 2, 'W'),), 'block2': ((1, 3, 'W'),)}}
