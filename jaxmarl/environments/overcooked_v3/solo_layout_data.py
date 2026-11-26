"""The one-cook kitchens of 11-17 (user; drawn in ``results/solo_1116/solo_maps_draft.py`` / ``solo_maps.png``): three
sets built from the palette's first map of each family, every kitchen 7 x 7, A then the training changes B-E and the
test changes F, G, one cook.

- solo_split: partition 1 (``split_2_family``) A, open; each change adds a full vertical wall (middle column) or a full
  horizontal one (middle row) with a single door at one end or in the middle. Test (user 11-17, drawn with
  default_rng(1117)): F the horizontal wall with the door on the right, G the vertical wall with the door in the middle.
- solo_outage: blackout 1 (``outage_2_family``) as it is, its own changes.
- solo_distance: inversion 1 (``distance_2_family``) without the wall at the bottom of the centre column (3, 5), so the
  cook can go round to the other side; its own changes.

The cook starts on ``SOLO_STARTS`` in A.
"""

from jaxmarl.environments.overcooked_v3.palette_layout_data import palette_grids, palette_splits

SOLO_STARTS = {"solo_split": (1, 4), "solo_outage": (1, 1), "solo_distance": (1, 1)}
SOLO_TRAIN = ("B", "C", "D", "E")
SOLO_TEST = ("F", "G")


def _put(rows, cells, char):
    grid = [list(row) for row in rows]
    for x, y in cells:
        grid[y][x] = char
    return ["".join(row) for row in grid]


def solo_grids():
    """Set name -> {letter: list of rows}, A first, B-G after (F, G the test changes)."""
    palette = palette_grids()
    for family in ("outage_2_family", "distance_2_family"):
        if palette_splits()[family] != (SOLO_TRAIN, SOLO_TEST):
            raise ValueError(f"{family}: the solo sets expect training changes B-E and test changes F, G")
    split_a = palette["split_2_family"]["A"]
    vertical = [(3, y) for y in range(1, 6)]
    horizontal = [(x, 3) for x in range(1, 6)]

    def walled(wall, door):
        return _put(split_a, [cell for cell in wall if cell != door], "W")

    split = {"A": split_a,
             "B": walled(vertical, (3, 1)),     # vertical wall, door at the top
             "C": walled(vertical, (3, 5)),     # vertical wall, door at the bottom
             "D": walled(horizontal, (1, 3)),   # horizontal wall, door on the left
             "E": walled(horizontal, (3, 3)),   # horizontal wall, door in the middle
             "F": walled(horizontal, (5, 3)),   # test: horizontal wall, door on the right
             "G": walled(vertical, (3, 3))}     # test: vertical wall, door in the middle
    outage = dict(palette["outage_2_family"])
    distance = {letter: _put(rows, [(3, 5)], " ") for letter, rows in palette["distance_2_family"].items()}
    return {"solo_split": split, "solo_outage": outage, "solo_distance": distance}


def solo_splits():
    """Set name -> (training letters, test letters)."""
    return {name: (SOLO_TRAIN, SOLO_TEST) for name in SOLO_STARTS}
