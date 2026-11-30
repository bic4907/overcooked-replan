"""The map sets of 10-27 (user, ``palette.txt``): six kitchens A, each with six
changed kitchens B-G of its family, written in the palette's text form.

The user (10-27): an episode starts in A and moves to the changed kitchens
and back, A-B-A-C-A-D, repeats allowed (A-B-A-B-A-C); two of the six changes of
every set are drawn once and kept out of training (the unseen changes).

Copied from ``palette.txt`` as the user fixed it (last edit 17:53: partition 1's A lost its centre wall, blackout 1 gained a
row and inversion 1 lost one, so every kitchen is 7 rows). No set places agents or a recipe display: the agents' starting cells
are chosen in ``layout_pools`` and every kitchen plays the three-onion soup.

Inversion 2 replaced (11-02 18:22, user's palette.txt): a 7 x 7 kitchen of two rooms split by a centre wall, pot
above and window below the wall; its changes add two wall bars and move the four stations round.

Every set redrawn (11-03 16:39, user's palette.txt): the palette now parts each set's changes itself -- B-E above the
line of slashes are the training changes, F and G below it the test changes (no more drawn held-out pair).
Blackout 1 and 2 changed again at 17:02 and 17:07 (user: to tune their difficulty).

Two Blackout 2 map tests added (11-06, user, projects ``*_maptest``): Blackout 2's A with the same cells of B-G
turned off but nothing moved, so the six changes are the six pairs of its four stations (C: no plates, F: no
onions) -- set 7 as is, set 8 with C and F trading places (no onions trained, no plates tested). Appended after
the six sets so their phase indices stay as they were.
Since 11-06 the parser and the evaluation plans also take a set's own split (any number of changes). (The user's two
new maps of 11-06, sets 9 and 10, were tried as Blackout 2 and dropped on 11-10: Blackout 2 stays set 4.)
"""

import re

PALETTE_TEXT = """
1. partition 1
WOWWWBW
W     W
W     W
W     W
W     W
W     W
WXWWWPW

to

WOWWWBW
W  W  W
W  W  W
W  WWWW
W     W
W     W
WXWWWPW

WOWWWBW
W  W  W
W  W  W
W  W  W
W  W  W
W  W  W
WXWWWPW

WOWWWBW
W  W  W
W  W  W
WWWW  W
W     W
W     W
WXWWWPW

WOWWWBW
W     W
W     W
W  WWWW
W  W  W
W  W  W
WXWWWPW

///////

WOWWWBW
W     W
W     W
WWWWWWW
W     W
W     W
WXWWWPW

WOWWWBW
W     W
W     W
WWWW  W
W  W  W
W  W  W
WXWWWPW


2. partition 2
WOWWWWW
W   WWW
W   BWW
W     W
WWP   W
WWW   W
WWWWWXW

to

WOWWWWW
W   WWW
WWWWBWW
W     W
WWP   W
WWW   W
WWWWWXW

WOWWWWW
W   WWW
W   BWW
WWWWWWW
WWP   W
WWW   W
WWWWWXW

WOWWWWW
W   WWW
W   BWW
W   W W
WWP W W
WWW W W
WWWWWXW

WOWWWWW
W  WWWW
W  WBWW
W  W  W
WWPW  W
WWWW  W
WWWWWXW

///////

WOWWWWW
W W WWW
W W BWW
W W   W
WWP   W
WWW   W
WWWWWXW

WOWWWWW
W   WWW
W   BWW
W     W
WWPWWWW
WWW   W
WWWWWXW


3. Blackout 1
WWWWWWW
B     O
WWW WWW
P     X
WWW WWW
O     B
WWWWWWW

to

WWWWWWW
W     W
WWW WWW
P     X
WWW WWW
O     B
WWWWWWW

WWWWWWW
B     W
WWW WWW
P     X
WWW WWW
W     B
WWWWWWW

WWWWWWW
W     O
WWW WWW
P     X
WWW WWW
W     B
WWWWWWW

WWWWWWW
B     W
WWW WWW
P     X
WWW WWW
O     W
WWWWWWW

//////

WWWWWWW
W     O
WWW WWW
P     X
WWW WWW
O     W
WWWWWWW

WWWWWWW
B     O
WWW WWW
P     X
WWW WWW
W     W
WWWWWWW



4. Blackout 2
WBWWWOW
W  W  W
W  W  W
P  W  X
W  W  W
W  W  W
WOWWWBW
to

WWWWWWW
W  W  W
W  W  W
P  W  X
W  W  W
W  W  W
WOWWWBW

WWWWWOW
W  W  W
W  W  W
P  W  X
W  W  W
W  W  W
WBWWWWW

WWWWWOW
W  W  W
W  W  W
P  W  X
W  W  W
W  W  W
WWWWWBW

WBWWWWW
W  W  W
W  W  W
P  W  X
W  W  W
W  W  W
WOWWWWW

///////

WOWWWWW
W  W  W
W  W  W
P  W  X
W  W  W
W  W  W
WWWWWBW

WBWWWOW
W  W  W
W  W  W
P  W  X
W  W  W
W  W  W
WWWWWWW


5. inversion 1
WWWWWWW
W  O  W
W  B  W
W  P  W
W  X  W
W  W  W
WWWWWWW

to

WWWWWWW
W  OW W
W  BW W
W WP  W
W WX  W
W  W  W
WWWWWWW

WWWWWWW
W  OW W
W WB  W
W  PW W
W WX  W
W  W  W
WWWWWWW

WWWWWWW
W  OW W
W WB  W
W WP  W
W  XW W
W  W  W
WWWWWWW

WWWWWWW
W WO  W
W  BW W
W  PW W
W WX  W
W  W  W
WWWWWWW

///////

WWWWWWW
W WO  W
W  BW W
W WP  W
W  XW W
W  W  W
WWWWWWW

WWWWWWW
W WO  W
W WB  W
W  PW W
W  XW W
W  W  W
WWWWWWW

6. inversion 2

WWWWWWW
W  P  W
W  W  W
B  W  O
W  W  W
W  X  W
WWWWWWW

to

WWWWWWW
W  P  W
W WWW W
B  W  O
W WWW W
W  X  W
WWWWWWW

WWWWWWW
W  P  W
W WWW W
O  W  B
W WWW W
W  X  W
WWWWWWW

WWWWWWW
W  P  W
W WWW W
X  W  O
W WWW W
W  B  W
WWWWWWW

WWWWWWW
W  P  W
W WWW W
B  W  X
W WWW W
W  O  W
WWWWWWW

///////

WWWWWWW
W  P  W
W WWW W
O  W  X
W WWW W
W  B  W
WWWWWWW

WWWWWWW
W  P  W
W WWW W
X  W  B
W WWW W
W  O  W
WWWWWWW


7. Blackout 2 maptest
WBWWWOW
W  W  W
W  W  W
P  W  X
W  W  W
W  W  W
WOWWWBW

to

WWWWWWW
W  W  W
W  W  W
P  W  X
W  W  W
W  W  W
WOWWWBW

WWWWWOW
W  W  W
W  W  W
P  W  X
W  W  W
W  W  W
WOWWWWW

WWWWWOW
W  W  W
W  W  W
P  W  X
W  W  W
W  W  W
WWWWWBW

WBWWWWW
W  W  W
W  W  W
P  W  X
W  W  W
W  W  W
WOWWWWW

///////

WBWWWWW
W  W  W
W  W  W
P  W  X
W  W  W
W  W  W
WWWWWBW

WBWWWOW
W  W  W
W  W  W
P  W  X
W  W  W
W  W  W
WWWWWWW


8. Blackout 2 maptest swap
WBWWWOW
W  W  W
W  W  W
P  W  X
W  W  W
W  W  W
WOWWWBW

to

WWWWWWW
W  W  W
W  W  W
P  W  X
W  W  W
W  W  W
WOWWWBW

WBWWWWW
W  W  W
W  W  W
P  W  X
W  W  W
W  W  W
WWWWWBW

WWWWWOW
W  W  W
W  W  W
P  W  X
W  W  W
W  W  W
WWWWWBW

WBWWWWW
W  W  W
W  W  W
P  W  X
W  W  W
W  W  W
WOWWWWW

///////

WWWWWOW
W  W  W
W  W  W
P  W  X
W  W  W
W  W  W
WOWWWWW

WBWWWOW
W  W  W
W  W  W
P  W  X
W  W  W
W  W  W
WWWWWWW

"""

# Set number in the palette -> pool map name. 11-02 (user): the palette kitchens are each
# family's maps 2 and 3 (maps 0 and 1 are split_0/1, outage_0/1, distance_0/1), named
# with _family so the older single kitchens split_2, outage_2/3, distance_2 keep theirs.
PALETTE_SET_NAMES = {
    1: "split_2_family",
    2: "split_3_family",
    3: "outage_2_family",
    4: "outage_3_family",
    5: "distance_2_family",
    6: "distance_3_family",
    7: "outage_3_maptest",
    8: "outage_3_maptest_swap",
}
PALETTE_SET_FAMILIES = {
    "split_2_family": "partition",
    "split_3_family": "partition",
    "outage_2_family": "blackout",
    "outage_3_family": "blackout",
    "distance_2_family": "inversion",
    "distance_3_family": "inversion",
    "outage_3_maptest": "blackout",
    "outage_3_maptest_swap": "blackout",
}
PALETTE_LETTERS = ("A", "B", "C", "D", "E", "F", "G")


def _parse(text):
    """Pool map name -> (kitchens, number of kitchens before the line of slashes)."""
    sets, current, grid = {}, None, []

    def flush():
        nonlocal grid
        if grid:
            current[0].append(grid)
            grid = []

    for line in text.split("\n"):
        header = re.match(r"^(\d+)\. ", line)
        if header:
            flush()
            current = sets.setdefault(PALETTE_SET_NAMES[int(header.group(1))], [[], None])
        elif line.strip() in ("", "to") or set(line.strip()) <= {"/", "\\"} and line.strip():
            # 11-03: a line of slashes parts a set's training changes (B-E)
            # from its test changes (F, G); 11-06: or of backslashes.
            flush()
            if line.strip() not in ("", "to"):
                current[1] = len(current[0])
        else:
            grid.append(line)
    flush()
    return sets


def palette_grids(text=PALETTE_TEXT):
    """Pool map name -> {letter: list of rows}, A first, then the changes in
    the palette's order (B-G for the six sets of 11-03; 11-06: a set may have
    fewer, its letters running on from B)."""
    out = {}
    for name, (grids, _) in _parse(text).items():
        if not 3 <= len(grids) <= len(PALETTE_LETTERS):
            raise ValueError(f"{name}: {len(grids)} kitchens, expected A and 2-6 changes")
        out[name] = dict(zip(PALETTE_LETTERS, grids))
    return out


def palette_splits(text=PALETTE_TEXT):
    """Pool map name -> (training letters, test letters): the changes above
    and below the set's line of slashes (11-06; B-E and F, G for the six sets)."""
    out = {}
    for name, (grids, cut) in _parse(text).items():
        if cut is None:
            raise ValueError(f"{name}: no line of slashes parting training and test changes")
        letters = PALETTE_LETTERS[1:len(grids)]
        out[name] = (letters[:cut - 1], letters[cut - 1:])
    return out
