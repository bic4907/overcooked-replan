"""Draft single-agent kitchens (11-16): split / outage / distance, A + seen B-E + unseen F, G. Checks every kitchen:
closed border, one connected floor (the agent can reach every room), and for each station type the cells the agent
can use; for split, which rooms hold a full set (O, B, P, X)."""
STATIONS = "OBPX"


def grid(rows):
    return [list(r) for r in rows]


def show(g):
    return ["".join(r) for r in g]


def put(g, cells, ch):
    g = [r[:] for r in g]
    for x, y in cells:
        g[y][x] = ch
    return g


def floor(g):
    return {(x, y) for y, r in enumerate(g) for x, c in enumerate(r) if c in " A"}


def rooms(g, walls_extra=()):
    fl = floor(g) - set(walls_extra)
    seen, out = set(), []
    for c in sorted(fl):
        if c in seen:
            continue
        st, room = [c], set()
        seen.add(c)
        while st:
            x, y = st.pop(); room.add((x, y))
            for n in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if n in fl and n not in seen:
                    seen.add(n); st.append(n)
        out.append(room)
    return out


def usable(g, room):
    """station type -> cells next to the room"""
    out = {s: set() for s in STATIONS}
    for x, y in room:
        for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if 0 <= ny < len(g) and 0 <= nx < len(g[0]):
                c = g[ny][nx].replace("0", "O").replace("1", "O")
                if c in out:
                    out[c].add((nx, ny))
    return out


def check(name, g, door_cells=()):
    h, w = len(g), len(g[0])
    border = [(x, y) for y in range(h) for x in range(w) if x in (0, w - 1) or y in (0, h - 1)]
    assert all(g[y][x] not in " A" for x, y in border), f"{name}: floor on border"
    rs = rooms(g)
    agent = next((x, y) for y, r in enumerate(g) for x, c in enumerate(r) if c == "A")
    mine = next(r for r in rs if agent in r)
    if "split" in name:
        mine = max(rs, key=lambda r: sum(bool(c) for c in usable(g, r).values()))
    # distance: the half the cook cannot reach yet is allowed; everywhere else one connected floor
    assert len(rs) == 1 or "distance" in name or "split" in name, f"{name}: {len(rs)} disconnected floor parts"
    if "split" in name and len(rs) > 1:
        full = [r for r in rs if all(usable(g, r)[s] for s in STATIONS)]
        assert len(full) == 1, f"{name}: {len(full)} full parts"
        leak = {s: c for r in rs if r is not full[0] for s, c in usable(g, r).items() if c and s != "P"}
        assert not leak, f"{name}: stations usable outside the room {leak}"
        return {"parts": len(rs), "room_cells": len(full[0])}
    u = usable(g, mine)
    missing = [s for s in STATIONS if not u[s]]
    assert not missing or "outage" in name, f"{name}: no usable {missing}"
    # rooms with the doors shut (split): which hold a full set
    if door_cells:
        sub = rooms(g, door_cells)
        full = [sorted(r)[0] for r in sub if all(usable(g, r)[s] for s in STATIONS)]
        assert len(full) == 1, f"{name}: full rooms {full}"
        size = [len(r | set(door_cells)) for r in sub if sorted(r)[0] in full][0]
        outside = [r for r in sub if sorted(r)[0] not in full]
        leak = {s: c for r in outside for s, c in usable(g, r).items() if c}
        assert not leak, f"{name}: stations usable outside the room {leak}"
        return {"rooms": len(sub), "room_cells_with_door": size}
    out = {"off": missing} if missing else {}
    if len(rs) > 1:
        out["parts"] = len(rs)
    return out


def report(family, kitchens, doors=None):
    print(f"===== {family}")
    for k, g in kitchens.items():
        info = check(f"{family}:{k}", g, (doors or {}).get(k, ()))
        print(f"-- {k} {info}")
        print("\n".join(show(g)))


# Every kitchen 7 x 7, the size of the palette sets (user 11-16: map size unified).
# ---------------- split (11-17, user): back to the palette's partition 1, one cook; each change adds a full vertical
# wall (the middle column) or a full horizontal one (the middle row) with a single door, at one of three places.
# Unseen: one end door and one middle door, sampled (below).
import sys as _sys0
_sys0.path.insert(0, "/home/cilab/Projects/Py/overcooked-replan")
from jaxmarl.environments.overcooked_v3.palette_layout_data import palette_grids as _pg0  # noqa: E402

SA = put(grid(_pg0()["split_2_family"]["A"]), [(1, 4)], "A")
VWALL = [(3, y) for y in range(1, 6)]
HWALL = [(x, 3) for x in range(1, 6)]


def walled(wall, door):
    g = put(SA, [c for c in wall if c != door], "W")
    if g[4][1] != "A":
        g = put(g, [(1, 4)], "A") if g[4][1] == " " else g
    return g


# 11-17 (user): the unseen pair sampled -- one end door and one middle door, one horizontal wall and one vertical
# (numpy default_rng(1117): the end door's wall drawn, then its side; the middle door on the other wall): H-right, V-mid
split = {"A": SA,
         "B": walled(VWALL, (3, 1)),   # vertical wall, door at the top
         "C": walled(VWALL, (3, 5)),   # vertical wall, door at the bottom
         "D": walled(HWALL, (1, 3)),   # horizontal wall, door on the left
         "E": walled(HWALL, (3, 3)),   # horizontal wall, door in the middle
         "F": walled(HWALL, (5, 3)),   # unseen: horizontal wall, door on the right (an end door)
         "G": walled(VWALL, (3, 3))}   # unseen: vertical wall, door in the middle
split_doors = {}

# ---------------- outage / distance: the palette's first map of each family (11-16 user: "map 0" of the new maps) ------
import sys as _sys
_sys.path.insert(0, "/home/cilab/Projects/Py/overcooked-replan")
from jaxmarl.environments.overcooked_v3.palette_layout_data import palette_grids as _pg  # noqa: E402

_G = _pg()
# blackout 1 (outage_2_family) as it is, its own changes B-E seen, F, G unseen; one cook
outage = {L: grid(rows) for L, rows in _G["outage_2_family"].items()}
outage = {L: put(g, [(1, 1)], "A") for L, g in outage.items()}
# inversion 1 (distance_2_family) without the wall at the bottom of the centre column (3, 5), so one cook can go
# round to the other side; its own changes B-E seen, F, G unseen
distance = {L: put(grid(rows), [(3, 5)], " ") for L, rows in _G["distance_2_family"].items()}
distance = {L: put(g, [(1, 1)], "A") for L, g in distance.items()}

if __name__ == "__main__":
    report("split", split, split_doors)
    report("outage", outage)
    report("distance", distance)
