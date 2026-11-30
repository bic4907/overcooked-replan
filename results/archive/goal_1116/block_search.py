"""Blocks for the goal sets (11-16, user: corners, edges, knight_a only, with blocks). Blocks are whole 90-degree
orbits (so the four goals of a set stay equivalent), never on a goal or the centre A; the floor must stay connected.
Ranked by the detour they add: mean over the set's goals and over every start cell of shortest path - Manhattan."""
import itertools
from collections import deque
def rot(c, k=1):
    for _ in range(k):
        c = (6 - c[1], c[0])
    return c
ORB = {n: [rot(c, k) for k in range(4)] for n, c in
       {"corners": (1, 1), "edges": (3, 1), "inner": (2, 2), "near_mid": (3, 2), "knight_a": (2, 1), "knight_b": (4, 1)}.items()}
FLOOR = [(x, y) for y in range(1, 6) for x in range(1, 6)]
def bfs(free, src):
    d = {src: 0}; q = deque([src])
    while q:
        c = q.popleft()
        for n in ((c[0]+1, c[1]), (c[0]-1, c[1]), (c[0], c[1]+1), (c[0], c[1]-1)):
            if n in free and n not in d:
                d[n] = d[c] + 1; q.append(n)
    return d
out = {}
for goal in ("corners", "edges", "knight_a"):
    rows = []
    others = [o for o in ORB if o not in (goal, "near_mid")]   # near_mid would shut the centre in
    for r in (1, 2):
        for blk in itertools.combinations(others, r):
            walls = {c for o in blk for c in ORB[o]}
            free = set(FLOOR) - walls
            d0 = bfs(free, (3, 3))
            if len(d0) != len(free):
                continue
            det = []
            for g in ORB[goal]:
                dg = bfs(free, g)
                det += [dg[s] - abs(s[0]-g[0]) - abs(s[1]-g[1]) for s in free]
            rows.append((sum(det) / len(det), max(det), blk, len(free)))
    rows.sort(reverse=True)
    out[goal] = rows
    print("==", goal)
    for r in rows[:5]:
        print(f"  blocks {r[2]} mean detour {r[0]:.2f} max {r[1]} floor {r[3]}")
