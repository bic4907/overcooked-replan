"""Planning mazes for the goal sets (11-16, user: still path-finding, but maps that check for real planning).
9 x 9 grid (7 x 7 floor), centre A (4, 4). Blocks are whole 90-degree orbits (a set's four goals stay equivalent);
the floor stays connected and at least 65 % open. Ranked by how often walking straight at the goal fails: a greedy
walker (always a step that brings it closer, never one that does not) gets stuck -- the share of (start, goal)
pairs where it cannot reach the goal -- then by the mean detour (shortest path over Manhattan)."""
import itertools, json
from collections import deque
N, C = 9, (4, 4)
def rot(c, k=1):
    for _ in range(k):
        c = (N - 1 - c[1], c[0])
    return c
FLOOR = [(x, y) for y in range(1, N - 1) for x in range(1, N - 1)]
orbits, seen = [], set()
for c in FLOOR:
    if c == C or c in seen: continue
    o = [rot(c, k) for k in range(4)]; seen |= set(o); orbits.append(o)
near = lambda c: [(c[0]+1, c[1]), (c[0]-1, c[1]), (c[0], c[1]+1), (c[0], c[1]-1)]
def bfs(free, s):
    d = {s: 0}; q = deque([s])
    while q:
        c = q.popleft()
        for n in near(c):
            if n in free and n not in d: d[n] = d[c] + 1; q.append(n)
    return d
def greedy_ok(free, s, g):
    # can a walker that only ever steps closer (Manhattan) reach g from s? (search over its choices)
    st, vis = [s], {s}
    while st:
        c = st.pop()
        if c == g: return True
        for n in near(c):
            if n in free and n not in vis and abs(n[0]-g[0]) + abs(n[1]-g[1]) < abs(c[0]-g[0]) + abs(c[1]-g[1]):
                vis.add(n); st.append(n)
    return False
GOALS = {"corners": (1, 1), "edges": (4, 1), "knight": (2, 1)}
res = {}
for name, g0 in GOALS.items():
    gorb = [rot(g0, k) for k in range(4)]
    cand = [o for o in orbits if not set(o) & set(gorb) and not set(o) & set(near(C))]
    best = []
    for r in range(1, 6):
        for blk in itertools.combinations(cand, r):
            walls = {c for o in blk for c in o}
            free = set(FLOOR) - walls
            if len(free) < 0.65 * len(FLOOR): continue
            if len(bfs(free, C)) != len(free): continue
            pairs = [(s, g) for g in gorb for s in free if s != g]
            stuck = sum(not greedy_ok(free, s, g) for s, g in pairs) / len(pairs)
            det = sum(bfs(free, g)[s] - abs(s[0]-g[0]) - abs(s[1]-g[1]) for s, g in pairs) / len(pairs)
            best.append((round(stuck, 3), round(det, 2), len(free), sorted(walls)))
    best.sort(reverse=True)
    res[name] = {"goals": gorb, "top": best[:3]}
    print(name, [(b[0], b[1], b[2]) for b in best[:3]])
json.dump(res, open("maze_search.json", "w"))
