"""Six 6-cell rooms in the 5 x 5 floor round the centre pot (3, 3): connected, next to the pot, every two sharing a
cell (a cook can wait in the shared cells for any change to any other), as compact and as spread as possible."""
import itertools, random
PC = (3, 3)
INNER = [(x, y) for y in range(1, 6) for x in range(1, 6) if (x, y) != PC]
NB = lambda c: [(c[0] + 1, c[1]), (c[0] - 1, c[1]), (c[0], c[1] + 1), (c[0], c[1] - 1)]
POT_NB = set(NB(PC))
# all connected 6-cell sets (grow from each cell)
shapes = set()
def grow(cur, frontier):
    if len(cur) == 6:
        shapes.add(frozenset(cur)); return
    for c in sorted(frontier):
        if c <= max(cur) and False:
            continue
        nc = cur | {c}
        nf = (frontier | {n for n in NB(c) if n in INNER_S}) - nc
        key = frozenset(nc)
        if key in seen: continue
        seen.add(key); grow(nc, nf)
INNER_S = set(INNER); seen = set()
for c in INNER:
    grow(frozenset([c]), {n for n in NB(c) if n in INNER_S})
def bbox(s):
    xs = [c[0] for c in s]; ys = [c[1] for c in s]
    return (max(xs) - min(xs) + 1) * (max(ys) - min(ys) + 1)
cand = [s for s in shapes if s & POT_NB and bbox(s) <= 8]   # compact: 3x2 / 2x3 / 3x3-bbox minus some, 2x4
print("shapes", len(shapes), "compact & next to pot", len(cand))
best = None
random.seed(0)
for it in range(200000):
    pick = []
    pool = cand[:]
    random.shuffle(pool)
    for s in pool:
        if all(s & t for t in pick):
            pick.append(s)
            if len(pick) == 6: break
    if len(pick) < 6: continue
    union = len(frozenset().union(*pick))
    maxov = max(len(a & b) for a, b in itertools.combinations(pick, 2))
    core = len(frozenset.intersection(*pick))
    score = (union, -core, -maxov, -sum(bbox(s) for s in pick))
    if best is None or score > best[0]:
        best = (score, pick)
print("best score (union, -common, -max pair overlap, -bbox sum):", best[0])
for s in best[1]:
    g = [["." if (x, y) in INNER_S else ("P" if (x, y) == PC else "#") for x in range(7)] for y in range(7)]
    for x, y in s: g[y][x] = "R"
    print("bbox", bbox(s), sorted(s)); print("\n".join("".join(r) for r in g))

# second search: as many plain rectangles (bbox 6) as possible, then spread
best = None
for it in range(200000):
    pool = cand[:]; random.shuffle(pool); pick = []
    for s in pool:
        if all(s & t for t in pick):
            pick.append(s)
            if len(pick) == 6: break
    if len(pick) < 6: continue
    rects = sum(bbox(s) == 6 for s in pick)
    score = (rects, -sum(bbox(s) for s in pick), len(frozenset().union(*pick)))
    if best is None or score > best[0]: best = (score, pick)
print("\nRECT-FIRST best (rects, -bbox sum, union):", best[0], "common", sorted(frozenset.intersection(*best[1])))
rows = [[] for _ in range(7)]
for s in best[1]:
    g = [["." if (x, y) in INNER_S else ("P" if (x, y) == PC else "#") for x in range(7)] for y in range(7)]
    for x, y in s: g[y][x] = "R"
    for i in range(7): rows[i].append("".join(g[i]))
print("\n".join("  ".join(r) for r in rows))
