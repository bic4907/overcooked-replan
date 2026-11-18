"""Six rectangular rooms (6-10 cells, 2 wide or 2 tall, user 11-16) round the centre pot (3, 3) of the 5 x 5 floor:
next to the pot, every two sharing a cell, each with >= 3 station spots; exhaustive, most spread first."""
import itertools
PC = (3, 3)
INNER = [(x, y) for y in range(1, 6) for x in range(1, 6) if (x, y) != PC]
S = set(INNER)
near = lambda c: [(c[0] + 1, c[1]), (c[0] - 1, c[1]), (c[0], c[1] + 1), (c[0], c[1] - 1)]
POT = set(near(PC))
def spots(cells):
    walls = {c for c in INNER if c not in cells and any(n in cells for n in near(c))}
    outside = S - cells - walls
    return [n for n in {n for c in cells for n in near(c)} if n not in cells and n != PC
            and not any(m in outside for m in near(n))]
rects = []
for w, h in [(2, 3), (3, 2), (2, 4), (4, 2), (2, 5), (5, 2)]:
    for x0 in range(1, 7 - w):
        for y0 in range(1, 7 - h):
            r = frozenset((x, y) for x in range(x0, x0 + w) for y in range(y0, y0 + h))
            if PC not in r and r & POT and len(spots(r)) >= 3:
                rects.append(r)
print("rectangles", len(rects))
best = []
for combo in itertools.combinations(rects, 6):
    if all(a & b for a, b in itertools.combinations(combo, 2)):
        union = len(frozenset().union(*combo))
        best.append((union, -max(len(a & b) for a, b in itertools.combinations(combo, 2)), combo))
best.sort(key=lambda t: (t[0], t[1]), reverse=True)
print("valid sets", len(best))
for union, negov, combo in best[:3]:
    print("cells covered", union, "max pair overlap", -negov, "common", sorted(frozenset.intersection(*combo)))
    rows = [[] for _ in range(7)]
    for s in sorted(combo, key=lambda s: (len(s), sorted(s))):
        g = [["." if (x, y) in S else ("P" if (x, y) == PC else "#") for x in range(7)] for y in range(7)]
        for x, y in s: g[y][x] = "R"
        for i in range(7): rows[i].append("".join(g[i]))
    print("\n".join("  ".join(r) for r in rows))
    print([sorted(s) for s in combo])
