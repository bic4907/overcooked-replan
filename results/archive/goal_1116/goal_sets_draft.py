"""Draft goal sets (11-16, user): a single-agent 7 x 7 grid (5 x 5 floor), reward +1 on reaching the visible goal,
then the agent is put on a random free cell. Each set: the start goal A, three seen goals (training changes) and one
unseen goal (test change), one fixed combination per set (user). Coordinates (x, y), floor 1..5."""
# 11-16 (user): seen and unseen symmetric -- the unseen goal is a seen goal turned by 90 degrees round the centre, so it
# is as far from A (the centre) and as hard. Each set is one 4-cell orbit of the 90-degree turn (3 seen, 1 unseen); the
# 5 x 5 floor round the centre has exactly six such orbits, so six sets, and since the orbits share no cell, no goal
# unseen in one set is trained in another (one policy over all sets). The unseen cell walks round the four corners'
# directions from set to set so no side is held out more than the others.
def _rot(c, k=1):  # k times 90 degrees clockwise round the centre (3, 3)
    for _ in range(k):
        c = (6 - c[1], c[0])
    return c


_SEEDS = {"corners": (1, 1), "edges": (3, 1), "knight_a": (2, 1)}   # 11-16 (user): these three only
# 11-16 (user): blocks, a different maze per set, and few of them so the ways stay open: one 90-degree orbit of four
# cells per set (so a set's four goals stay equivalent), never on a goal or the centre, floor connected
# (results/goal_1116/block_search.py; detour = shortest path over Manhattan, mean over start cells and goals).
BLOCKS = {"corners": [_rot((3, 1), k) for k in range(4)],    # the edge middles (detour 0.38)
          "edges": [_rot((4, 1), k) for k in range(4)],      # knight_b ring (0.10)
          "knight_a": [_rot((2, 2), k) for k in range(4)]}   # the inner diagonal cells (0.19)
SETS = {}
for _i, (_name, _c) in enumerate(_SEEDS.items()):
    _orbit = [_rot(_c, k) for k in range(4)]
    _u = _orbit[(_i + 2) % 4]           # the held-out turn moves on with each set
    SETS[_name] = {"A": (3, 3), "seen": [c for c in _orbit if c != _u], "unseen": _u, "blocks": BLOCKS[_name]}
_seen = {c for s in SETS.values() for c in s["seen"]}
assert not _seen & {s["unseen"] for s in SETS.values()}, "an unseen goal is trained in another set"
assert all(not set(s["blocks"]) & set(s["seen"] + [s["unseen"], s["A"]]) for s in SETS.values()), "block on a goal"


if __name__ == "__main__":
    from PIL import Image, ImageDraw, ImageFont
    T, gap = 30, 26
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", 12); big = ImageFont.truetype("DejaVuSans-Bold.ttf", 14)
    img = Image.new("RGB", (len(SETS) * (7 * T + gap) + gap, 7 * T + 60), "white"); d = ImageDraw.Draw(img)
    for i, (name, s) in enumerate(SETS.items()):
        x0 = gap + i * (7 * T + gap); y0 = 30
        d.text((x0 + 2 * T, 6), name, fill="black", font=big)
        for y in range(7):
            for x in range(7):
                wall = x in (0, 6) or y in (0, 6) or (x, y) in s.get("blocks", ())
                r = (x0 + x * T, y0 + y * T, x0 + (x + 1) * T - 1, y0 + (y + 1) * T - 1)
                d.rectangle(r, fill=(150, 150, 150) if wall else (245, 240, 225))
                lab, colr = None, None
                if (x, y) == s["A"]: lab, colr = "A", (90, 140, 230)
                elif (x, y) in s["seen"]: lab, colr = "S", (120, 200, 120)
                elif (x, y) == s["unseen"]: lab, colr = "U", (240, 120, 0)
                if lab:
                    d.rectangle(r, fill=colr); d.text((r[0] + 10, r[1] + 8), lab, fill="white", font=font)
    d.text((gap, 7 * T + 38), "A = start goal (blue), S = seen goals (green), U = unseen goal (orange)", fill="black", font=font)
    img.save("goal_sets_draft.png")
