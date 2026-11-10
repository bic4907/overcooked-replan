"""The six family sets as redrawn 11-03 (user palette.txt, 17:02) as one sheet: rows = sets (labelled by family only), columns = kitchen A |
the four training changes B-E | the two test changes F, G. Changed cells (vs A) are outlined orange.
    python results/family_sets_1103/scripts/render_family_sets.py"""
import os, jax, numpy as np, jaxmarl
from PIL import Image, ImageDraw, ImageFont
from jaxmarl.viz.overcooked_v3_visualizer import OvercookedV3Visualizer
from jaxmarl.environments.overcooked_v3.layout_pools import PALETTE_UNSEEN
from jaxmarl.environments.overcooked_v3.palette_layout_data import palette_grids
OUT = "results/family_sets_1103/maps"; TILE = 40
vis = OvercookedV3Visualizer(tile_size=TILE, countdown_numbers=False)
font = ImageFont.truetype("DejaVuSans-Bold.ttf", 15)
big = ImageFont.truetype("DejaVuSans-Bold.ttf", 22)
env = jaxmarl.make("overcooked_v3", layout="palette_pool_all", layout_mode="periodic_schedule",
                   schedule_period=75, max_steps=450, random_agent_positions=False)
_, st = env.reset(jax.random.PRNGKey(0))
names = [p.name for p in env.dynamic_layout.phases]
statics = np.asarray(env.phase_static_objects)
cells = {}
for idx, name in enumerate(names):
    set_name, letter = name.split(":")
    img = np.asarray(vis._render_frame(env._install_phase_kitchen(st, jax.numpy.int32(idx)))).astype(np.uint8)
    cells[(set_name, letter)] = (idx, img)
sets = list(dict.fromkeys(n.split(":")[0] for n in names))
# Rows = sets, the two sets of a family one under the other beside one family name. Columns = kitchen A |
# the four seen changes | the two unseen ones, every kitchen centred in a slot as wide as the widest set
# (the pool pads every kitchen to 11 columns), so the vertical rules between the groups run straight.
gap, fam_gap, S, left = 10, 40, 56, 150
widths = {s: max(len(r) for k in palette_grids()[s].values() for r in k) * TILE for s in sets}
h = next(iter(cells.values()))[1].shape[0]; slot = max(widths.values())
y, ys = 0, {}
for i, s in enumerate(sets):
    if i:
        y += fam_gap if i % 2 == 0 else gap
    ys[s] = y; y += h
xs = [left] + [left + (1 + i) * (slot + gap) + S for i in range(4)] + [left + (5 + j) * (slot + gap) + 2 * S for j in range(2)]
sheet = Image.new("RGB", (xs[-1] + slot, y), (255, 255, 255))
d = ImageDraw.Draw(sheet)
for i in range(0, len(sets), 2):
    a, b = sets[i], sets[i + 1]
    name = {"split": "partition"}.get(a.split("_")[0], a.split("_")[0])
    d.text((left // 2 - 6, (ys[a] + ys[b] + h) // 2), name, fill=(0, 0, 0), font=big, anchor="mm")
for s in sets:
    order = ["A"] + [L for L in "BCDEFG" if L not in PALETTE_UNSEEN[s]] + list(PALETTE_UNSEEN[s])
    a_idx = cells[(s, "A")][0]; y0 = ys[s]
    for L, xslot in zip(order, xs):
        idx, img = cells[(s, L)]; x0 = xslot + (slot - widths[s]) // 2
        sheet.paste(Image.fromarray(img[:, :widths[s]]), (x0, y0))
        if L == "A":
            continue
        for yy, xx in zip(*np.nonzero(statics[a_idx] != statics[idx])):
            d.rectangle((x0 + xx * TILE, y0 + yy * TILE, x0 + (xx + 1) * TILE - 1, y0 + (yy + 1) * TILE - 1), outline=(255, 140, 0), width=3)
for x in (xs[1] - S // 2 - gap // 2, xs[5] - S // 2 - gap // 2):
    d.rectangle((x - 3, 0, x + 3, sheet.height), fill=(40, 40, 40))
M = 24  # white margin all round
framed = Image.new("RGB", (sheet.width + 2 * M, sheet.height + 2 * M), (255, 255, 255)); framed.paste(sheet, (M, M)); sheet = framed
os.makedirs(OUT, exist_ok=True); sheet.save(f"{OUT}/family_sets.png"); print(sheet.size)
