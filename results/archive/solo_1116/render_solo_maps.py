"""The single-play kitchens (11-17, user: the toy in our own Overcooked v3, images redrawn in the game's look), as
render_family_sets.py draws the palette sets: rows = families, columns = kitchen A | seen changes B-E | unseen F, G;
cells changed from A outlined orange. One cook (the A in each grid), the three-onion soup.
Kitchens from results/solo_1116/solo_maps_draft.py.
    PYTHONPATH=. python results/solo_1116/render_solo_maps.py"""
import os, sys
import jax, numpy as np
from PIL import Image, ImageDraw, ImageFont
from jaxmarl.environments.overcooked_v3.layouts import Layout
from jaxmarl.environments.overcooked_v3.overcooked import OvercookedV3Base as OvercookedV3
from jaxmarl.viz.overcooked_v3_visualizer import OvercookedV3Visualizer

sys.path.insert(0, os.path.dirname(__file__))
import solo_maps_draft as m  # noqa: E402

OUT = os.path.dirname(__file__); TILE = 40
vis = OvercookedV3Visualizer(tile_size=TILE, countdown_numbers=False)
font = ImageFont.truetype("DejaVuSans-Bold.ttf", 15); big = ImageFont.truetype("DejaVuSans-Bold.ttf", 20)
FAMS = [("partition", m.split), ("blackout", m.outage), ("inversion", m.distance)]


def render(rows):
    grid = "\n".join("".join(r) for r in rows)
    env = OvercookedV3(layout=Layout.from_string(grid, possible_recipes=[[0, 0, 0]]), max_steps=450)
    _, st = env.reset(jax.random.PRNGKey(0))
    return np.asarray(vis._render_frame(st)).astype(np.uint8), np.asarray(st.grid[:, :, 0])


cells = {(f, L): render(k[L]) for f, k in FAMS for L in "ABCDEFG"}
h, w = next(iter(cells.values()))[0].shape[:2]
gap, S, left, top = 12, 40, 140, 40
xs = [left] + [left + (1 + i) * (w + gap) + S for i in range(4)] + [left + (5 + j) * (w + gap) + 2 * S for j in range(2)]
sheet = Image.new("RGB", (xs[-1] + w + 24, top + len(FAMS) * (h + gap) + 12), (255, 255, 255)); d = ImageDraw.Draw(sheet)
for j, lab in enumerate(["A (start)", "B", "C", "D", "E", "F (unseen)", "G (unseen)"]):
    d.text((xs[j] + w // 2, top // 2), lab, fill=(0, 0, 0), font=font, anchor="mm")
for i, (f, _) in enumerate(FAMS):
    y0 = top + i * (h + gap)
    d.text((left // 2, y0 + h // 2), f, fill=(0, 0, 0), font=big, anchor="mm")
    base = cells[(f, "A")][1]
    for L, x0 in zip("ABCDEFG", xs):
        img, static = cells[(f, L)]
        sheet.paste(Image.fromarray(img), (x0, y0))
        if L != "A":
            for yy, xx in zip(*np.nonzero(static != base)):
                d.rectangle((x0 + xx * TILE, y0 + yy * TILE, x0 + (xx + 1) * TILE - 1, y0 + (yy + 1) * TILE - 1),
                            outline=(255, 140, 0), width=3)
for x in (xs[1] - S // 2 - gap // 2, xs[5] - S // 2 - gap // 2):
    d.rectangle((x - 3, top - 8, x + 3, sheet.height), fill=(40, 40, 40))
sheet.save(os.path.join(OUT, "solo_maps.png")); print(sheet.size)
