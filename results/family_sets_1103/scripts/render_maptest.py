"""Blackout 2 and its two map tests (11-06): one row per set, A | training changes B-E | test changes F, G, changed cells
outlined orange, under each kitchen what it removes and the alert-20 RNN points per 75-step stretch (SP / XP; train_test
plan, F and G of the test plan in brackets for the map tests). Reads data/eval_cache/maptest and data/rnn_per_kitchen.json.
    JAX_PLATFORMS=cpu PYTHONPATH=. python results/family_sets_1103/scripts/render_maptest.py"""
import gzip, json
from collections import defaultdict
import jax, numpy as np
from PIL import Image, ImageDraw, ImageFont
from jaxmarl.environments.overcooked_v3.layouts import Layout
from jaxmarl.environments.overcooked_v3.overcooked import OvercookedV3Base
from jaxmarl.environments.overcooked_v3.palette_layout_data import palette_grids
from jaxmarl.viz.overcooked_v3_visualizer import OvercookedV3Visualizer

HERE = "results/family_sets_1103"; TILE = 40
G = palette_grids(); NAMES = [f"{s}:{L}" for s, k in G.items() for L in k]
ROWS = [("outage_3_family", "현재 Blackout 2"), ("outage_3_maptest", "maptest: 위치 변경 없음 (C 접시 없음 학습, F 양파 없음 시험)"),
        ("outage_3_maptest_swap", "maptest swap: C·F 맞바꿈 (C 양파 없음 학습, F 접시 없음 시험)")]
WHAT = {"outage_3_family": dict(B="L:양파 R:접시", C="L:접시 R:양파*", D="L 빈 방", E="R 빈 방", F="L:양파* R:접시", G="L:접시 R:양파"),
        "outage_3_maptest": dict(B="접시 R→L", C="접시 없음", D="L 빈 방", E="L 자급", F="양파 없음", G="양파 R→L"),
        "outage_3_maptest_swap": dict(B="접시 R→L", C="양파 없음", D="L 빈 방", E="L 자급", F="접시 없음", G="양파 R→L")}


def kitchen_points(path):
    out = {}
    for t in ("SP", "XP"):
        kit = defaultdict(list)
        for p in json.load(gzip.open(path)):
            if p["pair_type"] != t:
                continue
            for e in p["agent_reward_episodes"]:
                rw, ph = np.asarray(e["team_rewards"][:450]), np.asarray(e["phase_indices"][:450])
                for k in range(6):
                    kit[NAMES[int(ph[75 * k + 5])].split(":")[1]].append(rw[75 * k:75 * k + 75].sum())
        out[t] = {L: float(np.mean(v)) for L, v in kit.items()}
    return out


pts = {"outage_3_family": json.load(open(f"{HERE}/data/rnn_per_kitchen.json"))["outage_3_family"]["alert-20"]}
import os
# every set is drawn; its points only once its evaluations are cached
for s in [r[0] for r in ROWS[1:] if os.path.exists(f"{HERE}/data/eval_cache/maptest/test/{r[0]}/agent_reward_episodes.json.gz")]:
    tt = kitchen_points(f"{HERE}/data/eval_cache/maptest/train_test/{s}/agent_reward_episodes.json.gz")
    te = kitchen_points(f"{HERE}/data/eval_cache/maptest/test/{s}/agent_reward_episodes.json.gz")
    pts[s] = {t: {**tt[t], **{f"{L}_test": te[t][L] for L in "FG"}} for t in ("SP", "XP")}

vis = OvercookedV3Visualizer(tile_size=TILE, countdown_numbers=False)


def render(rows):
    rows = [list(r) for r in rows]
    rows[1][1] = rows[1][4] = "A"
    lay = Layout.from_string("\n".join("".join(r) for r in rows).replace("O", "0"), possible_recipes=[[0, 0, 0]])
    _, st = OvercookedV3Base(layout=lay, max_steps=10).reset(jax.random.PRNGKey(0))
    return np.asarray(vis._render_frame(st)).astype(np.uint8)


F = "/usr/share/fonts/truetype/nanum/NanumSquareRoundB.ttf"
font, small, big = ImageFont.truetype(F, 15), ImageFont.truetype(F, 13), ImageFont.truetype(F, 19)
K = 7 * TILE; gap, S, left, head, lab = 12, 46, 20, 30, 44
xs = [left] + [left + (1 + i) * (K + gap) + S for i in range(4)] + [left + (5 + j) * (K + gap) + 2 * S for j in range(2)]
H = 44 + len(ROWS) * (head + K + lab + 20)
sheet = Image.new("RGB", (xs[-1] + K + 20, H), "white"); d = ImageDraw.Draw(sheet)
for x, t in ((xs[0], "A"), (xs[1], "학습 맵 B–E"), (xs[5], "시험 맵 F, G")):
    d.text((x, 10), t, fill="black", font=big)
y = 44
for s, title in ROWS:
    d.text((left, y + 4), title, fill=(40, 40, 40), font=font); y0 = y + head
    for L, x in zip("ABCDEFG", xs):
        sheet.paste(Image.fromarray(render(G[s][L])[:K, :K]), (x, y0))
        if L != "A":
            for yy in range(7):
                for xx in range(7):
                    if G[s]["A"][yy][xx] != G[s][L][yy][xx]:
                        d.rectangle((x + xx * TILE, y0 + yy * TILE, x + (xx + 1) * TILE - 1, y0 + (yy + 1) * TILE - 1),
                                    outline=(255, 140, 0), width=3)
            d.text((x + K // 2, y0 + K + 3), f"{L}: {WHAT[s][L]}" if WHAT[s][L] else L, fill="black", font=small, anchor="mt")
        key = "A0" if s == "outage_3_family" and L == "A" else L
        sp, xp = (pts[s]["SP"].get(key), pts[s]["XP"].get(key)) if s in pts else (None, None)
        txt = f"SP {sp:.0f} / XP {xp:.0f}" if sp is not None else ""
        if s in pts and L in "FG" and f"{L}_test" in pts[s]["SP"]:
            txt += f"  (test {pts[s]['SP'][L + '_test']:.0f}/{pts[s]['XP'][L + '_test']:.0f})"
        d.text((x + K // 2, y0 + K + 21), txt, fill=(90, 90, 90), font=small, anchor="mt")
    y = y0 + K + lab + 20
for x in (xs[1] - S // 2 - gap // 2, xs[5] - S // 2 - gap // 2):
    d.rectangle((x - 2, 36, x + 2, H), fill=(40, 40, 40))
sheet.save(f"{HERE}/maps/blackout2_maptest.png"); print(sheet.size)
