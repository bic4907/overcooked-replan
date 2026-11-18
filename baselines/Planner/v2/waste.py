"""Where the time goes in recorded pool episodes (11-03): replay ``pool.py --record`` actions in the Python
simulator and count, per cell and per 75-step stretch, what each cook and each pot was doing.

    PYTHONPATH=. JAX_PLATFORMS=cpu python -m baselines.Planner.v2.waste --name py_greedy_fs_cur py_oracle_fs_cur

Per cook-step (two cooks, so 150 cook-steps per stretch): ``idle`` (did not move and changed nothing:
stay, bumped, or an interact without effect), ``move_empty`` / ``move_carry`` (moved, hands empty / full),
``act`` (picked or put something). Per stretch also: deliveries, pot-steps a pot is empty or part-filled
and not cooking while at least one cook's hands are empty (``pot_idle``), pot-steps a cooked soup waits
in the pot (``soup_wait``), counter puts and counter picks (``put_ctr`` / ``pick_ctr``), what each cook
holds at the step of the change into the stretch (``hands_in``), steps from the start of the stretch to
the first pot fill / plate on soup / delivery (``first_fill`` / ``first_soup`` / ``first_deliver``,
75 when none). Writes outputs/oracle/waste/<name>.json and prints per-cell and per-family summaries.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

OUT = Path("outputs/oracle")
FAMILY = {"palette_partition_1": "partition", "palette_partition_2": "partition", "palette_blackout_1": "outage",
          "palette_blackout_2": "outage", "palette_inversion_1": "distance", "palette_inversion_2": "distance"}


def held_name(v):
    from baselines.Planner.v2.sim import COOKED, PLATE

    if v == 0:
        return "-"
    if v & COOKED:
        return "dish"
    if v & PLATE:
        return "plate"
    return "ing"


def _rooms(static):
    """Room id per floor cell (-1 elsewhere): 4-connected components of the empty cells."""
    H, W = static.shape
    room = -np.ones((H, W), dtype=int)
    n = 0
    for y in range(H):
        for x in range(W):
            if static[y, x] != 0 or room[y, x] >= 0:
                continue
            stack = [(x, y)]
            room[y, x] = n
            while stack:
                cx, cy = stack.pop()
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nx, ny = cx + dx, cy + dy
                    if 0 <= nx < W and 0 <= ny < H and static[ny, nx] == 0 and room[ny, nx] < 0:
                        room[ny, nx] = n
                        stack.append((nx, ny))
            n += 1
    return room


def replay(set_name, setting, key, actions, episode=None):
    import jax

    from baselines.Planner.v2.pool import _env_of
    from baselines.Planner.v2.sim import COOKED, PLATE, POT

    env, sim, reset = _env_of(set_name, setting)
    _, js = reset(jax.random.PRNGKey(key)) if episode is None else reset(jax.random.PRNGKey(key), episode=episode)
    s = sim.from_jax(js)
    P = sim.period
    n_str = -(-sim.max_steps // P)
    rows = [dict(kitchen=None, deliveries=0, idle=[0, 0], move_empty=[0, 0], move_carry=[0, 0], act=[0, 0],
                 pot_idle=0, soup_wait=0, put_ctr=0, pick_ctr=0, hands_in=None, first_fill=P, first_soup=P,
                 first_deliver=P) for _ in range(n_str)]
    for t, a in enumerate(actions):
        k = s.step // P
        st = rows[k]
        if st["kitchen"] is None:
            st["kitchen"] = sim.names[s.layout_index].split(":")[-1]
            st["hands_in"] = [held_name(v) for v in s.inv]
            rooms = _rooms(s.static)
            n_rooms = int(rooms.max()) + 1
            st["rooms"] = n_rooms
            # a split kitchen: are the two cooks in different rooms when it starts?
            st["split_ok"] = (None if n_rooms < 2 else
                              int(rooms[s.pos[0][1], s.pos[0][0]] != rooms[s.pos[1][1], s.pos[1][0]]))
        pots = (s.static == POT)
        cooking = pots & (s.timer > 0)
        cooked = pots & ((s.items & COOKED) != 0)
        if any(v == 0 for v in s.inv):
            st["pot_idle"] += int(np.sum(pots & ~cooking & ~cooked))
        st["soup_wait"] += int(np.sum(cooked))
        before_pos = [tuple(p) for p in s.pos]
        before_inv = list(s.inv)
        before_items = s.items.copy()
        r = sim.step(s, a)
        rel = t - k * P
        if r > 0:
            st["deliveries"] += int(round(r / 20.0))
            st["first_deliver"] = min(st["first_deliver"], rel)
        for i in range(2):
            if s.inv[i] != before_inv[i]:
                st["act"][i] += 1
                if before_inv[i] == PLATE and s.inv[i] & COOKED:
                    st["first_soup"] = min(st["first_soup"], rel)
            elif tuple(s.pos[i]) != before_pos[i]:
                st["move_carry" if before_inv[i] else "move_empty"][i] += 1
            else:
                st["idle"][i] += 1
        # pot fills and counter traffic, read off the item grid
        for y, x in zip(*np.nonzero(s.items != before_items)):
            if s.static[y, x] == POT:
                if s.items[y, x] > before_items[y, x] and not (s.items[y, x] & COOKED):
                    st["first_fill"] = min(st["first_fill"], rel)
            elif s.static[y, x] != 0:
                if before_items[y, x] == 0:
                    st["put_ctr"] += 1
                elif s.items[y, x] == 0:
                    st["pick_ctr"] += 1
    return rows


def summarize(cells):
    keys = ["deliveries", "pot_idle", "soup_wait", "put_ctr", "pick_ctr", "first_fill", "first_soup", "first_deliver"]
    out = {}
    for k in keys:
        out[k] = float(np.mean([st[k] for st in cells]))
    for k in ("idle", "move_empty", "move_carry", "act"):
        out[k] = float(np.mean([sum(st[k]) for st in cells]))
    out["zero"] = float(np.mean([st["deliveries"] == 0 for st in cells]))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", nargs="+", required=True)
    p.add_argument("--base", type=int, default=1000)
    args = p.parse_args(argv)
    (OUT / "waste").mkdir(parents=True, exist_ok=True)
    for name in args.name:
        d = OUT / "pool_actions" / name
        result = {}
        for f in sorted(d.glob("*.json")):
            setting = next(st for st in ("plan_train_test", "plan_train", "plan_test", "fsnr_seen", "fsnr_all", "fs_seen", "fs_all", "pal_seen", "pal_unseen",
                                         "pal_all", "paf_seen", "paf_all", "paf_unseen") if f.stem.endswith("_" + st))
            set_name = f.stem[: -len(setting) - 1]
            eps = json.loads(f.read_text())
            from baselines.Planner.v2.settings import episode_of

            result[f"{setting}:{set_name}"] = [replay(set_name, setting, args.base + i, a, episode_of(setting, i))
                                               for i, a in enumerate(eps)]
        (OUT / "waste" / f"{name}.json").write_text(json.dumps(result))
        print(f"== {name}")
        hdr = ("cell", "deliv", "zero%", "idle", "mv_empty", "mv_carry", "act", "pot_idle", "soup_wait", "put", "pick",
               "1st_fill", "1st_soup", "1st_deliv")
        print(" ".join(f"{h:>9s}" for h in hdr))
        fam = {}
        for key, eps in result.items():
            flat = [st for ep in eps for st in ep]
            sm = summarize(flat)
            fam.setdefault((FAMILY[key.split(":")[1]], key.split(":")[0]), []).extend(flat)
            print(f"{key:>32s} " + " ".join(f"{sm[k]:9.2f}" for k in ("deliveries", "zero", "idle", "move_empty",
                  "move_carry", "act", "pot_idle", "soup_wait", "put_ctr", "pick_ctr", "first_fill", "first_soup",
                  "first_deliver")))
        print("-- per family (all stretches; per stretch: cook-steps of 150, pot-steps)")
        for (f_, nr), flat in sorted(fam.items()):
            sm = summarize(flat)
            print(f"{f_ + ' ' + nr:>32s} " + " ".join(f"{sm[k]:9.2f}" for k in (
                "deliveries", "zero", "idle", "move_empty", "move_carry", "act", "pot_idle", "soup_wait", "put_ctr",
                "pick_ctr", "first_fill", "first_soup", "first_deliver")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
