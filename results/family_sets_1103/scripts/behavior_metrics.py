"""Behaviour metrics of the palette 1103 policies around a kitchen change (11-10), from the step records of
behavior_rollouts.py. Per change (the step where the phase moves on), over the 75 steps that follow:
  split      Partition: the change parts the floor into rooms that each hold a station; 1 if the two agents stand in
             different rooms (they cannot cross later, so this is decided where they stood when the wall came up)
  handoff    items one agent put on a counter that the other agent picked up, per change
  stock      Blackout: at the change, onions / plates within reach of the rooms that just lost every pile of that kind
             (held by an agent standing there, or on a counter beside them) -- a room that still has such a pile, or a
             change that only moves a pile, does not count (deprived(); 11-10, user: after the change this can only fall,
             unless the other room hands some over)
  dead_face  Blackout: steps an agent faces a station cell that the change turned into plain wall (walks to what is gone)
  path_eff   onion and soup carries (from picking the item up to putting it down -- pot, window or a counter): the
             shortest walk to the cell it was put on, plus the put-down step, over the steps it took (1 = straight there);
             carries that span a change are left out, plate carries too (they wait at the pot for the soup)
  stay       share of the agents' actions that were "stay" (needs the action record)
  near_pick  share of pile pickups (onion, plate) made by the agent that was nearer the pile, by walking distance, when
             the picker last had empty hands -- the division of labour following the kitchen (Inversion swaps it)
Printed per method / condition / plan / set and pair type, and written to data/behavior/metrics.json; under "per_pair"
(11-26, for tests over pairs) each pair's mean of the per-change metrics, {metric: {"i-j": [mean, n]}}.
Methods: rnn, fcp (behavior_rollouts.py), single_ippo (the single-kitchen specialists, single_kitchen_eval.py --record).
    python results/family_sets_1103/scripts/behavior_metrics.py"""
import glob, json, os
from collections import defaultdict, deque

import numpy as np

HERE = "results/family_sets_1103"; ROOT = os.path.join(HERE, "data", "behavior")
EMPTY, WALL, GOAL, POT, PLATE_PILE, ONION_PILE = 0, 1, 4, 5, 8, 9
ONION, PLATE = 4, 1
DIRS = np.array([(0, -1), (0, 1), (1, 0), (-1, 0)])  # UP DOWN RIGHT LEFT as (dx, dy)
KINDS = {"onion": lambda s: s >= ONION_PILE, "plate": lambda s: s == PLATE_PILE, "pot": lambda s: s == POT,
         "goal": lambda s: s == GOAL}


def rooms(static):
    """Room label per floor cell (-1 elsewhere), 4-connected."""
    h, w = static.shape; lab = -np.ones((h, w), int); n = 0
    for y in range(h):
        for x in range(w):
            if static[y, x] != EMPTY or lab[y, x] >= 0:
                continue
            q = deque([(x, y)]); lab[y, x] = n
            while q:
                cx, cy = q.popleft()
                for dx, dy in DIRS:
                    nx, ny = cx + dx, cy + dy
                    if 0 <= nx < w and 0 <= ny < h and static[ny, nx] == EMPTY and lab[ny, nx] < 0:
                        lab[ny, nx] = n; q.append((nx, ny))
            n += 1
    return lab, n


def room_kinds(static, lab, n):
    """For each room the station kinds next to one of its cells."""
    h, w = static.shape; out = [set() for _ in range(n)]
    for y in range(h):
        for x in range(w):
            if lab[y, x] < 0:
                continue
            for dx, dy in DIRS:
                nx, ny = x + dx, y + dy
                if 0 <= nx < w and 0 <= ny < h:
                    for k, f in KINDS.items():
                        if f(static[ny, nx]):
                            out[lab[y, x]].add(k)
    return out


def next_to(mask):
    """Cells 4-adjacent to a cell of mask."""
    out = np.zeros_like(mask)
    out[1:] |= mask[:-1]; out[:-1] |= mask[1:]; out[:, 1:] |= mask[:, :-1]; out[:, :-1] |= mask[:, 1:]
    return out


def deprived(S0, S1):
    """[(item code, floor mask)] per pile kind (onion, plate) that some rooms of S1 reached in S0 and reach no more."""
    lab, n = rooms(S1); out = []
    for code, f in ((ONION, lambda s: s >= ONION_PILE), (PLATE, lambda s: s == PLATE_PILE)):
        near0, near1 = next_to(f(S0)), next_to(f(S1))
        lost = [r for r in range(n) if (near0 & (lab == r)).any() and not (near1 & (lab == r)).any()]
        if lost:
            out.append((code, np.isin(lab, lost)))
    return out


def deprived_stock(dep, S1, inv, pos, items):
    """Items of each lost kind held by an agent standing in its rooms or lying on a counter beside them."""
    total = 0
    for code, mask in dep:
        total += sum(int(inv[a] == code and mask[pos[a][1], pos[a][0]]) for a in (0, 1))
        total += int(((items == code) & next_to(mask) & (S1 == WALL)).sum())
    return total


def dist_to(static, start, cells):
    """Walking steps from start (x, y) to the nearest floor cell beside one of cells; inf if none is reachable."""
    h, w = static.shape
    goal = {(x + dx, y + dy) for x, y in cells for dx, dy in DIRS}
    seen = {tuple(start)}; q = deque([(tuple(start), 0)])
    while q:
        (cx, cy), d = q.popleft()
        if (cx, cy) in goal:
            return d
        for dx, dy in DIRS:
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < w and 0 <= ny < h and static[ny, nx] == EMPTY and (nx, ny) not in seen:
                seen.add((nx, ny)); q.append(((nx, ny), d + 1))
    return np.inf


def is_kind(v, kind):
    return v == ONION if kind == "onion" else bool((v & 1) and (v & 2))


def facing(pos, d):
    return pos[0] + DIRS[d][0], pos[1] + DIRS[d][1]


def episode_metrics(pos, dr, inv, phase, static, items, action=None):
    """Metrics of one episode: a list of per-change dicts, plus the pickups before any change (A) for near_pick."""
    T = len(phase) - 1; changes = [t for t in range(1, T + 1) if phase[t] != phase[t - 1]]
    placed = {}  # counter cell -> agent that last put an item there
    picks = []   # (t, agent, kind, near?)
    handoffs = []
    trip_start = [0, 0]
    carry = [None, None]  # (start step, kind) of an onion / soup in hand
    trips = []            # (start, end, efficiency)
    for t in range(1, T + 1):
        for a in (0, 1):
            before, after = inv[t - 1, a], inv[t, a]
            if before == after:
                continue
            fx, fy = facing(pos[t - 1, a], dr[t - 1, a])
            st = static[t - 1, fy, fx] if 0 <= fy < static.shape[1] and 0 <= fx < static.shape[2] else -1
            if before != 0 and after == 0 and st == WALL:
                placed[(fx, fy)] = a
            if before == 0 and after != 0:
                if st == WALL and placed.get((fx, fy), a) != a:
                    handoffs.append(t)
                placed.pop((fx, fy), None)
                kind = "onion" if st >= ONION_PILE else "plate" if st == PLATE_PILE else None
                if kind:
                    s = trip_start[a]; S = static[s]
                    cells = list(zip(*np.nonzero(KINDS[kind](S))[::-1]))
                    da, db = dist_to(S, pos[s, a], cells), dist_to(S, pos[s, 1 - a], cells)
                    picks.append((t, a, kind, da <= db))
            if after == 0:
                trip_start[a] = t
            if carry[a] and (after == 0 or not is_kind(after, carry[a][1])):
                s0 = carry[a][0]
                if after == 0 and st >= 0 and phase[s0] == phase[t - 1]:
                    d = dist_to(static[s0], pos[s0, a], [(fx, fy)])
                    if np.isfinite(d):
                        trips.append((s0, t, min(1.0, (d + 1) / (t - s0))))
                carry[a] = None
            if after != 0 and carry[a] is None:
                k = "onion" if after == ONION else "soup" if (after & 1) and (after & 2) else None
                if k:
                    carry[a] = (t, k)
    out = []
    for c in changes:
        end = min(T, c + 75); S0, S1 = static[c - 1], static[c]
        lab, n = rooms(S1); rk = room_kinds(S1, lab, n)
        occ = {int(lab[pos[c, a][1], pos[c, a][0]]) for a in (0, 1)}
        useful = [r for r in range(n) if rk[r]]
        m = {"phase": int(phase[c]), "step": c, "handoff": sum(c <= t < end for t in handoffs)}
        if len(useful) >= 2:
            m["split"] = float(len(occ) == 2 and occ <= set(useful))
        gone = [(x, y) for y, x in zip(*np.nonzero((S0 != S1) & (S1 == WALL)))
                if S0[y, x] in (GOAL, POT, PLATE_PILE) or S0[y, x] >= ONION_PILE]
        if gone:
            dep = deprived(S0, S1)
            if dep:
                m["stock"] = float(deprived_stock(dep, S1, inv[c], pos[c], items[c]))
            m["dead_face"] = float(sum(facing(pos[t, a], dr[t, a]) in gone for t in range(c, end) for a in (0, 1)))
        if action is not None:
            m["stay"] = float((action[c:end] == 4).mean())
        e = [k[2] for k in trips if c <= k[0] < end]
        if e:
            m["path_eff"] = float(np.mean(e))
        p = [k[3] for k in picks if c <= k[0] < end]
        if p:
            m["near_pick"] = float(np.mean(p)); m["n_pick"] = len(p)
        out.append(m)
    first = changes[0] if changes else T + 1
    pre = {"near_pick_A": [k[3] for k in picks if k[0] < first], "path_eff_A": [k[2] for k in trips if k[1] <= first]}
    if action is not None:
        pre["stay_A"] = list((action[:first] == 4).reshape(-1).astype(float))
    return out, pre


def summarise(path):
    b = dict(np.load(path)); names = b["phase_names"]  # one read per array (npz keys reload on access)
    res = defaultdict(lambda: defaultdict(list)); pair = defaultdict(lambda: defaultdict(list))
    for p in range(len(b["pairs"])):
        typ = str(b["pair_type"][p]); name = "-".join(str(int(x)) for x in b["pairs"][p])
        for e in range(b["pos"].shape[1]):
            per, pre = episode_metrics(b["pos"][p, e], b["dir"][p, e], b["inv"][p, e], b["phase"][p, e],
                                       b["static"][p, e], b["items"][p, e],
                                       b["action"][p, e] if "action" in b else None)
            for k, v in pre.items():
                if v:
                    res[typ][k].append(np.mean(v))
            for m in per:
                letter = str(names[m["phase"]]).split(":")[1]
                for k, v in m.items():
                    if k not in ("phase", "step", "n_pick"):
                        res[typ][k].append(v); res[typ][f"{k}@{letter}"].append(v); pair[k][name].append(v)
    out = {t: {k: (float(np.mean(v)), len(v)) for k, v in d.items()} for t, d in res.items()}
    out["per_pair"] = {k: {n: (float(np.mean(v)), len(v)) for n, v in d.items()} for k, d in pair.items()}  # 11-26
    return out


if __name__ == "__main__":
    out = {}
    for f in sorted(glob.glob(os.path.join(ROOT, "*", "*", "*", "*.npz"))):
        cond, method, plan, set_ = os.path.relpath(f, ROOT)[:-4].split(os.sep)
        out[f"{method}/{cond}/{plan}/{set_}"] = s = summarise(f)
        print(f"== {method} {cond} {plan} {set_}")
        for typ in ("SP", "XP"):
            if typ in s:
                keys = [k for k in ("split", "handoff", "stock", "dead_face", "path_eff_A", "path_eff", "stay_A", "stay", "near_pick_A", "near_pick") if k in s[typ]]
                print(f"   {typ}: " + "  ".join(f"{k} {s[typ][k][0]:.2f} (n={s[typ][k][1]})" for k in keys))
    json.dump(out, open(os.path.join(ROOT, "metrics.json"), "w"), indent=1)
