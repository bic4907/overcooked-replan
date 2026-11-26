"""High-level labels of the partner prediction check (11-19 user; WORK_QUEUE 6), from a collect.py rollout.

Per episode, step t and seat:
  next_type  the next interaction the agent completes at step t or later (its action at t included):
             0 onion pile, 1 plate pile, 2 into the pot, 3 soup from the pot, 4 serve, 5 put on a counter,
             6 take from a counter, 7 none left in the episode (TYPES)
  next_cell  the cell it faces doing so, y * 7 + x (49 = none)
  handover   the next interaction is a put on a counter that the other agent takes next from that cell
             (before this agent takes it back)
  prep_room  before the change only (t < change step): the room of the next kitchen (B) the agent stands in when the
             kitchen changes (B's floor parted by its walls, rooms numbered in reading order of their first cell);
             -1 from the change on. Whether it got there on purpose is read against the other labels.
  prep_hold  before the change only: what it holds when the kitchen changes, 0 nothing, 1 onion, 2 plate, 3 soup
             (stocking up before the change); -1 from the change on.
  steps_to_next  (11-20, user: is a far-off next interaction harder to read?) the steps from t to the step that
             completes next_type (0 = it completes it at t); -1 when none is left.
"""

import numpy as np

# 11-23 (user: the predictor must drive a high-level selector on all six palette sets): the sets collect.py plays and
# the rollout file names, shared by collect.py and train.py. split_2_family keeps the names of 11-20.
SETS = ("split_2_family", "split_3_family", "outage_2_family", "outage_3_family", "distance_2_family",
        "distance_3_family")
DEFAULT_SET = "split_2_family"
LEGACY_KINDS = ("specialist", "generalist")  # their first runs (split_2_family, B) are <kind>_seed<k>.npz


def data_name(kind, set_, target, seed):
    """The rollout file of collect.py: <kind>_seed<k> (specialist / generalist, split_2_family B), <kind>_<target>_seed<k>
    (split_2_family), <kind>_<set>_<target>_seed<k> (the other sets)."""
    if set_ != DEFAULT_SET:
        return f"{kind}_{set_}_{target}_seed{seed}.npz"
    if kind in LEGACY_KINDS and target == "B":
        return f"{kind}_seed{seed}.npz"
    return f"{kind}_{target}_seed{seed}.npz"


TYPES =("onion_pile", "plate_pile", "into_pot", "soup_from_pot", "serve", "put_counter", "take_counter", "none")
# OLD_EVENTS index -> type (baselines/ZSCEval/events.py)
EVENT_TYPE = {"pickup_onion_from_O": 0, "pickup_dish_from_D": 1, "PLACEMENT_IN_POT": 2, "SOUP_PICKUP": 3,
              "delivery": 4, "put_onion_on_X": 5, "put_dish_on_X": 5, "put_soup_on_X": 5,
              "pickup_onion_from_X": 6, "pickup_dish_from_X": 6, "pickup_soup_from_X": 6}
DIR_TO_VEC = np.array([(0, -1), (0, 1), (1, 0), (-1, 0)])  # common.Direction UP, DOWN, RIGHT, LEFT
WIDTH = 7
NONE_CELL = 49
# held object codes (common.DynamicObject): PLATE = 1, COOKED = 2, ingredients from bit 2 on
PLATE, COOKED = 1, 2


def rooms(static):
    """Room index per cell (-1 off the floor): connected empty cells, numbered in reading order."""
    h, w = static.shape
    room = -np.ones((h, w), dtype=int)
    count = 0
    for y in range(h):
        for x in range(w):
            if static[y, x] != 0 or room[y, x] >= 0:
                continue
            stack = [(x, y)]
            room[y, x] = count
            while stack:
                cx, cy = stack.pop()
                for nx, ny in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
                    if 0 <= nx < w and 0 <= ny < h and static[ny, nx] == 0 and room[ny, nx] < 0:
                        room[ny, nx] = count
                        stack.append((nx, ny))
            count += 1
    return room


def held(inventory):
    """0 nothing, 1 ingredient, 2 plate, 3 soup."""
    inv = np.asarray(inventory)
    return np.where(inv == 0, 0, np.where((inv & COOKED) != 0, 3, np.where(inv == PLATE, 2, 1)))


# station codes (common.StaticObject): WALL 1 (a counter), GOAL 4, POT 5, PLATE_PILE 8, ingredient piles from 9
_WALL, _GOAL, _POT, _PLATE_PILE, _PILE_BASE = 1, 4, 5, 8, 9


def feasible(d):
    """(11-20, user: how often is an interaction predicted that the partner could not do, not just did not do?)
    [episode, step, agent, 7]: whether each interaction type (TYPES without none) can be the agent's next one at t,
    from its hand and the stations its room reaches in the kitchen of t: onion / plate pile and take from a counter
    with empty hands, into the pot with an ingredient, soup from the pot with a plate, serve with a soup, put on a
    counter with anything. Pot contents and counter items are not recorded, so those are taken as possible."""
    static = d["static"]
    phases = static.shape[0]
    # per phase: room grid and, per room, which stations (onion pile, plate pile, pot, goal, counter) it reaches
    room_of, reach = [], []
    for k in range(phases):
        room = rooms(static[k])
        n = room.max() + 1
        r = np.zeros((max(n, 1), 5), dtype=bool)
        h, w = static[k].shape
        for y in range(h):
            for x in range(w):
                s = static[k, y, x]
                kind = 0 if s >= _PILE_BASE else {_PLATE_PILE: 1, _POT: 2, _GOAL: 3, _WALL: 4}.get(int(s))
                if kind is None:
                    continue
                for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                    if 0 <= nx < w and 0 <= ny < h and room[ny, nx] >= 0:
                        r[room[ny, nx], kind] = True
        room_of.append(room)
        reach.append(r)
    pos, layout = d["pos"], d["layout"]
    e, t, a = pos.shape[:3]
    st = np.zeros((e, t, a, 5), dtype=bool)
    for ei in range(e):
        for ti in range(t):
            k = layout[ei, ti]
            for ai in range(a):
                x, y = pos[ei, ti, ai]
                rm = room_of[k][y, x]
                if rm >= 0:
                    st[ei, ti, ai] = reach[k][rm]
    h = held(d["inventory"])
    empty, ing, plate, soup = h == 0, h == 1, h == 2, h == 3
    return np.stack([empty & st[..., 0], empty & st[..., 1], ing & st[..., 2], plate & st[..., 2], soup & st[..., 3],
                     ~empty & st[..., 4], empty & st[..., 4]], axis=-1)


def make_labels(d):
    events, pos, direction, layout = d["events"], d["pos"], d["dir"], d["layout"]
    names = list(d["event_names"])
    episodes, steps, agents = events.shape[:3]
    # the interaction done at each step (-1 none) and the faced cell
    done_type = -np.ones((episodes, steps, agents), dtype=int)
    for name, kind in EVENT_TYPE.items():
        done_type[events[..., names.index(name)] > 0] = kind
    faced = pos + DIR_TO_VEC[direction]
    faced_cell = faced[..., 1] * WIDTH + faced[..., 0]
    valid = d["valid"]
    done_type[~valid] = -1

    next_type = np.full((episodes, steps, agents), len(TYPES) - 1)
    next_cell = np.full((episodes, steps, agents), NONE_CELL)
    handover = np.zeros((episodes, steps, agents), dtype=bool)
    steps_to_next = -np.ones((episodes, steps, agents), dtype=int)
    for e in range(episodes):
        # handovers: a put at (t, a) on cell c whose next take from c is by the other agent
        put_handover = np.zeros((steps, agents), dtype=bool)
        for t, a in zip(*np.nonzero(done_type[e] == 5)):
            c = faced_cell[e, t, a]
            later = [(t2, a2) for t2 in range(t + 1, steps) for a2 in range(agents)
                     if done_type[e, t2, a2] == 6 and faced_cell[e, t2, a2] == c]
            put_handover[t, a] = bool(later) and later[0][1] != a
        for a in range(agents):
            nt, nc, nh, tn = len(TYPES) - 1, NONE_CELL, False, None
            for t in range(steps - 1, -1, -1):
                if done_type[e, t, a] >= 0:
                    nt, nc, nh, tn = done_type[e, t, a], faced_cell[e, t, a], put_handover[t, a], t
                next_type[e, t, a], next_cell[e, t, a], handover[e, t, a] = nt, nc, nh
                steps_to_next[e, t, a] = -1 if tn is None else tn - t

    # preparation: where the agent is and what it holds when the kitchen changes
    change = np.argmax(layout != layout[:, :1], axis=1)  # first step in the next kitchen (0 if it never changes)
    prep_room = -np.ones((episodes, steps, agents), dtype=int)
    prep_hold = -np.ones((episodes, steps, agents), dtype=int)
    hold = held(d["inventory"])
    for e in range(episodes):
        c = change[e]
        if c == 0:
            continue
        room = rooms(d["static"][layout[e, c]])
        for a in range(agents):
            x, y = pos[e, c, a]
            prep_room[e, :c, a] = room[y, x]
            prep_hold[e, :c, a] = hold[e, c, a]
    return {"next_type": next_type, "next_cell": next_cell, "handover": handover, "prep_room": prep_room,
            "prep_hold": prep_hold, "change": change, "done_type": done_type, "steps_to_next": steps_to_next}
