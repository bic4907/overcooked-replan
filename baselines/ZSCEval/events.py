"""ZSC-Eval's event counts on Overcooked V3 (11-17).

ZSC-Eval (Wang et al., 2024) shapes its biased partners with w0 . e, e the
per-agent event counts of its Overcooked env, and selects them by the events of
their best responses. EVENTS is its event list for the new layouts
(overcooked_new SHAPED_INFOS), OLD_EVENTS the one for the onion-only layouts
(overcooked SHAPED_INFOS), each in the order of the w0 strings of
train_bias_agents.sh; "dish" is an empty plate and "soup" a plated soup. The
palette kitchens play the three-onion soup only, so they take the old list.

V3 has no event log, so ``step_events`` reads each agent's events off one
transition: what it held before and after, and the static tile it faced. The
original resolves the same cases from the same facts (its resolve_interacts):
  * a counter (V3 WALL): put/pickup by what changed hands, else IDLE_INTERACT;
  * a pile: pickup_onion_from_O / pickup_tomato_from_T (ingredient 0 / 1) or
    pickup_dish_from_D, with USEFUL_DISH_PICKUP when fewer plates are held than
    pots hold anything and no plate lies on a counter; holding something,
    IDLE_INTERACT;
  * a pot: SOUP_PICKUP, PLACEMENT_IN_POT with potting_<ingredient> and its
    viable / optimal / catastrophic / useless kind, cook when the pot starts
    (V3 also starts it by the last placement); anything else counts nothing;
  * the serving tile: delivery, its size, and deliver_useless_order when it
    earns nothing; empty-handed, IDLE_INTERACT;
  * anything else faced: IDLE_INTERACT.
A move counts MOVEMENT, and IDLE_MOVEMENT when neither position nor direction
changed; stay counts STAY. V3 plays one recipe at a time, so a placement is
viable when the pot still fits the recipe, and optimal when it keeps the best
reachable soup's value (it stays viable, or was not).
"""

import numpy as np
import jax
import jax.numpy as jnp

from jaxmarl.environments.overcooked_v3.common import (
    DIR_TO_VEC,
    DynamicObject,
    OvercookedActionsEnum,
    StaticObject,
)

EVENTS = (
    "put_onion_on_X",
    "put_tomato_on_X",
    "put_dish_on_X",
    "put_soup_on_X",
    "pickup_onion_from_X",
    "pickup_onion_from_O",
    "pickup_tomato_from_X",
    "pickup_tomato_from_T",
    "pickup_dish_from_X",
    "pickup_dish_from_D",
    "pickup_soup_from_X",
    "USEFUL_DISH_PICKUP",
    "SOUP_PICKUP",
    "PLACEMENT_IN_POT",
    "viable_placement",
    "optimal_placement",
    "catastrophic_placement",
    "useless_placement",
    "potting_onion",
    "potting_tomato",
    "cook",
    "delivery",
    "deliver_size_two_order",
    "deliver_size_three_order",
    "deliver_useless_order",
    "STAY",
    "MOVEMENT",
    "IDLE_MOVEMENT",
    "IDLE_INTERACT",
)
OLD_EVENTS = (
    "put_onion_on_X",
    "put_dish_on_X",
    "put_soup_on_X",
    "pickup_onion_from_X",
    "pickup_onion_from_O",
    "pickup_dish_from_X",
    "pickup_dish_from_D",
    "pickup_soup_from_X",
    "USEFUL_DISH_PICKUP",
    "SOUP_PICKUP",
    "PLACEMENT_IN_POT",
    "delivery",
    "STAY",
    "MOVEMENT",
    "IDLE_MOVEMENT",
    "IDLE_INTERACT_X",
    "IDLE_INTERACT_EMPTY",
)
_FIELDS = 8  # 2-bit ingredient counts held by an object or a recipe


def base_state(state):
    """The Overcooked state under LogWrapper and friends."""
    while not hasattr(state, "grid"):
        state = state.env_state
    return state


def _fits(contents, recipe):
    """Every ingredient count of contents is at most the recipe's."""
    shifts = 2 + 2 * jnp.arange(_FIELDS)
    have = (contents[..., None] >> shifts) & 0x3
    need = (recipe[..., None] >> shifts) & 0x3
    return jnp.all(have <= need, axis=-1)


def _kind(obj):
    """(onion, tomato, dish, soup) of a held object."""
    soup = (obj & DynamicObject.COOKED) != 0
    dish = obj == DynamicObject.PLATE
    raw = DynamicObject.is_ingredient(obj)
    onion = raw & (((obj >> 2) & 0x3) != 0)
    tomato = raw & (((obj >> 4) & 0x3) != 0)
    return onion, tomato, dish, soup


def step_events(prev, nxt, actions, sparse_by_agent, names=OLD_EVENTS):
    """Event counts [num_agents, len(names)] of one transition of one env.

    prev / nxt: base states before and after the step; actions: [num_agents]
    action indices; sparse_by_agent: [num_agents] delivery reward of each agent
    this step (the env's individual_reward)."""
    grid = prev.grid
    static, dyn, extra = grid[..., 0], grid[..., 1], grid[..., 2]
    inv0 = prev.agents.inventory.reshape(-1)
    inv1 = nxt.agents.inventory.reshape(-1)
    pos0 = jnp.stack([prev.agents.pos.x.reshape(-1), prev.agents.pos.y.reshape(-1)], -1)
    pos1 = jnp.stack([nxt.agents.pos.x.reshape(-1), nxt.agents.pos.y.reshape(-1)], -1)
    dir0, dir1 = prev.agents.dir.reshape(-1), nxt.agents.dir.reshape(-1)
    step = DIR_TO_VEC[dir1]  # Agent.get_fwd_pos is written for one agent
    fx = jnp.clip(pos1[:, 0] + step[:, 0], 0, static.shape[1] - 1)
    fy = jnp.clip(pos1[:, 1] + step[:, 1], 0, static.shape[0] - 1)
    faced = static[fy, fx]
    pot_before, extra_before = dyn[fy, fx], extra[fy, fx]
    pot_after, extra_after = nxt.grid[fy, fx, 1], nxt.grid[fy, fx, 2]

    interact = actions == OvercookedActionsEnum.interact
    move = actions < OvercookedActionsEnum.stay
    stay = actions == OvercookedActionsEnum.stay
    on_counter = faced == StaticObject.WALL
    on_pot = faced == StaticObject.POT
    on_goal = faced == StaticObject.GOAL
    on_plates = faced == StaticObject.PLATE_PILE
    on_ingredients = StaticObject.is_ingredient_pile(faced)
    pile_idx = faced - StaticObject.INGREDIENT_PILE_BASE
    gave = (inv0 != 0) & (inv1 == 0)
    took = (inv0 == 0) & (inv1 != 0)
    o0, t0, d0, s0 = _kind(inv0)
    o1, t1, d1, s1 = _kind(inv1)

    plates_on_counters = jnp.sum((static == StaticObject.WALL) & (dyn == DynamicObject.PLATE))
    plates_held = jnp.sum(inv0 == DynamicObject.PLATE)
    busy_pots = jnp.sum((static == StaticObject.POT) & (dyn != 0))
    useful_dish = (plates_on_counters == 0) & (plates_held < busy_pots)

    counter = interact & on_counter
    pot = interact & on_pot
    goal = interact & on_goal
    placed = pot & gave & (o0 | t0)
    viable_before = _fits(pot_before, prev.recipe)
    viable_after = _fits(pot_after, prev.recipe)
    started = pot & (extra_before == 0) & (extra_after > 0) & ((pot_before & DynamicObject.COOKED) == 0)
    delivered = goal & gave & s0
    size = jax.vmap(DynamicObject.ingredient_count)(inv0)
    pile_took = interact & (on_ingredients | on_plates) & took
    still = jnp.all(pos0 == pos1, axis=-1) & (dir0 == dir1)
    idle_interact = interact & (
        (on_counter & ~gave & ~took)
        | ((on_ingredients | on_plates) & ~took)
        | (on_goal & (inv0 == 0))
        | ~(on_counter | on_pot | on_goal | on_ingredients | on_plates)
    )

    columns = {
        "put_onion_on_X": counter & gave & o0,
        "put_tomato_on_X": counter & gave & t0,
        "put_dish_on_X": counter & gave & d0,
        "put_soup_on_X": counter & gave & s0,
        "pickup_onion_from_X": counter & took & o1,
        "pickup_onion_from_O": pile_took & on_ingredients & (pile_idx == 0),
        "pickup_tomato_from_X": counter & took & t1,
        "pickup_tomato_from_T": pile_took & on_ingredients & (pile_idx == 1),
        "pickup_dish_from_X": counter & took & d1,
        "pickup_dish_from_D": pile_took & on_plates,
        "pickup_soup_from_X": counter & took & s1,
        "USEFUL_DISH_PICKUP": pile_took & on_plates & useful_dish,
        "SOUP_PICKUP": pot & d0 & s1,
        "PLACEMENT_IN_POT": placed,
        "viable_placement": placed & viable_after,
        "optimal_placement": placed & (viable_before == viable_after),
        "catastrophic_placement": placed & viable_before & ~viable_after,
        "useless_placement": placed & ~viable_before,
        "potting_onion": placed & o0,
        "potting_tomato": placed & t0,
        "cook": started,
        "delivery": delivered,
        "deliver_size_two_order": delivered & (size == 2),
        "deliver_size_three_order": delivered & (size == 3),
        "deliver_useless_order": delivered & (sparse_by_agent <= 0),
        "STAY": stay,
        "MOVEMENT": move,
        "IDLE_MOVEMENT": move & still,
        "IDLE_INTERACT": idle_interact,
        # the old env splits it by what was faced: a counter, or anything else
        "IDLE_INTERACT_X": idle_interact & on_counter,
        "IDLE_INTERACT_EMPTY": idle_interact & ~on_counter,
    }
    return jnp.stack([columns[name] for name in names], axis=-1).astype(jnp.float32)


def parse_weights(text, names=OLD_EVENTS):
    """A w0 / w1 string of train_bias_agents.sh ("0,...,[-20:0],...,1"): one value
    list per event of names, the last for the sparse reward."""
    values = []
    for s in text.split(","):
        s = s.strip()
        values.append([float(v) for v in s[1:-1].split(":")] if s.startswith("[") else [float(s)])
    if len(values) != len(names) + 1:
        raise ValueError(f"{len(values)} weights for {len(names)} events + sparse")
    return values


def weight_candidates(text, names=OLD_EVENTS, max_biased=3):
    """Every w0 of a template, as train_bias_agent.py enumerates them: the
    product of the value lists, keeping those with at most max_biased non-zero
    entries among the ranged events (C_max)."""
    import itertools

    values = parse_weights(text, names)
    ranged = [i for i, v in enumerate(values) if len(v) > 1]
    out = []
    for cand in itertools.product(*values):
        if sum(cand[i] != 0 for i in ranged) <= max_biased:
            out.append(list(cand))
    return out


# train_bias_agents.sh. New layouts (EVENTS): w0 of the biased partner, w1 of its partner.
W0_TEMPLATE = "0,0,0,0,0,0,0,0,0,0,0,3,5,3,0,0,0,0,[-20:0],[-20:0],0,0,[-5:0:20],[-15:0:10],0,[-0.1:0:0.1],0,0,0,1"
W1_TEMPLATE = "0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1"

# Old layouts (OLD_EVENTS), one w0 per kind of kitchen. random0_medium, Forced
# Coordination's variant, also biases taking onions and soups off the counter
# (54 candidates); random1 / random3 / unident_s, the open kitchens, bias only
# the dispensers, delivery and staying (52).
OLD_W0 = {
    "random0_medium": "0,0,0,[-20:0],[-20:0:10],0,[0:10],[-20:0],3,5,3,0,[-0.1:0:0.1],0,0,0,0,[0.1:1]",
    "open": "0,0,0,0,[-20:0:10],0,[-20:0:10],0,3,5,3,[-20:0],[-0.1:0:0.1],0,0,0,0,[0.1:1]",
}
OLD_W1 = "0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1"

# 11-17 (user: keep the maps, fit the template to them). The user's list of the
# sets that pass things over a counter: both inversions, Blackout 2, and both
# partitions (all their kitchens but the first, A) take the hand-over template;
# Blackout 1 alone the open one.
SET_W0 = {
    "split_2_family": OLD_W0["random0_medium"],
    "split_3_family": OLD_W0["random0_medium"],
    "outage_3_family": OLD_W0["random0_medium"],
    "distance_2_family": OLD_W0["random0_medium"],
    "distance_3_family": OLD_W0["random0_medium"],
    "outage_2_family": OLD_W0["open"],
}


# 11-20 (user): the cooperation-preparation extension (11-18: candidates with preparation events at {0, +20} beside
# the original ones). Two events, counted once per agent at every change of kitchen, from the next kitchen's rooms
# (its floor parted by its walls) -- the same rule on every map:
#   PREP_ZONE   it stands in another room than its partner, and its room offers a station the partner's room lacks
#               (claiming the part of the kitchen the pair will need);
#   PREP_STOCK  it holds, or a counter by its room holds, an onion / a plate / a soup whose source (onion pile /
#               plate pile / pot) its room lacks (stocking up before the change).
PREP_EVENTS = OLD_EVENTS + ("PREP_ZONE", "PREP_STOCK")
_SOURCES = 3  # onion pile, plate pile, pot
_STATIONS = 4  # those and the serving tile


def prep_tables(phase_static):
    """Per phase [P, H, W] static grids -> (room [P, H, W] (-1 off the floor), has [P, R, 4] stations by room,
    counter_room [P, H, W, R] counters next to room)."""
    phase_static = np.asarray(phase_static)
    p, h, w = phase_static.shape
    rooms = -np.ones((p, h, w), dtype=np.int32)
    count = 1
    for k in range(p):
        n = 0
        for y in range(h):
            for x in range(w):
                if phase_static[k, y, x] != StaticObject.EMPTY or rooms[k, y, x] >= 0:
                    continue
                stack = [(x, y)]
                rooms[k, y, x] = n
                while stack:
                    cx, cy = stack.pop()
                    for nx, ny in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
                        if 0 <= nx < w and 0 <= ny < h and phase_static[k, ny, nx] == StaticObject.EMPTY \
                                and rooms[k, ny, nx] < 0:
                            rooms[k, ny, nx] = n
                            stack.append((nx, ny))
                n += 1
        count = max(count, n)
    has = np.zeros((p, count, _STATIONS), dtype=bool)
    counter_room = np.zeros((p, h, w, count), dtype=bool)
    for k in range(p):
        for y in range(h):
            for x in range(w):
                s = phase_static[k, y, x]
                kind = {StaticObject.INGREDIENT_PILE_BASE: 0, StaticObject.PLATE_PILE: 1, StaticObject.POT: 2,
                        StaticObject.GOAL: 3}.get(int(s))
                for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                    if 0 <= nx < w and 0 <= ny < h and rooms[k, ny, nx] >= 0:
                        if kind is not None:
                            has[k, rooms[k, ny, nx], kind] = True
                        if s == StaticObject.WALL:
                            counter_room[k, y, x, rooms[k, ny, nx]] = True
    return jnp.asarray(rooms), jnp.asarray(has), jnp.asarray(counter_room)


def _sources_needed(obj):
    """[..., 3] which source makes obj: onion -> onion pile, empty plate -> plate pile, soup -> pot."""
    onion, _, dish, soup = _kind(obj)
    return jnp.stack([onion, dish, soup], axis=-1)


def prep_events(prev, nxt, tables):
    """[num_agents, 2] PREP_ZONE, PREP_STOCK of one transition (two agents), 1 on the step the kitchen changes."""
    rooms, has, counter_room = tables
    changed = prev.layout_index != nxt.layout_index
    phase = nxt.layout_index
    x, y = nxt.agents.pos.x.reshape(-1), nxt.agents.pos.y.reshape(-1)
    room = rooms[phase, y, x]  # [2]
    own = has[phase, jnp.maximum(room, 0)]  # [2, 4]
    other = own[::-1]
    zone = (room >= 0) & (room != room[::-1]) & jnp.any(own & ~other, axis=-1)
    lacks = ~own[:, :_SOURCES]  # [2, 3]
    held = jnp.any(_sources_needed(nxt.agents.inventory.reshape(-1)) & lacks, axis=-1)
    dyn = nxt.grid[..., 1]
    near = counter_room[phase][..., jnp.maximum(room, 0)]  # [H, W, 2]
    on_counter = (rooms[phase] < 0)[..., None] & near & (dyn != 0)[..., None]
    useful = jnp.any(_sources_needed(dyn)[..., None, :] & lacks[None, None], axis=-1)  # [H, W, 2]
    stocked = jnp.any(on_counter & useful, axis=(0, 1))
    stock = (room >= 0) & (held | stocked)
    return (changed & jnp.stack([zone, stock], axis=-1)).astype(jnp.float32)


# The templates with the two preparation events at {0, +20} (PREP_EVENTS order); only the candidates with a
# preparation weight are trained anew (the rest are the original candidates).
PREP_SET_W0 = {s: t[: t.rindex(",")] + ",[0:20],[0:20]" + t[t.rindex(","):] for s, t in SET_W0.items()}


def prep_candidates(set_):
    """The set's extension candidates: every w0 of its preparation template with a preparation weight (C_max 3)."""
    n = len(OLD_EVENTS)
    return [c for c in weight_candidates(PREP_SET_W0[set_], PREP_EVENTS) if c[n] or c[n + 1]]
