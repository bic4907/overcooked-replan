"""The beam planner (``planner.Planner.plan``) as fixed-shape JAX code.

Node = abstract kitchen state of one partial plan:
    pc, pr, pf, pl : [NP] pot contents, ready step (-1 none), free-from, last-add
    it, av         : [NC] item on each station, step from which that holds
    cp, ch, cf, ca : [2] cook pose, held item, free-at, arrived-at
    score, rew     : discounted progress so far, reward
    fs, fk, fp, fa, fi : [2] first task of each cook (station, kind, pose, at, item); fk -1 = none

Task kinds: 0 pick_ing, 1 pick_plate, 2 pick_counter, 3 put_pot, 4 put_counter, 5 drop, 6 soup,
7 deliver, 8 wait.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

INF = 10_000
NEG = -(10**6)
PLATE, COOKED = 1, 2
COOK_TIME = 20
K_PICK_ING, K_PICK_PLATE, K_PICK_COUNTER, K_PUT_POT, K_PUT_COUNTER, K_DROP, K_SOUP, K_DELIVER, K_WAIT = range(9)


def counts(x):
    """[..., 3] ingredient counts of an encoded item."""
    sh = jnp.array([2, 4, 6], dtype=jnp.int32)
    return (x[..., None] >> sh) & 3


def is_ing(x):
    return ((x >> 2) != 0) & ((x & PLATE) == 0)


class Node(NamedTuple):
    pc: jax.Array
    pr: jax.Array
    pf: jax.Array
    pl: jax.Array
    it: jax.Array
    av: jax.Array
    cp: jax.Array
    ch: jax.Array
    cf: jax.Array
    ca: jax.Array
    score: jax.Array
    rew: jax.Array
    fs: jax.Array
    fk: jax.Array
    fp: jax.Array
    fa: jax.Array
    fi: jax.Array


class Ctx(NamedTuple):
    """Per-plan context (phase tables sliced, weights, strategy)."""

    D: jax.Array  # [S, S]
    cost_to: jax.Array  # [NC, S]
    best_spot: jax.Array  # [NC, S]
    spots: jax.Array  # [NC, 4]
    has: jax.Array  # [NC] station exists in this phase
    pots: jax.Array  # [NP] station idx (-1 pad)
    goals: jax.Array  # [NG]
    plates: jax.Array  # [NPL]
    piles: jax.Array  # [3, NPI]
    kind_order: jax.Array  # [3]
    counters: jax.Array  # [NK]
    cc: jax.Array  # [NCC]
    cc_handoff: jax.Array  # [NCC]
    cc_staging: jax.Array  # [NCC]
    is_handoff: jax.Array  # [NC]
    zone_on: jax.Array  # bool: the zone rule applies now
    zone: jax.Array  # [ncell]
    to_zone: jax.Array  # [2, S]
    home: jax.Array  # [2]
    earliest: jax.Array
    margin: jax.Array
    recipe: jax.Array
    legacy_dish: jax.Array  # -1 none
    next_want: jax.Array  # [3]
    has_next: jax.Array  # bool
    compat_risk: jax.Array
    extra: jax.Array  # stock plates wanted
    now: jax.Array
    keep_s: jax.Array  # [2] station of each cook's current task (-2 none)
    keep_k: jax.Array  # [2]
    active: jax.Array  # [2] cooks the plan gives tasks to
    cc_park: jax.Array  # [NCC] that counter cell is a parking cell (dishes only)
    park_on: jax.Array  # bool
    # trap costs (planner.Planner.trap_loss); trap_on False: none
    trap_on: jax.Array
    trap_cost: jax.Array
    trap_p: jax.Array
    trap_L: jax.Array
    max_steps: jax.Array
    close_zone: jax.Array  # [S]
    door: jax.Array  # [NC] door counters
    uz_plate: jax.Array  # [2]
    uz_dish: jax.Array  # [2]


class W(NamedTuple):
    """Weights (traced, so one compile serves every config)."""

    w_ing_held: jax.Array
    w_ing_pot: jax.Array
    w_full_bonus: jax.Array
    w_plate: jax.Array
    w_dish: jax.Array
    w_handoff: jax.Array
    w_conc: jax.Array
    next_batch: jax.Array
    w_stock: jax.Array
    w_churn: jax.Array
    plate_gate: jax.Array
    keep_bonus: jax.Array
    rho: jax.Array
    gamma: jax.Array
    horizon: jax.Array
    max_wait: jax.Array
    handoff_need: jax.Array
    drop_off_handoff: jax.Array
    plate_lead: jax.Array
    w_park: jax.Array
    w_handoff_plate: jax.Array
    w_handoff_dish: jax.Array
    relay_turns: jax.Array


WEIGHT_DEFAULTS = dict(w_ing_held=0.5, w_ing_pot=2.5, w_full_bonus=2.5, w_plate=0.5, w_dish=16.0, w_handoff=0.3,
                       w_conc=0.0, next_batch=1, w_stock=1.0, w_churn=0.05, plate_gate=1, keep_bonus=0.3,
                       rho=0.0, gamma=0.985, horizon=40, max_wait=40, handoff_need=0, drop_off_handoff=0,
                       plate_lead=-1, w_park=3.0, w_handoff_plate=0.0, w_handoff_dish=0.0, relay_turns=0)


def make_weights(opts, F):
    vals = {k: opts.get(k, v) for k, v in WEIGHT_DEFAULTS.items()}
    ints = ("next_batch", "plate_gate", "horizon", "max_wait", "handoff_need", "drop_off_handoff", "plate_lead",
            "relay_turns")
    return W(**{k: jnp.asarray(v, dtype=jnp.int32 if k in ints else F) for k, v in vals.items()})


# -- the potential -------------------------------------------------------------


def potential(n: Node, c: Ctx, w: W):
    F = n.score.dtype
    want = counts(c.recipe)  # [3]
    size = want.sum()
    dish = c.recipe | PLATE | COOKED
    pmask = c.pots >= 0
    cont, ready = n.pc, n.pr
    empty = pmask & (cont == 0)
    full = pmask & ~empty & (((cont & COOKED) != 0) | (ready >= 0))
    have = counts(cont)  # [NP,3]
    spoiled = jnp.any(have > want, axis=-1)
    partial = pmask & ~empty & ~full & ~spoiled
    n_in = have.sum(-1)
    pv = w.w_ing_pot * n_in + w.w_conc * jnp.maximum(0, n_in - 1)
    incompat = c.has_next & jnp.any(have > c.next_want, axis=-1)
    pv = jnp.where(incompat, pv * (1.0 - c.compat_risk), pv)
    v = jnp.sum(jnp.where(full, w.w_ing_pot * size + w.w_full_bonus, 0.0)) + jnp.sum(jnp.where(partial, pv, 0.0))
    nonempty = jnp.sum(full) + jnp.sum(partial)
    need = (jnp.sum(jnp.where(empty[:, None], want, 0), 0)
            + jnp.sum(jnp.where((full & (w.next_batch > 0))[:, None], want, 0), 0)
            + jnp.sum(jnp.where(partial[:, None], want - have, 0), 0))  # [3]
    # items: cooks first, then counters in station order
    items = jnp.concatenate([n.ch, n.it])
    on_h = jnp.concatenate([jnp.zeros(2, bool), _handoff_station_mask(c, n.it.shape[0])])
    plates = jnp.sum(items == PLATE)
    v = v + w.w_dish * jnp.sum(items == dish)
    park_m = _cc_mask(c, c.cc_park, n.it.shape[0])
    v = v + jnp.where(c.park_on, w.w_park * jnp.sum((n.it == dish) & park_m), 0.0)
    ing = is_ing(items) & (items != 0)
    ic = counts(items)  # [M,3]
    first_kind = jnp.argmax(ic > 0, axis=-1)
    for k in range(3):
        of_k = ing & (first_kind == k)
        rank = jnp.cumsum(of_k) - 1
        credited = of_k & (rank < need[k])
        v = v + jnp.sum(jnp.where(credited, w.w_ing_held + jnp.where(on_h, w.w_handoff, 0.0), 0.0))
    v = v + w.w_plate * jnp.minimum(plates, nonempty)
    # relays (GREEDY): a plate (up to one per filled pot) or a dish left between two rooms
    v = v + w.w_handoff_plate * jnp.minimum(jnp.sum(on_h & (items == PLATE)), nonempty)
    v = v + w.w_handoff_dish * jnp.sum(on_h & (items == dish))
    v = v + jnp.where((c.extra > 0) & (plates > nonempty),
                      w.w_stock * jnp.minimum(plates - nonempty, c.extra), 0.0)
    return v.astype(F)


def _handoff_station_mask(c: Ctx, NC):
    return _cc_mask(c, c.cc_handoff, NC)


def _cc_mask(c: Ctx, flags, NC):
    m = jnp.zeros(NC, bool)
    idx = jnp.where(c.cc >= 0, c.cc, NC)
    return m.at[idx].set(flags, mode="drop")


# -- rules ---------------------------------------------------------------------


def allowed(c: Ctx, i, pose, at):
    z_ok = c.zone[pose // 4] == c.home[i]
    back = at + 1 + c.to_zone[c.home[i] if True else 0][pose]
    ok = z_ok | (back + c.margin < c.earliest)
    return jnp.where(c.zone_on, ok, True)


def _allowed_home(c: Ctx, i, pose, at):
    h = jnp.clip(c.home[i], 0, 1)
    z_ok = c.zone[pose // 4] == c.home[i]
    back = at + 1 + c.to_zone[h, pose]
    return jnp.where(c.zone_on, z_ok | (back + c.margin < c.earliest), True)


def door_ok(c: Ctx, i, item, take):
    """planner.Planner.door_ok: plates go towards the pots' part, dishes towards the windows'."""
    h = jnp.clip(c.home[i], 0, 1)
    in_use = jnp.where(item == PLATE, c.uz_plate[h], c.uz_dish[h]) & (c.home[i] >= 0)
    return ~c.trap_on | (in_use == take)


def trap_loss(n: Node, c: Ctx, w: W, i, po, at):
    """planner.Planner.trap_loss for cook i going from (n.cp[i], n.cf[i]) to pose po, interacting at ``at``."""
    F = n.score.dtype
    pose0, t0 = n.cp[i], n.cf[i]
    h = c.home[i]
    hc = jnp.clip(h, 0, 1)
    out1 = c.close_zone[po] != h
    out0 = c.close_zone[pose0] != h
    a1 = jnp.where(out0, t0, jnp.maximum(t0, t0 + c.D[pose0, po] - c.to_zone[hc, po]))
    a = jnp.where(out1, a1, t0)
    b = jnp.where(out1, at + 1, t0 + c.to_zone[hc, pose0])
    b = b + c.margin
    E = c.earliest
    q = 1.0 - c.trap_p
    s_a = q ** jnp.maximum(0, a - E).astype(F)
    s_b = q ** jnp.maximum(0, b + 1 - E).astype(F)
    rem = jnp.clip((c.max_steps - jnp.maximum(a, E)).astype(F) / c.trap_L, 0.0, 1.0)
    disc = w.gamma ** jnp.maximum(0, a - c.now).astype(F)
    loss = c.trap_cost * rem * disc * (s_a - s_b)
    on = c.trap_on & (out1 | out0) & ~(b < E)
    return jnp.where(on, loss, 0.0).astype(F)


def can_use(n: Node, c: Ctx, w: W, j, item):
    pose, t = n.cp[j], n.cf[j]
    want = counts(c.recipe)

    def ok(st):
        stc = jnp.maximum(st, 0)
        d = c.cost_to[stc, pose]
        sp = c.best_spot[stc, pose]
        return (st >= 0) & (d < 1000) & _allowed_home(c, j, sp, t + d)

    pots_ok = jax.vmap(ok)(c.pots)
    cont, ready = n.pc, n.pr
    busy = ((cont & COOKED) != 0) | (ready >= 0)
    have = counts(cont)
    compat = jnp.all(have + counts(item) <= want, axis=-1)
    plate_case = jnp.any(pots_ok & ((cont != 0) | (c.extra > 0)))
    dish_case = jnp.any(jax.vmap(ok)(c.goals)) | (
        (w.relay_turns > 0) & jnp.any(jax.vmap(ok)(c.cc) & c.cc_handoff & (c.cc >= 0)))
    ing_case = jnp.any(pots_ok & jnp.where(busy, w.next_batch > 0, compat))
    return jnp.where(item == PLATE, plate_case, jnp.where((item & COOKED) != 0, dish_case, ing_case))


def _add(n: Node, c: Ctx, w: W, i, st, earliest):
    """(valid, at, pose) of walking to station ``st`` and interacting, for cook i."""
    pose, t0 = n.cp[i], n.cf[i]
    j = 1 - i
    o_cell, o_arr, o_free = n.cp[j] // 4, n.ca[j], n.cf[j]
    stc = jnp.maximum(st, 0)
    sps = c.spots[stc]  # [4]
    spc = jnp.maximum(sps, 0)
    d = jnp.where(sps >= 0, c.D[pose, spc], INF)
    reach = d < 1000
    at = jnp.maximum(t0 + d, earliest)
    occ = (spc // 4 == o_cell) & (at >= o_arr) & (t0 + d <= o_free)
    at = jnp.where(occ, jnp.maximum(at, o_free + 1), at)
    at = jnp.where(reach, at, 10**9)
    b = jnp.argmin(at)
    at_b, sp_b, d_b = at[b], spc[b], d[b]
    valid = (st >= 0) & c.has[stc] & jnp.any(reach) & (at_b - (t0 + d_b) <= w.max_wait)
    valid = valid & _allowed_home(c, i, sp_b, at_b)
    return valid, at_b, sp_b


def candidates(n: Node, c: Ctx, w: W, i):
    """Slots: [3 pick_ing][1 pick_plate][NK pick_counter][NP pot][1 deliver][NCC put_counter][1 drop][1 wait].
    Returns (valid, station, kind, at, pose, item) each [T]."""
    pose, held, t0 = n.cp[i], n.ch[i], n.cf[i]
    want = counts(c.recipe)
    size = want.sum()
    dish = c.recipe | PLATE | COOKED
    pmask = c.pots >= 0
    cont, ready = n.pc, n.pr
    cooked = (cont & COOKED) != 0
    busy = cooked | (ready >= 0)
    have = counts(cont)
    spoiled = jnp.any(have > want, axis=-1)
    # need and plates (held == 0 branch)
    need = jnp.sum(jnp.where((pmask & busy & (w.next_batch > 0))[:, None], want, 0), 0) + jnp.sum(
        jnp.where((pmask & ~busy & ~spoiled)[:, None], want - have, 0), 0)
    nonempty = jnp.sum(pmask & busy) + jnp.sum(pmask & ~busy & ~spoiled & (cont != 0))
    items = jnp.concatenate([n.ch, n.it])
    plates = jnp.sum(items == PLATE)
    loose = (items != 0) & ((items & (PLATE | COOKED)) == 0)
    need = need - jnp.sum(jnp.where(loose[:, None], counts(items), 0), 0)
    plates_in_hand = jnp.sum(n.ch == PLATE)

    V, ST, KD, AT, PO, IT = [], [], [], [], [], []

    def push(valid, st, kind, at, po, item):
        V.append(valid)
        ST.append(st)
        KD.append(jnp.full_like(st, kind) if not isinstance(kind, int) else jnp.int32(kind) + 0 * st)
        AT.append(at)
        PO.append(po)
        IT.append(item)

    empty_hand = held == 0
    # pick_ing per kind (reference dict order)
    for j in range(3):
        kind = c.kind_order[j]
        kc = jnp.maximum(kind, 0)
        cells = c.piles[kc]
        dd = jnp.where(cells >= 0, c.cost_to[jnp.maximum(cells, 0), pose], 10**8)
        st = cells[jnp.argmin(dd)]
        st = jnp.where(jnp.min(dd) < 10**8, st, -1)
        ok, at, po = _add(n, c, w, i, st, NEG)
        push(empty_hand & (kind >= 0) & (need[kc] > 0) & ok, st, K_PICK_ING, at, po, 4 << (2 * kc))
    # pick_plate
    dd = jnp.where(c.plates >= 0, c.cost_to[jnp.maximum(c.plates, 0), pose], 10**8)
    st = jnp.where(jnp.min(dd) < 10**8, c.plates[jnp.argmin(dd)], -1)
    ok, at, po = _add(n, c, w, i, st, NEG)
    want_plate = (plates < nonempty) | (plates < nonempty + c.extra)
    stc = jnp.maximum(st, 0)
    t_have = t0 + c.cost_to[stc, pose]
    sp_have = c.best_spot[stc, pose]
    pots_c = jnp.maximum(c.pots, 0)
    due = jnp.any(pmask & (cooked | ((ready >= 0) & (ready - (t_have + c.cost_to[pots_c, sp_have]) <= w.plate_lead))))
    lead_ok = (w.plate_lead < 0) | (plates < c.extra) | due
    push(empty_hand & (st >= 0) & want_plate & lead_ok & ok, st, K_PICK_PLATE, at, po, jnp.int32(PLATE))
    # pick_counter per counter
    def pick_counter(st):
        stc = jnp.maximum(st, 0)
        itm = n.it[stc]
        gate = (itm == PLATE) & (w.plate_gate > 0) & (plates_in_hand >= nonempty)
        gate = gate | (c.door[stc] & ~door_ok(c, i, itm, True))
        okc, at, po = _add(n, c, w, i, st, n.av[stc])
        valid = empty_hand & (st >= 0) & (itm != 0) & c.has[stc] & ~gate & can_use(n, c, w, i, itm) & okc
        return valid, at, po, itm

    v_, a_, p_, i_ = jax.vmap(pick_counter)(c.counters)
    V.append(v_); ST.append(c.counters); KD.append(jnp.full_like(c.counters, K_PICK_COUNTER)); AT.append(a_)
    PO.append(p_); IT.append(i_)
    # pot slots: soup (plate) / put_pot (ingredient)
    held_ing = is_ing(held) & (held != 0)
    hh = counts(held)
    compat = jnp.all(have + hh <= want, axis=-1)
    idle_ok = pmask & ~busy & (have.sum(-1) < size) & compat

    def pot_slot(p):
        st = c.pots[p]
        earliest = jnp.where(held == PLATE, jnp.where(cooked[p], NEG, ready[p]), n.pf[p])
        ok, at, po = _add(n, c, w, i, st, earliest)
        soup = (held == PLATE) & pmask[p] & busy[p] & ok
        put = held_ing & idle_ok[p] & ok
        kind = jnp.where(held == PLATE, K_SOUP, K_PUT_POT)
        item = jnp.where(held == PLATE, cont[p] | PLATE | COOKED, held)
        return soup | put, kind, at, po, item

    v_, k_, a_, p_, i_ = jax.vmap(pot_slot)(jnp.arange(c.pots.shape[0]))
    V.append(v_); ST.append(c.pots); KD.append(k_); AT.append(a_); PO.append(p_); IT.append(i_)
    # deliver
    is_dish = (held & COOKED) != 0
    deliverable = is_dish & ((held == dish) | ((c.legacy_dish >= 0) & (held == c.legacy_dish)))
    dd = jnp.where(c.goals >= 0, c.cost_to[jnp.maximum(c.goals, 0), pose], 10**8)
    st = jnp.where(jnp.min(dd) < 10**8, c.goals[jnp.argmin(dd)], -1)
    ok, at, po = _add(n, c, w, i, st, NEG)
    push(deliverable & (st >= 0) & ok, st, K_DELIVER, at, po, held)
    # useful?
    useful = jnp.where(held == PLATE, True,
                       jnp.where(is_dish, deliverable,
                                 jnp.any(idle_ok) | ((w.next_batch > 0) & jnp.any(pmask & busy)
                                                     & jnp.all(hh <= want))))
    useful = useful & (held != 0)
    # put_counter over counter cells
    o_pose = n.cp[1 - i]
    other_can = can_use(n, c, w, 1 - i, held)
    plate_or_dish = (held == PLATE) | is_dish
    self_can = can_use(n, c, w, i, held)
    block_handoff = (w.handoff_need > 0) & plate_or_dish & self_can

    def put_counter(k):
        st = c.cc[k]
        stc = jnp.maximum(st, 0)
        stag = c.cc_staging[k]
        park = c.cc_park[k]
        cond = jnp.where(park, c.park_on & is_dish,
                         jnp.where(stag, ~is_dish, other_can & (c.cost_to[stc, o_pose] < 1000) & ~block_handoff))
        # door counters: plates and dishes only, towards where they are used
        cond = cond & ~(c.door[stc] & ~(plate_or_dish & door_ok(c, i, held, False)))
        # relay_turns: no plate onto a hand-over counter while the other cook holds a plate or a dish
        o_held = n.ch[1 - i]
        cond = cond & ~((held == PLATE) & (w.relay_turns > 0) & c.cc_handoff[k]
                        & ((o_held == PLATE) | ((o_held & COOKED) != 0)))
        free = n.it[stc] == 0
        ok, at, po = _add(n, c, w, i, st, n.av[stc])
        return useful & (st >= 0) & cond & free & ok, at, po

    v_, a_, p_ = jax.vmap(put_counter)(jnp.arange(c.cc.shape[0]))
    V.append(v_); ST.append(c.cc); KD.append(jnp.full_like(c.cc, K_PUT_COUNTER)); AT.append(a_); PO.append(p_)
    IT.append(jnp.full_like(c.cc, 0) + held)
    any_out = jnp.any(jnp.concatenate([jnp.atleast_1d(x) for x in V]))
    # drop: nearest free counter this cook may use
    def drop_d(st):
        stc = jnp.maximum(st, 0)
        d = c.cost_to[stc, pose]
        d2 = d + jnp.where((w.drop_off_handoff > 0) & c.is_handoff[stc], 1000, 0)
        # never onto a door counter; relay_turns: no plate or dish dropped on a hand-over counter
        barred = c.door[stc] | ((w.relay_turns > 0) & plate_or_dish & c.is_handoff[stc])
        ok = (st >= 0) & c.has[stc] & (n.it[stc] == 0) & (d2 < 10**9) & ~barred & _allowed_home(
            c, i, c.best_spot[stc, pose], t0 + d)
        return jnp.where(ok, d2, 10**9)

    dd = jax.vmap(drop_d)(c.counters)
    st = jnp.where(jnp.min(dd) < 10**9, c.counters[jnp.argmin(dd)], -1)
    ok, at, po = _add(n, c, w, i, st, NEG)
    push((held != 0) & (~useful | ~any_out) & (st >= 0) & ok, st, K_DROP, at, po, held)
    # wait
    other_free = n.cf[1 - i]
    wait_until = jnp.minimum(jnp.maximum(other_free, t0 + 2), t0 + 8)
    push(jnp.bool_(True), jnp.int32(-1), K_WAIT, wait_until - 1, pose, jnp.int32(0))
    cat = lambda xs, dt: jnp.concatenate([jnp.atleast_1d(jnp.asarray(x)).astype(dt) for x in xs])
    return (cat(V, bool), cat(ST, jnp.int32), cat(KD, jnp.int32), cat(AT, jnp.int32), cat(PO, jnp.int32),
            cat(IT, jnp.int32))


def apply(n: Node, c: Ctx, w: W, i, st, kind, at, po, item, pot0):
    """Child of ``n`` after cook i does a task (one task, vectorize with vmap)."""
    F = n.score.dtype
    stc = jnp.maximum(st, 0)
    held = n.ch[i]
    recipe = c.recipe
    it, av = n.it, n.av
    pc, pr, pf, pl = n.pc, n.pr, n.pf, n.pl
    ch = n.ch
    rew = jnp.zeros((), F)
    # which pot slot
    pslot = jnp.argmax(c.pots == st)
    is_pick = (kind == K_PICK_ING) | (kind == K_PICK_PLATE)
    ch = jnp.where(is_pick, ch.at[i].set(item), ch)
    # pick_counter
    pk = kind == K_PICK_COUNTER
    ch = jnp.where(pk, ch.at[i].set(it[stc]), ch)
    it = jnp.where(pk, it.at[stc].set(0), it)
    av = jnp.where(pk, av.at[stc].set(at + 1), av)
    # put_counter / drop
    pt = (kind == K_PUT_COUNTER) | (kind == K_DROP)
    it = jnp.where(pt, it.at[stc].set(held), it)
    av = jnp.where(pt, av.at[stc].set(at + 1), av)
    ch = jnp.where(pt, ch.at[i].set(0), ch)
    # put_pot
    pp = kind == K_PUT_POT
    new_c = pc[pslot] + held
    new_l = jnp.maximum(pl[pslot], at)
    pc = jnp.where(pp, pc.at[pslot].set(new_c), pc)
    pl = jnp.where(pp, pl.at[pslot].set(new_l), pl)
    pr = jnp.where(pp & (new_c == recipe), pr.at[pslot].set(new_l + COOK_TIME), pr)
    ch = jnp.where(pp, ch.at[i].set(0), ch)
    # soup
    so = kind == K_SOUP
    ch = jnp.where(so, ch.at[i].set((pc[pslot] | COOKED) | PLATE), ch)
    pc = jnp.where(so, pc.at[pslot].set(0), pc)
    pr = jnp.where(so, pr.at[pslot].set(-1), pr)
    pf = jnp.where(so, pf.at[pslot].set(at + 1), pf)
    pl = jnp.where(so, pl.at[pslot].set(0), pl)
    # deliver
    de = kind == K_DELIVER
    good = (held == (recipe | PLATE | COOKED)) | ((c.legacy_dish >= 0) & (held == c.legacy_dish))
    rew = jnp.where(de & good, 20.0, 0.0).astype(F)
    ch = jnp.where(de, ch.at[i].set(0), ch)
    score = n.score
    churn = ((kind == K_PUT_COUNTER) | (kind == K_DROP) | (kind == K_PICK_COUNTER)) & ~is_ing(item) & ~(
        (st >= 0) & c.is_handoff[stc])
    score = score - jnp.where(churn, w.w_churn, 0.0)
    score = score - trap_loss(n, c, w, i, po, at)
    ca = jnp.where(kind != K_WAIT, n.ca.at[i].set(n.cf[i] + c.D[n.cp[i], po]), n.ca)
    cp = n.cp.at[i].set(po)
    cf = n.cf.at[i].set(at + 1)
    child = n._replace(pc=pc, pr=pr, pf=pf, pl=pl, it=it, av=av, cp=cp, ch=ch, cf=cf, ca=ca)
    after = potential(child, c, w)
    disc = w.gamma ** jnp.maximum(0, at - c.now).astype(F)
    score = score + disc * (after - pot0 + rew)
    # first task of this cook
    first_new = n.fk[i] < 0
    bonus = first_new & (c.keep_s[i] == st) & (c.keep_k[i] == kind) & (kind != K_WAIT)
    score = score + jnp.where(bonus, w.keep_bonus, 0.0)
    fs = jnp.where(first_new, n.fs.at[i].set(st), n.fs)
    fk = jnp.where(first_new, n.fk.at[i].set(kind), n.fk)
    fp = jnp.where(first_new, n.fp.at[i].set(po), n.fp)
    fa = jnp.where(first_new, n.fa.at[i].set(at), n.fa)
    fi = jnp.where(first_new, n.fi.at[i].set(item), n.fi)
    return child._replace(score=score, rew=n.rew + rew, fs=fs, fk=fk, fp=fp, fa=fa, fi=fi)


def signature(n: Node, mult):
    """Two independent 32-bit hashes of what the reference's signature() compares."""
    parts = jnp.concatenate([n.cp, n.ch, n.cf, n.ca, n.pc, n.pr, n.it]).astype(jnp.uint32)
    return jnp.sum(parts[None, :] * mult, axis=1, dtype=jnp.uint32)


def plan(root: Node, c: Ctx, w: W, width: int, max_iters: int = 160):
    """Time-synchronous beam; returns (best node, its key)."""
    F = root.score.dtype
    T = None
    horizon_end = c.now + w.horizon
    expand_one = lambda n: _expand(n, c, w)
    # beam arrays: W copies of root, only the first valid
    beam = jax.tree.map(lambda x: jnp.broadcast_to(x, (width,) + x.shape), root)
    valid = jnp.zeros(width, bool).at[0].set(True)
    nparts = 2 * 4 + 2 * root.pc.shape[0] + root.it.shape[0]
    mult = jax.random.bits(jax.random.PRNGKey(7), (2, nparts), jnp.uint32) | jnp.uint32(1)
    best_key = jnp.array(-jnp.inf, F)
    best = root

    def key_of(nd, t_ref):
        return nd.score - w.rho * (nd.cf[..., 0] + nd.cf[..., 1] - 2 * t_ref)

    def body(carry):
        beam, valid, best, best_key, it_, stop = carry
        minfree = jnp.minimum(beam.cf[:, 0], beam.cf[:, 1])
        t_star = jnp.min(jnp.where(valid, minfree, 10**9))
        at_t = valid & (minfree == t_star)
        icook = jnp.where(beam.cf[:, 0] <= beam.cf[:, 1], 0, 1)
        free_i = jnp.where(icook == 0, beam.cf[:, 0], beam.cf[:, 1])
        done_new = at_t & (free_i >= horizon_end)
        # best of the finished (first strictly better in order)
        k_done = jnp.where(done_new, key_of(beam, horizon_end), -jnp.inf)
        jb = jnp.argmax(k_done)
        better = k_done[jb] > best_key
        best = jax.tree.map(lambda b, x: jnp.where(better, x[jb], b), best, beam)
        best_key = jnp.where(better, k_done[jb], best_key)
        expand = at_t & ~done_new
        rest = valid & ~at_t
        kids, kvalid = jax.vmap(expand_one)(beam)  # [W, T] nodes
        kvalid = kvalid & expand[:, None]
        flat = jax.tree.map(lambda x: x.reshape((-1,) + x.shape[2:]), kids)
        pool = jax.tree.map(lambda a, b: jnp.concatenate([a, b]), beam, flat)
        pvalid = jnp.concatenate([rest, kvalid.reshape(-1)])
        rank = jnp.where(pvalid, pool.score - w.rho * (pool.cf[:, 0] + pool.cf[:, 1] - 2 * t_star), -jnp.inf)
        top = jnp.argsort(-rank, stable=True)  # the whole pool, best first (as the reference walks it)
        M = top.shape[0]
        tv = pvalid[top]
        sig = jax.vmap(lambda nd: signature(nd, mult))(jax.tree.map(lambda x: x[top], pool))
        # a node is a duplicate if a better-ranked valid node has its signature: group equal
        # signatures (valid first, then by rank position) and keep the first of each group
        pos_ = jnp.arange(M)
        srt = jnp.lexsort((pos_, ~tv, sig[:, 1], sig[:, 0]))
        s0, s1, sv = sig[srt, 0], sig[srt, 1], tv[srt]
        same_prev = jnp.concatenate([jnp.array([False]), (s0[1:] == s0[:-1]) & (s1[1:] == s1[:-1]) & sv[:-1]])
        dup = jnp.zeros(M, bool).at[srt].set(same_prev)
        keep = tv & ~dup
        pos = jnp.cumsum(keep) - 1
        sel = jnp.where(keep & (pos < width), pos, width)
        idx = jnp.full(width + 1, 0, jnp.int32).at[sel].set(top, mode="drop")[:width]
        nvalid = jnp.zeros(width + 1, bool).at[sel].set(True, mode="drop")[:width]
        beam = jax.tree.map(lambda x: x[idx], pool)
        valid = nvalid
        # all busy past the horizon: they are finished
        minfree = jnp.minimum(beam.cf[:, 0], beam.cf[:, 1])
        all_done = jnp.all(~valid | (minfree >= horizon_end)) | ~jnp.any(valid)
        k_fin = jnp.where(valid & all_done, key_of(beam, horizon_end), -jnp.inf)
        jf = jnp.argmax(k_fin)
        better = k_fin[jf] > best_key
        best = jax.tree.map(lambda b, x: jnp.where(better, x[jf], b), best, beam)
        best_key = jnp.where(better, k_fin[jf], best_key)
        return beam, valid, best, best_key, it_ + 1, all_done

    def cond(carry):
        return ~carry[5] & (carry[4] < max_iters)

    carry = (beam, valid, best, best_key, jnp.int32(0), jnp.bool_(False))
    beam, valid, best, best_key, its, stop = jax.lax.while_loop(cond, body, carry)
    # ran out of iterations: take the best of what is left
    k_left = jnp.where(valid, key_of(beam, horizon_end), -jnp.inf)
    jl = jnp.argmax(k_left)
    use_left = ~jnp.isfinite(best_key) & jnp.any(valid)
    best = jax.tree.map(lambda b, x: jnp.where(use_left, x[jl], b), best, beam)
    return best, its


def _expand(n: Node, c: Ctx, w: W):
    """All children of n (cook with the earliest free time decides)."""
    i = jnp.where(n.cf[0] <= n.cf[1], 0, 1)
    i = jnp.where(c.active[0] & c.active[1], i, jnp.where(c.active[0], 0, 1))
    pot0 = potential(n, c, w)
    v, st, kd, at, po, itm = candidates(n, c, w, i)
    kids = jax.vmap(lambda s, k, a, p, x: apply(n, c, w, i, s, k, a, p, x, pot0))(st, kd, at, po, itm)
    return kids, v
