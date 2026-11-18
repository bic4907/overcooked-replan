"""The oracle controller in JAX, in two modes, and an episode runner.

ORACLE mode (``controllers.Oracle``): one planner plans both cooks jointly.
GREEDY mode (``greedy.GreedyCook`` x 2): each seat runs its own copy; the
partner enters only as a prediction from what can be seen (its held item ->
its likely next interaction), then leaves the model; the copy moves only its
own cook, gives the predicted partner the right of way unless it has made no
progress for a while (then takes it on a coin flip), and side-steps at
random when stuck.

What a controller reads from the env state: positions, facings, hands,
grid (stations, items, pot timers), recipe, previous recipe and legacy count,
the step, the layout index, and the alert exactly as the cooks observe it
(``env.scope_alert_active``). ``schedule_ends`` is read only through that
alert call; the countdown and the look-ahead move area are never read.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.experimental
import jax.numpy as jnp
import numpy as np

from baselines.Planner.v2.jx import motion as JM
from baselines.Planner.v2.jx import plan as JP
from baselines.Planner.v2.jx.plan import COOKED, INF, NEG, PLATE, Ctx, Node, counts, is_ing

WALL = 1
GONE = 10**8
TASK_NONE = -1


class Static(NamedTuple):
    """Map tables as jnp arrays (phase-major) plus scalars."""

    S: int
    floor_pose: jax.Array  # [2, S]
    nxt: jax.Array
    D: jax.Array
    cell_of: jax.Array
    station_of: jax.Array
    obj: jax.Array
    spots: jax.Array
    cost_to: jax.Array
    best_spot: jax.Array
    pots: jax.Array
    goals: jax.Array
    plates: jax.Array
    piles: jax.Array
    kind_order: jax.Array
    counters: jax.Array
    cc: jax.Array
    cc_handoff: jax.Array
    cc_staging: jax.Array
    cc_park: jax.Array
    is_handoff: jax.Array
    zone: jax.Array
    to_zone: jax.Array
    has_zone: bool
    split_phase: int
    split_rooms: int
    stock_any: jax.Array  # [2] bool: the phase lays in plate stock
    park_any: jax.Array  # [2] bool: the phase has parking cells
    recipes: jax.Array
    is_counter: jax.Array  # [2, NC]
    sx: jax.Array  # [NC] station x
    sy: jax.Array  # [NC] station y
    close_zone: jax.Array  # [S]
    door: jax.Array  # [NC] bool
    uz_plate: jax.Array  # [2] bool
    uz_dish: jax.Array  # [2] bool


def make_static(tab):
    a = lambda x: jnp.asarray(x)
    floor_pose = np.repeat(tab.floor, 4, axis=1)
    return Static(
        S=tab.S, floor_pose=a(floor_pose), nxt=a(tab.nxt), D=a(tab.D), cell_of=a(tab.cell_of),
        station_of=a(tab.station_of), obj=a(tab.obj), spots=a(tab.spots), cost_to=a(tab.cost_to),
        best_spot=a(tab.best_spot), pots=a(tab.pots), goals=a(tab.goals), plates=a(tab.plates), piles=a(tab.piles),
        kind_order=a(tab.kind_order), counters=a(tab.counters), cc=a(tab.counter_cells), cc_handoff=a(tab.cc_handoff),
        cc_staging=a(tab.cc_staging), cc_park=a(tab.cc_park), is_handoff=a(tab.is_handoff), zone=a(tab.zone),
        to_zone=a(tab.to_zone), has_zone=bool(tab.has_zone), split_phase=int(tab.split_phase),
        split_rooms=int(tab.n_rooms[tab.split_phase]) if tab.split_phase >= 0 else 0,
        stock_any=a((tab.stock_cells >= 0).any(axis=1)), park_any=a(tab.cc_park.any(axis=1)),
        recipes=a(tab.recipes), is_counter=a(tab.obj == WALL), sx=a(tab.station_xy[:, 0]),
        sy=a(tab.station_xy[:, 1]), close_zone=a(tab.close_zone), door=a(tab.door), uz_plate=a(tab.uz_plate),
        uz_dish=a(tab.uz_dish))


class Opts(NamedTuple):
    """Strategy options (traced)."""

    H: jax.Array
    margin: jax.Array
    stock_plates: jax.Array
    compat: jax.Array
    compat_window: jax.Array
    park: jax.Array
    park_window: jax.Array
    park_tail: jax.Array
    max_steps: jax.Array
    commit: jax.Array  # GREEDY: see greedy.GreedyCook
    trap_cost: jax.Array  # > 0: zones as an expected trap cost (controllers.Oracle.trap_strategy)
    trap_slack: jax.Array
    p: jax.Array  # change probability


class Mem(NamedTuple):
    """What one controller remembers (one per seat in GREEDY mode)."""

    last_change: jax.Array
    last_index: jax.Array
    home: jax.Array  # [2]
    ts: jax.Array  # [2] current task station
    tk: jax.Array  # [2] current task kind
    prev_first: jax.Array
    # GREEDY mode only
    stuck: jax.Array
    last_pos: jax.Array  # [2]
    last_act: jax.Array
    goal_key: jax.Array
    best_d: jax.Array
    since: jax.Array
    asserting: jax.Array
    key: jax.Array
    last_inv: jax.Array  # [2] (own seat's entry used)


class Obs(NamedTuple):
    step: jax.Array
    li: jax.Array
    pos: jax.Array  # [2,2] (x, y)
    dir: jax.Array
    inv: jax.Array
    static: jax.Array
    items: jax.Array
    timer: jax.Array
    recipe: jax.Array
    prev_recipe: jax.Array
    legacy: jax.Array
    alert: jax.Array


def observe(env, s):
    with jax.experimental.disable_x64():
        alert = env.scope_alert_active(s.step, s.schedule_ends)
    return Obs(step=s.step, li=s.layout_index, pos=jnp.stack([s.agents.pos.x, s.agents.pos.y], -1),
               dir=s.agents.dir, inv=s.agents.inventory, static=s.grid[:, :, 0], items=s.grid[:, :, 1],
               timer=s.grid[:, :, 2], recipe=s.recipe, prev_recipe=s.previous_recipe,
               legacy=s.legacy_recipe_deliveries_remaining,
               alert=alert)


def init_mem(st: Static, o: Obs, key):
    poses = pose_of(st, o)
    cells = poses // 4
    home = jnp.where(st.has_zone, st.zone[cells], jnp.array([-1, -1]))
    clash = st.has_zone & (home[0] == home[1])
    h1 = jnp.where((home[0] == 0) | (home[0] == 1), 1 - home[0], 1)
    home = jnp.where(clash, home.at[1].set(h1), home)
    z = jnp.int32(0)
    return Mem(last_change=z, last_index=o.li, home=home.astype(jnp.int32), ts=jnp.array([-2, -2], jnp.int32),
               tk=jnp.array([-1, -1], jnp.int32), prev_first=jnp.int32(-1), stuck=z, last_pos=o.pos[0] * 0,
               last_act=jnp.int32(JM.A_STAY), goal_key=jnp.int32(-999), best_d=jnp.int32(10**9), since=z,
               asserting=z, key=key, last_inv=o.inv.astype(jnp.int32))


def pose_of(st: Static, o: Obs):
    cells = st.cell_of[o.pos[:, 1], o.pos[:, 0]]
    return 4 * cells + o.dir


# -- strategy ------------------------------------------------------------------


def strategy(st: Static, op: Opts, m: Mem, o: Obs):
    """Updates home zones; returns (mem, zone_on, earliest, extra, compat_risk, park_on)."""
    k = o.li % 2
    poses = pose_of(st, o)
    cells = poses // 4
    earliest = jnp.where(o.alert, o.step + 1, m.last_change + op.H + 1)
    home = m.home
    if st.has_zone:
        in_split = k == st.split_phase
        z = st.zone[cells]
        home_split = jnp.where(z >= 0, z, home)
        clash = (home[0] == home[1]) & (st.split_rooms >= 2)
        other = jnp.where((home[0] == 0) | (home[0] == 1), 1 - home[0], 0)
        d = st.to_zone[k, jnp.clip(other, 0, 1), poses]
        who = jnp.where(d[0] < d[1], 0, 1)
        home_join = jnp.where(clash, home.at[who].set(other), home)
        # trap costs: when each stands in the other's part, they swap parts
        swap = (op.trap_cost > 0) & (z[0] == home_join[1]) & (z[1] == home_join[0]) & (home_join[0] != home_join[1])
        home_join = jnp.where(swap, home_join[::-1], home_join)
        home = jnp.where(in_split, home_split, home_join)
        zone_on = ~in_split & ~(op.trap_cost > 0)
    else:
        zone_on = jnp.bool_(False)
    extra = jnp.where(st.stock_any[k], op.stock_plates, 0)
    compat_risk = jnp.where(earliest - o.step <= op.compat_window, op.compat, 0.0)
    park_on = (op.park > 0) & st.park_any[k] & (earliest - o.step <= op.park_window) & (
        op.max_steps - o.step > op.park_tail)
    return m._replace(home=home.astype(jnp.int32)), zone_on, earliest, extra, compat_risk, park_on


def make_ctx(st: Static, o: Obs, m: Mem, zone_on, earliest, extra, compat_risk, park_on, op: Opts, active, F):
    k = o.li % 2
    nr = st.recipes[1 - k]
    has_next = (nr >= 0) & (nr != o.recipe)
    legacy = jnp.where(o.legacy > 0, o.prev_recipe | PLATE | COOKED, -1)
    return Ctx(D=st.D[k], cost_to=st.cost_to[k], best_spot=st.best_spot[k], spots=st.spots[k],
               has=st.spots[k, :, 0] >= 0, pots=st.pots[k], goals=st.goals[k], plates=st.plates[k],
               piles=st.piles[k], kind_order=st.kind_order[k], counters=st.counters[k], cc=st.cc[k],
               cc_handoff=st.cc_handoff[k], cc_staging=st.cc_staging[k], is_handoff=st.is_handoff,
               zone_on=zone_on, zone=st.zone, to_zone=st.to_zone[k], home=m.home, earliest=earliest,
               margin=jnp.where((op.trap_cost > 0) & ~zone_on & (earliest <= o.step + 1), 0, op.margin), recipe=o.recipe, legacy_dish=legacy, next_want=counts(jnp.maximum(nr, 0)),
               has_next=has_next, compat_risk=jnp.asarray(compat_risk, F), extra=extra, now=o.step,
               keep_s=m.ts, keep_k=m.tk, active=active, cc_park=st.cc_park[k], park_on=park_on,
               trap_on=jnp.bool_(st.has_zone) & (k != st.split_phase) & (op.trap_cost > 0),
               trap_cost=op.trap_cost, trap_p=op.p,
               trap_L=(op.H + jnp.where(op.p > 0, 1.0 / jnp.where(op.p > 0, op.p, 1.0), 10**6)).astype(F),
               max_steps=op.max_steps, close_zone=st.close_zone, door=st.door, uz_plate=st.uz_plate,
               uz_dish=st.uz_dish)


def make_root(st: Static, o: Obs, F):
    k = o.li % 2
    pots = st.pots[k]
    sx, sy = st.sx, st.sy
    it_all = o.items[sy, sx]
    tm_all = o.timer[sy, sx]
    pc_ = it_all[jnp.maximum(pots, 0)]
    tm = tm_all[jnp.maximum(pots, 0)]
    pr = jnp.where(tm > 0, o.step + tm, -1)
    is_c = st.is_counter[k] & (st.spots[k, :, 0] >= 0)
    it = jnp.where(is_c, it_all, 0)
    av = jnp.where(is_c & (it != 0), o.step, NEG)
    poses = pose_of(st, o)
    z2 = jnp.zeros(2, jnp.int32)
    return Node(pc=jnp.where(pots >= 0, pc_, 0), pr=jnp.where(pots >= 0, pr, -1), pf=jnp.full_like(pots, 0) + o.step,
                pl=jnp.full_like(pots, 0) + o.step - 1, it=it, av=av, cp=poses, ch=o.inv.astype(jnp.int32),
                cf=z2 + o.step, ca=z2 + o.step, score=jnp.zeros((), F), rew=jnp.zeros((), F),
                fs=z2 - 1, fk=z2 - 1, fp=z2 - 1, fa=z2 - 1, fi=z2)


def valid_now(st: Static, o: Obs, i, s_, kind):
    """Would interacting now do what the task means?"""
    sx, sy = st.sx, st.sy
    stc = jnp.maximum(s_, 0)
    it = o.items[sy[stc], sx[stc]]
    tm = o.timer[sy[stc], sx[stc]]
    held = o.inv[i]
    size = counts(o.recipe).sum()
    r = jnp.select(
        [kind == JP.K_PICK_ING, kind == JP.K_PICK_PLATE, kind == JP.K_PICK_COUNTER,
         (kind == JP.K_PUT_COUNTER) | (kind == JP.K_DROP), kind == JP.K_PUT_POT, kind == JP.K_SOUP,
         kind == JP.K_DELIVER],
        [held == 0, held == 0, (held == 0) & (it != 0), (held != 0) & (it == 0),
         is_ing(held) & (held != 0) & (tm == 0) & ((it & COOKED) == 0) & (counts(it).sum() < size),
         (held == PLATE) & ((it & COOKED) != 0), (held & COOKED) != 0], False)
    return r & (s_ >= 0)


def goal_of(st: Static, o: Obs, m: Mem, op: Opts, zone_on, earliest, i, s_, kind):
    """(field [S], mask [S], has_goal, interact) of cook i for its task, or its way home."""
    k = o.li % 2
    poses = pose_of(st, o)
    S = st.S
    cell = poses[i] // 4
    if st.has_zone:
        h = jnp.clip(m.home[i], 0, 1)
        back = st.to_zone[k, h, poses[i]]
        out = zone_on & (st.zone[cell] != m.home[i]) & ~(o.step + back + op.margin < earliest)
        # trap costs (controllers.Oracle.go_home_trap): an idle cook clears a doorway, and walks
        # back from the wrong part once a split may come within its way back plus the slack
        idle = ~((s_ >= 0) & (kind >= 0) & (kind != JP.K_WAIT))
        soft = idle & ((st.zone[cell] < 0) | ((st.close_zone[poses[i]] != m.home[i])
                                               & ~(o.step + back + op.margin + op.trap_slack < earliest)))
        out = out | ((op.trap_cost > 0) & (k != st.split_phase) & soft)
        zmask = (st.zone[jnp.arange(S) // 4] == m.home[i]) & st.floor_pose[k]
        zfield = st.to_zone[k, h]
    else:
        out = jnp.bool_(False)
        zmask = jnp.zeros(S, bool)
        zfield = jnp.zeros(S, jnp.int32)
    stc = jnp.maximum(s_, 0)
    tmask = jnp.zeros(S, bool).at[jnp.where(st.spots[k, stc] >= 0, st.spots[k, stc], S)].set(True, mode="drop")
    tfield = st.cost_to[k, stc]
    has_task = (s_ >= 0) & (kind >= 0) & (kind != JP.K_WAIT)
    field = jnp.where(out, zfield, tfield)
    mask = jnp.where(out, zmask, tmask)
    has = out | has_task
    inter = ~out & has_task & valid_now(st, o, i, s_, kind)
    return field, mask, has, inter, out


# -- ORACLE mode -------------------------------------------------------------


def oracle_step(st: Static, op: Opts, w, width, m: Mem, o: Obs, F):
    changed = o.li != m.last_index
    m = m._replace(last_change=jnp.where(changed, o.step, m.last_change), last_index=o.li,
                   ts=jnp.where(changed, -2, m.ts), tk=jnp.where(changed, -1, m.tk))
    m, zone_on, earliest, extra, compat_risk, park_on = strategy(st, op, m, o)
    ctx = make_ctx(st, o, m, zone_on, earliest, extra, compat_risk, park_on, op, jnp.array([True, True]), F)
    root = make_root(st, o, F)
    best, _ = JP.plan(root, ctx, w, width)
    m = m._replace(ts=best.fs, tk=best.fk)
    g = [goal_of(st, o, m, op, zone_on, earliest, i, best.fs[i], best.fk[i]) for i in range(2)]
    k = o.li % 2
    acts, pf = JM.act(st.nxt[k], st.floor_pose[k], pose_of(st, o), jnp.stack([g[0][0], g[1][0]]),
                      jnp.stack([g[0][1], g[1][1]]), jnp.stack([g[0][2], g[1][2]]),
                      jnp.stack([g[0][3], g[1][3]]), m.prev_first)
    return m._replace(prev_first=pf), acts


# -- GREEDY mode ---------------------------------------------------------------


def predict_partner(st: Static, o: Obs, root: Node, j):
    """(station, kind, pose, at, item) of the partner's likely next interaction, or station -1."""
    k = o.li % 2
    pose, held = root.cp[j], root.ch[j]
    t0 = o.step
    want = counts(o.recipe)
    size = want.sum()
    # dish -> nearest goal
    gd = jnp.where(st.goals[k] >= 0, st.cost_to[k, jnp.maximum(st.goals[k], 0), pose], 10**8)
    g_ok = jnp.min(gd) < 1000
    g_st = st.goals[k][jnp.argmin(gd)]
    # plate -> soonest full pot
    pots = st.pots[k]
    pd = jnp.where(pots >= 0, st.cost_to[k, jnp.maximum(pots, 0), pose], 10**8)
    full = (pots >= 0) & (((root.pc & COOKED) != 0) | (root.pr >= 0)) & (pd < 1000)
    p_at = jnp.where(full, jnp.maximum(t0 + pd, jnp.maximum(root.pr, 0)), 10**9)
    p_ok = jnp.any(full)
    p_st = pots[jnp.argmin(p_at)]
    # ingredient -> nearest pot that takes it
    have = counts(root.pc)
    takes = (pots >= 0) & (root.pr < 0) & ((root.pc & COOKED) == 0) & (have.sum(-1) < size) & jnp.all(
        have + counts(held) <= want, -1) & (pd < 1000)
    i_d = jnp.where(takes, pd, 10**9)
    i_ok = jnp.any(takes)
    i_st = pots[jnp.argmin(i_d)]
    is_dish = (held & COOKED) != 0
    st_ = jnp.where(held == 0, -1, jnp.where(is_dish, jnp.where(g_ok, g_st, -1),
                                             jnp.where(held == PLATE, jnp.where(p_ok, p_st, -1),
                                                       jnp.where(i_ok, i_st, -1))))
    kind = jnp.where(is_dish, JP.K_DELIVER, jnp.where(held == PLATE, JP.K_SOUP, JP.K_PUT_POT))
    stc = jnp.maximum(st_, 0)
    d = st.cost_to[k, stc, pose]
    at = jnp.where(held == PLATE, jnp.maximum(t0 + d, jnp.maximum(root.pr[jnp.argmax(pots == st_)], 0)), t0 + d)
    item = jnp.where(held == PLATE, root.pc[jnp.argmax(pots == st_)] | PLATE | COOKED, held)
    return st_, kind, st.best_spot[k, stc, pose], at, item


def greedy_step(st: Static, op: Opts, w, width, me: int, m: Mem, o: Obs, F,
                no_progress=4, assert_steps=4, stuck_steps=3):
    j = 1 - me
    changed = o.li != m.last_index
    m = m._replace(last_change=jnp.where(changed, o.step, m.last_change), last_index=o.li,
                   ts=jnp.where(changed, -2, m.ts), tk=jnp.where(changed, -1, m.tk))
    m, zone_on, earliest, extra, compat_risk, park_on = strategy(st, op, m, o)
    active = jnp.array([me == 0, me == 1])
    m_keep = m._replace(ts=m.ts.at[j].set(-2), tk=m.tk.at[j].set(-1))
    ctx = make_ctx(st, o, m_keep, zone_on, earliest, extra, compat_risk, park_on, op, active, F)
    root = make_root(st, o, F)
    # counter-based draws, the same numbers as the reference's GreedyCook.uniform
    u1 = jax.random.uniform(jax.random.fold_in(m.key, 2 * o.step), dtype=jnp.float32)
    u2 = jax.random.uniform(jax.random.fold_in(m.key, 2 * o.step + 1), dtype=jnp.float32)
    commit = op.commit > 0
    # commit: assert before planning, on the progress lost so far (and a change of hands is progress)
    since0 = jnp.where(commit & (o.inv[me] != m.last_inv[me]), 0, m.since)
    a_dec = jnp.where(m.asserting > 0, m.asserting - 1, 0)
    a_start = (m.asserting <= 0) & (since0 >= no_progress) & (u1 < 0.5)
    asserting_c = jnp.where(a_start, assert_steps, a_dec)
    since0 = jnp.where(a_start, 0, since0)
    ps, pk, pp, pa, pi = predict_partner(st, o, root, j)
    ps = jnp.where(commit & (asserting_c > 0), -1, ps)  # asserting: as if the partner took nothing
    pot0 = JP.potential(root, ctx, w)
    applied = JP.apply(root, ctx, w, j, ps, pk, pa, pp, pi, pot0)
    root = jax.tree.map(lambda a, b: jnp.where(ps >= 0, a, b), applied, root)
    root = root._replace(cf=root.cf.at[j].set(GONE), ca=root.ca.at[j].set(GONE), score=jnp.zeros((), F),
                         fs=root.fs.at[j].set(-1), fk=root.fk.at[j].set(-1))
    best, _ = JP.plan(root, ctx, w, width)
    m = m._replace(ts=m.ts.at[me].set(best.fs[me]), tk=m.tk.at[me].set(best.fk[me]))
    g_me = goal_of(st, o, m, op, zone_on, earliest, me, best.fs[me], best.fk[me])
    k = o.li % 2
    S = st.S
    psc = jnp.maximum(ps, 0)
    pmask = jnp.zeros(S, bool).at[jnp.where(st.spots[k, psc] >= 0, st.spots[k, psc], S)].set(True, mode="drop")
    g_j = (st.cost_to[k, psc], pmask, ps >= 0, jnp.bool_(False), jnp.bool_(False))
    g = [g_me, g_j] if me == 0 else [g_j, g_me]
    poses = pose_of(st, o)
    # progress toward the goal (goal key: the station, or the way home -- as the reference's goal sets)
    d = g_me[0][poses[me]]
    gk = jnp.where(g_me[2], jnp.where(g_me[4], -100 - m.home[me], best.fs[me]), -999)
    # commit=1: progress only when the same goal is neared; a new goal counts as no progress
    same_g = gk == m.goal_key
    near = same_g & (d < m.best_d)
    best_d_c = jnp.where(g_me[2], jnp.where(near, d, jnp.where(same_g, m.best_d, d)), 10**9)
    since_c = jnp.where(g_me[2], jnp.where(near, 0, since0 + 1), 0)
    # commit=0 (first version): a new goal or nearing it is progress; assert afterwards
    better = (gk != m.goal_key) | (d < m.best_d)
    best_d_o = jnp.where(g_me[2], jnp.where(better, d, m.best_d), 10**9)
    since_o = jnp.where(g_me[2], jnp.where(better, 0, m.since + 1), 0)
    start_o = (m.asserting <= 0) & (since_o >= no_progress) & (u1 < 0.5)
    asserting_o = jnp.where(start_o, assert_steps, jnp.where(m.asserting > 0, m.asserting - 1, 0))
    since_o = jnp.where(start_o, 0, since_o)
    best_d = jnp.where(commit, best_d_c, best_d_o)
    since = jnp.where(commit, since_c, since_o)
    asserting = jnp.where(commit, asserting_c, asserting_o)
    key = m.key
    prio = jnp.where(asserting > 0, me, jnp.where(ps >= 0, j, -1))
    acts, pf = JM.act(st.nxt[k], st.floor_pose[k], poses, jnp.stack([g[0][0], g[1][0]]),
                      jnp.stack([g[0][1], g[1][1]]), jnp.stack([g[0][2], g[1][2]]),
                      jnp.stack([g[0][3], g[1][3]]), m.prev_first, prio)
    a = acts[me]
    # stuck: tried to move and did not -> random side-step
    moved_try = (m.last_act >= 0) & (m.last_act <= 3)
    same = jnp.all(o.pos[me] == m.last_pos)
    stuck = jnp.where(moved_try & same, m.stuck + 1, jnp.where(~same, 0, m.stuck))
    nb = st.nxt[k, poses[me]]  # [4]
    free = (nb // 4 != poses[me] // 4) & (nb // 4 != poses[j] // 4)
    nfree = jnp.sum(free)
    r = jnp.minimum((u2 * nfree).astype(jnp.int32), nfree - 1)  # the r-th free direction
    pick = jnp.argmax(free & (jnp.cumsum(free) - 1 == r))
    side = (stuck >= stuck_steps) & (a != JM.A_INTERACT) & jnp.any(free)
    a = jnp.where(side, JM.DIR_ACTION[pick], a)
    stuck = jnp.where(side, 0, stuck)
    m = m._replace(prev_first=pf, stuck=stuck, last_pos=o.pos[me], last_act=a, goal_key=gk, best_d=best_d,
                   since=since, asserting=asserting, key=key,
                   last_inv=m.last_inv.at[me].set(o.inv[me].astype(m.last_inv.dtype)))
    return m, a


# -- episodes ------------------------------------------------------------------


def seat_keys(seed):
    """Each GREEDY seat's own key, as the reference's GreedyCook makes it."""
    base = jax.random.PRNGKey(seed)
    return jnp.stack([jax.random.fold_in(base, 0), jax.random.fold_in(base, 1)])


def to32(tree):
    """Env state with 32-bit leaves (the env is not written for x64)."""
    def cast(x):
        x = jnp.asarray(x)
        if x.dtype == jnp.int64:
            return x.astype(jnp.int32)
        if x.dtype == jnp.float64:
            return x.astype(jnp.float32)
        return x
    return jax.tree.map(cast, tree)


def make_opts(sim_or_env, opts, F):
    H = getattr(sim_or_env, "schedule_honeymoon_steps", None)
    if H is None:
        H = sim_or_env.H
    return Opts(H=jnp.int32(H), margin=jnp.int32(opts.get("zone_margin", 2)),
                stock_plates=jnp.int32(opts.get("stock_plates", 4)), compat=jnp.asarray(opts.get("compat", 0.0), F),
                compat_window=jnp.int32(opts.get("compat_window", 30)), park=jnp.int32(opts.get("park", 0)),
                park_window=jnp.int32(opts.get("park_window", 60)), park_tail=jnp.int32(opts.get("park_tail", 60)),
                max_steps=jnp.int32(sim_or_env.max_steps), commit=jnp.int32(opts.get("commit", 1)),
                trap_cost=jnp.asarray(opts.get("trap_cost", 0.0), F), trap_slack=jnp.int32(opts.get("trap_slack", 10)),
                p=jnp.asarray(getattr(sim_or_env, "schedule_change_prob", getattr(sim_or_env, "p", 0.0)), F))


def make_runner(env, st: Static, width, mode, F, max_steps=None):
    """Returns run(reset_key, seed, op, w) -> (episode return, actions); jit/vmap it."""
    T = max_steps or env.max_steps

    def run(reset_key, seed, op, w):
        with jax.experimental.disable_x64():
            _, s = env.reset(reset_key)
        s = to32(s)
        o = observe(env, s)
        if mode == "oracle":
            mem = init_mem(st, o, jax.random.PRNGKey(0))
        else:
            mem = jax.vmap(lambda kk: init_mem(st, o, kk))(seat_keys(seed))

        def body(carry, t):
            s, mem, total = carry
            o = observe(env, s)
            mem_in = mem
            if mode == "oracle":
                mem, acts = oracle_step(st, op, w, width, mem, o, F)
            else:
                m0 = jax.tree.map(lambda x: x[0], mem)
                m1 = jax.tree.map(lambda x: x[1], mem)
                m0, a0 = greedy_step(st, op, w, width, 0, m0, o, F)
                m1, a1 = greedy_step(st, op, w, width, 1, m1, o, F)
                mem = jax.tree.map(lambda a, b: jnp.stack([a, b]), m0, m1)
                acts = jnp.stack([a0, a1])
            mem = jax.tree.map(lambda new, old: new.astype(old.dtype), mem, mem_in)
            acts = acts.astype(jnp.int32)
            with jax.experimental.disable_x64():
                _, s, r, _, _ = env.step_env(jax.random.PRNGKey(0), s, {"agent_0": acts[0], "agent_1": acts[1]})
            s = to32(s)
            return (s, mem, total + r["agent_0"]), acts

        (s, mem, total), acts = jax.lax.scan(body, (s, mem, jnp.zeros((), jnp.float32)), jnp.arange(T))
        return total, acts

    return run


def make_split_runner(env, st: Static, width, mode, F, max_steps=None):
    """Like ``make_runner`` but with float64 planner scores, as the reference.

    The env cannot be traced inside an x64 jit, so the episode loop is a host
    loop over two jitted, episode-batched functions: the env step (traced and
    run with x64 off) and the controller step (x64 on). Needs
    ``jax_enable_x64``. Returns run_batch(reset_keys [B,2], seeds [B], op, w)
    -> (returns [B], actions [B,T,2]) as numpy arrays.
    """
    import numpy as np

    T = max_steps or env.max_steps

    def env_reset(k):
        _, s = env.reset(k)
        return s, observe(env, s)

    def env_step(s, acts):
        _, s, r, _, _ = env.step_env(jax.random.PRNGKey(0), s, {"agent_0": acts[0], "agent_1": acts[1]})
        return s, observe(env, s), r["agent_0"]

    with jax.experimental.disable_x64():
        reset_b = jax.jit(jax.vmap(env_reset))
        step_b = jax.jit(jax.vmap(env_step))

    def init(o, seed):
        if mode == "oracle":
            return init_mem(st, o, jax.random.PRNGKey(0))
        return jax.vmap(lambda kk: init_mem(st, o, kk))(seat_keys(seed))

    def cstep(mem, o, op, w):
        mem_in = mem
        if mode == "oracle":
            mem, acts = oracle_step(st, op, w, width, mem, o, F)
        else:
            m0 = jax.tree.map(lambda x: x[0], mem)
            m1 = jax.tree.map(lambda x: x[1], mem)
            m0, a0 = greedy_step(st, op, w, width, 0, m0, o, F)
            m1, a1 = greedy_step(st, op, w, width, 1, m1, o, F)
            mem = jax.tree.map(lambda a, b: jnp.stack([a, b]), m0, m1)
            acts = jnp.stack([a0, a1])
        mem = jax.tree.map(lambda new, old: new.astype(old.dtype), mem, mem_in)
        return mem, acts.astype(jnp.int32)

    init_b = jax.jit(jax.vmap(init))
    cstep_b = jax.jit(jax.vmap(cstep, in_axes=(0, 0, None, None)))

    def run_batch(keys, seeds, op, w):
        with jax.experimental.disable_x64():
            s, o = reset_b(keys)
        mem = init_b(o, jnp.asarray(seeds, jnp.int32))
        total = np.zeros(keys.shape[0])
        acts_all = []
        for _ in range(T):
            mem, acts = cstep_b(mem, o, op, w)
            with jax.experimental.disable_x64():
                s, o, r = step_b(s, acts)
            total += np.asarray(r, np.float64)
            acts_all.append(acts)
        return total, np.stack([np.asarray(a) for a in acts_all], axis=1)

    return run_batch
