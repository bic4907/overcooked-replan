"""``motion.Motion.act`` (prioritised space-time planning, both orders) in JAX.

Goals come as (field, mask): ``field[s]`` steps from pose s to the goal set
(INF if none), ``mask[s]`` whether s is a goal pose. Ties in the space-time
DP follow the reference's dict insertion order (see ``space_time``).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

INF = 10_000
A_RIGHT, A_DOWN, A_LEFT, A_UP, A_STAY, A_INTERACT = range(6)
DIR_ACTION = jnp.array([A_UP, A_DOWN, A_RIGHT, A_LEFT], jnp.int32)  # by direction UP, DOWN, RIGHT, LEFT
HORIZON = 16
DETOUR = 3
HYSTERESIS = 4
BIGKEY = 2**31 - 1


def first_action(nxt, s, t):
    hit = nxt[s] == t
    d = jnp.argmax(hit)
    return jnp.where(s == t, A_STAY, jnp.where(jnp.any(hit), DIR_ACTION[d], A_STAY))


def greedy_path(nxt, s, field, length=HORIZON):
    def step(s, _):
        nf = field[nxt[s]]
        d = jnp.argmin(nf)
        s2 = jnp.where((field[s] != 0) & (nf[d] < field[s]), nxt[s, d], s).astype(s.dtype)
        return s2, s2

    _, traj = jax.lax.scan(step, s, None, length=length)
    return jnp.concatenate([jnp.array([s]), traj])


def field_blocked(nxt, floor_pose, mask, blocked_cell, iters=64):
    S = mask.shape[0]
    cell = jnp.arange(S) // 4
    ok = floor_pose & (cell != blocked_cell)
    dist = jnp.where(mask & ok, 0, INF)
    selfloop = nxt == jnp.arange(S)[:, None]

    def body(_, dist):
        nd = jnp.where(selfloop, INF, dist[nxt])
        cand = jnp.min(nd, axis=1) + 1
        return jnp.where(ok, jnp.minimum(dist, cand), dist).astype(jnp.int32)

    return jax.lax.fori_loop(0, iters, body, dist.astype(jnp.int32))


def space_time(nxt, s0, field, trajP, H=HORIZON):
    """(first action, cost) of the path clear of trajP with least summed field.

    Ties are broken as the reference's dicts break them: by the order in which
    poses were first reached (``rank``), then by option order (stay, dir 0..3).
    """
    S = field.shape[0]
    assert S * 5 < 4096, S
    opts = jnp.concatenate([jnp.arange(S)[:, None], nxt], axis=1)  # [S,5]
    c = jnp.arange(S) // 4
    vc = opts // 4
    cost = jnp.full(S, INF * 1000, jnp.int32).at[s0].set(0)
    first = jnp.full(S, -1, jnp.int32)
    alive = jnp.zeros(S, bool).at[s0].set(True)
    rank = jnp.full(S, S, jnp.int32).at[s0].set(0)
    inv = jnp.zeros(S, jnp.int32).at[0].set(s0)  # pose of each rank

    def layer(carry, t):
        cost, first, alive, rank, inv, dead = carry
        pc_now = trajP[t] // 4
        pc_next = trajP[t + 1] // 4
        okm = alive[:, None] & (vc != pc_next) & ~((vc == pc_now) & (c[:, None] == pc_next) & (vc != c[:, None]))
        nc = cost[:, None] + field[opts]
        order = rank[:, None] * 5 + jnp.arange(5)[None, :]  # iteration order of the reference
        # (cost, order) packed into int32: cost <= 17 * INF < 2**31 / 4096, S * 5 < 4096
        key = jnp.where(okm, nc.astype(jnp.int32) * 4096 + order, BIGKEY)
        best = jnp.full(S, BIGKEY, jnp.int32).at[opts.reshape(-1)].min(key.reshape(-1))
        reach = jnp.full(S, BIGKEY, jnp.int32).at[opts.reshape(-1)].min(jnp.where(okm, order, BIGKEY).reshape(-1))
        new_alive = best < BIGKEY
        o = best % 4096
        src = inv[jnp.clip(o // 5, 0, S - 1)]
        f_src = first[src]
        new_first = jnp.where(new_alive, jnp.where(f_src < 0, jnp.arange(S), f_src), -1)
        new_cost = jnp.where(new_alive, best // 4096, INF * 1000)
        okey = jnp.where(new_alive, reach, BIGKEY)
        new_inv = jnp.argsort(okey, stable=True).astype(jnp.int32)
        new_rank = jnp.where(new_alive, jnp.argsort(new_inv).astype(jnp.int32), S)
        empty = ~jnp.any(new_alive)
        keep = dead | empty
        sel = lambda a, b: jnp.where(keep, a, b).astype(a.dtype)
        return (sel(cost, new_cost), sel(first, new_first), jnp.where(keep, alive, new_alive),
                sel(rank, new_rank), sel(inv, new_inv), dead | empty), None

    init = (cost, first, alive, rank, inv, jnp.bool_(False))
    (cost, first, alive, rank, inv, dead), _ = jax.lax.scan(layer, init, jnp.arange(H))
    # least cost, then least field, then first reached
    cmin = jnp.min(jnp.where(alive, cost, BIGKEY))
    m1 = alive & (cost == cmin)
    fmin = jnp.min(jnp.where(m1, field, BIGKEY))
    b = jnp.argmin(jnp.where(m1 & (field == fmin), rank, BIGKEY))
    act = jnp.where(first[b] < 0, A_STAY, first_action(nxt, s0, first[b]))
    return jnp.where(dead, A_STAY, act), jnp.where(dead, INF * 1000, cost[b])


def act(nxt, floor_pose, poses, fields, masks, has_goal, interact, prev_first, priority=-1):
    """Joint action of both cooks; returns (acts [2], new prev_first)."""
    S = fields.shape[1]
    at_goal = has_goal & masks[jnp.arange(2), poses]
    active = has_goal & ~at_goal
    acts = jnp.where(at_goal & interact, A_INTERACT, A_STAY).astype(jnp.int32)
    cells = poses // 4
    BIGC = INF * 1000

    def option(P):
        Q = 1 - P
        fP = fields[P]
        fb = field_blocked(nxt, floor_pose, masks[P], cells[Q])
        use_b = fb[poses[P]] <= fP[poses[P]] + DETOUR
        trajP = greedy_path(nxt, poses[P], jnp.where(use_b, fb, fP))
        costP = jnp.sum(fP[trajP[1:]])
        oP = first_action(nxt, poses[P], trajP[1])
        # the other cook
        st_a, st_c = space_time(nxt, poses[Q], fields[Q], trajP)
        away = jnp.where(jnp.isin(jnp.arange(S) // 4, trajP // 4), 1, 0).astype(fields.dtype)
        fQ = jnp.where(has_goal[Q], fields[Q], away)
        sa_a, sa_c = space_time(nxt, poses[Q], fQ, trajP)
        in_path = jnp.any(trajP[1:] // 4 == cells[Q])
        q_inter = acts[Q] == A_INTERACT
        oQ = jnp.where(active[Q], st_a, jnp.where(q_inter, acts[Q], jnp.where(in_path, sa_a, acts[Q])))
        cQ = jnp.where(active[Q], st_c, jnp.where(q_inter, 0, jnp.where(in_path, sa_c, 0)))
        oP = jnp.where(~active[Q] & q_inter & (trajP[1] // 4 == cells[Q]), A_STAY, oP)
        out = jnp.zeros(2, jnp.int32).at[P].set(oP).at[Q].set(oQ)
        return costP + cQ, out

    c0, o0 = option(0)
    c1, o1 = option(1)
    costs = jnp.array([c0, c1])
    outs = jnp.stack([o0, o1])
    valid = active
    pr_ok = (priority >= 0) & valid[jnp.clip(priority, 0, 1)]
    valid = jnp.where(pr_ok, jnp.arange(2) == priority, valid)
    ck = jnp.where(valid, costs, BIGC * 10)
    best = jnp.argmin(ck)  # ties: option 0 (the reference tries cook 0 first)
    pv = (prev_first >= 0) & valid[jnp.clip(prev_first, 0, 1)]
    pc = ck[jnp.clip(prev_first, 0, 1)]
    use_prev = pv & (pc < INF) & (pc <= ck[best] + HYSTERESIS)
    best = jnp.where(use_prev, prev_first, best)
    chosen = outs[best]
    # nobody can get by: each steps along its detour if it has one
    fb0 = field_blocked(nxt, floor_pose, masks[0], cells[1])
    fb1 = field_blocked(nxt, floor_pose, masks[1], cells[0])
    t0 = greedy_path(nxt, poses[0], fb0, 1)
    t1 = greedy_path(nxt, poses[1], fb1, 1)
    fall = jnp.array([jnp.where(active[0] & (fb0[poses[0]] < INF), first_action(nxt, poses[0], t0[1]), acts[0]),
                      jnp.where(active[1] & (fb1[poses[1]] < INF), first_action(nxt, poses[1], t1[1]), acts[1])])
    stuck = ck[best] >= INF  # as the reference: an order costing INF or more is no way through
    result = jnp.where(~jnp.any(active), acts, jnp.where(stuck, fall, chosen))
    new_prev = jnp.where(jnp.any(active), best, prev_first)
    return result.astype(jnp.int32), new_prev
