"""The planners on the palette sets (10-27): a layout pool on a fixed change schedule.

    JAX_PLATFORMS=cpu PYTHONPATH=. python -m baselines.Planner.v2.pool --mode oracle --config palette1 \\
        --settings pal_seen pal_all pal_unseen --episodes 20 --workers 8 --name py_oracle_palette_timed

An episode of a palette set plays its kitchen A, then one of the set's changes X
(drawn afresh at every departure from A), A again, and so on, a change every 75
steps (``settings.env_kwargs`` for the ``pal_*`` settings). The planners
(``controllers.Oracle`` = ORACLE, ``greedy.Decentral`` = GREEDY) model a map as
two kitchens; ``PoolController`` keeps one of them per pair (A, X) and plays
the pair of the kitchen that comes next, handing its memory over on a switch.

What the controllers know (user, 10-28: on this fixed schedule the change times
may be used; the 35 Bernoulli cells keep the version that does not use them):

* the period: the kitchen changes at steps 75, 150, ... -- given to the planner
  as (H, p) = (74, 1), as the p100 cells are;
* the static kitchens of the set: A and the changes of the pool being played;
* the change mask exactly as the cooks observe it: for the 20 steps before a
  change, which cells it will rewrite. The coming kitchen is the change whose
  difference from the current kitchen is that mask; when two changes rewrite the
  same cells (inversion_2 E and G) it cannot be told, and the one seen last (else
  the first) is assumed until the kitchen shows which it is;
* before the mask (steps 0-54 of a stretch in A) the coming change is unknown;
  option ``pre`` says what the planner assumes then: "none" (A stays A: no
  preparation), "last" (the change seen last), "hedge" (A with every station some
  change of the pool takes away walled over: lay in for all of them), or a letter.

Never read: the drawn phase sequence (``phase_sequence``) beyond what the mask
shows, ``steps_until_layout_change``. Only ``PoolSim`` (the simulator) holds
the sequence; the controller gets ``Obs`` plus ``change_mask``.

Python reference only (the JAX planner's tables are built for one pair of
kitchens per compiled runner).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np

from baselines.Planner.v2.sim import Sim

LETTERS = "ABCDEFG"
OUT = Path("outputs/oracle")


def phase_change_mask(u, v):
    """The cells the env's change mask marks between kitchens u and v
    (``get_layout_change_mask``): the static cells that differ, and the recipe indicator
    when both kitchens fix a recipe and the recipes differ (family pools: distance_0's
    changes). Where no kitchen changes the recipe (the palette sets) it is the static
    difference alone."""
    from baselines.Planner.v2.sim import RECIPE_INDICATOR

    mask = u.static != v.static
    if u.recipe is not None and v.recipe is not None and u.recipe != v.recipe:
        mask = mask | (u.static == RECIPE_INDICATOR) | (v.static == RECIPE_INDICATOR)
    return mask


class PoolSim(Sim):
    """``Sim`` for a layout pool: the flat phase after each change is read from the
    episode's drawn sequence (simulator side only)."""

    def __init__(self, env):
        super().__init__(env)
        if not getattr(env, "is_pool", False) or env.layout_mode != "periodic_schedule":
            raise ValueError("PoolSim needs a layout pool under periodic_schedule")
        self.period = int(env.schedule_period)
        # the planners' view of the schedule: still for period - 1 steps, then a change for sure
        self.H = self.period - 1
        self.p = 1.0
        self.still_after = True
        self.warn = int(env.transition_warning_steps)
        # the schedule's rule (a setting, not a draw): A only in the first stretch
        self.first_only = bool(getattr(env, "pool_original_first_only", False))
        self.names = [ph.name for ph in env.dynamic_layout.phases]
        row = 0  # pool_maps narrows the pool to one set
        if int(env.pool_allowed_maps.shape[0]) != 1:
            raise ValueError("score one palette set at a time (pool_maps)")
        self.a_index = int(env.pool_map_starts[int(env.pool_allowed_maps[row])])
        n = int(env.pool_allowed_counts[row])
        self.changes = [int(c) for c in np.asarray(env.pool_allowed_changes[row])[:n]]
        self.seq = None
        # option know_ahead (11-03, evaluation plans): the controller is shown the coming kitchen's change mask
        # this many steps before each change instead of the env's warning length (the plans are fixed orders,
        # and the oracle may know a fixed schedule's coming kitchens; user 10-28). 0: the env's warning (off).
        self.ahead = 0

    def from_jax(self, state):
        s = super().from_jax(state)
        self.seq = np.asarray(state.phase_sequence, dtype=np.int64)
        return s

    def layout_index_at(self, step, ends):
        return int(self.seq[int(np.sum(step >= ends))])

    def alert(self, step, ends):
        # the planners' "the kitchen may change at the next step"
        return bool(np.any(ends == step + 1))

    def change_mask(self, s):
        """The env's observed change mask (``get_observation_layout_change_mask``), or None."""
        n = int(np.sum(s.step >= s.ends))
        remaining = int(s.ends[n]) - s.step if n < len(s.ends) else 10**9
        if not 0 < remaining <= max(self.warn, self.ahead):
            return None
        nxt = int(self.seq[n + 1])
        return phase_change_mask(self.phases[s.layout_index], self.phases[nxt])

    def observe(self, s):
        obs = super().observe(s)
        obs.change_mask = self.change_mask(s)
        return obs


class PairView:
    """What a two-kitchen controller is built from: kitchens A and X, H, p, the length."""

    def __init__(self, phase_a, phase_x, H, p, max_steps):
        self.phases = [phase_a, phase_x]
        self.n_phases = 2
        self.H, self.p, self.max_steps = H, p, max_steps


GREEDY_MEMORY = ("stuck", "last_pos", "last_act", "since", "asserting", "last_inv")


class PoolController:
    """One two-kitchen controller per pair (A, X); plays the pair of the coming kitchen."""

    def __init__(self, sim, mode="oracle", opts_for=None, pre="none", a_opts=None, a_where="A", pre_pair="none",
                 split_assign=0, pre_opts=None, pre_steps=20):
        # copies of what may be known; no reference to the simulator (and its sequence)
        self.phases = list(sim.phases)
        self.names = list(sim.names)
        self.a = sim.a_index
        self.changes = list(sim.changes)
        self.H, self.p, self.max_steps = sim.H, sim.p, sim.max_steps
        self.mode = mode
        self.opts_for = opts_for or (lambda letter: {})
        self.pre = pre
        # option a_opts (10-28): planner options that hold only while the cooks are in kitchen A
        # (on top of the pair's), so A and the changed kitchens are played differently; each pair
        # then has two controllers, swapped (memory handed over) at every change. None: off.
        self.a_opts = dict(a_opts) if a_opts else None
        # option a_where (10-29): where a_opts hold -- "A" (default: kitchen A only), "all", or "self":
        # also in any kitchen whose every room with floor works a pot, an ingredient pile and a
        # plate pile itself (no room depends on another across a counter), read off its layout
        self.a_where = a_where
        # option pre_pair (10-29, first-only schedule): what a changed kitchen X assumes comes
        # next before its mask -- "none" (default: the pair X was the coming kitchen of) or
        # "hedge" (X with every station some other change lacks walled over: lay in plates and
        # ingredients and bank dishes for all of them, the whole stretch long)
        self.pre_pair = pre_pair
        # option split_assign (11-03, partition): once the change mask names a coming kitchen that
        # divides the floor, the two cooks are given different rooms of it -- the pair of rooms they
        # reach soonest from where they stand (walking the kitchen in play) -- so that when the wall
        # appears each is on its own side; the zone rules then bring them there in time
        self.split_assign = int(split_assign)  # > 1: only in the last split_assign steps before the change
        # option pre_opts (11-03): planner options that hold only in the last pre_steps steps before each change
        # (the change times are a rule of the fixed schedule), e.g. a full pot or a plated soup at the change;
        # like a_opts, a second controller per pair, swapped with the memory handed over. None: off.
        self.pre_opts = dict(pre_opts) if pre_opts else None
        self.pre_steps = int(pre_steps)
        self.period = int(getattr(sim, "period", 0) or 0)
        self._selfsuff = {}
        self.ctrls = {}
        self.diff = {x: phase_change_mask(self.phases[self.a], self.phases[x]) for x in self.changes}
        # "A first only" schedule (10-29, env option pool_original_first_only; a rule of the
        # setting, like the period, not a draw): A is played once, every later change goes from
        # one change X to another Y. Then a pair controller (X, Y) is built from the change mask
        # seen in X, as (A, X) is from the mask seen in A; on the alternating schedule none of
        # this runs (X is always followed by A, and the (A, X) pair plays it as before).
        self.first_only = bool(getattr(sim, "first_only", False))
        self.pair_diff = {}
        self.last_next = None
        self.key = None

    @staticmethod
    def _pair(k):
        """(X, Y) for a pair key "pair:X:Y" (first-only schedule), else None."""
        if isinstance(k, str) and k.startswith("pair:"):
            _, x, y = k.split(":")
            return int(x), int(y)
        return None

    def _base(self, key):
        return key[0] if isinstance(key, tuple) else key

    def letter(self, x):
        if isinstance(x, tuple):
            x = x[0]
        pr = self._pair(x)
        if pr is not None:
            x = pr[1] if pr[1] >= 0 else pr[0]
        if x == "hedge":
            return "A"
        return self.names[x].split(":")[-1]

    def hedge_of(self, x):
        """Kitchen x with every station that some other change (not x, not A) walls over walled
        over: the coming kitchen x assumes before its mask under pre_pair="hedge"."""
        from baselines.Planner.v2.sim import EMPTY, WALL, Phase

        k = self.phases[x]
        st = k.static.copy()
        for y in self.changes:
            if y == x:
                continue
            ys = self.phases[y].static
            st[(k.static != EMPTY) & (k.static != WALL) & (ys == WALL)] = WALL
        return Phase(st, k.spawn, k.recipe)

    def hedge_phase(self):
        """Kitchen A with every station that some change of the pool walls over walled over:
        the coming kitchen assumed before the mask (``pre="hedge"``), so whatever a change
        can take away (onions, plates, the window) is laid in or banked for."""
        from baselines.Planner.v2.sim import EMPTY, WALL, Phase

        a = self.phases[self.a]
        st = a.static.copy()
        for x in self.changes:
            xs = self.phases[x].static
            gone = (a.static != EMPTY) & (a.static != WALL) & (xs == WALL)
            st[gone] = WALL
        return Phase(st, a.spawn, a.recipe)

    def _build(self, x):
        from baselines.Planner.v2.controllers import build

        if x not in self.ctrls:
            k, in_a = (x[0], x[1]) if isinstance(x, tuple) else (x, False)
            in_pre = isinstance(x, tuple) and len(x) > 2 and x[2]
            pr = self._pair(k)
            if pr is not None:
                nxt = self.phases[pr[1]] if pr[1] >= 0 else self.hedge_of(pr[0])
                view = PairView(self.phases[pr[0]], nxt, self.H, self.p, self.max_steps)
                opts = self.opts_for(self.letter(k))
                # option zones_split: zones from the coming kitchen when both divide the floor
                view.zone_next = bool(opts.get("zones_split", 0))
            else:
                nxt = self.hedge_phase() if k == "hedge" else self.phases[k]
                view = PairView(self.phases[self.a], nxt, self.H, self.p, self.max_steps)
                opts = self.opts_for(self.letter(k) if k != self.a else "A")
            view.period = self.period  # the stretch length (option stock_need sizes the stock by it)
            if in_a:
                opts = {**opts, **self.a_opts}
            if in_pre:
                opts = {**opts, **self.pre_opts}
            self.ctrls[x] = build("oracle" if self.mode == "oracle" else "decentral", view, **opts)
        return self.ctrls[x]

    def view_obs(self, obs, key=None):
        pr = self._pair(self._base(self.key if key is None else key))
        first = self.a if pr is None else pr[0]
        return dataclasses.replace(obs, layout_index=0 if obs.layout_index == first else 1)

    def key_name(self):
        k = self.key[0] if isinstance(self.key, tuple) else self.key
        return "hedge" if k == "hedge" else self.letter(k)

    def self_sufficient(self, idx):
        """Every room of kitchen ``idx`` (with floor) reaches a pot, an ingredient pile and a plate pile."""
        if idx not in self._selfsuff:
            from baselines.Planner.v2.sim import EMPTY, ING_BASE, PLATE_PILE, POT

            st = self.phases[idx].static
            H, W = st.shape
            room = -np.ones((H, W), dtype=int)
            n = 0
            for y in range(H):
                for x in range(W):
                    if st[y, x] != EMPTY or room[y, x] >= 0:
                        continue
                    stack = [(x, y)]
                    room[y, x] = n
                    while stack:
                        cx, cy = stack.pop()
                        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                            nx, ny = cx + dx, cy + dy
                            if 0 <= nx < W and 0 <= ny < H and st[ny, nx] == EMPTY and room[ny, nx] < 0:
                                room[ny, nx] = n
                                stack.append((nx, ny))
                    n += 1
            ok = True
            for r in range(n):
                seen = set()
                for y in range(H):
                    for x in range(W):
                        if room[y, x] != r:
                            continue
                        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                            nx, ny = x + dx, y + dy
                            if 0 <= nx < W and 0 <= ny < H:
                                o = int(st[ny, nx])
                                seen.add("pot" if o == POT else "ing" if o >= ING_BASE else
                                         "plate" if o == PLATE_PILE else None)
                if not {"pot", "ing", "plate"} <= seen:
                    ok = False
            self._selfsuff[idx] = ok
        return self._selfsuff[idx]

    def extra_on(self, idx):
        if idx == self.a:
            return True
        if self.a_where == "all":
            return True
        return self.a_where == "self" and self.self_sufficient(idx)

    def full_key(self, x, obs):
        """The controller key: the pair, and with a_opts whether they hold in the kitchen in play (and with
        pre_opts whether the change is at most pre_steps away)."""
        if self.pre_opts:
            left = self.period - obs.step % self.period
            return (x, bool(self.a_opts) and self.extra_on(obs.layout_index), left <= self.pre_steps)
        return (x, self.extra_on(obs.layout_index)) if self.a_opts else x

    def identify(self, mask):
        hits = [x for x in self.changes if np.array_equal(self.diff[x], mask)]
        if not hits:
            return None
        if self.last_x in hits:
            return self.last_x
        return hits[0]

    def identify_next(self, cur, mask):
        """First-only schedule: the change Y (not the one in play, not A) whose difference
        from the current kitchen is the mask; the one identified last on a tie, else the first."""
        hits = []
        for y in self.changes:
            if y == cur:
                continue
            d = self.pair_diff.get((cur, y))
            if d is None:
                d = self.pair_diff[(cur, y)] = phase_change_mask(self.phases[cur], self.phases[y])
            if np.array_equal(d, mask):
                hits.append(y)
        if not hits:
            return None
        y = self.last_next if self.last_next in hits else hits[0]
        self.last_next = y
        return y

    def wanted(self, obs):
        if obs.layout_index != self.a:
            cur = obs.layout_index
            if self.first_only:
                mask = getattr(obs, "change_mask", None)
                if mask is not None:
                    y = self.identify_next(cur, mask)
                    if y is not None:
                        return f"pair:{cur}:{y}"
                if self.pre_pair == "hedge":
                    return f"pair:{cur}:-1"
                # before the mask: the pair this kitchen was the coming one of, if any
                b = self._base(self.key) if self.key is not None else None
                pr = self._pair(b)
                if pr is not None and pr[1] == cur:
                    return b
            return obs.layout_index
        mask = getattr(obs, "change_mask", None)
        if mask is not None:
            x = self.identify(mask)
            if x is not None:
                return x
        if self.pre == "last" and self.last_x is not None:
            return self.last_x
        if self.pre == "hedge":
            return "hedge"
        if self.pre not in ("none", "last"):
            for x in self.changes:
                if self.letter(x) == self.pre:
                    return x
        return self.a

    def reset(self, obs):
        self.last_x = None
        self.prev_layout = obs.layout_index
        self.last_next = None
        self.key = None
        self.key = self.full_key(self.wanted(obs), obs)
        self.ctrl = self._build(self.key)
        self.ctrl.reset(self.view_obs(obs))
        self.switches = 0

    def _seats(self, c):
        return c.cooks if hasattr(c, "cooks") else [c]

    def _switch(self, key, obs, vobs):
        old = self.ctrl
        new = self._build(key)
        new.reset(vobs)
        for o, n in zip(self._seats(old), self._seats(new)):
            # the change (if any) has been seen by the old controller's memory or is seen now
            n.last_change = o.last_change
            n.last_index = o.last_index
            n.prev_inv = list(o.prev_inv)
            for attr in GREEDY_MEMORY:
                if hasattr(o, attr):
                    setattr(n, attr, getattr(o, attr))
            if self.first_only and obs.layout_index == self.prev_layout:
                # no change this step: the kitchen the old controller has seen is the one in
                # play, which may have the other index in the new pair (X: 1 in (A, X), 0 in (X, Y))
                n.last_index = vobs.layout_index
            self._fix_home(n, obs)
        self.ctrl = new
        self.key = key
        self.switches += 1

    @staticmethod
    def _fix_home(c, obs):
        """A cook standing where the coming split has no floor gets the nearest free part."""
        k = c.kitchen
        if k.zone is None:
            return
        if getattr(k, "same_zone", None) is not None:
            c.home = [k.same_zone, k.same_zone]  # option same_room
            return
        nz = k.phase[k.split_phase].n_rooms
        ph = k.phase[0]
        for i in range(2):
            if 0 <= c.home[i] < nz:
                continue
            taken = c.home[1 - i]
            pose = ph.pose(obs.pos[i][0], obs.pos[i][1], obs.dir[i])
            best = None
            for z in range(min(nz, len(k.to_zone[0]))):
                if z == taken:
                    continue
                d = k.to_zone[0][z][pose]
                if best is None or d < best[0]:
                    best = (d, z)
            if best is not None:
                c.home[i] = best[1]

    def act(self, obs):
        if obs.layout_index != self.a:
            self.last_x = obs.layout_index
        key = self.full_key(self.wanted(obs), obs)
        vobs = self.view_obs(obs, key)
        if key != self.key:
            if obs.layout_index == self.a:
                # back in A and switching at once: the old controller has not seen this
                # step's change; note it so the new one inherits the right last change
                for c in self._seats(self.ctrl):
                    if c.last_index != 0:
                        c.last_change = obs.step
                        c.last_index = 0
            elif self.prev_layout not in (None, self.a) and obs.layout_index != self.prev_layout:
                # one change straight to another (the "A first only" schedule, 10-29; never on
                # the alternating one): both are index 1 of their pair, so mark the change for
                # the new controller to see it this step
                for c in self._seats(self.ctrl):
                    c.last_index = -1
            self._switch(key, obs, vobs)
        if self.split_assign and getattr(obs, "change_mask", None) is not None and (
                self.split_assign <= 1 or self.period - obs.step % self.period <= self.split_assign):
            self._assign_rooms(obs, vobs)
        self.prev_layout = obs.layout_index
        return self.ctrl.act(vobs)

    def _assign_rooms(self, obs, vobs):
        """split_assign: homes in different rooms of the coming split kitchen, by the soonest pair."""
        for c in self._seats(self.ctrl):
            k = c.kitchen
            if k.zone is None or k.to_zone is None:
                return
            if getattr(k, "same_zone", None) is not None:
                c.home = [k.same_zone, k.same_zone]  # option same_room
                return
            cur = vobs.layout_index % 2
            if cur == k.split_phase:
                return  # already split: the homes follow where the cooks are
            nz = k.phase[k.split_phase].n_rooms
            if nz < 2:
                return
            ph = k.phase[cur]
            poses = [ph.pose(obs.pos[i][0], obs.pos[i][1], obs.dir[i]) for i in range(2)]
            best = None
            for z0 in range(nz):
                for z1 in range(nz):
                    if z0 == z1:
                        continue
                    a, b = k.to_zone[cur][z0][poses[0]], k.to_zone[cur][z1][poses[1]]
                    cand = (max(a, b), a + b, z0, z1)
                    if best is None or cand < best:
                        best = cand
            c.home = [best[2], best[3]]


# -- evaluation -----------------------------------------------------------------


def opts_factory(config, set_name, setting):
    from baselines.Planner.v2.configs import CONFIGS, options

    base = options(config, set_name, setting)
    table = CONFIGS.get(config, {}) if config else {}

    def opts_for(letter):
        return {**base, **table.get(f"{set_name}:{letter}", {})}

    return opts_for


_ENVS = {}  # (set, setting) -> (env, PoolSim, jitted reset), built once per worker process


def _env_of(set_name, setting):
    """The env, its PoolSim and its jitted reset, cached per process (11-03, speed: building the env
    and compiling its reset took ~5 s of every episode). The PoolSim holds no episode state but the
    drawn sequence, which ``from_jax`` sets at every reset."""
    key = (set_name, setting)
    if key not in _ENVS:
        import jax

        from baselines.Planner.v2.settings import make_env

        env = make_env(set_name, setting)
        _ENVS[key] = (env, PoolSim(env), jax.jit(env.reset))
    return _ENVS[key]


def play_episode(job):
    set_name, setting, i, base, mode, config, params, pre, record = job
    if "select" in params:
        # option select (11-05): look-ahead choice among option sets, stretch by stretch (lookahead.py)
        from baselines.Planner.v2.lookahead import play_episode_select

        return play_episode_select(job)
    import jax

    from baselines.Planner.v2.settings import episode_of

    env, sim, reset = _env_of(set_name, setting)
    ep = episode_of(setting, i)
    # an evaluation plan (plan_* settings) fixes episode i's kitchen order: reset(key, episode=i)
    _, js = reset(jax.random.PRNGKey(base + i)) if ep is None else reset(jax.random.PRNGKey(base + i), episode=ep)
    s = sim.from_jax(js)
    of = opts_factory(config, set_name, setting)
    params = dict(params)
    # the pre-mask model may come with the options (a config's "pre" key, or --param pre=...)
    pre = params.pop("pre", of("A").get("pre", pre))
    a_opts = params.pop("a_opts", of("A").get("a_opts"))
    a_where = params.pop("a_where", of("A").get("a_where", "A"))
    pre_pair = params.pop("pre_pair", of("A").get("pre_pair", "none"))
    split_assign = params.pop("split_assign", of("A").get("split_assign", 0))
    pre_opts = params.pop("pre_opts", of("A").get("pre_opts"))
    pre_steps = params.pop("pre_steps", of("A").get("pre_steps", 20))
    sim.ahead = int(params.pop("know_ahead", of("A").get("know_ahead", 0)))

    def opts_for(letter):
        return {k: v for k, v in {**of(letter), **params}.items()
                if k not in ("pre", "a_opts", "a_where", "pre_pair", "split_assign", "pre_opts", "pre_steps",
                             "know_ahead")}

    ctrl = PoolController(sim, mode, opts_for, pre, a_opts, a_where, pre_pair, split_assign, pre_opts, pre_steps)
    obs = sim.observe(s)
    ctrl.reset(obs)
    total = 0.0
    per = []  # (kitchen letter, deliveries) per stretch
    acts_log = []
    by_stretch = [0.0] * (-(-sim.max_steps // sim.period))  # team points per stretch index (step // period)
    for _ in range(sim.max_steps):
        if not per or per[-1][0] != sim.names[s.layout_index]:
            per.append([sim.names[s.layout_index], 0])
        k = s.step // sim.period
        acts = ctrl.act(obs)
        if record:
            acts_log.append([int(a) for a in acts])
        r = sim.step(s, acts)
        total += r
        by_stretch[k] += r
        per[-1][1] += int(round(r / 20.0))
        obs = sim.observe(s)
    return dict(set=set_name, setting=setting, episode=i, score=total, stretches=per, by_stretch=by_stretch,
                actions=acts_log if record else None, params=job[6])


def play_episode_retry(job, tries=3):
    """``play_episode``, tried again on a flaky XLA CPU compile error (seen under memory
    pressure: "Failed to materialize symbols"); the episode is deterministic, so a retry
    gives the same result."""
    for k in range(tries):
        try:
            return play_episode(job)
        except Exception as exc:  # noqa: BLE001
            if k == tries - 1 or "materialize" not in str(exc):
                raise
            time.sleep(5)


def _collect(r, cells):
    cells.setdefault((r["setting"], r["set"]), []).append(r)


def summarize_stretches(eps):
    """Deliveries per 75-step stretch, by kitchen letter (A, B, ...)."""
    acc = {}
    for e in eps:
        for name, n in e["stretches"]:
            acc.setdefault(name.split(":")[-1], []).append(n)
    return {k: round(float(np.mean(v)), 2) for k, v in sorted(acc.items())}


def main(argv=None):
    from baselines.Planner.v2.eval import parse_params
    from baselines.Planner.v2.settings import FAMILY_SETTINGS, PALETTE_MAPS, PALETTE_SETTINGS, family_maps

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["oracle", "greedy"], default="oracle")
    p.add_argument("--config", default=None)
    p.add_argument("--settings", nargs="+", default=list(PALETTE_SETTINGS))
    p.add_argument("--maps", nargs="+", default=None,
                   help="default: the palette sets, or for a family setting (fam_*) the maps it is scored on")
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--base", type=int, default=1000)
    p.add_argument("--no-dedupe", action="store_true", help="play every plan episode, also repeated orders")
    p.add_argument("--episode-ids", type=int, nargs="*", default=None,
                   help="play only these episode numbers (default 0 .. episodes - 1); a screen subset")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--pre", default="none")
    p.add_argument("--param", nargs="*", default=[])
    p.add_argument("--name", default=None)
    p.add_argument("--no-save", action="store_true")
    p.add_argument("--record", action="store_true", help="keep the actions (for replays) in outputs/oracle/pool_actions/")
    p.add_argument("--cell-options", default=None,
                   help="JSON file {\"<setting>:<set>\": {options}}: play exactly these cells, each with its own "
                        "options (on top of --param), in one worker pool")
    args = p.parse_args(argv)
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    params = parse_params(args.param)
    def maps_of(setting):
        if args.maps is not None:
            return args.maps
        return family_maps(setting) if setting in FAMILY_SETTINGS else PALETTE_MAPS

    ids = list(range(args.episodes)) if args.episode_ids is None else list(args.episode_ids)
    args.episodes = len(ids)
    if args.cell_options:
        cell_opts = json.loads(Path(args.cell_options).read_text())
        jobs = [(key.split(":")[1], key.split(":")[0], i, args.base, args.mode, args.config, {**prm, **params},
                 args.pre, args.record) for key, prm in cell_opts.items() for i in ids]
    else:
        jobs = [(m, s, i, args.base, args.mode, args.config, params, args.pre, args.record)
                for s in args.settings for m in maps_of(s) for i in ids]
    # an evaluation plan's episodes with the same kitchen order are the same episode (the reset key changes
    # nothing there and the planners are deterministic): play one of each order, copy it to the others
    from baselines.Planner.v2.settings import FAMILY_PLAN_SETTINGS

    run_jobs, copies, first = [], {}, {}
    for job in jobs:
        set_name, setting, i = job[0], job[1], job[2]
        if setting in FAMILY_PLAN_SETTINGS and not args.no_dedupe:
            from jaxmarl.environments.overcooked_v3.layout_pools import palette_plan

            order = palette_plan(FAMILY_PLAN_SETTINGS[setting])[i % 24]
            rep = first.setdefault((set_name, setting, order, json.dumps(job[6], sort_keys=True)), i)
            if rep != i:
                copies.setdefault((setting, set_name, rep), []).append(i)
                continue
        run_jobs.append(job)
    cells = {}
    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(max(1, min(args.workers, 8, len(run_jobs))), maxtasksperchild=6) as pool:  # workers grow ~1 GB per episode
        for r0 in pool.imap_unordered(play_episode_retry, run_jobs):
            if r0.get("select_log") is not None and not args.no_save:
                with (OUT / "select_log.jsonl").open("a") as fh:
                    fh.write(json.dumps(dict(name=args.name, set=r0["set"], setting=r0["setting"],
                                             episode=r0["episode"], log=r0["select_log"])) + "\n")
            for r in [r0] + [dict(r0, episode=k) for k in copies.get((r0["setting"], r0["set"], r0["episode"]), [])]:
                _collect(r, cells)
            key = (r0["setting"], r0["set"])
            if len(cells[key]) < args.episodes:
                continue
            eps = sorted(cells[key], key=lambda e: e["episode"])
            scores = [e["score"] for e in eps]
            per = summarize_stretches(eps)
            print(f"  {key[0]:10s} {key[1]:20s} {args.mode:6s} mean {np.mean(scores):6.1f} std {np.std(scores):5.1f} "
                  f"min {min(scores):4.0f}  per-stretch {per}  ({time.time() - t0:.0f}s)", flush=True)
            if args.record:
                d = OUT / "pool_actions" / (args.name or args.mode)
                d.mkdir(parents=True, exist_ok=True)
                (d / f"{key[1]}_{key[0]}.json").write_text(json.dumps([e["actions"] for e in eps]))
            if not args.no_save:
                OUT.mkdir(parents=True, exist_ok=True)
                with (OUT / "results.jsonl").open("a") as fh:
                    fh.write(json.dumps(dict(
                        name=args.name or f"py_{args.mode}_palette", controller=f"pool_{args.mode}",
                        config=args.config, params=eps[0].get("params", params), pre=args.pre, timed=True,
                        setting=key[0], map=key[1], episodes=len(scores), base=args.base,
                        mean=float(np.mean(scores)), std=float(np.std(scores)), scores=scores,
                        per_stretch=per, jax=False, time=time.strftime("%Y-%m-%d %H:%M:%S"),
                        stretch_points=[float(np.mean([e["by_stretch"][k] for e in eps]))
                                        for k in range(len(eps[0]["by_stretch"]))],
                    )) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
