"""Option ``select`` (11-05, family-set plans): the ORACLE picks, stretch by stretch, which of several option sets
plays, by playing each forward in its own model of the kitchen.

The planner's options were tuned per set, the same for every kitchen of the set, though kitchens of one set want
different things (a supplier in one, none in another; stock laid in before one change and not before another).
Here the cell's options are the first candidate and ``select`` lists further candidates (option overrides on top
of the cell's). At each decision point -- step 0 and every step a change mask first shows the coming kitchen
(``period - warn`` into a stretch) -- every candidate is played forward from the current state in a copy of the
simulator, with the candidate's own controller (the playing one is copied as it stands; another is handed the
playing one's memory, as ``PoolController`` hands it over at a swap), until the next decision point: the
following mask, the step the coming-after kitchen would first be shown, or the end of the episode. The candidate
with the most points plus a value of what is left in hand and in the pots (``terminal_value``) plays until the
next decision point; ties keep the one playing, then the earlier candidate.

What the look-ahead may know is what the controllers know: the current state, the kitchens of the set, the fixed
change period, and the coming kitchen once its mask shows (identified from the mask as ``PoolController`` does;
on a tie the first, or the one seen last). The model's schedule is the true one up to the kitchen in play and the
identified coming kitchen after that (repeated: no later change shows within the look-ahead, which ends before
the next mask). It never reads the drawn sequence beyond that.

Python reference only; deterministic, so the recorded actions replay in the JAX env as any other cell's.
"""

from __future__ import annotations

import copy

import numpy as np

from baselines.Planner.v2.sim import COOKED, PLATE, POT, count


def terminal_value(s, recipe_size=3):
    """Points the state is worth at a look-ahead's end: dishes, soups in the pots, onions on the way."""
    v = 0.0
    for held in s.inv:
        if held & COOKED:
            v += 16.0
        elif held == PLATE:
            v += 0.5
        elif held:
            v += 1.0
    pots = np.argwhere(s.static == POT)
    for y, x in pots:
        it = int(s.items[y, x])
        t = int(s.timer[y, x])
        if it & COOKED:
            v += 14.0
        elif t > 0:
            v += 10.0 + 4.0 * (1.0 - t / 20.0)
        elif it:
            v += 2.5 * count(it)
    # dishes on counters
    dish = (s.items & COOKED).astype(bool) & (s.static != POT)
    v += 15.0 * int(np.sum(dish))
    return v


class Selector:
    """Plays one of several ``PoolController``s at a time; picks among them by look-ahead (see module doc)."""

    def __init__(self, sim, make, n_cands, log=None, mid=(), full=0, stock_w=0.0):
        self.sim = sim  # used only as the model's dynamics; its sequence is replaced in every look-ahead copy
        self.make = make  # j -> a fresh PoolController for candidate j
        self.n = n_cands
        self.period = int(sim.period)
        self.warn = int(sim.warn)
        self.max_steps = int(sim.max_steps)
        self.cands = [None] * n_cands
        self.active = 0
        self.log = log if log is not None else []
        # option select_mid: further decision points this many steps into each stretch (before its mask); their
        # look-ahead ends at the mask
        self.mid = tuple(int(m) for m in mid)
        # option select_full (11-06, Blackout: stock for a kitchen without a pile): when the coming kitchen lacks a
        # pile (an ingredient's or the plates') that the kitchen in play has, the look-ahead from its mask runs to
        # the end of the coming stretch (not to its mask), so that what the stock left at the change can still
        # cook there counts
        self.full = int(full)
        # option select_stock = w (11-06): a look-ahead that ends before the kitchen after it is known also counts the
        # stock left out for it -- onions (plates) on counters and in hands, up to what one stretch cooks with, times
        # the share of the set's changed kitchens (other than the one in play) without an onion (plate) pile, w per
        # soup's worth (an onion a third of a soup, a plate one)
        self.stock_w = float(stock_w)
        self.steps_per_soup = 40

    @staticmethod
    def _piles(static):
        from baselines.Planner.v2.sim import ING_BASE, PLATE_PILE

        return {int(v) for v in np.unique(static) if v >= ING_BASE or v == PLATE_PILE}

    def _stock_value(self, s):
        from baselines.Planner.v2.sim import ING_BASE, PLATE_PILE

        ph = self.sim.phases
        cur = int(s.layout_index)
        others = [x for x in self.sim.changes if x != cur]  # the set's changed kitchens (a rule, not the draw)
        if not others:
            return 0.0
        lack_on = sum(1 for x in others if not (ph[x].static >= ING_BASE).any()) / len(others)
        lack_pl = sum(1 for x in others if not (ph[x].static == PLATE_PILE).any()) / len(others)
        if not lack_on and not lack_pl:
            return 0.0
        on = pl = 0
        for y, x in zip(*np.nonzero(s.items)):
            if s.static[y, x] == POT:
                continue
            it = int(s.items[y, x])
            if it & COOKED:
                continue
            if it & PLATE:
                pl += 1
            else:
                on += count(it)
        for v in s.inv:
            v = int(v)
            if v & COOKED or not v:
                continue
            if v & PLATE:
                pl += 1
            else:
                on += count(v)
        n = -(-self.period // self.steps_per_soup)
        return self.stock_w * (lack_on * min(on, 3 * n) / 3.0 + lack_pl * min(pl, n))

    def _loses_pile(self, cur, nxt):
        ph = self.sim.phases
        return bool(self._piles(ph[cur].static) - self._piles(ph[nxt].static))

    # -- what may be known ------------------------------------------------

    def _next_from_mask(self, obs):
        """The coming kitchen named by the mask (None before the mask), as the playing controller identifies it."""
        mask = getattr(obs, "change_mask", None)
        if mask is None:
            return None
        pc = self.cands[self.active]
        from baselines.Planner.v2.pool import phase_change_mask

        cur = obs.layout_index
        pool = [x for x in pc.changes if x != cur]
        hits = [y for y in pool if np.array_equal(phase_change_mask(pc.phases[cur], pc.phases[y]), mask)]
        if not hits:
            return None
        last = pc.last_next if cur != pc.a else pc.last_x
        return last if last in hits else hits[0]

    def _model(self, s, nxt):
        """A copy of the simulator whose sequence is what is known: the past and present, then ``nxt``."""
        m = copy.copy(self.sim)
        n = int(np.sum(s.step >= s.ends))  # stretch index now
        seq = np.array(self.sim.seq, copy=True)
        if nxt is None:
            seq[n + 1:] = seq[n]
        else:
            seq[n + 1:] = nxt
        m.seq = seq
        return m

    # -- candidates -------------------------------------------------------

    def _cand(self, j):
        if self.cands[j] is None:
            self.cands[j] = self.make(j)
        return self.cands[j]

    def _synced(self, j, obs):
        """Candidate j's controller holding the playing one's memory (the playing one itself for j == active)."""
        act = self.cands[self.active]
        if j == self.active:
            return act
        pc = self._cand(j)
        pc.last_x = act.last_x
        pc.prev_layout = act.prev_layout
        pc.last_next = act.last_next
        pc.switches = getattr(act, "switches", 0)
        key = pc.full_key(pc.wanted(obs), obs)
        pc.ctrl = act.ctrl  # the old controller whose memory _switch hands over
        pc.key = ("__sync__",)
        pc._switch(key, obs, pc.view_obs(obs, key))
        # a controller of the other mode has another number of seats (ORACLE one, GREEDY two): every seat gets the
        # change memory _switch handed to the first
        seats = pc._seats(pc.ctrl)
        for n in seats[1:]:
            n.last_change, n.last_index = seats[0].last_change, seats[0].last_index
        return pc

    def reset(self, obs):
        pc = self._cand(0)
        pc.reset(obs)
        self.active = 0

    def _decide(self, obs, s):
        t = s.step
        if t % self.period < self.period - self.warn:
            end = t - t % self.period + self.period - self.warn
        else:
            end = t + self.period
        end = min(end, self.max_steps)
        nxt = self._next_from_mask(obs)
        if self.full and nxt is not None and self._loses_pile(int(s.layout_index), int(nxt)):
            end = min(t - t % self.period + 2 * self.period, self.max_steps)
        scores = []
        for j in range(self.n):
            import sys

            jx = sys.modules.get("jax")  # GREEDY cooks hold the jax module (their tie-break draws): shared, not copied
            pc = copy.deepcopy(self._synced(j, obs), {id(jx): jx} if jx is not None else None)
            m = self._model(s, nxt)
            ss = s.copy()
            o = m.observe(ss)
            total = 0.0
            while ss.step < end:
                a = pc.act(o)
                total += m.step(ss, a)
                o = m.observe(ss)
            val = total + (terminal_value(ss) if ss.step < self.max_steps else 0.0)
            if self.stock_w and ss.step < self.max_steps:
                val += self._stock_value(ss)
            scores.append(val)
        best = self.active
        for j in range(self.n):
            if scores[j] > scores[best] + 1e-9:
                best = j
        self.log.append((t, int(s.layout_index), None if nxt is None else int(nxt), [round(x, 2) for x in scores], best))
        if best != self.active:
            pc = self._synced(best, obs)
            self.active = best

    def act(self, obs, s):
        t = s.step
        if t == 0 or (t % self.period == self.period - self.warn and getattr(obs, "change_mask", None) is not None) \
                or (t % self.period in self.mid and t % self.period < self.period - self.warn):
            self._decide(obs, s)
        return self.cands[self.active].act(obs)


POOL_KEYS = ("pre", "a_opts", "a_where", "pre_pair", "split_assign", "pre_opts", "pre_steps", "know_ahead")


def make_factory(sim, of, params, overrides, mode, pre):
    """j -> a fresh ``PoolController`` for candidate j (the cell's options ``params`` with override j on top).

    An override may name the other planner (``"mode": "greedy"``: each cook plans alone) with options of its own;
    option ``replace`` (11-16, per-kitchen choice among whole option sets, e.g. a set's tuned options): the
    override's options alone, not on top of the cell's (0 / absent: on top, as before)."""
    from baselines.Planner.v2.pool import PoolController

    DEFAULTS = dict(pre=pre, a_opts=None, a_where="A", pre_pair="none", split_assign=0, pre_opts=None, pre_steps=20)

    def make(j):
        prm = {**params, **overrides[j]}
        prm.pop("know_ahead", None)
        cmode = prm.pop("mode", mode)
        if cmode != mode or overrides[j].get("replace", 0):
            prm = {k: v for k, v in overrides[j].items() if k not in ("mode", "replace")}
        pk = {k: prm.pop(k, of("A").get(k, d)) for k, d in DEFAULTS.items()}

        def opts_for(letter, prm=prm):
            return {k: v for k, v in {**of(letter), **prm}.items() if k not in POOL_KEYS}

        return PoolController(sim, cmode, opts_for, pk["pre"], pk["a_opts"], pk["a_where"], pk["pre_pair"],
                              pk["split_assign"], pk["pre_opts"], pk["pre_steps"])

    return make


def play_episode_select(job):
    """``pool.play_episode`` with option ``select`` = [override, ...]: the cell's options are candidate 0."""
    set_name, setting, i, base, mode, config, params, pre, record = job
    import jax

    from baselines.Planner.v2.pool import _env_of, opts_factory
    from baselines.Planner.v2.settings import episode_of

    env, sim, reset = _env_of(set_name, setting)
    ep = episode_of(setting, i)
    _, js = reset(jax.random.PRNGKey(base + i)) if ep is None else reset(jax.random.PRNGKey(base + i), episode=ep)
    s = sim.from_jax(js)
    of = opts_factory(config, set_name, setting)
    params = dict(params)
    overrides = [{}] + list(params.pop("select"))
    mid = params.pop("select_mid", ())
    full = params.pop("select_full", 0)
    stock_w = params.pop("select_stock", 0.0)
    sim.ahead = int(params.pop("know_ahead", of("A").get("know_ahead", 0)))
    make = make_factory(sim, of, params, overrides, mode, pre)
    log = []
    ctrl = Selector(sim, make, len(overrides), log, mid, full, stock_w)
    obs = sim.observe(s)
    ctrl.reset(obs)
    total = 0.0
    per = []
    acts_log = []
    by_stretch = [0.0] * (-(-sim.max_steps // sim.period))
    for _ in range(sim.max_steps):
        if not per or per[-1][0] != sim.names[s.layout_index]:
            per.append([sim.names[s.layout_index], 0])
        k = s.step // sim.period
        acts = ctrl.act(obs, s)
        if record:
            acts_log.append([int(a) for a in acts])
        r = sim.step(s, acts)
        total += r
        by_stretch[k] += r
        per[-1][1] += int(round(r / 20.0))
        obs = sim.observe(s)
    return dict(set=set_name, setting=setting, episode=i, score=total, stretches=per, by_stretch=by_stretch,
                actions=acts_log if record else None, params=job[6], select_log=log)
