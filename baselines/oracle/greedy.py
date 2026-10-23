"""GREEDY mode: the oracle's planner, run by each cook for itself.

A ``GreedyCook`` controls one seat. It plans with the same beam over the same
task model as the joint oracle, but only its own cook gets tasks. It knows
nothing of the partner's plan, task or next action; the partner enters the
model only as a prediction from what can be seen:

* holding an ingredient: it will put it into the nearest pot that can take
  it; a plate: it will take the soup of the nearest full pot; a dish: it
  will deliver it at the nearest window -- each timed by the walk there;
* empty-handed: nothing is assumed.

After that the partner leaves the model (it neither works nor blocks a
station any more), so the plan never relies on the partner's help beyond
the item it already carries. Moving, the cook treats the partner's predicted
walk (or its current cell) as an obstacle it plans around, and when it has
been stuck for a few steps it side-steps at random (seeded per seat), which
breaks a stand-off with any partner, a copy of itself included.

The random draws are counter-based -- u = uniform(fold_in(fold_in(PRNGKey(seed),
seat), 2 * step + purpose)) -- so the JAX version draws the very same numbers.

``Decentral`` plays two GreedyCooks, one per seat, each seeing only the
observation and its own memory.
"""

from __future__ import annotations

from baselines.oracle.controllers import Oracle
from baselines.oracle.planner import Task
from baselines.oracle.sim import A_INTERACT, A_STAY, COOKED, PLATE, count, counts, is_ingredient, DIR_ACTION

GONE = 10**8


class GreedyCook(Oracle):
    def __init__(self, sim, seat=0, stuck_steps=3, no_progress=4, assert_steps=4, seed=0, commit=1, **kw):
        super().__init__(sim, **kw)
        self.seat = seat
        # commit=1: progress is lost on a change of goal too (not only when the goal is not
        # neared), and while asserting the cook also plans without the partner's prediction --
        # this breaks two copies that keep swapping targets in step (each yielding the pot it
        # predicts the other takes). commit=0: the round-4 first version.
        self.commit = commit
        self.stuck_steps = stuck_steps
        self.no_progress = no_progress
        self.assert_steps = assert_steps
        import jax

        self._jax = jax
        self.key = jax.random.fold_in(jax.random.PRNGKey(seed), seat)

    def uniform(self, step, purpose):
        jr = self._jax.random
        return float(jr.uniform(jr.fold_in(self.key, 2 * step + purpose), dtype="float32"))

    def reset(self, obs):
        super().reset(obs)
        self.stuck = 0
        self.last_pos = list(obs.pos[self.seat])
        self.last_act = A_STAY
        self.goal_key = None
        self.best_d = 10**9
        self.since = 0
        self.asserting = 0
        self.last_inv = obs.inv[self.seat]

    # -- the partner, from what can be seen -------------------------------------

    def predict_partner(self, obs, ph, root):
        """The partner's likely next interaction (a Task), or None."""
        j = 1 - self.seat
        pose, held = root.cooks[j][0], root.cooks[j][1]
        t0 = obs.step
        cost_to, best_spot = ph.cost_to, ph.best_spot
        best = None
        if held == 0:
            return None
        if held & COOKED:
            for g in ph.goals:
                d = cost_to[g][pose]
                if d < 1000 and (best is None or d < best[0]):
                    best = (d, g, "deliver", t0 + d)
        elif held == PLATE:
            for c, (cont, ready, *_) in root.pots.items():
                d = cost_to[c][pose]
                if d >= 1000 or not (cont & COOKED or ready is not None):
                    continue
                at = max(t0 + d, ready if ready is not None else 0)
                if best is None or at < best[3]:
                    best = (d, c, "soup", at)
        elif is_ingredient(held):
            want = counts(obs.recipe)
            have_h = counts(held)
            for c, (cont, ready, free_from, *_) in root.pots.items():
                d = cost_to[c][pose]
                if d >= 1000 or ready is not None or cont & COOKED or count(cont) >= count(obs.recipe):
                    continue
                have = counts(cont)
                if all(have[k] + have_h[k] <= want[k] for k in range(3)) and (best is None or d < best[0]):
                    best = (d, c, "put_pot", t0 + d)
        if best is None:
            return None
        d, c, kind, at = best
        return Task(c, kind, best_spot[c][pose], at, held)

    # -- acting ---------------------------------------------------------------

    def act(self, obs):
        me, j = self.seat, 1 - self.seat
        if obs.layout_index != self.last_index:
            self.last_change = obs.step
            self.last_index = obs.layout_index
            self.tasks = [None, None]
        ph = self.kitchen.of(obs.layout_index)
        legacy = (obs.previous_recipe | PLATE | COOKED) if obs.legacy > 0 else None
        allowed, extra, stock = self.strategy(obs, ph)
        keep = [t.key() if t is not None else None for t in self.tasks]
        keep[j] = None
        root = self.root(obs, ph)
        if self.commit:
            # assert now (before planning) on the progress lost so far
            if obs.inv[me] != self.last_inv:
                self.since = 0
            self.last_inv = obs.inv[me]
            if self.asserting > 0:
                self.asserting -= 1
            elif self.since >= self.no_progress and self.uniform(obs.step, 0) < 0.5:
                self.asserting = self.assert_steps
                self.since = 0
        pt = self.predict_partner(obs, ph, root)
        if self.commit and self.asserting > 0:
            pt = None  # asserting: my own plan, as if the partner took nothing
        pl = self.planner
        pl.set_context(obs.recipe, ph, extra, legacy, None, stock, self.next_recipe, self.compat_risk, self.park)
        pl.now = obs.step
        if pt is not None:
            pl.apply(root, j, pt, obs.recipe, obs.step, pl.potential(root, obs.recipe))
        # the partner leaves the model: it takes no tasks and holds no station
        root.cooks[j][2] = GONE
        root.cooks[j][3] = GONE
        root.score = 0.0
        best = pl.plan(root, obs.recipe, ph, obs.step, keep=keep, legacy_dish=legacy, allowed=allowed,
                       extra_plates=extra, stock_cells=stock, next_recipe=self.next_recipe,
                       compat_risk=self.compat_risk, park_cells=self.park)
        t = best.first[me]
        self.tasks = [None, None]
        self.tasks[me] = t
        self.tasks[j] = pt
        goals = [None, None]
        inter = [False, False]
        home = self.go_home(obs, ph, me)
        if home is not None:
            goals[me] = home
        elif t is not None and t.kind != "wait" and t.cell is not None:
            goals[me] = frozenset(ph.spots[t.cell])
            inter[me] = self.valid_now(obs, me, t)
        if pt is not None and pt.cell in ph.spots:
            goals[j] = frozenset(ph.spots[pt.cell])
        poses = [ph.pose(obs.pos[i][0], obs.pos[i][1], obs.dir[i]) for i in range(2)]
        # progress toward the goal; no progress for a while -> take the right of way for a
        # few steps on a coin flip (breaks symmetric give-way with any partner)
        if self.commit:
            if goals[me] is not None:
                d = self.motion.field(ph, goals[me])[poses[me]]
                if goals[me] == self.goal_key and d < self.best_d:
                    self.best_d, self.since = d, 0
                else:
                    if goals[me] != self.goal_key:
                        self.goal_key, self.best_d = goals[me], d
                    self.since += 1
            else:
                self.goal_key, self.best_d, self.since = None, 10**9, 0
        else:
            if goals[me] is not None:
                d = self.motion.field(ph, goals[me])[poses[me]]
                if goals[me] != self.goal_key or d < self.best_d:
                    self.goal_key, self.best_d, self.since = goals[me], d, 0
                else:
                    self.since += 1
            else:
                self.goal_key, self.best_d, self.since = None, 10**9, 0
            if self.asserting > 0:
                self.asserting -= 1
            elif self.since >= self.no_progress and self.uniform(obs.step, 0) < 0.5:
                self.asserting = self.assert_steps
                self.since = 0
        prio = me if self.asserting > 0 else (j if goals[j] is not None else None)
        a = self.motion.act(ph, poses, goals, inter, priority=prio)[me]
        # stuck: tried to move and did not, several steps running -> random side-step
        if self.last_act in DIR_ACTION.values() and list(obs.pos[me]) == self.last_pos:
            self.stuck += 1
        elif list(obs.pos[me]) != self.last_pos:
            self.stuck = 0
        if self.stuck >= self.stuck_steps and a != A_INTERACT:
            free = []
            for d in range(4):
                v = ph.nxt_list[poses[me]][d]
                if v // 4 != poses[me] // 4 and v // 4 != poses[j] // 4:
                    free.append(DIR_ACTION[d])
            if free:
                a = free[min(int(self.uniform(obs.step, 1) * len(free)), len(free) - 1)]
                self.stuck = 0
        self.last_pos = list(obs.pos[me])
        self.last_act = a
        return a


class Decentral:
    """Two GreedyCooks, one per seat; nothing passes between them."""

    def __init__(self, sim, **kw):
        self.cooks = [GreedyCook(sim, seat=0, **kw), GreedyCook(sim, seat=1, **kw)]
        self.tasks = [None, None]

    def reset(self, obs):
        for c in self.cooks:
            c.reset(obs)

    def act(self, obs):
        acts = [self.cooks[0].act(obs), self.cooks[1].act(obs)]
        self.tasks = [self.cooks[0].tasks[0], self.cooks[1].tasks[1]]
        return acts
