"""Rollout policy improvement on top of the beam controller ("rollout").

At a task decision (some cook's hands changed, or every ``r_every`` steps) the
beam's best finished plans with distinct first tasks (up to ``r_k``) are the
candidates. Each is played out in the simulator for ``r_h`` steps with the
base controller (the same beam controller and options) after imposing the
candidate's first tasks, on ``r_m`` sampled futures, and the candidate with
the best mean (discounted deliveries + the planner's potential of the final
state) is imposed on the real cooks until their hands change.

The futures are drawn from what the cooks may know only: the step, the step
the last change was seen, the still stretch H and the change probability p.
After the earliest possible change (last + H + 1) every step changes the
kitchen with probability p, and each change starts a new still stretch. The
real schedule never enters a rollout: rollout states are built from the
observation and a sampled schedule.
"""

from __future__ import annotations

import random

import numpy as np

from baselines.Planner.v2.controllers import Oracle
from baselines.Planner.v2.sim import COOKED, NEVER, PLATE, SimState


def sample_ends(rng, step, last_change, n_before, H, p, max_steps):
    """A schedule consistent with what is known: ``n_before`` changes so far
    (the last at ``last_change``), future ones drawn from the hazard model."""
    ends = [last_change] * n_before
    t = max(step + 1, last_change + H + 1)
    while t < max_steps:
        if rng.random() < p:
            ends.append(t)
            t += H + 1
        else:
            t += 1
    ends.append(NEVER)
    return np.array(ends, dtype=np.int64)


class RolloutOracle(Oracle):
    def __init__(self, sim, r_k=3, r_h=50, r_m=2, r_every=0, r_gamma=0.99, r_pot=1.0, r_base=None, seed=0, **kw):
        super().__init__(sim, **kw)
        self.stepper = sim  # dynamics only; every rollout state carries a sampled schedule
        # the base policy of the rollouts: these options, optionally overridden (e.g. a cheaper beam)
        self.base = Oracle(sim, **{**kw, **(r_base or {})})
        self.r_k, self.r_h, self.r_m, self.r_every = r_k, r_h, r_m, r_every
        self.r_gamma, self.r_pot = r_gamma, r_pot
        self.rng = random.Random(seed)
        self.max_steps = sim.max_steps

    def reset(self, obs):
        super().reset(obs)
        self.force = [None, None]
        self.n_changes = 0

    def act(self, obs):
        if obs.layout_index != self.last_index:
            self.n_changes += 1
        decision = obs.inv != self.prev_inv or self.tasks[0] is None or self.tasks[1] is None or (
            self.r_every and obs.step % self.r_every == 0)
        acts = None
        if decision and self.r_k > 1:
            # plan as usual (this also updates the controller's memory), then compare
            ph_index = obs.layout_index
            super().act(obs)  # sets tasks, last_done
            cands = []
            seen = set()
            for n in self.planner.last_done:
                key = tuple(t.key() if t is not None else None for t in n.first)
                if key in seen:
                    continue
                seen.add(key)
                cands.append(n.first)
                if len(cands) >= self.r_k:
                    break
            if len(cands) > 1:
                futures = [sample_ends(self.rng, obs.step, self.last_change, self.n_changes, self.H, self.p,
                                       self.max_steps) for _ in range(self.r_m)]
                vals = [np.mean([self.rollout(obs, c, ends) for ends in futures]) for c in cands]
                best = cands[int(np.argmax(vals))]
                self.set_force(obs, [t if t is not None and t.kind != "wait" else None for t in best])
                self.tasks = list(best)
            ph = self.kitchen.of(ph_index)
            self.apply_force(obs, False)
            return self.execute(obs, ph)
        return super().act(obs)

    def rollout(self, obs, first, ends):
        s = SimState(obs.step, obs.layout_index, [list(p) for p in obs.pos], list(obs.dir), list(obs.inv),
                     obs.static.copy(), obs.items.copy(), obs.timer.copy(), obs.recipe, obs.previous_recipe,
                     obs.legacy, ends)
        b = self.base
        # the base controller continues from this controller's memory
        b.last_change, b.last_index = self.last_change, self.last_index
        b.home = list(self.home)
        b.tasks = list(self.tasks)
        b.prev_inv = list(obs.inv)
        b.last_plan_step = -10**9
        b.next_task = list(getattr(self, "next_task", [None, None]))
        b.motion.prev_first = getattr(self.motion, "prev_first", None)
        b.set_force(obs, [t if t is not None and t.kind != "wait" else None for t in first])
        sim = self.stepper
        o = sim.observe(s)
        total, g = 0.0, 1.0
        for _ in range(self.r_h):
            if s.step >= self.max_steps:
                break
            a = b.act(o)
            total += g * sim.step(s, a)
            g *= self.r_gamma
            o = sim.observe(s)
        b.force = [None, None]
        if self.r_pot and s.step < self.max_steps:
            ph = self.kitchen.of(o.layout_index)
            legacy = (o.previous_recipe | PLATE | COOKED) if o.legacy > 0 else None
            b.planner.set_context(o.recipe, ph, legacy_dish=legacy)
            total += self.r_pot * g * b.planner.potential(b.root(o, ph), o.recipe)
        return total
