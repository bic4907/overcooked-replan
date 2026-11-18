"""The repo's GreedyPlanner (all dials 0) in both seats, minus what it may not see.

``GreedyPlanner`` reads two things that give the change time away:

* ``state.steps_until_layout_change`` (the true countdown), and
* ``env._get_move_area(state)``, which looks up the kitchen of the *next*
  step from the drawn schedule (so a cell about to close reads as blocked
  one step early).

Here the planner gets an env view whose move area is the current floor only,
and a state whose countdown is replaced by an estimate built from what the
cooks may know: the step, the step they saw the last change happen, the still
stretch H and the change probability p. The earliest possible change is
``last + H + 1``; after it the wait is geometric, so the estimate is the
remaining still stretch plus the mean geometric wait ``(1 - p) / p``. At
p = 1 that is exact, as it should be: the schedule is then fixed by H alone.
The schedule itself is replaced by a dummy before the planner sees the state.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from baselines.Planner.v1.planner import GreedyPlanner
from jaxmarl.environments.overcooked_v3.common import StaticObject


class SafeEnvView:
    """The env, except that the move area cannot see the next kitchen."""

    def __init__(self, env):
        self._env = env

    def __getattr__(self, name):
        return getattr(self._env, name)

    def _get_move_area(self, state):
        return state.grid[:, :, 0] == StaticObject.EMPTY


class SafeGreedy:
    """GreedyPlanner in both seats, fed an estimated countdown."""

    def __init__(self, env):
        self.env = env
        self.planner = GreedyPlanner(SafeEnvView(env))
        self.H = int(env.schedule_honeymoon_steps)
        self.p = float(env.schedule_change_prob)

    def initial_carry(self, state):
        return (self.planner.initial_carry(self._blind(state, jnp.int32(0))), jnp.int32(0), state.layout_index)

    def _blind(self, state, estimate):
        return state.replace(
            steps_until_layout_change=estimate.astype(jnp.int32),
            schedule_ends=jnp.full_like(state.schedule_ends, jnp.iinfo(jnp.int32).max),
        )

    def actions(self, carry, state, key):
        inner, last_change, last_index = carry
        last_change = jnp.where(state.layout_index != last_index, state.step, last_change)
        earliest = last_change + self.H + 1
        mean_wait = int(round((1.0 - self.p) / self.p))
        estimate = jnp.maximum(earliest - state.step, 0) + mean_wait
        inner, actions = self.planner.actions(inner, self._blind(state, estimate), key)
        return (inner, last_change, state.layout_index), actions
