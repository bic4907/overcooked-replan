"""Overcooked V3: Overcooked V2 dynamics with cyclic map changes."""

from typing import Union

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jaxtyping import PRNGKeyArray

from jaxmarl.environments.multi_agent_env import Actions
from jaxmarl.environments.overcooked_v3.common import (
    DIR_TO_VEC,
    Direction,
    DynamicObject,
    Position,
    StaticObject,
)
from jaxmarl.environments.overcooked_v3.dynamic_layouts import (
    DynamicLayout,
    DynamicLayoutPool,
    dynamic_layouts,
)
from jaxmarl.environments.overcooked_v3.overcooked import (
    ObservationType,
    OvercookedV3Base,
    State,
)
from jaxmarl.environments.overcooked_v3.utils import (
    OvercookedPathPlanner,
    compute_enclosed_spaces,
)


def _floor_rooms(static_objects: np.ndarray) -> np.ndarray:
    """Room index per cell (-1 off the floor): 4-connected empty cells,
    numbered in reading order."""
    h, w = static_objects.shape
    room = -np.ones((h, w), dtype=int)
    count = 0
    for y in range(h):
        for x in range(w):
            if static_objects[y, x] != StaticObject.EMPTY or room[y, x] >= 0:
                continue
            room[y, x] = count
            stack = [(x, y)]
            while stack:
                cx, cy = stack.pop()
                for nx, ny in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
                    if (0 <= nx < w and 0 <= ny < h and room[ny, nx] < 0
                            and static_objects[ny, nx] == StaticObject.EMPTY):
                        room[ny, nx] = count
                        stack.append((nx, ny))
            count += 1
    return room

class OvercookedV3(OvercookedV3Base):
    """Overcooked V2-compatible environment whose map changes cyclically."""

    TRANSITION_OBSERVERS = ("none", "agent_0", "agent_1", "both")

    def __init__(
        self,
        layout: Union[str, DynamicLayout] = "split_0",
        include_transition_countdown: bool = True,
        include_layout_change_mask: Union[bool, None] = None,
        transition_observer: str = "both",
        transition_warning_steps: int = 20,
        max_steps: int = 450,
        layout_mode: str = "cyclic",
        schedule_honeymoon_steps: int = 50,
        schedule_min_gap: int = 30,
        schedule_tail_steps: int = 30,
        schedule_change_prob: float = 0.01,
        schedule_period: int = 100,
        transition_alert_scope: str = "every",
        schedule_still_after_change: bool = False,
        cancel_layout_changes: bool = False,
        pool_maps=None,
        pool_transforms=None,
        pool_original_first_only: bool = False,
        transition_warning_range=None,
        transition_countdown_scale=None,
        pool_episode_plan=None,
        pool_target_change=None,
        pool_single_kitchen=None,
        pool_single_room_starts: bool = False,
        **kwargs,
    ):
        if transition_observer not in self.TRANSITION_OBSERVERS:
            raise ValueError(
                "transition_observer must be one of "
                f"{self.TRANSITION_OBSERVERS}, got {transition_observer!r}"
            )
        if isinstance(transition_warning_steps, bool) or not isinstance(
            transition_warning_steps, int
        ):
            raise ValueError("transition_warning_steps must be a positive integer")
        if transition_warning_steps <= 0:
            raise ValueError("transition_warning_steps must be a positive integer")
        if layout_mode not in {"cyclic", "episode_random", "random_schedule", "bernoulli_schedule",
                               "periodic_schedule"}:
            raise ValueError(
                "layout_mode must be 'cyclic', 'episode_random', 'random_schedule', "
                "'bernoulli_schedule' or 'periodic_schedule'"
            )
        # random_schedule walks the authored phases in order, A -> B -> A ...,
        # but draws when each change comes afresh every episode: none in the
        # first schedule_honeymoon_steps, at least schedule_min_gap apart, and
        # the last at least schedule_tail_steps before max_steps. The authored
        # phase lengths are not used.
        self.schedule_honeymoon_steps = int(schedule_honeymoon_steps)
        self.schedule_min_gap = int(schedule_min_gap)
        self.schedule_tail_steps = int(schedule_tail_steps)
        # bernoulli_schedule: after the first schedule_honeymoon_steps (0 for
        # none), every step on its own changes the kitchen with probability
        # schedule_change_prob, so the number of changes varies from episode
        # to episode. The phases are walked in order and wrap round,
        # A -> B -> A ...
        self.schedule_change_prob = float(schedule_change_prob)
        # With schedule_still_after_change the still stretch follows every
        # change, not only the episode's start: after each change the kitchen
        # holds for schedule_honeymoon_steps before it may change again (10-15,
        # user). Without it (the 10-14 runs), only the start is still.
        self.schedule_still_after_change = bool(schedule_still_after_change)
        # periodic_schedule changes the kitchen every schedule_period steps,
        # the same in every episode (the authored phase lengths are not used).
        self.schedule_period = int(schedule_period)
        # All three keep their change steps in the state, set at reset.
        self.drawn_schedule = layout_mode in ("random_schedule", "bernoulli_schedule", "periodic_schedule")

        self.layout_mode = layout_mode
        self.include_transition_countdown = include_transition_countdown
        self.include_layout_change_mask = (
            include_transition_countdown
            if include_layout_change_mask is None
            else include_layout_change_mask
        )
        self.transition_observer = transition_observer
        self.transition_warning_steps = transition_warning_steps
        # transition_warning_range (11-03, user: alert "random"): (low, high),
        # each change of an episode alerted its own number of steps ahead,
        # drawn from low .. high (both included); transition_warning_steps then
        # only bounds it. Pool layouts only.
        if transition_warning_range is not None:
            low, high = (int(value) for value in transition_warning_range)
            if not 0 < low <= high <= transition_warning_steps:
                raise ValueError(
                    "transition_warning_range must satisfy 0 < low <= high <= transition_warning_steps"
                )
            transition_warning_range = (low, high)
        self.transition_warning_range = transition_warning_range
        # transition_countdown_scale (11-03, user): the countdown reads the steps
        # left over this scale, so its value means the same whatever the alert
        # length (20 for the alert-length runs); by default the alert length.
        self.transition_countdown_scale = int(transition_countdown_scale or transition_warning_steps)
        # transition_alert_scope "every" counts down to every change. "once"
        # raises the alert on a single step, the one at which the still
        # stretch at the start of a drawn or periodic schedule ends (step
        # schedule_honeymoon_steps, or schedule_period under periodic_schedule;
        # step 0, the first observation, when there is no still stretch):
        # the countdown feature reads 1 and the mask shows the cells the
        # A <-> B change touches. Nothing else is ever alerted.
        # "window" (10-15, user) keeps the alert on from the step changes
        # become possible until the kitchen changes: off through each still
        # stretch, on through the open stretch that follows it.
        # "time" (10-19, user) gives no alert at all: the countdown feature
        # carries the episode clock, step / max_steps, and the change mask
        # stays empty, so an agent can only infer from the clock and the
        # changes it has seen when the kitchen may change next.
        if transition_alert_scope not in ("every", "once", "window", "time"):
            raise ValueError("transition_alert_scope must be 'every', 'once', 'window' or 'time'")
        self.transition_alert_scope = transition_alert_scope
        self.honeymoon_end = (
            self.schedule_period if layout_mode == "periodic_schedule" else self.schedule_honeymoon_steps
        )
        if transition_alert_scope in ("once", "window") and not self.drawn_schedule:
            raise ValueError(f"transition_alert_scope {transition_alert_scope!r} needs a drawn or periodic schedule")
        # Evaluation only (10-19, user: false alarms): the schedule and every
        # alert run as drawn, but the kitchen never leaves its first phase,
        # so each alert is followed by no change.
        self.cancel_layout_changes = bool(cancel_layout_changes)
        if self.cancel_layout_changes and not self.drawn_schedule:
            raise ValueError("cancel_layout_changes needs a drawn or periodic schedule")
        if isinstance(layout, str):
            if layout not in dynamic_layouts:
                raise ValueError(
                    f"Invalid dynamic layout: {layout}, "
                    f"allowed layouts: {dynamic_layouts.keys()}"
                )
            dynamic_layout = dynamic_layouts[layout]
        elif isinstance(layout, DynamicLayout):
            dynamic_layout = layout
        else:
            raise ValueError(
                "layout must be a DynamicLayout or a key in dynamic_layouts"
            )

        self.dynamic_layout = dynamic_layout
        self.is_pool = isinstance(dynamic_layout, DynamicLayoutPool)
        self.has_scheduled_recipes = any(
            phase.recipe is not None for phase in dynamic_layout.phases
        )
        super().__init__(
            layout=dynamic_layout.initial_layout, max_steps=max_steps, **kwargs
        )

        self.phase_static_objects = jnp.asarray(
            np.stack([phase.layout.static_objects for phase in dynamic_layout.phases]),
            dtype=jnp.int32,
        )
        self.phase_agent_positions = jnp.asarray(
            [phase.agent_positions for phase in dynamic_layout.phases],
            dtype=jnp.int32,
        )
        self.phase_enclosed_spaces = jnp.asarray(
            np.stack(
                [
                    np.asarray(
                        compute_enclosed_spaces(
                            jnp.asarray(phase.layout.static_objects)
                            == StaticObject.EMPTY
                        )
                    )
                    for phase in dynamic_layout.phases
                ]
            ),
            dtype=jnp.int32,
        )
        self.phase_durations = jnp.asarray(
            [phase.steps for phase in dynamic_layout.phases], dtype=jnp.int32
        )
        self.phase_has_recipe = jnp.asarray(
            [phase.recipe is not None for phase in dynamic_layout.phases],
            dtype=jnp.bool_,
        )
        self.phase_recipes = jnp.asarray(
            [
                0
                if phase.recipe is None
                else sum(1 << (2 + 2 * ingredient) for ingredient in phase.recipe)
                for phase in dynamic_layout.phases
            ],
            dtype=jnp.int32,
        )
        self.phase_ends = jnp.cumsum(self.phase_durations)
        self.cycle_steps = int(dynamic_layout.cycle_steps)
        self.schedule_transitions = len(dynamic_layout.phases) - 1
        self.schedule_phases = len(dynamic_layout.phases)
        if layout_mode == "bernoulli_schedule":
            if self.schedule_transitions < 1:
                raise ValueError("bernoulli_schedule needs a layout with two or more phases")
            # 1 is allowed (10-15): with schedule_still_after_change the kitchen
            # then changes on the first step after every still stretch.
            if not 0.0 < self.schedule_change_prob <= 1.0:
                raise ValueError("schedule_change_prob must lie in (0, 1]")
        if layout_mode == "periodic_schedule" and not 0 < self.schedule_period < max_steps:
            raise ValueError("schedule_period must lie between 0 and max_steps")
        if layout_mode == "random_schedule":
            if self.schedule_transitions < 1:
                raise ValueError("random_schedule needs a layout with two or more phases")
            slack = self._schedule_slack(max_steps)
            if slack < 0:
                raise ValueError(
                    f"random_schedule cannot fit {self.schedule_transitions} changes "
                    f"{self.schedule_min_gap} apart between step "
                    f"{self.schedule_honeymoon_steps} and "
                    f"{max_steps - self.schedule_tail_steps}"
                )
        self.unique_phase_indices = jnp.asarray(
            self._find_distinct_kitchens(dynamic_layout), dtype=jnp.int32
        )
        # pool_original_first_only (10-28, user): the drawn map's A is played
        # in the first stretch only; every change after that goes to another
        # of its allowed changes (never the one in play), so no stretch
        # returns to A.
        self.pool_original_first_only = bool(pool_original_first_only)
        # pool_target_change (11-19, user: specialists): the episode starts in
        # another kitchen of the one pool map (its A or another allowed change,
        # drawn uniformly, never the target) and changes once, at
        # schedule_period, to the target change ("B" or "<map>:B") for the rest
        # of the episode.
        self.pool_target_change = pool_target_change
        # pool_single_kitchen (11-24, user: single-kitchen specialists as an
        # upper bound): the whole episode in one kitchen of the one pool map,
        # "A" or a change ("B" or "<map>:B"); the kitchen never changes, so no
        # alert comes (the countdown and mask channels stay in the observation,
        # at 0).
        self.pool_single_kitchen = pool_single_kitchen
        self._setup_pool(dynamic_layout, pool_maps, pool_transforms)
        if self.pool_original_first_only and not self.is_pool:
            raise ValueError("pool_original_first_only needs a layout pool")
        if self.pool_target_change is not None and (
            not self.is_pool or self.pool_original_first_only or pool_episode_plan is not None
            or layout_mode != "periodic_schedule"
        ):
            raise ValueError(
                "pool_target_change needs a layout pool under periodic_schedule, "
                "without pool_original_first_only or pool_episode_plan"
            )
        if self.pool_single_kitchen is not None and (
            not self.is_pool or self.pool_target_change is not None or pool_episode_plan is not None
            or layout_mode != "periodic_schedule"
        ):
            raise ValueError(
                "pool_single_kitchen needs a layout pool under periodic_schedule, "
                "without pool_target_change or pool_episode_plan"
            )
        if self.transition_warning_range is not None and not self.is_pool:
            raise ValueError("transition_warning_range needs a layout pool")
        # pool_single_room_starts (11-25, user: in a kitchen split into rooms
        # the two cooks start one in each room, not at random): when the single
        # kitchen's spawn cells share a room while another room exists, agent 1
        # starts instead on the floor cell of another room nearest its spawn
        # (ties in reading order), the same in every episode.
        if pool_single_room_starts:
            if self.pool_single_kitchen is None or self.num_agents != 2:
                raise ValueError("pool_single_room_starts needs pool_single_kitchen and two agents")
            spawns = np.asarray(self.phase_agent_positions[self.pool_single_phase])
            room = _floor_rooms(np.asarray(self.phase_static_objects[self.pool_single_phase]))
            (x0, y0), (x1, y1) = spawns
            if room.max() > 0 and room[y0, x0] == room[y1, x1]:
                ys, xs = np.nonzero((room >= 0) & (room != room[y1, x1]))
                best = np.argmin(np.abs(xs - x1) + np.abs(ys - y1))
                self.phase_agent_positions = self.phase_agent_positions.at[
                    self.pool_single_phase, 1
                ].set(jnp.asarray([xs[best], ys[best]], dtype=jnp.int32))
        self._setup_episode_plan(dynamic_layout, pool_episode_plan)

        if self.num_agents == 1:  # 11-20: the one-cook sets; "both" and "agent_0" both mean the cook
            masks = {"none": (False,), "agent_0": (True,), "both": (True,)}
        elif self.num_agents == 2:
            masks = {
                "none": (False, False),
                "agent_0": (True, False),
                "agent_1": (False, True),
                "both": (True, True),
            }
        else:
            raise ValueError("transition_observer requires one or two agents")
        self.transition_observer_mask = jnp.asarray(masks[transition_observer], dtype=jnp.bool_)

    @staticmethod
    def _pool_names(value, what):
        """None, a name, names joined by '+', or a sequence of names."""
        if value is None:
            return None
        if isinstance(value, str):
            names = [name.strip() for name in value.split("+") if name.strip()]
        else:
            names = [str(name) for name in value]
        if not names:
            raise ValueError(f"{what} must name at least one entry")
        return names

    def _setup_pool(self, dynamic_layout, pool_maps, pool_transforms):
        """Family pools (10-22): a map drawn per episode and a change drawn
        at every departure from phase A, from the maps and changes allowed
        (``pool_maps`` / ``pool_transforms`` narrow them for evaluation)."""
        self.is_pool = isinstance(dynamic_layout, DynamicLayoutPool)
        if not self.is_pool:
            if pool_maps is not None or pool_transforms is not None:
                raise ValueError("pool_maps and pool_transforms need a layout pool")
            return
        if self.layout_mode not in ("bernoulli_schedule", "periodic_schedule"):
            raise ValueError(
                "A layout pool runs under layout_mode 'periodic_schedule' or "
                f"'bernoulli_schedule', not {self.layout_mode!r}"
            )
        map_names = list(dynamic_layout.map_names)
        transform_vocab = sorted(
            {name for names in dynamic_layout.map_transform_names for name in names}
        )
        maps = self._pool_names(pool_maps, "pool_maps")
        transforms = self._pool_names(pool_transforms, "pool_transforms")
        if maps is None:
            maps = map_names
        unknown = [name for name in maps if name not in map_names]
        if unknown:
            raise ValueError(f"pool_maps {unknown} are not maps of this pool: {map_names}")
        if transforms is not None:
            unknown = [name for name in transforms if name not in transform_vocab]
            if unknown:
                raise ValueError(
                    f"pool_transforms {unknown} are not changes of this pool: {transform_vocab}"
                )
        starts = dynamic_layout.map_starts
        allowed = []
        for name in maps:
            index = map_names.index(name)
            changes = [
                starts[index] + 1 + k
                for k, change in enumerate(dynamic_layout.map_transform_names[index])
                if transforms is None or change in transforms
            ]
            if not changes:
                raise ValueError(f"No allowed change is left for pool map {name!r}")
            allowed.append((index, changes))
        widest = max(len(changes) for _, changes in allowed)
        if self.pool_target_change is not None:
            if len(allowed) != 1:
                raise ValueError("pool_target_change needs exactly one pool map")
            index, changes = allowed[0]
            target = str(self.pool_target_change)
            if ":" not in target:
                target = f"{map_names[index]}:{target}"
            names = list(dynamic_layout.map_transform_names[index])
            if target not in names or starts[index] + 1 + names.index(target) not in changes:
                raise ValueError(f"pool_target_change {target!r} is not an allowed change of {map_names[index]}")
            self.pool_target_phase = starts[index] + 1 + names.index(target)
            self.pool_target_previous = jnp.asarray(
                [starts[index]] + [c for c in changes if c != self.pool_target_phase], dtype=jnp.int32
            )
        if self.pool_single_kitchen is not None:
            if len(allowed) != 1:
                raise ValueError("pool_single_kitchen needs exactly one pool map")
            index, _ = allowed[0]
            kitchen = str(self.pool_single_kitchen)
            if ":" not in kitchen:
                kitchen = f"{map_names[index]}:{kitchen}"
            names = list(dynamic_layout.map_transform_names[index])
            if kitchen == f"{map_names[index]}:A":
                self.pool_single_phase = starts[index]
            elif kitchen in names:
                self.pool_single_phase = starts[index] + 1 + names.index(kitchen)
            else:
                raise ValueError(f"pool_single_kitchen {kitchen!r} is not a kitchen of {map_names[index]}")
        self.pool_map_names = tuple(map_names)
        self.pool_transform_vocab = tuple(transform_vocab)
        self.pool_allowed_maps = jnp.asarray([index for index, _ in allowed], dtype=jnp.int32)
        self.pool_map_starts = jnp.asarray(starts, dtype=jnp.int32)
        # Row r: the flat phases of allowed map r's allowed changes, padded
        # with its first (never drawn: the draw stays below the count).
        self.pool_allowed_changes = jnp.asarray(
            [changes + changes[:1] * (widest - len(changes)) for _, changes in allowed],
            dtype=jnp.int32,
        )
        self.pool_allowed_counts = jnp.asarray(
            [len(changes) for _, changes in allowed], dtype=jnp.int32
        )
        phase_map, phase_change = [], []
        for index, names in enumerate(dynamic_layout.map_transform_names):
            phase_map += [index] * (1 + len(names))
            phase_change += [-1] + [transform_vocab.index(name) for name in names]
        self.pool_phase_map = jnp.asarray(phase_map, dtype=jnp.int32)
        self.pool_phase_transform = jnp.asarray(phase_change, dtype=jnp.int32)

    def _setup_episode_plan(self, dynamic_layout, plan):
        """Evaluation plans (11-03, user; ``layout_pools.palette_plan``): every
        episode plays a fixed kitchen order, episode k the plan's order k (and
        under a drawn alert length its fixed alert lengths), so all pairs and
        evaluations see the same episodes. Needs ``reset(key, episode=k)``."""
        self.pool_episode_plan = plan
        if plan is None:
            return
        from jaxmarl.environments.overcooked_v3.layout_pools import (
            palette_plan,
            palette_plan_warnings,
        )

        if not self.is_pool:
            raise ValueError("pool_episode_plan needs a layout pool")
        from jaxmarl.environments.overcooked_v3.palette_layout_data import palette_splits

        from jaxmarl.environments.overcooked_v3.solo_layout_data import solo_splits

        splits = {**palette_splits(), **solo_splits()}
        table = []
        for index in np.asarray(self.pool_allowed_maps):
            name = self.pool_map_names[int(index)]
            # 11-06: each set's own training / test changes
            orders = palette_plan(plan, *splits[name])
            start = int(dynamic_layout.map_starts[int(index)])
            changes = list(dynamic_layout.map_transform_names[int(index)])
            rows = []
            for order in orders:
                row = []
                for letter in order:
                    if letter == "A":
                        row.append(start)
                    elif f"{name}:{letter}" in changes:
                        row.append(start + 1 + changes.index(f"{name}:{letter}"))
                    else:
                        raise ValueError(f"pool_episode_plan {plan!r}: {name} has no change {letter}")
                rows.append(row)
            table.append(rows)
        self.plan_sequences = jnp.asarray(table, dtype=jnp.int32)
        self.plan_episodes = len(orders)
        changes = len(orders[0]) - 1
        if self.transition_warning_range is not None:
            warnings = palette_plan_warnings(*self.transition_warning_range, changes)
        else:
            warnings = np.full((len(orders), changes), self.transition_warning_steps)
        self.plan_warnings = jnp.asarray(warnings, dtype=jnp.int32)

    def sample_pool_sequence(self, key: PRNGKeyArray, length: int) -> jax.Array:
        """The flat phase after each number of changes, 0 .. length - 1: the
        drawn map's A after an even number, after an odd number one of its
        allowed changes, each drawn uniformly and on its own."""
        map_key, change_key = jax.random.split(key)
        if self.pool_target_change is not None:
            previous = self.pool_target_previous[
                jax.random.randint(change_key, (), 0, self.pool_target_previous.shape[0])
            ]
            return jnp.where(jnp.arange(length) == 0, previous, self.pool_target_phase).astype(jnp.int32)
        if self.pool_single_kitchen is not None:
            return jnp.full((length,), self.pool_single_phase, dtype=jnp.int32)
        row = jax.random.randint(map_key, (), 0, self.pool_allowed_maps.shape[0])
        start = self.pool_map_starts[self.pool_allowed_maps[row]]
        draws = jax.random.randint(change_key, (length,), 0, self.pool_allowed_counts[row])
        changes = self.pool_allowed_changes[row][draws]
        if self.pool_original_first_only:
            # After the first change, each next one moves 1 .. count - 1 places
            # round the allowed changes, so it is uniform over the others
            # (with a single allowed change it can only stay).
            count = self.pool_allowed_counts[row]
            first_key, step_key = jax.random.split(change_key)
            first = jax.random.randint(first_key, (), 0, count)
            moves = jax.random.randint(step_key, (length,), 1, jnp.maximum(count, 2))
            moves = jnp.where(count > 1, moves, 0).at[0].set(0).at[1].set(0)
            draws = (first + jnp.cumsum(moves)) % count
            changes = self.pool_allowed_changes[row][draws]
            return jnp.where(jnp.arange(length) == 0, start, changes).astype(jnp.int32)
        return jnp.where(jnp.arange(length) % 2 == 0, start, changes).astype(jnp.int32)

    def _pool_sequence_ready(self, ends, sequence) -> bool:
        return (
            self.is_pool
            and sequence is not None
            and sequence.shape[0] > 0
            and not self._no_schedule(ends)
        )

    def _next_layout_index(self, step, layout_index, ends=None, sequence=None):
        """The kitchen the coming change brings (shown by the change mask)."""
        if not self._pool_sequence_ready(ends, sequence):
            return (layout_index + 1) % self.phase_static_objects.shape[0]
        coming = self._changes_so_far(step, ends) + 1
        if self.cancel_layout_changes:
            # The kitchen stays in A; show the change each alert announces.
            coming = jnp.where(coming % 2 == 1, coming, coming - 1)
        return sequence[coming]

    @staticmethod
    def _find_distinct_kitchens(dynamic_layout: DynamicLayout) -> list:
        """Index of the first phase of every distinct kitchen.

        An ``A -> B -> A`` cycle lists three phases but only two kitchens.
        ``episode_random`` draws over these representatives so the repeated
        phase does not get twice the mass.
        """
        representatives = []
        for index, phase in enumerate(dynamic_layout.phases):
            seen = any(
                np.array_equal(
                    np.asarray(dynamic_layout.phases[other].layout.static_objects),
                    np.asarray(phase.layout.static_objects),
                )
                and dynamic_layout.phases[other].agent_positions
                == phase.agent_positions
                and dynamic_layout.phases[other].recipe == phase.recipe
                for other in representatives
            )
            if not seen:
                representatives.append(index)
        return representatives

    def _get_obs_shape(self):
        obs_shape = super()._get_obs_shape()

        def _append_transition_features(shape, obs_type):
            extra_features = int(self.include_transition_countdown)
            if self.has_scheduled_recipes:
                extra_features += self.layout.num_ingredients
            if self.include_layout_change_mask:
                extra_features += (
                    1
                    if obs_type == ObservationType.DEFAULT
                    else self.height * self.width
                )
            return (*shape[:-1], shape[-1] + extra_features)

        if isinstance(obs_shape, list):
            return [
                _append_transition_features(shape, obs_type)
                for shape, obs_type in zip(obs_shape, self.observation_type)
            ]
        return _append_transition_features(obs_shape, self.observation_type)

    def _schedule_slack(self, max_steps: int) -> int:
        """Steps a random schedule may spread over beyond its fixed spacing."""
        first = self.schedule_honeymoon_steps + 1
        last = max_steps - self.schedule_tail_steps
        return last - first - (self.schedule_transitions - 1) * self.schedule_min_gap

    def sample_schedule_ends(self, key: PRNGKeyArray) -> jax.Array:
        """Random change steps for one episode, as each phase's end.

        Draw the changes' offsets into the slack, sort them, and space them by
        the minimum gap: every change falls after the honeymoon, no two are
        closer than the gap, and the last leaves the tail. The final phase
        runs past the episode.
        """
        slack = self._schedule_slack(self.max_steps)
        offsets = jnp.sort(
            jax.random.randint(key, (self.schedule_transitions,), 0, slack + 1)
        )
        changes = (
            self.schedule_honeymoon_steps
            + 1
            + offsets
            + self.schedule_min_gap * jnp.arange(self.schedule_transitions)
        )
        return jnp.concatenate(
            [changes, jnp.array([jnp.iinfo(jnp.int32).max], dtype=changes.dtype)]
        ).astype(jnp.int32)

    def sample_bernoulli_ends(self, key: PRNGKeyArray) -> jax.Array:
        """Change steps for one episode under bernoulli_schedule.

        Steps after the honeymoon, up to max_steps - 1, each change the
        kitchen with probability schedule_change_prob, independently; the
        drawn steps, sorted and padded with a step never reached to a fixed
        length, are the phases' ends. The draw covers every step whatever the
        honeymoon, so a key gives the same steps their same chances.
        """
        steps = jnp.arange(1, self.max_steps, dtype=jnp.int32)
        change = jax.random.uniform(key, steps.shape) < self.schedule_change_prob
        if self.schedule_still_after_change:
            # Keep a drawn step only once the still stretch after the last kept
            # change (or after the start) is over; the same draws as without.
            def keep(last, step_change):
                step, drawn = step_change
                kept = drawn & (step > last + self.schedule_honeymoon_steps)
                return jnp.where(kept, step, last), kept

            _, change = jax.lax.scan(keep, jnp.int32(0), (steps, change))
        else:
            change &= steps > self.schedule_honeymoon_steps
        never = jnp.iinfo(jnp.int32).max
        ends = jnp.sort(jnp.where(change, steps, never))
        return jnp.concatenate([ends, jnp.array([never], dtype=jnp.int32)]).astype(jnp.int32)

    def periodic_ends(self, key: PRNGKeyArray) -> jax.Array:
        """Change steps under periodic_schedule: every schedule_period steps,
        as the phases' ends, padded with a step never reached. The key is
        not used: every episode changes at the same steps."""
        never = jnp.iinfo(jnp.int32).max
        changes = np.arange(self.schedule_period, self.max_steps, self.schedule_period)
        if self.is_pool and self.pool_target_change is not None:
            changes = changes[:1]
        if self.is_pool and self.pool_single_kitchen is not None:
            changes = changes[:0]
        return jnp.asarray(np.concatenate([changes, [never]]), dtype=jnp.int32)

    def _changes_so_far(self, step: jax.Array, ends) -> jax.Array:
        return jnp.sum(step >= ends).astype(jnp.int32)

    def _no_schedule(self, ends) -> bool:
        """A random-schedule state before its ends are drawn (the base reset
        builds one observation first): it reads as one phase, no change."""
        return ends is None or ends.shape[0] == 0

    def get_layout_index(self, step: jax.Array, ends=None, sequence=None) -> jax.Array:
        if self.is_pool:
            if not self._pool_sequence_ready(ends, sequence):
                return jnp.array(0, dtype=jnp.int32)
            if self.cancel_layout_changes:
                return sequence[0]
            return sequence[self._changes_so_far(step, ends)]
        if self.cancel_layout_changes:
            return jnp.array(0, dtype=jnp.int32)
        if self.drawn_schedule:
            if self._no_schedule(ends):
                return jnp.array(0, dtype=jnp.int32)
            # The phases wrap round; random_schedule never passes its last.
            return jnp.mod(self._changes_so_far(step, ends), self.schedule_phases)
        cycle_step = jnp.mod(step, self.cycle_steps)
        return jnp.sum(cycle_step >= self.phase_ends).astype(jnp.int32)

    def get_steps_until_layout_change(self, step: jax.Array, ends=None) -> jax.Array:
        if self.layout_mode == "episode_random":
            return jnp.array(0, dtype=jnp.int32)
        if self.drawn_schedule:
            if self._no_schedule(ends):
                return jnp.array(0, dtype=jnp.int32)
            return ends[self._changes_so_far(step, ends)] - step
        cycle_step = jnp.mod(step, self.cycle_steps)
        layout_index = self.get_layout_index(step)
        return self.phase_ends[layout_index] - cycle_step

    def once_alert_active(self, step: jax.Array, ends=None) -> jax.Array:
        """Under the "once" scope: the step where changes become possible --
        the start's still stretch ending, and with schedule_still_after_change
        also the end of the still stretch after each change."""
        active = step == self.honeymoon_end
        if self.schedule_still_after_change and not self._no_schedule(ends):
            never = jnp.iinfo(jnp.int32).max
            reopen = jnp.where(ends < never, ends + self.schedule_honeymoon_steps, -1)
            active |= jnp.any(reopen == step)
        return active

    def window_alert_active(self, step: jax.Array, ends=None) -> jax.Array:
        """Under the "window" scope: from the step changes become possible
        until the next change -- the still stretch after the last change (or
        after the start) is over."""
        if self._no_schedule(ends) or not self.schedule_still_after_change:
            return step >= self.honeymoon_end
        last = jnp.max(jnp.where(ends <= step, ends, 0))
        return step >= last + self.schedule_honeymoon_steps

    def scope_alert_active(self, step: jax.Array, ends=None) -> jax.Array:
        """Whether the alert of the "once" or "window" scope is on."""
        if self.transition_alert_scope == "window":
            return self.window_alert_active(step, ends)
        return self.once_alert_active(step, ends)

    def _warning_steps(self, step: jax.Array, ends=None, warnings=None):
        """How many steps ahead the coming change is alerted: its own drawn
        length when the episode carries them, else transition_warning_steps."""
        if warnings is None or warnings.shape[0] == 0 or self._no_schedule(ends):
            return self.transition_warning_steps
        coming = jnp.minimum(self._changes_so_far(step, ends), warnings.shape[0] - 1)
        return warnings[coming]

    def get_transition_countdown(self, step: jax.Array, ends=None, warnings=None) -> jax.Array:
        if self.transition_alert_scope == "time":
            return (step / float(self.max_steps)).astype(jnp.float32)
        if self.transition_alert_scope in ("once", "window"):
            return jnp.where(self.scope_alert_active(step, ends), 1.0, 0.0).astype(jnp.float32)
        steps_remaining = self.get_steps_until_layout_change(step, ends)
        warning_active = self.get_transition_warning_active(step, ends, warnings)
        countdown = steps_remaining.astype(jnp.float32) / float(
            self.transition_countdown_scale
        )
        return jnp.where(warning_active, countdown, 0.0)

    def get_transition_warning_active(self, step: jax.Array, ends=None, warnings=None) -> jax.Array:
        if self.layout_mode == "episode_random" or self.transition_alert_scope == "time":
            return jnp.array(False)
        if self.transition_alert_scope in ("once", "window"):
            return self.scope_alert_active(step, ends)
        steps_remaining = self.get_steps_until_layout_change(step, ends)
        return (steps_remaining > 0) & (
            steps_remaining <= self._warning_steps(step, ends, warnings)
        )

    def get_layout_change_mask(self, step: jax.Array, ends=None, sequence=None) -> jax.Array:
        if self.layout_mode == "episode_random":
            return jnp.zeros((self.height, self.width), dtype=jnp.bool_)
        layout_index = self.get_layout_index(step, ends, sequence)
        next_layout_index = self._next_layout_index(step, layout_index, ends, sequence)
        static_change_mask = (
            self.phase_static_objects[layout_index]
            != self.phase_static_objects[next_layout_index]
        )
        recipe_changes = (
            self.phase_has_recipe[layout_index]
            & self.phase_has_recipe[next_layout_index]
            & (
                self.phase_recipes[layout_index]
                != self.phase_recipes[next_layout_index]
            )
        )
        recipe_indicator_mask = (
            self.phase_static_objects[layout_index] == StaticObject.RECIPE_INDICATOR
        ) | (
            self.phase_static_objects[next_layout_index]
            == StaticObject.RECIPE_INDICATOR
        )
        return static_change_mask | (recipe_changes & recipe_indicator_mask)

    def get_observation_layout_change_mask(self, step: jax.Array, ends=None, sequence=None,
                                           warnings=None) -> jax.Array:
        return self.get_layout_change_mask(step, ends, sequence) & self.get_transition_warning_active(
            step, ends, warnings
        )

    def _set_transition_awareness(self, state: State) -> State:
        if self.layout_mode == "episode_random":
            return state.replace(
                steps_until_layout_change=self.get_steps_until_layout_change(
                    state.step
                ),
                layout_change_mask=self.get_layout_change_mask(state.step),
                next_recipe=state.recipe,
            )
        ends = state.schedule_ends
        sequence = state.phase_sequence
        layout_index = self.get_layout_index(state.step, ends, sequence)
        next_layout_index = self._next_layout_index(state.step, layout_index, ends, sequence)
        next_recipe = jnp.where(
            self.phase_has_recipe[next_layout_index],
            self.phase_recipes[next_layout_index],
            state.recipe,
        )
        return state.replace(
            steps_until_layout_change=self.get_steps_until_layout_change(state.step, ends),
            layout_change_mask=self.get_layout_change_mask(state.step, ends, sequence),
            next_recipe=next_recipe,
        )

    def _append_default_next_recipe(self, obs, state):
        if not self.has_scheduled_recipes:
            return obs
        ingredient_indices = jnp.arange(self.layout.num_ingredients)
        ingredient_counts = (state.next_recipe >> (2 + 2 * ingredient_indices)) & 0x3
        recipe_indicator_mask = state.grid[:, :, 0] == StaticObject.RECIPE_INDICATOR
        preview = (
            recipe_indicator_mask[..., None] * ingredient_counts[None, None, :]
        ).astype(jnp.float32)
        preview = jnp.broadcast_to(preview, (*obs.shape[:-3], *preview.shape))
        return jnp.concatenate([obs.astype(jnp.float32), preview], axis=-1)

    def _append_featurized_next_recipe(self, obs, state):
        if not self.has_scheduled_recipes:
            return obs
        ingredient_indices = jnp.arange(self.layout.num_ingredients)
        ingredient_counts = (
            (state.next_recipe >> (2 + 2 * ingredient_indices)) & 0x3
        ).astype(jnp.float32)
        preview = jnp.broadcast_to(
            ingredient_counts, (*obs.shape[:-1], ingredient_counts.size)
        )
        return jnp.concatenate([obs.astype(jnp.float32), preview], axis=-1)

    def _append_default_transition_features(self, obs, step, ends=None, sequence=None, warnings=None):
        transition_layers = []
        if self.include_transition_countdown:
            countdown = self.get_transition_countdown(step, ends, warnings)
            countdown_layer = jnp.full(
                (*obs.shape[:-1], 1), countdown, dtype=jnp.float32
            )
            transition_layers.append(
                self._select_transition_observers(countdown_layer)
            )
        if self.include_layout_change_mask:
            change_mask = self.get_observation_layout_change_mask(step, ends, sequence, warnings).astype(
                jnp.float32
            )
            change_mask = jnp.broadcast_to(
                change_mask,
                (*obs.shape[:-3], *change_mask.shape),
            )
            transition_layers.append(
                self._select_transition_observers(change_mask[..., None])
            )
        if not transition_layers:
            return obs
        return jnp.concatenate([obs.astype(jnp.float32), *transition_layers], axis=-1)

    def _append_featurized_transition_features(self, obs, step, ends=None, sequence=None, warnings=None):
        transition_features = []
        if self.include_transition_countdown:
            countdown = self.get_transition_countdown(step, ends, warnings)
            countdown_feature = jnp.full(
                (*obs.shape[:-1], 1), countdown, dtype=jnp.float32
            )
            transition_features.append(
                self._select_transition_observers(countdown_feature)
            )
        if self.include_layout_change_mask:
            change_mask = self.get_observation_layout_change_mask(step, ends, sequence, warnings).astype(
                jnp.float32
            )
            transition_features.append(
                self._select_transition_observers(
                    jnp.broadcast_to(
                        change_mask.flatten(), (*obs.shape[:-1], change_mask.size)
                    )
                )
            )
        if not transition_features:
            return obs
        return jnp.concatenate([obs.astype(jnp.float32), *transition_features], axis=-1)

    def _select_transition_observers(self, transition_features):
        """Hide warning-window values without changing policy input shape."""

        gate_shape = (self.num_agents,) + (1,) * (transition_features.ndim - 1)
        observer_gate = self.transition_observer_mask.reshape(gate_shape)
        return transition_features * observer_gate

    def get_obs_default(self, state: State):
        obs = super().get_obs_default(state)
        obs = self._append_default_transition_features(
            obs, state.step, state.schedule_ends, state.phase_sequence, state.warning_steps
        )
        return self._append_default_next_recipe(obs, state)

    def get_obs_featurized(self, state: State):
        obs = super().get_obs_featurized(state)
        obs = self._append_featurized_transition_features(
            obs, state.step, state.schedule_ends, state.phase_sequence, state.warning_steps
        )
        return self._append_featurized_next_recipe(obs, state)

    def reset(self, key: PRNGKeyArray, episode=None):
        if self.layout_mode == "episode_random":
            reset_key, layout_key, randomize_key = jax.random.split(key, 3)
            _, state = super().reset(reset_key)
            layout_index = self.unique_phase_indices[
                jax.random.randint(
                    layout_key,
                    (),
                    0,
                    self.unique_phase_indices.shape[0],
                    dtype=jnp.int32,
                )
            ]
            state = self._install_phase_kitchen(state, layout_index)
            # The base reset randomised the phase-0 kitchen; redo it on ours.
            if self.random_reset:
                state = self._randomize_state(state, randomize_key)
            elif self.random_agent_positions:
                state = self._randomize_agent_positions(state, randomize_key)
        elif self.is_pool:
            # A pool draws its map and the change at every departure from A
            # from a key of its own; the schedule as for one map.
            reset_key, schedule_key, pool_key, randomize_key = jax.random.split(key, 4)
            _, state = super().reset(reset_key)
            sample = {
                "bernoulli_schedule": self.sample_bernoulli_ends,
                "periodic_schedule": self.periodic_ends,
            }[self.layout_mode]
            ends = sample(schedule_key)
            if self.pool_episode_plan is not None:
                sequence, warnings = self._planned_episode(pool_key, episode, ends.shape[0])
            else:
                sequence = self.sample_pool_sequence(pool_key, ends.shape[0] + 1)
                # A key of its own (folded in), so the draws above stay those
                # of a run without drawn alert lengths.
                warnings = (
                    jax.random.randint(
                        jax.random.fold_in(schedule_key, 1103), ends.shape,
                        self.transition_warning_range[0], self.transition_warning_range[1] + 1,
                    ).astype(jnp.int32)
                    if self.transition_warning_range is not None
                    else state.warning_steps
                )
            layout_index = sequence[0]
            state = self._install_phase_kitchen(state, layout_index)
            state = state.replace(schedule_ends=ends, phase_sequence=sequence, warning_steps=warnings)
            # The base reset randomised the first map's kitchen; redo it.
            if self.random_reset:
                state = self._randomize_state(state, randomize_key)
            elif self.random_agent_positions:
                state = self._randomize_agent_positions(state, randomize_key)
        elif self.drawn_schedule:
            reset_key, schedule_key = jax.random.split(key)
            layout_index = jnp.array(0, dtype=jnp.int32)
            _, state = super().reset(reset_key)
            sample = {
                "random_schedule": self.sample_schedule_ends,
                "bernoulli_schedule": self.sample_bernoulli_ends,
                "periodic_schedule": self.periodic_ends,
            }[self.layout_mode]
            state = state.replace(schedule_ends=sample(schedule_key))
        else:
            layout_index = jnp.array(0, dtype=jnp.int32)
            _, state = super().reset(key)
        initial_recipe = jnp.where(
            self.phase_has_recipe[layout_index],
            self.phase_recipes[layout_index],
            state.recipe,
        )
        state = state.replace(
            recipe=initial_recipe,
            previous_recipe=initial_recipe,
            legacy_recipe_deliveries_remaining=0,
        )
        state = self._set_transition_awareness(state)
        obs = self.get_obs(state)
        return lax.stop_gradient(obs), lax.stop_gradient(state)

    def _get_move_area(self, state: State) -> jax.Array:
        current_empty = state.grid[:, :, 0] == StaticObject.EMPTY
        if self.layout_mode == "episode_random":
            return current_empty
        next_layout_index = self.get_layout_index(
            state.step + 1, state.schedule_ends, state.phase_sequence
        )
        layout_will_change = next_layout_index != state.layout_index
        next_empty = self.phase_static_objects[next_layout_index] == StaticObject.EMPTY
        return current_empty & jnp.where(layout_will_change, next_empty, True)

    def _get_enclosed_spaces(self, state: State) -> jax.Array:
        return self.phase_enclosed_spaces[state.layout_index]

    def _get_closest_target_pos(self, state, targets, pos, direction):
        return OvercookedPathPlanner.get_closest_target_pos_static(
            state.grid[:, :, 0] == StaticObject.EMPTY,
            targets,
            pos,
            direction,
        )

    def step_env(self, key: PRNGKeyArray, state: State, actions: Actions):
        recipe_before_step = state.recipe
        obs, state, rewards, dones, infos = super().step_env(key, state, actions)

        if self.layout_mode == "episode_random":
            layout_index = state.layout_index
            layout_changed = jnp.array(False)
        else:
            layout_index = self.get_layout_index(
                state.step, state.schedule_ends, state.phase_sequence
            )
            layout_changed = layout_index != state.layout_index
            state = lax.cond(
                layout_changed,
                self._change_layout,
                lambda current_state, _: current_state.replace(
                    layout_index=layout_index
                ),
                state,
                layout_index,
            )
        recipe_changed = state.recipe != recipe_before_step
        state = self._set_transition_awareness(state)
        obs = self.get_obs(state)
        steps_until_layout_change = state.steps_until_layout_change
        transition_countdown = self.get_transition_countdown(
            state.step, state.schedule_ends, state.warning_steps
        )
        static_objects = state.grid[:, :, 0]
        layout_change_tile_count = jnp.sum(state.layout_change_mask)
        wall_tile_count = jnp.sum(static_objects == StaticObject.WALL)
        ingredient_pile_count = jnp.sum(
            static_objects >= StaticObject.INGREDIENT_PILE_BASE
        )
        center_column = static_objects.shape[1] // 2
        column_indices = jnp.arange(static_objects.shape[1])[None, :]
        left_mask = column_indices < center_column
        right_mask = column_indices > center_column
        workload_mask = (
            (static_objects == StaticObject.POT)
            | (static_objects == StaticObject.PLATE_PILE)
            | (static_objects == StaticObject.GOAL)
        )
        ingredient_pile_mask = StaticObject.is_ingredient_pile(static_objects)
        left_workload_tile_count = jnp.sum(workload_mask & left_mask)
        right_workload_tile_count = jnp.sum(workload_mask & right_mask)
        left_ingredient_pile_count = jnp.sum(ingredient_pile_mask & left_mask)
        right_ingredient_pile_count = jnp.sum(ingredient_pile_mask & right_mask)
        infos = {
            **infos,
            "layout_index": jnp.full((self.num_agents,), layout_index),
            "layout_changed": jnp.full((self.num_agents,), layout_changed),
            "recipe_changed": jnp.full((self.num_agents,), recipe_changed),
            "recipe_onion_count": jnp.full(
                (self.num_agents,), (state.recipe >> 2) & 0x3
            ),
            "recipe_tomato_count": jnp.full(
                (self.num_agents,), (state.recipe >> 4) & 0x3
            ),
            "legacy_recipe_deliveries_remaining": jnp.full(
                (self.num_agents,), state.legacy_recipe_deliveries_remaining
            ),
            "steps_until_layout_change": jnp.full(
                (self.num_agents,), steps_until_layout_change
            ),
            "transition_countdown": jnp.full((self.num_agents,), transition_countdown),
            "layout_change_tile_count": jnp.full(
                (self.num_agents,), layout_change_tile_count
            ),
            "wall_tile_count": jnp.full((self.num_agents,), wall_tile_count),
            "ingredient_pile_count": jnp.full(
                (self.num_agents,), ingredient_pile_count
            ),
            "left_workload_tile_count": jnp.full(
                (self.num_agents,), left_workload_tile_count
            ),
            "right_workload_tile_count": jnp.full(
                (self.num_agents,), right_workload_tile_count
            ),
            "left_ingredient_pile_count": jnp.full(
                (self.num_agents,), left_ingredient_pile_count
            ),
            "right_ingredient_pile_count": jnp.full(
                (self.num_agents,), right_ingredient_pile_count
            ),
        }
        if self.is_pool:
            # Which map this episode plays and which change, if any, the
            # kitchen is in (an index into pool_transform_vocab; -1 in A).
            infos["pool_map_index"] = jnp.full(
                (self.num_agents,), self.pool_phase_map[layout_index]
            )
            infos["pool_transform_index"] = jnp.full(
                (self.num_agents,), self.pool_phase_transform[layout_index]
            )
        return (
            lax.stop_gradient(obs),
            lax.stop_gradient(state),
            rewards,
            dones,
            infos,
        )

    def _planned_episode(self, pool_key, episode, ends_length):
        """The plan's kitchen order and alert lengths for ``episode`` (taken
        round the plan's 24), on the map the key draws as without a plan."""
        if episode is None:
            raise ValueError("pool_episode_plan: reset needs the episode number")
        map_key, _ = jax.random.split(pool_key)
        row = jax.random.randint(map_key, (), 0, self.pool_allowed_maps.shape[0])
        k = jnp.mod(jnp.asarray(episode, dtype=jnp.int32), self.plan_episodes)
        order = self.plan_sequences[row, k]
        alerts = self.plan_warnings[k]
        # Hold the last kitchen past the plan, and give the never-reached end
        # the last alert length.
        sequence = jnp.concatenate([order, jnp.repeat(order[-1:], ends_length + 1 - order.shape[0])])
        warnings = jnp.concatenate([alerts, jnp.repeat(alerts[-1:], ends_length - alerts.shape[0])])
        if self.transition_warning_range is None:
            warnings = jnp.zeros((0,), dtype=jnp.int32)
        return sequence[: ends_length + 1].astype(jnp.int32), warnings[:ends_length].astype(jnp.int32)

    def _install_phase_kitchen(self, state: State, layout_index: jax.Array) -> State:
        """Put a phase's untouched kitchen and spawn positions into ``state``."""
        static_objects = self.phase_static_objects[layout_index]
        grid = jnp.stack(
            [
                static_objects,
                jnp.zeros_like(static_objects),
                jnp.zeros_like(static_objects),
            ],
            axis=-1,
        ).astype(jnp.int32)
        spawn_positions = self.phase_agent_positions[layout_index]
        return state.replace(
            agents=state.agents.replace(
                pos=Position(x=spawn_positions[:, 0], y=spawn_positions[:, 1]),
                dir=jnp.full((self.num_agents,), Direction.UP),
                inventory=jnp.zeros((self.num_agents,), dtype=jnp.int32),
            ),
            grid=grid,
            layout_index=layout_index,
        )

    def _change_layout(self, state: State, layout_index: jax.Array) -> State:
        old_static = state.grid[:, :, 0]
        new_static = self.phase_static_objects[layout_index]
        changed_cells = old_static != new_static

        grid = state.grid.at[:, :, 0].set(new_static)
        grid = grid.at[:, :, 1].set(
            jnp.where(changed_cells, DynamicObject.EMPTY, grid[:, :, 1])
        )
        grid = grid.at[:, :, 2].set(jnp.where(changed_cells, 0, grid[:, :, 2]))

        next_recipe = jnp.where(
            self.phase_has_recipe[layout_index],
            self.phase_recipes[layout_index],
            state.recipe,
        )
        recipe_changed = next_recipe != state.recipe
        old_cooked_recipe = state.recipe | DynamicObject.COOKED
        old_plated_recipe = old_cooked_recipe | DynamicObject.PLATE
        dynamic_objects = grid[:, :, 1]
        extra_info = grid[:, :, 2]
        old_started_pots = (
            (new_static == StaticObject.POT)
            & (dynamic_objects == state.recipe)
            & (extra_info > 0)
        )
        old_cooked_pots = (new_static == StaticObject.POT) & (
            dynamic_objects == old_cooked_recipe
        )
        old_plated_on_grid = dynamic_objects == old_plated_recipe
        old_plated_in_inventory = state.agents.inventory == old_plated_recipe
        legacy_deliveries = (
            jnp.sum(old_started_pots)
            + jnp.sum(old_cooked_pots)
            + jnp.sum(old_plated_on_grid)
            + jnp.sum(old_plated_in_inventory)
        ).astype(jnp.int32)

        agent_positions = self._relocate_blocked_agents(
            state.agents.pos,
            state.agents.dir,
            new_static,
            self.phase_agent_positions[layout_index],
        )

        return state.replace(
            agents=state.agents.replace(pos=agent_positions),
            grid=grid,
            recipe=next_recipe,
            previous_recipe=jnp.where(
                recipe_changed, state.recipe, state.previous_recipe
            ),
            legacy_recipe_deliveries_remaining=jnp.where(
                recipe_changed,
                legacy_deliveries,
                state.legacy_recipe_deliveries_remaining,
            ),
            layout_index=layout_index,
        )

    def _relocate_blocked_agents(
        self,
        positions: Position,
        directions,
        static_objects,
        spawn_positions,
    ) -> Position:
        opposite = jnp.array([1, 0, 3, 2], dtype=jnp.int32)
        clockwise = jnp.array([2, 3, 1, 0], dtype=jnp.int32)

        def _relocate_one(agent_index, current_positions):
            x = current_positions.x[agent_index]
            y = current_positions.y[agent_index]
            occupied = (
                jnp.zeros((self.height, self.width), dtype=jnp.bool_)
                .at[current_positions.y, current_positions.x]
                .set(True)
                .at[y, x]
                .set(False)
            )
            available = (static_objects == StaticObject.EMPTY) & ~occupied

            first = opposite[directions[agent_index]]
            second = clockwise[first]
            third = clockwise[second]
            fourth = clockwise[third]
            vectors = DIR_TO_VEC[jnp.stack([first, second, third, fourth])]
            candidate_x = x + vectors[:, 0]
            candidate_y = y + vectors[:, 1]
            in_bounds = (
                (candidate_x >= 0)
                & (candidate_x < self.width)
                & (candidate_y >= 0)
                & (candidate_y < self.height)
            )
            safe_x = jnp.clip(candidate_x, 0, self.width - 1)
            safe_y = jnp.clip(candidate_y, 0, self.height - 1)
            valid_neighbor = in_bounds & available[safe_y, safe_x]
            neighbor_index = jnp.argmax(valid_neighbor)
            neighbor_x = safe_x[neighbor_index]
            neighbor_y = safe_y[neighbor_index]

            spawn_order = (
                jnp.arange(self.num_agents, dtype=jnp.int32) + agent_index
            ) % self.num_agents
            ordered_spawns = spawn_positions[spawn_order]
            valid_spawn = available[ordered_spawns[:, 1], ordered_spawns[:, 0]]
            spawn = ordered_spawns[jnp.argmax(valid_spawn)]

            target_x = jnp.where(jnp.any(valid_neighbor), neighbor_x, spawn[0])
            target_y = jnp.where(jnp.any(valid_neighbor), neighbor_y, spawn[1])
            is_blocked = static_objects[y, x] != StaticObject.EMPTY
            target_x = jnp.where(is_blocked, target_x, x)
            target_y = jnp.where(is_blocked, target_y, y)
            return Position(
                x=current_positions.x.at[agent_index].set(target_x),
                y=current_positions.y.at[agent_index].set(target_y),
            )

        return lax.fori_loop(0, self.num_agents, _relocate_one, positions)

    @property
    def name(self) -> str:
        return "Overcooked V3"


__all__ = ["OvercookedV3"]
