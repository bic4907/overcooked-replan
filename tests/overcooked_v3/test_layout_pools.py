"""Family pools (10-22): maps drawn per episode, changes drawn per departure."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxmarl
from jaxmarl.environments.overcooked_v3 import DynamicLayoutPool, dynamic_layouts
from jaxmarl.environments.overcooked_v3.layout_pools import LAYOUT_POOLS

POOL_KWARGS = dict(
    layout_mode="periodic_schedule",
    schedule_period=75,
    max_steps=600,
    transition_alert_scope="every",
    transition_warning_steps=20,
    random_agent_positions=False,
)


def _make(layout, **kwargs):
    return jaxmarl.make("overcooked_v3", layout=layout, **{**POOL_KWARGS, **kwargs})


def test_split_2_is_split_thick_0():
    alias, source = dynamic_layouts["split_2"], dynamic_layouts["split_thick_0"]
    assert len(alias.phases) == len(source.phases)
    for a, b in zip(alias.phases, source.phases):
        np.testing.assert_array_equal(a.layout.static_objects, b.layout.static_objects)
        assert (a.agent_positions, a.steps, a.recipe) == (b.agent_positions, b.steps, b.recipe)


@pytest.mark.parametrize("family", ["partition", "blackout", "inversion"])
def test_every_pool_of_a_family_shares_the_observation_shape(family):
    names = [name for name, spec in LAYOUT_POOLS.items() if spec[0] == family]
    shapes = {_make(name).observation_space("agent_0").shape for name in names}
    assert len(shapes) == 1
    assert all(isinstance(dynamic_layouts[name], DynamicLayoutPool) for name in names)


def test_pool_changes_every_75_steps_with_a_20_step_alert_and_true_mask():
    env = _make("partition_pool")
    obs, state = env.reset(jax.random.PRNGKey(3))
    sequence = np.asarray(state.phase_sequence)
    ends = np.asarray(state.schedule_ends)
    step = jax.jit(env.step_env)
    alerts, changes, previous = [], [], int(state.layout_index)
    for t in range(600):
        countdown = float(obs["agent_0"][0, 0, -2])
        if countdown > 0:
            alerts.append(int(state.step))
            done = int(np.sum(int(state.step) >= ends))
            want = np.asarray(
                env.phase_static_objects[sequence[done]]
                != env.phase_static_objects[sequence[done + 1]]
            )
            np.testing.assert_array_equal(np.asarray(obs["agent_0"][..., -1]) > 0, want)
        obs, state, *_ = step(jax.random.PRNGKey(t), state, {a: jnp.int32(4) for a in env.agents})
        if int(state.layout_index) != previous:
            changes.append(int(state.step))
        previous = int(state.layout_index)
    assert changes == list(range(75, 600, 75))
    assert alerts == [s for change in changes for s in range(change - 20, change)]


def test_pool_draws_maps_and_changes_uniformly_and_reproducibly():
    env = _make("blackout_pool")
    keys = jax.random.split(jax.random.PRNGKey(0), 1200)
    _, states = jax.vmap(env.reset)(keys)
    sequences = np.asarray(states.phase_sequence)
    maps = np.asarray(env.pool_phase_map)[sequences[:, 0]]
    assert (np.asarray(env.pool_phase_map)[sequences] == maps[:, None]).all()
    assert np.all(np.abs(np.bincount(maps, minlength=3) / 1200 - 1 / 3) < 0.05)
    changes = np.asarray(env.pool_phase_transform)[sequences[:, 1:9:2]]
    assert (np.asarray(env.pool_phase_transform)[sequences[:, 0:9:2]] == -1).all()
    assert abs(np.mean(changes == 0) - 0.5) < 0.05
    _, again = jax.vmap(env.reset)(keys)
    np.testing.assert_array_equal(np.asarray(again.phase_sequence), sequences)


def test_pool_restrictions_and_rejections():
    env = _make("inversion_pool", pool_maps="distance_2", pool_transforms="T2")
    _, states = jax.vmap(env.reset)(jax.random.split(jax.random.PRNGKey(1), 50))
    sequences = np.asarray(states.phase_sequence)
    assert set(np.asarray(env.pool_phase_map)[sequences].ravel()) == {2}
    assert set(np.asarray(env.pool_phase_transform)[sequences[:, 1::2]].ravel()) == {1}
    for bad in (
        dict(pool_maps="split_9"),
        dict(pool_transforms="T3"),
        dict(layout_mode="cyclic"),
    ):
        with pytest.raises(ValueError):
            _make("partition_pool", **bad)
    with pytest.raises(ValueError):
        _make("split_0", pool_maps="split_0")
