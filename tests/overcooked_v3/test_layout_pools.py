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


# Leave one transform out (10-23): one map, five changes, folds by pool_transforms.
LOTO = ("loto_split_0", "loto_outage_0", "loto_distance_1")


@pytest.mark.parametrize("pool", LOTO)
def test_loto_pool_keeps_its_map_grid_and_has_five_distinct_changes(pool):
    from jaxmarl.environments.overcooked_v3.layout_pools import LOTO_POOLS

    layout = dynamic_layouts[pool]
    source = dynamic_layouts[LOTO_POOLS[pool]]
    assert layout.map_transform_names == (("T1", "T2", "T3", "T4", "T5"),)
    np.testing.assert_array_equal(
        layout.phases[0].layout.static_objects, source.phases[0].layout.static_objects
    )
    np.testing.assert_array_equal(  # T1 is the map's own phase B
        layout.phases[1].layout.static_objects, source.phases[1].layout.static_objects
    )
    kitchens = {np.asarray(p.layout.static_objects).tobytes() for p in layout.phases}
    assert len(kitchens) == 6
    env = _make(pool)
    assert env.observation_space("agent_0").shape == _make(LOTO_POOLS[pool]).observation_space("agent_0").shape
    assert env.observation_space("agent_0").shape[-1] == 31


@pytest.mark.parametrize("held_out", ["T1", "T2", "T3", "T4", "T5"])
def test_loto_fold_trains_on_four_changes_and_scores_on_the_fifth(held_out):
    seen = [t for t in ("T1", "T2", "T3", "T4", "T5") if t != held_out]
    keys = jax.random.split(jax.random.PRNGKey(7), 1000)
    fold = _make("loto_outage_0", pool_transforms="+".join(seen))
    _, states = jax.vmap(fold.reset)(keys)
    sequences = np.asarray(states.phase_sequence)
    changes = np.asarray(fold.pool_phase_transform)[sequences[:, 1:9:2]].ravel()
    counts = np.bincount(changes, minlength=5)
    vocab = list(fold.pool_transform_vocab)
    assert counts[vocab.index(held_out)] == 0
    assert all(abs(counts[vocab.index(t)] / changes.size - 0.25) < 0.03 for t in seen)
    assert (sequences[:, 0:9:2] == 0).all()
    test = _make("loto_outage_0", pool_transforms=held_out)
    _, states = jax.vmap(test.reset)(keys[:50])
    tested = np.asarray(test.pool_phase_transform)[np.asarray(states.phase_sequence)[:, 1::2]]
    assert set(tested.ravel()) == {vocab.index(held_out)}


def test_loto_baseline_stays_in_a_with_the_alerts_on():
    env = _make("loto_split_0", cancel_layout_changes=True)
    obs, state = env.reset(jax.random.PRNGKey(0))
    step = jax.jit(env.step_env)
    kitchens, alerts = set(), 0
    for t in range(200):
        obs, state, *_ = step(jax.random.PRNGKey(t), state, {a: jnp.int32(4) for a in env.agents})
        kitchens.add(int(state.layout_index))
        alerts += int(float(obs["agent_0"][0, 0, -2]) > 0)
    assert kitchens == {0}
    assert alerts == 40
