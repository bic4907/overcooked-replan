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


def test_palette_sets_part_their_changes_into_training_and_test():
    from jaxmarl.environments.overcooked_v3.palette_layout_data import palette_splits

    every = dynamic_layouts["palette_pool_all"]
    for set_name, (train, test) in palette_splits().items():
        assert train and test and not set(train) & set(test)
        changes = every.map_transform_names[every.map_names.index(set_name)]
        assert tuple(change.split(":")[1] for change in changes) == train + test


def test_palette_original_first_only_never_returns_to_a_or_repeats_a_change():
    env = _make("palette_pool", pool_original_first_only=True)
    _, states = jax.vmap(env.reset)(jax.random.split(jax.random.PRNGKey(0), 1200))
    sequences = np.asarray(states.phase_sequence)
    changes = np.asarray(env.pool_phase_transform)[sequences]
    assert (changes[:, 0] == -1).all() and (changes[:, 1:] >= 0).all()
    assert (changes[:, 2:] != changes[:, 1:-1]).all()
    maps = np.asarray(env.pool_phase_map)[sequences]
    assert (maps == maps[:, :1]).all()
    # a single allowed change can only stay
    first = env.pool_map_names[0]
    one = _make("palette_pool", pool_original_first_only=True,
                pool_transforms=dynamic_layouts["palette_pool"].map_transform_names[0][0], pool_maps=first)
    _, s = one.reset(jax.random.PRNGKey(1))
    assert len(set(np.asarray(s.phase_sequence)[1:].tolist())) == 1
    with pytest.raises(ValueError):
        _make("split_0", pool_original_first_only=True)



def test_palette_plans_give_24_fixed_orders():
    from jaxmarl.environments.overcooked_v3.layout_pools import palette_plan

    train, train_test, test = (palette_plan(plan) for plan in ("train", "train_test", "test"))
    assert len(set(train)) == len(set(train_test)) == 24 and len(test) == 24
    assert all(order[0] == "A" and order[1] == order[5] and set(order[1:5]) == set("BCDE") for order in train)
    for order in train_test:
        assert {order[2], order[4]} == {"F", "G"} and len({order[1], order[3], order[5]}) == 3
        assert set((order[1], order[3], order[5])) <= set("BCDE")
    assert sum(order[2] == "F" for order in train_test) == 12
    assert test[0] == tuple("AFGFGF") and test[1] == tuple("AGFGFG") and test == palette_plan("test")


# any palette set will do (the sets are not fixed): the first one of the palette
FIRST_SET = dynamic_layouts["palette_pool_all"].map_names[0]


def _palette_env(**kwargs):
    return jaxmarl.make(
        "overcooked_v3", max_steps=450, layout_mode="periodic_schedule", schedule_period=75,
        pool_original_first_only=True, random_agent_positions=False, **kwargs,
    )


def test_planned_episodes_follow_the_plan_whatever_the_key():
    env = _palette_env(layout="palette_pool_all", pool_maps=FIRST_SET, pool_episode_plan="train_test",
                       transition_warning_range=(5, 20), transition_countdown_scale=20)
    _, first = env.reset(jax.random.PRNGKey(0), episode=3)
    _, other = env.reset(jax.random.PRNGKey(7), episode=3)
    assert jnp.array_equal(first.phase_sequence, other.phase_sequence)
    assert jnp.array_equal(first.warning_steps, other.warning_steps)
    names = ["A"] + [change.split(":")[1] for change in dynamic_layouts["palette_pool_all"].map_transform_names[0]]
    from jaxmarl.environments.overcooked_v3.layout_pools import palette_plan

    assert tuple(names[int(i)] for i in first.phase_sequence[:6]) == palette_plan("train_test")[3]
    with pytest.raises(ValueError):
        env.reset(jax.random.PRNGKey(0))


def test_drawn_alert_lengths_start_the_alert_and_keep_the_scale():
    env = _palette_env(layout="palette_pool", transition_warning_range=(5, 20), transition_countdown_scale=20)
    _, state = env.reset(jax.random.PRNGKey(3))
    warnings = np.asarray(state.warning_steps)
    assert ((warnings >= 5) & (warnings <= 20)).all()
    for change, end in enumerate((75, 150, 225, 300, 375)):
        lead = int(warnings[change])
        before = env.get_transition_countdown(jnp.int32(end - lead - 1), state.schedule_ends, state.warning_steps)
        first = env.get_transition_countdown(jnp.int32(end - lead), state.schedule_ends, state.warning_steps)
        assert float(before) == 0.0 and float(first) == pytest.approx(lead / 20)
    plain = _palette_env(layout="palette_pool")
    _, plain_state = plain.reset(jax.random.PRNGKey(3))
    assert jnp.array_equal(plain_state.phase_sequence, state.phase_sequence)
    assert plain_state.warning_steps.shape == (0,)


def test_palette_pools_follow_each_sets_own_training_and_test_split():
    from jaxmarl.environments.overcooked_v3.palette_layout_data import palette_splits

    for pool, part in (("palette_pool", 0), ("palette_pool_unseen", 1)):
        if pool not in dynamic_layouts:
            continue
        layout = dynamic_layouts[pool]
        for set_name, split in palette_splits().items():
            if set_name in layout.map_names:
                changes = layout.map_transform_names[layout.map_names.index(set_name)]
                assert tuple(change.split(":")[1] for change in changes) == split[part]


def _rooms(static_objects):
    from jaxmarl.environments.overcooked_v3.common import StaticObject

    floor = {(int(x), int(y)) for y, x in np.argwhere(static_objects == StaticObject.EMPTY)}
    rooms = []
    while floor:
        stack = [floor.pop()]
        room = set(stack)
        while stack:
            x, y = stack.pop()
            for cell in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if cell in floor:
                    floor.remove(cell)
                    room.add(cell)
                    stack.append(cell)
        rooms.append(room)
    return sorted(rooms, key=len, reverse=True)


def test_palette_kitchens_start_in_their_two_largest_rooms():
    every = dynamic_layouts["palette_pool_all"]
    for start in every.map_starts:
        kitchen_a = every.phases[start]
        starts = kitchen_a.agent_positions
        rooms = _rooms(np.asarray(kitchen_a.layout.static_objects))
        if len(rooms) == 1:
            continue
        held = [next(room for room in rooms if start in room) for start in starts]
        assert held[0] is not held[1]
        assert sorted(map(len, held), reverse=True) == [len(room) for room in rooms[:2]]


def test_palette_plans_for_a_set_with_three_training_changes():
    from jaxmarl.environments.overcooked_v3.layout_pools import palette_plan

    train, train_test = palette_plan("train", ("B", "C", "D")), palette_plan("train_test", ("B", "C", "D"))
    assert len(train) == len(train_test) == 24
    for order in train:
        assert order[0] == "A" and set(order[1:4]) == set("BCD") and order[4:] == order[1:3]
    assert len(set(train)) == 6
    for order in train_test:
        assert {order[2], order[4]} == {"F", "G"} and {order[1], order[3], order[5]} == set("BCD")
    assert sum(order[2] == "F" for order in train_test) == 12
    for orders in (train, train_test):
        assert all(a != b for order in orders for a, b in zip(order, order[1:]))


@pytest.mark.parametrize("plan", ["train", "train_test", "test"])
def test_reset_with_episode_k_plays_order_k_of_the_plan(plan):
    from jaxmarl.environments.overcooked_v3.layout_pools import (
        palette_plan,
        palette_plan_warnings,
    )

    env = _palette_env(layout="palette_pool_all", pool_maps=FIRST_SET, pool_episode_plan=plan,
                       transition_warning_range=(5, 20), transition_countdown_scale=20)
    set_index = env.pool_map_names.index(FIRST_SET)
    start = int(env.pool_map_starts[set_index])
    letters = ["A"] + [c.split(":")[1] for c in dynamic_layouts["palette_pool_all"].map_transform_names[set_index]]
    episodes = jnp.arange(26)
    keys = jax.random.split(jax.random.PRNGKey(5), 26)
    _, states = jax.jit(jax.vmap(env.reset))(keys, episodes)
    sequences = np.asarray(states.phase_sequence)
    orders = palette_plan(plan)
    for k in range(26):
        assert tuple(letters[i - start] for i in sequences[k, :6]) == orders[k % 24]
    np.testing.assert_array_equal(np.asarray(states.warning_steps)[:24, :5], palette_plan_warnings(5, 20))
    np.testing.assert_array_equal(np.asarray(states.layout_index), np.full(26, start))


def test_planned_episodes_without_an_alert_range_use_the_fixed_alert():
    env = _palette_env(layout="palette_pool_all", pool_maps=FIRST_SET, pool_episode_plan="test")
    obs, state = env.reset(jax.random.PRNGKey(0), episode=0)
    assert state.warning_steps.shape == (0,)
    countdown = [
        float(env.get_transition_countdown(jnp.int32(step), state.schedule_ends, state.warning_steps))
        for step in (54, 55, 74)
    ]
    assert countdown == [0.0, 1.0, pytest.approx(1 / 20)]


def test_drawn_alert_lengths_are_per_change_and_reproducible():
    env = _palette_env(layout="palette_pool", transition_warning_range=(5, 20), transition_countdown_scale=20)
    keys = jax.random.split(jax.random.PRNGKey(11), 300)
    _, states = jax.vmap(env.reset)(keys)
    # One alert per change (75 .. 375) and one for the end never reached.
    warnings = np.asarray(states.warning_steps)[:, :5]
    assert states.warning_steps.shape[1] == states.schedule_ends.shape[1] == 6
    assert set(np.unique(warnings)) == set(range(5, 21))
    assert np.mean(warnings[:, 0] != warnings[:, 1]) > 0.8
    _, again = jax.vmap(env.reset)(keys)
    np.testing.assert_array_equal(np.asarray(again.warning_steps)[:, :5], warnings)
    with pytest.raises(ValueError):
        _palette_env(layout="palette_pool", transition_warning_range=(5, 25))
    with pytest.raises(ValueError):
        jaxmarl.make("overcooked_v3", layout="split_0", transition_warning_range=(5, 20))


@pytest.mark.parametrize("which", [0, -1])
def test_pool_maps_narrows_a_palette_pool_to_one_set(which):
    set_name = dynamic_layouts["palette_pool_all"].map_names[which]
    env = _palette_env(layout="palette_pool_all", pool_maps=set_name)
    index = env.pool_map_names.index(set_name)
    sequences = jax.vmap(lambda key: env.sample_pool_sequence(key, 7))(
        jax.random.split(jax.random.PRNGKey(2), 200)
    )
    assert set(np.asarray(env.pool_phase_map)[np.asarray(sequences)].ravel()) == {index}
    changes = dynamic_layouts["palette_pool_all"].map_transform_names[index]
    assert len(set(np.asarray(sequences)[:, 1:].ravel())) == len(changes)


def test_evaluation_episode_records_the_planned_kitchen_of_every_step():
    from baselines.IPPO.eval_ippo_overcooked_v3 import evaluate_episode
    from jaxmarl.environments.overcooked_v3.layout_pools import palette_plan

    env = jaxmarl.make(
        "overcooked_v3", layout="palette_pool_all", max_steps=380, layout_mode="periodic_schedule",
        schedule_period=75, pool_original_first_only=True, random_agent_positions=False,
        pool_maps=FIRST_SET, pool_episode_plan="train_test",
    )

    def stay(params, hidden, obs, done, key):
        return hidden, jnp.full((1, env.num_agents), 4, dtype=jnp.int32)

    record = {}
    evaluate_episode(stay, None, jax.jit(env.step_env), env, jax.random.PRNGKey(0), 8,
                     record_trajectory=False, agent_reward_episode=record, episode_index=5)
    names = [phase.name for phase in env.dynamic_layout.phases]
    played = [names[i].split(":")[1] for i in record["phase_indices"]]
    assert len(played) == 380
    order = palette_plan("train_test")[5]
    assert [played[t] for t in (0, 74, 75, 150, 225, 300, 375)] == [order[0], *order]
    assert all(names[i].startswith(f"{FIRST_SET}:") for i in record["phase_indices"])


@pytest.mark.xfail(
    reason="_planned_episode pads the plan with a negative repeat when an episode has fewer "
    "than five changes (max_steps <= 375); see the test report of 11-06",
    raises=TypeError,
    strict=True,
)
def test_a_plan_also_plays_in_a_shorter_episode():
    from jaxmarl.environments.overcooked_v3.layout_pools import palette_plan

    short = jaxmarl.make(
        "overcooked_v3", layout="palette_pool_all", max_steps=230, layout_mode="periodic_schedule",
        schedule_period=75, pool_original_first_only=True, random_agent_positions=False,
        pool_maps=FIRST_SET, pool_episode_plan="test",
    )
    _, state = short.reset(jax.random.PRNGKey(0), episode=0)
    names = [phase.name.split(":")[1] for phase in short.dynamic_layout.phases]
    assert tuple(names[int(i)] for i in state.phase_sequence) == palette_plan("test")[0][:4]
