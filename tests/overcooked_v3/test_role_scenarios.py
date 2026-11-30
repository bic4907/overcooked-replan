import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxmarl.environments.overcooked_v3.common import (
    Direction,
    DynamicObject,
    OvercookedActionsEnum,
    Position,
    StaticObject,
)
from jaxmarl.environments.overcooked_v3.dynamic_layouts import (
    ROLE_SCENARIO_LAYOUTS,
    SELECTED_BENCHMARK_LAYOUT_NAMES,
    dynamic_layouts,
)
from jaxmarl.environments.overcooked_v3.dynamic_overcooked import OvercookedV3
from jaxmarl.environments.overcooked_v3.layouts import overcooked_v3_base_layouts
from jaxmarl.viz.overcooked_v3_visualizer import OvercookedV3Visualizer

CANONICAL_ROLE_SCENARIOS = tuple(
    name for names in ROLE_SCENARIO_LAYOUTS.values() for name in names
)


def _reachable_floor(static_objects, start):
    width = static_objects.shape[1]
    height = static_objects.shape[0]
    frontier = [start]
    reached = {start}
    while frontier:
        x, y = frontier.pop()
        for next_x, next_y in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
            next_pos = (next_x, next_y)
            if (
                0 <= next_x < width
                and 0 <= next_y < height
                and static_objects[next_y, next_x] == StaticObject.EMPTY
                and next_pos not in reached
            ):
                reached.add(next_pos)
                frontier.append(next_pos)
    return reached


def _can_interact_from(static_objects, object_position, reachable_floor):
    x, y = object_position
    return any(
        neighbor in reachable_floor
        for neighbor in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1))
    )


STAY = OvercookedActionsEnum.stay
INTERACT = OvercookedActionsEnum.interact


def _phase(layout_name, index):
    return np.asarray(dynamic_layouts[layout_name].phases[index].layout.static_objects)


def _expected_channels(layout_name):
    layout = dynamic_layouts[layout_name]
    ingredients = layout.initial_layout.num_ingredients
    # V2 layers, then the countdown and change-mask channels, then the
    # next-recipe preview when the recipe follows the schedule.
    channels = 16 + ingredients + 4 * (ingredients + 2) + 2
    if any(phase.recipe is not None for phase in layout.phases):
        channels += ingredients
    return channels


def _interactable_stations(static_objects, reachable):
    stations = set()
    for y, x in np.argwhere(static_objects != StaticObject.EMPTY):
        kind = int(static_objects[y, x])
        if kind != StaticObject.WALL and _can_interact_from(
            static_objects, (x, y), reachable
        ):
            stations.add(kind)
    return stations


def _place(state, agent, position, direction, inventory=None):
    x, y = position
    agents = state.agents.replace(
        pos=Position(
            x=state.agents.pos.x.at[agent].set(x),
            y=state.agents.pos.y.at[agent].set(y),
        ),
        dir=state.agents.dir.at[agent].set(direction),
    )
    if inventory is not None:
        agents = agents.replace(inventory=agents.inventory.at[agent].set(inventory))
    return state.replace(agents=agents)


def _actions(env, first=STAY, second=STAY):
    return {
        env.agents[0]: jnp.array(first),
        env.agents[1]: jnp.array(second),
    }


def test_role_scenario_catalog_registers_every_family_and_the_selected_six():
    assert set(ROLE_SCENARIO_LAYOUTS) == {
        "split",
        "outage",
        "recipe_switch",
        "distance_switch",
    }
    assert all(name in dynamic_layouts for name in CANONICAL_ROLE_SCENARIOS)
    assert set(SELECTED_BENCHMARK_LAYOUT_NAMES) <= set(CANONICAL_ROLE_SCENARIOS)
    assert SELECTED_BENCHMARK_LAYOUT_NAMES == (
        "split_0",
        "split_1",
        "outage_0",
        "outage_1",
        "distance_0",
        "distance_1",
    )
    signatures = {
        (_phase(name, 0).tobytes(), _phase(name, 1).tobytes())
        for name in SELECTED_BENCHMARK_LAYOUT_NAMES
    }
    assert len(signatures) == len(SELECTED_BENCHMARK_LAYOUT_NAMES)


@pytest.mark.parametrize("layout_name", CANONICAL_ROLE_SCENARIOS)
def test_all_role_scenario_variants_are_resettable(layout_name):
    env = OvercookedV3(layout=layout_name, max_steps=220)
    obs, state = env.reset(jax.random.PRNGKey(0))

    layout_shape = dynamic_layouts[layout_name].initial_layout.static_objects.shape
    expected_shape = (*layout_shape, 3)
    assert state.grid.shape == expected_shape
    assert obs["agent_0"].shape == (*layout_shape, _expected_channels(layout_name))
    assert obs["agent_1"].shape == obs["agent_0"].shape


@pytest.mark.parametrize("layout_name", CANONICAL_ROLE_SCENARIOS)
def test_all_role_scenarios_alternate_two_kitchens_on_shared_boundaries(layout_name):
    layout = dynamic_layouts[layout_name]
    expected = (
        (150, 150, 1000)
        if layout_name.startswith("recipe_switch")
        else (75, 75, 75, 75, 75, 1000)
    )
    assert tuple(phase.steps for phase in layout.phases) == expected
    first, second = layout.phases[:2]
    assert (
        not np.array_equal(first.layout.static_objects, second.layout.static_objects)
        or first.recipe != second.recipe
    )
    for index, phase in enumerate(layout.phases):
        source = layout.phases[index % 2]
        np.testing.assert_array_equal(
            phase.layout.static_objects, source.layout.static_objects
        )
        assert phase.recipe == source.recipe
        assert phase.agent_positions == source.agent_positions


DISTANCE_SWITCH_LAYOUTS = tuple(
    name for name in ROLE_SCENARIO_LAYOUTS["distance_switch"] if name != "distance_0"
)


@pytest.mark.parametrize("layout_name", DISTANCE_SWITCH_LAYOUTS)
def test_distance_switch_keeps_local_access_and_reverses_role_costs(
    layout_name,
):
    layout = dynamic_layouts[layout_name]
    assert all(phase.recipe is None for phase in layout.phases)

    phase_a, phase_b = _phase(layout_name, 0), _phase(layout_name, 1)
    starts = layout.phases[0].agent_positions
    agent_0_start, agent_1_start = starts
    assert all(phase.agent_positions == starts for phase in layout.phases)
    assert np.array_equal(
        phase_a == StaticObject.EMPTY,
        phase_b == StaticObject.EMPTY,
    )
    reachable_0 = _reachable_floor(phase_a, agent_0_start)
    reachable_1 = _reachable_floor(phase_a, agent_1_start)
    assert agent_1_start not in reachable_0
    assert agent_0_start not in reachable_1

    onion = StaticObject.ingredient_pile(0)
    for phase in (phase_a, phase_b):
        for station_type in (onion, StaticObject.POT, StaticObject.PLATE_PILE, StaticObject.GOAL):
            positions = np.argwhere(phase == station_type)
            assert positions.shape == (2, 2)
            for reachable in (reachable_0, reachable_1):
                assert any(
                    _can_interact_from(phase, (x, y), reachable) for y, x in positions
                )

    for fixed in (StaticObject.POT, StaticObject.PLATE_PILE):
        assert np.array_equal(np.argwhere(phase_a == fixed), np.argwhere(phase_b == fixed))
    changed = phase_a != phase_b
    assert np.isin(phase_a[changed], (onion, StaticObject.GOAL, StaticObject.WALL)).all()
    assert np.isin(phase_b[changed], (onion, StaticObject.GOAL, StaticObject.WALL)).all()
    # Every onion pile or window the change touches turns into the other kind
    # or into a wall, so the cheap loop of each cook is reversed.
    moved = [
        (phase_a[y, x], phase_b[y, x]) for y, x in np.argwhere(changed)
        if phase_a[y, x] != StaticObject.WALL and phase_b[y, x] != StaticObject.WALL
    ]
    assert all({before, after} == {onion, StaticObject.GOAL} for before, after in moved)
    for y, x in np.argwhere(changed):
        if StaticObject.WALL in (phase_a[y, x], phase_b[y, x]):
            assert {phase_a[y, x], phase_b[y, x]} & {onion, StaticObject.GOAL}


def test_distance_0_alternates_two_recipes_and_keeps_both_ingredients_reachable():
    layout = dynamic_layouts["distance_0"]
    recipes = [phase.recipe for phase in layout.phases]
    assert recipes[:2] == [(0, 0, 1), (0, 1, 1)]
    assert recipes == [recipes[index % 2] for index in range(len(recipes))]
    env = OvercookedV3(layout="distance_0", max_steps=20)
    assert env.has_scheduled_recipes
    for index in (0, 1):
        phase = _phase("distance_0", index)
        starts = layout.phases[index].agent_positions
        team = set().union(*(_reachable_floor(phase, start) for start in starts))
        stations = _interactable_stations(phase, team)
        assert {
            StaticObject.ingredient_pile(0),
            StaticObject.ingredient_pile(1),
            StaticObject.POT,
            StaticObject.PLATE_PILE,
            StaticObject.GOAL,
        } <= stations


def test_distance_switch_zero_starts_from_canonical_asymmetric_advantages():
    distance_switch = dynamic_layouts["distance_switch_0"].phases[0]
    canonical = overcooked_v3_base_layouts["asymm_advantages"]
    assert np.array_equal(
        distance_switch.layout.static_objects, canonical.static_objects
    )
    assert distance_switch.agent_positions == tuple(canonical.agent_positions)


def test_outage_uses_two_onion_recipe_while_split_keeps_three_onions():
    onion = DynamicObject.ingredient(0)

    for layout_name in ROLE_SCENARIO_LAYOUTS["split"]:
        env = OvercookedV3(layout=layout_name, max_steps=20)
        _, state = env.reset(jax.random.PRNGKey(0))
        assert env.recipe_size == 3
        assert state.recipe == 3 * onion

    for layout_name in ROLE_SCENARIO_LAYOUTS["outage"]:
        env = OvercookedV3(layout=layout_name, max_steps=20)
        _, state = env.reset(jax.random.PRNGKey(0))
        assert env.recipe_size == 2
        assert state.recipe == 2 * onion


def test_outage_pot_starts_cooking_after_second_onion():
    env = OvercookedV3(layout="outage", max_steps=20)
    _, state = env.reset(jax.random.PRNGKey(0))
    onion = DynamicObject.ingredient(0)
    state = state.replace(
        grid=state.grid.at[0, 2, 1].set(onion),
        agents=state.agents.replace(
            pos=Position(
                x=state.agents.pos.x.at[0].set(2),
                y=state.agents.pos.y.at[0].set(1),
            ),
            dir=state.agents.dir.at[0].set(Direction.UP),
            inventory=state.agents.inventory.at[0].set(onion),
        ),
    )
    actions = {
        env.agents[0]: jnp.array(OvercookedActionsEnum.interact),
        env.agents[1]: jnp.array(OvercookedActionsEnum.stay),
    }

    _, state, _, _, _ = env.step_env(jax.random.PRNGKey(1), state, actions)

    assert DynamicObject.ingredient_count(state.grid[0, 2, 1]) == 2
    assert state.grid[0, 2, 2] == 19


@pytest.mark.parametrize("layout_name", ("outage", "outage_0", "outage_1"))
def test_outage_removes_every_plate_dispenser_inside_one_shared_room(layout_name):
    layout = dynamic_layouts[layout_name]
    normal_phase, outage_phase = _phase(layout_name, 0), _phase(layout_name, 1)
    onion = StaticObject.ingredient_pile(0)

    differences = np.argwhere(normal_phase != outage_phase)
    expected_plates = np.sum(normal_phase == StaticObject.PLATE_PILE)
    assert expected_plates > 0
    assert differences.shape == (expected_plates, 2)
    for outage_y, outage_x in differences:
        assert normal_phase[outage_y, outage_x] == StaticObject.PLATE_PILE
        assert outage_phase[outage_y, outage_x] == StaticObject.WALL
    assert np.sum(outage_phase == StaticObject.PLATE_PILE) == 0
    for object_type in (onion, StaticObject.POT, StaticObject.GOAL):
        assert np.array_equal(normal_phase == object_type, outage_phase == object_type)

    first_start, second_start = layout.phases[0].agent_positions
    for phase in (normal_phase, outage_phase):
        room = _reachable_floor(phase, first_start)
        assert second_start in room
        expected = {onion, StaticObject.POT, StaticObject.GOAL}
        if phase is normal_phase:
            expected.add(StaticObject.PLATE_PILE)
        assert expected <= _interactable_stations(phase, room)


@pytest.mark.parametrize("layout_name", ("split_0", "split_1"))
def test_split_closes_one_doorway_into_bays_with_complementary_stations(layout_name):
    layout = dynamic_layouts[layout_name]
    open_phase, closed_phase = _phase(layout_name, 0), _phase(layout_name, 1)
    starts = layout.phases[0].agent_positions

    (door_y, door_x), = np.argwhere(open_phase != closed_phase)
    assert open_phase[door_y, door_x] == StaticObject.EMPTY
    assert closed_phase[door_y, door_x] == StaticObject.WALL
    assert starts[1] in _reachable_floor(open_phase, starts[0])

    bays = [_reachable_floor(closed_phase, start) for start in starts]
    assert starts[1] not in bays[0]
    floor = {(int(x), int(y)) for y, x in np.argwhere(closed_phase == StaticObject.EMPTY)}
    assert bays[0] | bays[1] == floor

    needed = {
        StaticObject.ingredient_pile(0),
        StaticObject.POT,
        StaticObject.PLATE_PILE,
        StaticObject.GOAL,
    }
    reach = [_interactable_stations(closed_phase, bay) & needed for bay in bays]
    assert reach[0] | reach[1] == needed
    assert reach[0].isdisjoint(reach[1])
    assert _interactable_stations(open_phase, _reachable_floor(open_phase, starts[0])) >= needed
    # The closed doorway is the counter the dish crosses.
    assert (door_x - 1, door_y) in floor and (door_x + 1, door_y) in floor
    assert {(door_x - 1, door_y) in bays[0], (door_x + 1, door_y) in bays[0]} == {True, False}


@pytest.mark.parametrize("layout_name", ("split_0", "split_1"))
def test_closed_doorway_counter_hands_an_onion_across_the_split(layout_name):
    env = OvercookedV3(layout=layout_name, max_steps=200)
    _, state = env.reset(jax.random.PRNGKey(0))
    step = jax.jit(env.step_env)
    state = state.replace(step=env.phase_durations[0] - 1)
    _, state, _, _, _ = step(jax.random.PRNGKey(1), state, _actions(env))
    assert state.layout_index.item() == 1

    (door_y, door_x), = np.argwhere(_phase(layout_name, 0) != _phase(layout_name, 1))
    onion = DynamicObject.ingredient(0)
    state = _place(state, 0, (door_x - 1, door_y), Direction.RIGHT, onion)
    state = _place(state, 1, (door_x + 1, door_y), Direction.LEFT, DynamicObject.EMPTY)

    _, state, _, _, _ = step(jax.random.PRNGKey(2), state, _actions(env, first=INTERACT))
    assert state.grid[door_y, door_x, 0].item() == StaticObject.WALL
    assert state.grid[door_y, door_x, 1].item() == onion
    assert state.agents.inventory[0].item() == DynamicObject.EMPTY

    _, state, _, _, _ = step(jax.random.PRNGKey(3), state, _actions(env, second=INTERACT))
    assert state.grid[door_y, door_x, 1].item() == DynamicObject.EMPTY
    assert state.agents.inventory[1].item() == onion


def _expected_change_mask(layout_name):
    layout = dynamic_layouts[layout_name]
    first, second = layout.phases[:2]
    mask = _phase(layout_name, 0) != _phase(layout_name, 1)
    if first.recipe is not None and second.recipe is not None and first.recipe != second.recipe:
        mask |= _phase(layout_name, 0) == StaticObject.RECIPE_INDICATOR
    return mask


@pytest.mark.parametrize("layout_name", (*SELECTED_BENCHMARK_LAYOUT_NAMES, "recipe_switch_0"))
def test_change_mask_marks_only_the_next_change(layout_name):
    env = OvercookedV3(layout=layout_name, max_steps=450)
    obs, state = env.reset(jax.random.PRNGKey(0))
    expected = _expected_change_mask(layout_name)
    assert expected.any()

    # The recipe preview, when there is one, follows the change mask.
    channel = -1 - env.layout.num_ingredients if env.has_scheduled_recipes else -1
    assert np.array_equal(np.asarray(state.layout_change_mask), expected)
    assert jnp.all(obs["agent_0"][..., channel] == 0.0)

    warning_step = int(env.phase_durations[0]) - env.transition_warning_steps
    for agent in env.agents:
        before = env.get_obs(state.replace(step=jnp.array(warning_step - 1)))[agent]
        warning = env.get_obs(state.replace(step=jnp.array(warning_step)))[agent]
        assert jnp.all(before[..., channel] == 0.0)
        assert np.array_equal(np.asarray(warning[..., channel]) == 1.0, expected)


@pytest.mark.parametrize("layout_name", SELECTED_BENCHMARK_LAYOUT_NAMES)
def test_selected_layout_installs_kitchen_b_and_returns_to_a_on_the_boundaries(layout_name):
    env = OvercookedV3(layout=layout_name, max_steps=450)
    _, state = env.reset(jax.random.PRNGKey(0))
    step = jax.jit(env.step_env)
    period = int(env.phase_durations[0])
    layout = dynamic_layouts[layout_name]

    # The schedule lists A, B, A, ...; the third phase is kitchen A again.
    for boundary, phase_index in ((period, 1), (2 * period, 2)):
        state = state.replace(step=jnp.array(boundary - 1))
        _, state, _, _, infos = step(jax.random.PRNGKey(boundary), state, _actions(env))
        assert state.step.item() == boundary
        assert state.layout_index.item() == phase_index
        assert jnp.all(infos["layout_changed"])
        assert jnp.all(infos["layout_index"] == phase_index)
        np.testing.assert_array_equal(
            np.asarray(state.grid[..., 0]), _phase(layout_name, phase_index % 2)
        )
        if layout.phases[phase_index].recipe is not None:
            recipe = sum(1 << (2 + 2 * i) for i in layout.phases[phase_index].recipe)
            assert state.recipe.item() == recipe


def test_non_storage_blocker_does_not_store_objects():
    layout_name = "split_1"
    static_objects = _phase(layout_name, 0)
    blocker_y, blocker_x = next(
        (y, x) for y, x in np.argwhere(static_objects == StaticObject.BLOCKER)
        if static_objects[y, x - 1] == StaticObject.EMPTY
    )
    env = OvercookedV3(layout=layout_name, max_steps=20)
    _, state = env.reset(jax.random.PRNGKey(0))
    onion = DynamicObject.ingredient(0)
    state = _place(state, 0, (blocker_x - 1, blocker_y), Direction.RIGHT, onion)
    if (int(state.agents.pos.x[1]), int(state.agents.pos.y[1])) == (blocker_x - 1, blocker_y):
        state = _place(state, 1, (blocker_x + 1, blocker_y), Direction.LEFT)

    _, state, rewards, _, _ = jax.jit(env.step_env)(
        jax.random.PRNGKey(1), state, _actions(env, first=INTERACT)
    )

    assert state.grid[blocker_y, blocker_x, 0].item() == StaticObject.BLOCKER
    assert state.grid[blocker_y, blocker_x, 1].item() == DynamicObject.EMPTY
    assert state.grid[blocker_y, blocker_x, 2].item() == 0
    assert state.agents.inventory[0] == onion
    assert rewards[env.agents[0]].item() == 0


@pytest.mark.parametrize(
    ("layout_name", "grid_shape"),
    (
        ("split", (7, 9, 3)),
        ("outage", (5, 7, 3)),
    ),
)
def test_role_scenario_is_registered_and_resettable(layout_name, grid_shape):
    env = OvercookedV3(layout=layout_name, max_steps=220)
    obs, state = env.reset(jax.random.PRNGKey(0))

    assert state.grid.shape == grid_shape
    assert obs["agent_0"].shape == (*grid_shape[:2], 31)
    assert state.layout_index.item() == 0


@pytest.mark.parametrize(
    ("layout_name", "recipe_position"),
    (
        ("split", (4, 0)),
        ("outage", (3, 0)),
    ),
)
def test_role_layout_keeps_recipe_indicator_at_a_separate_fixed_tile(
    layout_name, recipe_position
):
    recipe_x, recipe_y = recipe_position
    for phase in dynamic_layouts[layout_name].phases:
        assert (
            phase.layout.static_objects[recipe_y, recipe_x]
            == StaticObject.RECIPE_INDICATOR
        )


def test_visualizer_formats_transition_countdown_in_seconds():
    env = OvercookedV3(layout="split", max_steps=220)
    _, state = env.reset(jax.random.PRNGKey(0))
    visualizer = OvercookedV3Visualizer(seconds_per_step=0.2)

    assert visualizer.caption_with_countdown(state, "step=0") == "step=0"
    assert (
        visualizer.caption_with_countdown(
            state.replace(step=jnp.array(19), steps_until_layout_change=21),
            "step=19",
        )
        == "step=19"
    )
    assert (
        visualizer.caption_with_countdown(
            state.replace(step=jnp.array(20), steps_until_layout_change=20),
            "step=20",
        )
        == "step=20 | phase change in 20 steps (4.0s)"
    )


def test_visualizer_blinks_and_draws_count_on_each_changing_tile():
    env = OvercookedV3(layout="split", max_steps=220)
    _, state = env.reset(jax.random.PRNGKey(0))
    visualizer = OvercookedV3Visualizer(tile_size=24)
    before_warning = state.replace(step=jnp.array(19), steps_until_layout_change=21)
    warning_on = state.replace(step=jnp.array(20), steps_until_layout_change=20)
    warning_off = state.replace(step=jnp.array(21), steps_until_layout_change=19)

    raw_before = np.asarray(visualizer._render_state(before_warning))
    frame_before = visualizer._render_frame(before_warning)
    raw_warning_on = np.asarray(visualizer._render_state(warning_on))
    raw_warning_off = np.asarray(visualizer._render_state(warning_off))
    frame_warning = visualizer._render_frame(warning_on)

    assert np.array_equal(frame_before, raw_before)
    assert not np.array_equal(raw_warning_on, raw_warning_off)

    changed_pixels = np.any(frame_warning != raw_warning_on, axis=-1)
    changed_tiles = np.zeros_like(state.layout_change_mask, dtype=bool)
    for tile_y, tile_x in np.argwhere(changed_pixels):
        changed_tiles[
            tile_y // visualizer.tile_size, tile_x // visualizer.tile_size
        ] = True
    assert np.array_equal(changed_tiles, np.asarray(state.layout_change_mask))


def test_visualizer_saves_low_resolution_mp4(tmp_path):
    env = OvercookedV3(layout="split", max_steps=2)
    _, state = env.reset(jax.random.PRNGKey(0))
    actions = {agent: jnp.array(0) for agent in env.agents}
    _, next_state, _, _, _ = env.step_env(jax.random.PRNGKey(1), state, actions)
    video_path = tmp_path / "episode.mp4"

    OvercookedV3Visualizer(tile_size=8).save_video(
        [state, next_state],
        video_path,
        captions=["step=0", "step=1"],
        fps=2,
        quality=3,
    )

    assert video_path.is_file()
    assert video_path.stat().st_size > 0
    assert video_path.read_bytes()[4:8] == b"ftyp"
