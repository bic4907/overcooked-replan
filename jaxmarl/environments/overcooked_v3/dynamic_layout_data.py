# Overcooked V3 layouts. Both ``0`` and ``O`` denote an onion pile.

# Role-formation scenarios -------------------------------------------------
#
# The recipe display stays at a separate fixed cell. A non-storage blocker
# separates the dynamic doorway or handoff counters from the rest of the map.
#
# Kitchen Split alternates an open central doorway and a handoff counter every
# 75 steps. The left bay has onions and pots, while the right bay has plates and
# serving, so agents must occupy different sides and divide labor.
#
# The selected Resource Outage layouts use a shared room. Every plate dispenser
# disappears in phase B, so agents must stockpile and ration plates before each
# transition. Inventory, stored objects, and pot contents survive map changes.
#
# Each paper category keeps its selected ``0`` layout. The Split, Outage, and
# Distance Switch families additionally expose a deliberately redesigned ``1``
# candidate with the same scenario mechanics and a different route geometry.


_ROLE_PHASE_STEPS = 75
_HARD_PHASE_STEPS = 150
_FINAL_PHASE_STEPS = 1000


def _alternating_role_phases(phase_a, phase_b):
    """Alternate A/B every role phase, then hold B through episode end."""
    return [
        [phase_a, _ROLE_PHASE_STEPS],
        [phase_b, _ROLE_PHASE_STEPS],
        [phase_a, _ROLE_PHASE_STEPS],
        [phase_b, _ROLE_PHASE_STEPS],
        [phase_a, _ROLE_PHASE_STEPS],
        [phase_b, _FINAL_PHASE_STEPS],
    ]


def _role_grid(
    resources,
    agent_positions,
    blocker_row,
    door=None,
    recipe_row=None,
    counters=(),
    width=11,
    height=7,
):
    """Build one role-scenario phase from explicit design constraints."""
    center_x = width // 2
    rows = [["W"] * width for _ in range(height)]
    for y in range(1, height - 1):
        for x in range(1, width - 1):
            rows[y][x] = " "
        rows[y][center_x] = "W"

    rows[blocker_row][center_x] = "N"
    if recipe_row is not None:
        rows[recipe_row][center_x] = "R"
    if door is not None:
        door_row, is_open = door
        rows[door_row][center_x] = " " if is_open else "W"

    for x, y in counters:
        if rows[y][x] != " ":
            raise ValueError(f"Role-layout counter collision at {(x, y)}")
        rows[y][x] = "W"
    for symbol, (x, y) in resources:
        if rows[y][x] not in {"W", " "}:
            raise ValueError(f"Role-layout resource collision at {(x, y)}")
        rows[y][x] = symbol
    for x, y in agent_positions:
        if rows[y][x] != " ":
            raise ValueError(f"Role-layout agent collision at {(x, y)}")
        rows[y][x] = "A"
    return "\n" + "\n".join("".join(row) for row in rows) + "\n"


def _build_split_workload(spec, width=11, recipe_row=0, counters=(), height=7):
    door_row, blocker_row, agents, left_resources, right_resources = spec
    resources = [*left_resources, *right_resources]
    open_grid = _role_grid(
        resources,
        agents,
        blocker_row,
        door=(door_row, True),
        recipe_row=recipe_row,
        counters=counters,
        width=width,
        height=height,
    )
    closed_grid = _role_grid(
        resources,
        agents,
        blocker_row,
        door=(door_row, False),
        recipe_row=recipe_row,
        counters=counters,
        width=width,
        height=height,
    )
    return _alternating_role_phases(open_grid, closed_grid)


def _compact_outage_grid(
    resources,
    agent_positions,
    blocker_row,
    notches=(),
):
    """Build a compact 5x7 kitchen with permanently separated movement bays."""
    width, height, center_x = 7, 5, 3
    rows = [["W"] * width for _ in range(height)]
    for y in range(1, height - 1):
        for x in range(1, width - 1):
            rows[y][x] = " "
        rows[y][center_x] = "W"

    rows[0][center_x] = "R"
    rows[blocker_row][center_x] = "N"
    for x, y in notches:
        rows[y][x] = "W"
        rows[y][width - 1 - x] = "W"
    for symbol, (x, y) in resources:
        if rows[y][x] not in {"W", " "}:
            raise ValueError(f"Compact outage resource collision at {(x, y)}")
        rows[y][x] = symbol
    for x, y in agent_positions:
        if rows[y][x] != " ":
            raise ValueError(f"Compact outage agent collision at {(x, y)}")
        rows[y][x] = "A"
    return "\n" + "\n".join("".join(row) for row in rows) + "\n"


def _build_compact_outage_variant(spec):
    blocker_row, agents, left_resources, notches = spec
    right_resources = tuple((symbol, (6 - x, y)) for symbol, (x, y) in left_resources)
    normal_grid = _compact_outage_grid(
        left_resources + right_resources,
        agents,
        blocker_row,
        notches,
    )
    outage_right_resources = [
        (("W" if symbol == "0" else symbol), position)
        for symbol, position in right_resources
    ]
    outage_grid = _compact_outage_grid(
        [*left_resources, *outage_right_resources],
        agents,
        blocker_row,
        notches,
    )
    return _alternating_role_phases(normal_grid, outage_grid)


def _rotated_take(positions, count, offset):
    """Take unique positions from a cyclically rotated placement palette."""
    if count > len(positions):
        raise ValueError(
            f"Requested {count} resources for {len(positions)} placement slots"
        )
    split = offset % len(positions)
    rotated = positions[split:] + positions[:split]
    return rotated[:count]


# Candidate source layouts retain the 7x9 split topology. The observer-positive
# source is registered as ``split_0``; a hand-designed route variant is added as
# ``split_1`` below. The workload tuple is
# (onion piles, pots, plate piles, serving stations). Resources remain assigned
# to their role-specific bay, while placement and starting positions vary.
_SPLIT_WORKLOADS = (
    (1, 1, 1, 1),
    (1, 2, 1, 1),
    (2, 1, 1, 1),
    (1, 1, 2, 1),
    (1, 1, 1, 2),
    (2, 2, 1, 1),
    (1, 3, 1, 1),
    (2, 1, 2, 1),
    (1, 2, 2, 1),
    (2, 2, 2, 1),
    (2, 3, 1, 1),
    (1, 3, 2, 1),
    (2, 2, 1, 2),
    (1, 2, 2, 2),
    (2, 3, 2, 1),
    (2, 2, 2, 2),
    (2, 3, 1, 2),
    (2, 3, 2, 2),
    (3, 3, 2, 2),
)
_SPLIT_LEFT_BOUNDARY = (
    (1, 0),
    (2, 0),
    (3, 0),
    (0, 1),
    (0, 2),
    (0, 3),
    (0, 4),
    (0, 5),
    (1, 6),
    (2, 6),
    (3, 6),
)
_SPLIT_RIGHT_BOUNDARY = tuple((8 - x, y) for x, y in _SPLIT_LEFT_BOUNDARY)
_SPLIT_DOOR_BLOCKER_ROWS = (
    (4, 2),
    (3, 1),
    (2, 4),
    (5, 3),
    (1, 4),
    (4, 1),
    (3, 5),
    (2, 5),
    (5, 2),
    (1, 3),
    (4, 2),
    (3, 1),
    (2, 4),
    (5, 3),
    (1, 4),
    (4, 1),
    (3, 5),
    (2, 5),
    (5, 2),
)
_SPLIT_AGENT_STARTS = (
    ((2, 4), (6, 4)),
    ((1, 2), (7, 2)),
    ((3, 3), (5, 3)),
    ((2, 1), (6, 5)),
    ((1, 4), (7, 1)),
    ((3, 5), (5, 2)),
)


def _build_split_catalog_variant(variant_index):
    onions, pots, plates, goals = _SPLIT_WORKLOADS[variant_index - 1]
    door_row, blocker_row = _SPLIT_DOOR_BLOCKER_ROWS[variant_index - 1]
    agents = _SPLIT_AGENT_STARTS[(variant_index - 1) % len(_SPLIT_AGENT_STARTS)]
    left_symbols = ("0",) * onions + ("P",) * pots
    right_symbols = ("B",) * plates + ("X",) * goals
    left_positions = _rotated_take(
        _SPLIT_LEFT_BOUNDARY,
        len(left_symbols),
        2 * variant_index,
    )
    right_positions = _rotated_take(
        _SPLIT_RIGHT_BOUNDARY,
        len(right_symbols),
        3 * variant_index + 1,
    )
    spec = (
        door_row,
        blocker_row,
        agents,
        tuple(zip(left_symbols, left_positions)),
        tuple(zip(right_symbols, right_positions)),
    )
    return _build_split_workload(spec, width=9)


# Outage candidate sources keep the compact 5x7, permanently separated two-bay
# topology. The observer-positive source becomes ``outage_0`` and the new
# route variant becomes ``outage_1``. Each side starts with an identical
# complete kitchen. All right-side
# onion piles disappear during outage, and the two center handoff counters stay
# available. Anchors keep an onion-to-handoff and handoff-to-pot route short.
_OUTAGE_WORKLOADS = (
    (1, 1, 1, 1),
    (1, 2, 1, 1),
    (2, 1, 1, 1),
    (1, 1, 2, 1),
    (1, 1, 1, 2),
    (2, 2, 1, 1),
    (1, 2, 2, 1),
    (2, 1, 2, 1),
    (2, 2, 2, 1),
    (1, 3, 1, 1),
    (2, 3, 1, 1),
    (1, 3, 2, 1),
    (2, 2, 1, 2),
    (1, 2, 2, 2),
    (2, 2, 2, 1),
    (1, 3, 1, 2),
    (2, 1, 2, 2),
    (2, 2, 1, 2),
    (2, 2, 2, 1),
)
_OUTAGE_BOUNDARY = (
    (1, 0),
    (2, 0),
    (0, 1),
    (0, 2),
    (0, 3),
    (1, 4),
    (2, 4),
)
_OUTAGE_ONION_POT_ANCHORS = (
    ((2, 0), (1, 0)),
    ((0, 1), (0, 2)),
    ((0, 2), (0, 1)),
    ((1, 0), (2, 0)),
)
_OUTAGE_AGENT_STARTS = (
    ((2, 2), (4, 2)),
    ((1, 1), (5, 3)),
    ((2, 3), (4, 1)),
    ((1, 2), (5, 2)),
)


def _build_outage_catalog_variant(variant_index):
    onions, pots, plates, goals = _OUTAGE_WORKLOADS[variant_index - 1]
    onion_anchor, pot_anchor = _OUTAGE_ONION_POT_ANCHORS[
        (variant_index - 1) % len(_OUTAGE_ONION_POT_ANCHORS)
    ]
    occupied = {onion_anchor, pot_anchor}
    available = tuple(
        position for position in _OUTAGE_BOUNDARY if position not in occupied
    )
    remaining_symbols = (
        ("0",) * (onions - 1) + ("P",) * (pots - 1) + ("B",) * plates + ("X",) * goals
    )
    remaining_positions = _rotated_take(
        available,
        len(remaining_symbols),
        variant_index,
    )
    left_resources = (
        ("0", onion_anchor),
        ("P", pot_anchor),
        *tuple(zip(remaining_symbols, remaining_positions)),
    )
    spec = (
        3,
        _OUTAGE_AGENT_STARTS[(variant_index - 1) % len(_OUTAGE_AGENT_STARTS)],
        left_resources,
        (),
    )
    return _build_compact_outage_variant(spec)


def _register_role_catalog():
    # Keep only the observer-positive paper layouts as public Easy tag 0.
    split_sources = (14,)
    outage_sources = (4,)
    for new_index, (split_source, outage_source) in enumerate(
        zip(split_sources, outage_sources)
    ):
        globals()[f"split_{new_index}"] = _build_split_catalog_variant(split_source)
        globals()[f"outage_{new_index}"] = _build_outage_catalog_variant(outage_source)

    # Candidate 1 places both agents in mirrored branches two moves from the
    # centered doorway. Their shortest routes share the same first tile, so one
    # must yield before an agent can cross to the right bay.
    split_candidate = (
        3,
        1,
        ((3, 2), (3, 4)),
        (("0", (2, 0)), ("P", (0, 2)), ("P", (1, 6))),
        (("B", (6, 0)), ("B", (8, 4)), ("X", (8, 1)), ("X", (7, 6))),
    )
    globals()["split_1"] = _build_split_workload(
        split_candidate,
        width=9,
        counters=((2, 2), (2, 4), (6, 2), (6, 4)),
    )

    # Candidate 1 keeps the two disconnected Outage bays, but places the two
    # handoff counters next to each other above the blocker.  The surviving
    # onion pile, handoff, and right pot form a one-move relay during outage;
    # mirrored lower notches prevent the relay from degenerating into a wide
    # open loop.  This preserves the 5x7 concept while making the transition
    # demand an immediate local-cook-versus-supplier decision.
    outage_candidate = (
        3,
        ((1, 2), (5, 2)),
        (
            ("0", (1, 0)),
            ("P", (2, 0)),
            ("B", (0, 1)),
            ("B", (0, 2)),
            ("X", (2, 4)),
        ),
        ((1, 3),),
    )
    globals()["outage_1"] = _build_compact_outage_variant(outage_candidate)


_register_role_catalog()


# Mixed Recipe Relay ------------------------------------------------------
#
# Both agents stay in permanently separated bays. The left bay owns onion
# piles and serving stations, while the right bay owns tomato and plate piles.
# Both sides have a pot, and exactly two shared counter cells are embedded in
# the otherwise non-storage center divider. The map never changes; only the
# active recipe follows a deterministic A -> B -> A schedule.


def _recipe_switch_grid(spec):
    """Build one separated mixed-recipe kitchen from an explicit layout spec."""
    width = spec["width"]
    height = spec["height"]
    center_x = width // 2
    if width % 2 != 1:
        raise ValueError("Recipe-switch layouts must have an odd width")

    rows = [["W"] * width for _ in range(height)]
    for y in range(1, height - 1):
        for x in range(1, width - 1):
            rows[y][x] = " "
        rows[y][center_x] = "N"

    rows[0][center_x] = "R"
    rows[height - 1][center_x] = "N"
    if len(set(spec["handoff_rows"])) != 2:
        raise ValueError("Recipe-switch layouts require exactly two handoffs")
    for y in spec["handoff_rows"]:
        if not 0 < y < height - 1:
            raise ValueError("Recipe-switch handoffs must be inside the map")
        rows[y][center_x] = "W"

    for x, y in spec.get("notches", ()):
        if x == center_x:
            raise ValueError("Recipe-switch notches cannot alter the divider")
        rows[y][x] = "W"

    resources = (*spec["left_resources"], *spec["right_resources"])
    for symbol, (x, y) in resources:
        if rows[y][x] not in {"W", " "}:
            raise ValueError(f"Recipe-switch resource collision at {(x, y)}")
        if symbol == "0" and x >= center_x:
            raise ValueError("Onion piles must stay in the left bay")
        if symbol == "1" and x <= center_x:
            raise ValueError("Tomato piles must stay in the right bay")
        rows[y][x] = symbol

    for x, y in spec["agent_positions"]:
        if rows[y][x] != " ":
            raise ValueError(f"Recipe-switch agent collision at {(x, y)}")
        rows[y][x] = "A"

    return "\n" + "\n".join("".join(row) for row in rows) + "\n"


# Retain the selected previous tag 2 (catalog 7) as public Easy tag 0.
_RECIPE_SWITCH_SPECS = (
    {
        "width": 7,
        "height": 5,
        "handoff_rows": (1, 3),
        "agent_positions": ((1, 2), (5, 2)),
        "left_resources": (
            ("0", (1, 0)),
            ("P", (0, 1)),
            ("P", (0, 3)),
            ("X", (2, 4)),
        ),
        "right_resources": (
            ("1", (5, 0)),
            ("P", (6, 1)),
            ("P", (6, 3)),
            ("B", (4, 4)),
        ),
    },
)

_RECIPE_ONION_MAJOR = [0, 0, 1]
_RECIPE_TOMATO_MAJOR = [0, 1, 1]
_RECIPE_SWITCH_TIMINGS = (
    (150, 150),
)
_RECIPE_SWITCH_ONION_MAJOR_FIRST = (False,)


def _register_recipe_switch_catalog():
    for variant_index, (spec, timings, onion_major_first) in enumerate(
        zip(
            _RECIPE_SWITCH_SPECS,
            _RECIPE_SWITCH_TIMINGS,
            _RECIPE_SWITCH_ONION_MAJOR_FIRST,
        )
    ):
        grid = _recipe_switch_grid(spec)
        recipe_a, recipe_b = (
            (_RECIPE_ONION_MAJOR, _RECIPE_TOMATO_MAJOR)
            if onion_major_first
            else (_RECIPE_TOMATO_MAJOR, _RECIPE_ONION_MAJOR)
        )
        first_phase_steps, second_phase_steps = timings
        globals()[f"recipe_switch_{variant_index}"] = [
            [grid, first_phase_steps, recipe_a],
            [grid, second_phase_steps, recipe_b],
            # Training episodes stop at step 450. A long final duration avoids
            # displaying a countdown for an unused wraparound transition.
            [grid, _FINAL_PHASE_STEPS, recipe_a],
        ]


_register_recipe_switch_catalog()


# Distance-Driven Role Switch --------------------------------------------
#
# The recipe stays fixed at the standard three-onion dish. These layouts follow
# Overcooked-AI's asymmetric_advantages design: a central pot bar separates the
# two agents, while each side still has direct access to an onion pile, pot,
# plate pile, and serving station. The role split is therefore a comparative
# cost advantage rather than an access restriction.
#
# Phase A gives agent 0 the short pot-to-plate-to-serving loop and agent 1 the
# short onion-to-pot loop. Phase B reverses those loop costs without moving
# pots, plates, agents, or walkable floor. The canonical layout swaps endpoint
# types in place, while the route candidate moves them onto previously unused
# counters. Phase C returns to the original assignment.


def _distance_switch_role_resources(spec, roles_swapped):
    """Return the role-dependent onion and serving placements for one phase."""
    phase_key = (
        "phase_b_role_resources" if roles_swapped else "phase_a_role_resources"
    )
    if phase_key in spec:
        return spec[phase_key]

    left_far, left_near = spec["left_role_slots"]
    right_near, right_far = spec["right_role_slots"]
    if roles_swapped:
        return (
            (left_far, "X"),
            (left_near, "0"),
            (right_near, "X"),
            (right_far, "0"),
        )
    return (
        (left_far, "0"),
        (left_near, "X"),
        (right_near, "0"),
        (right_far, "X"),
    )


def _distance_switch_grid(spec, roles_swapped=False):
    """Build one phase of an asymmetric-advantages-style kitchen."""
    width = spec["width"]
    height = spec["height"]
    rows = [["W"] * width for _ in range(height)]
    for y in range(1, height - 1):
        for x in range(1, width - 1):
            rows[y][x] = " "

    for x, y in spec["divider"]:
        if rows[y][x] != " ":
            raise ValueError(f"Distance-switch divider collision at {(x, y)}")
        rows[y][x] = "W"

    for x, y in spec.get("counters", ()):
        if rows[y][x] != " ":
            raise ValueError(f"Distance-switch counter collision at {(x, y)}")
        rows[y][x] = "W"

    for (x, y), symbol in (
        *((position, "P") for position in spec["pot_positions"]),
        *((position, "B") for position in spec["plate_positions"]),
    ):
        if rows[y][x] != "W":
            raise ValueError(
                f"Distance-switch fixed station needs a counter at {(x, y)}"
            )
        rows[y][x] = symbol

    for (x, y), symbol in _distance_switch_role_resources(spec, roles_swapped):
        if rows[y][x] != "W":
            raise ValueError(
                f"Distance-switch role station needs a counter at {(x, y)}"
            )
        rows[y][x] = symbol

    for x, y in spec["agent_positions"]:
        if rows[y][x] != " ":
            raise ValueError(f"Distance-switch agent collision at {(x, y)}")
        rows[y][x] = "A"
    return "\n" + "\n".join("".join(row) for row in rows) + "\n"


def _distance_switch_floor_distances(rows, start):
    floor = {
        (x, y)
        for y, row in enumerate(rows)
        for x, cell in enumerate(row)
        if cell in {" ", "A"}
    }
    frontier = [(start, 0)]
    distances = {start: 0}
    while frontier:
        (x, y), distance = frontier.pop(0)
        for neighbor in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
            if neighbor in floor and neighbor not in distances:
                distances[neighbor] = distance + 1
                frontier.append((neighbor, distance + 1))
    return distances


def _distance_switch_interaction_floors(position, distances):
    x, y = position
    return {
        candidate
        for candidate in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1))
        if candidate in distances
    }


def _distance_switch_route_distance(reachable, starts, goals):
    goal_floors = _distance_switch_interaction_floors(goals, reachable)
    start_floors = _distance_switch_interaction_floors(starts, reachable)
    if not start_floors or not goal_floors:
        raise ValueError(
            f"Distance-switch route endpoint is not interactable: {starts} -> {goals}"
        )
    frontier = [(position, 0) for position in start_floors]
    visited = {position for position, _ in frontier}
    while frontier:
        position, distance = frontier.pop(0)
        if position in goal_floors:
            return distance
        x, y = position
        for neighbor in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
            if neighbor in reachable and neighbor not in visited:
                visited.add(neighbor)
                frontier.append((neighbor, distance + 1))
    raise ValueError(f"No distance-switch route from {starts} to {goals}")


def _validate_distance_switch_spec(spec):
    """Enforce local resource access and a reversible task-loop advantage."""
    phase_a = _distance_switch_grid(spec, roles_swapped=False)
    phase_b = _distance_switch_grid(spec, roles_swapped=True)
    rows_a = [row for row in phase_a.splitlines() if row]
    rows_b = [row for row in phase_b.splitlines() if row]
    if len(rows_a) != len(rows_b) or any(
        len(a) != len(b) for a, b in zip(rows_a, rows_b)
    ):
        raise ValueError("Distance-switch phases must keep the same shape")
    if any(
        (cell_a in {" ", "A"}) != (cell_b in {" ", "A"})
        for row_a, row_b in zip(rows_a, rows_b)
        for cell_a, cell_b in zip(row_a, row_b)
    ):
        raise ValueError("Distance-switch phases must keep the same walkable floor")

    agents = spec["agent_positions"]
    reachable = tuple(
        _distance_switch_floor_distances(rows_a, agent) for agent in agents
    )
    if agents[1] in reachable[0]:
        raise ValueError("Distance-switch agents should occupy separate work regions")

    minimum_advantage = spec.get("minimum_advantage", 3)
    pots = spec["pot_positions"]
    plates = spec["plate_positions"]
    local_pots_by_agent = []
    local_plates_by_agent = []
    for agent_index, distances in enumerate(reachable):
        local_pots = [
            position
            for position in pots
            if _distance_switch_interaction_floors(position, distances)
        ]
        local_plates = [
            position
            for position in plates
            if _distance_switch_interaction_floors(position, distances)
        ]
        if not local_pots or not local_plates:
            raise ValueError(f"Agent {agent_index} needs local access to pot and plate")
        local_pots_by_agent.append(local_pots)
        local_plates_by_agent.append(local_plates)

    def route(agent_index, starts, goals):
        return _distance_switch_route_distance(reachable[agent_index], starts, goals)

    def input_cost(agent_index, onion):
        return min(
            route(agent_index, onion, pot) for pot in local_pots_by_agent[agent_index]
        )

    def serving_cost(agent_index, goal):
        return min(
            route(agent_index, pot, plate) + route(agent_index, plate, goal)
            for pot in local_pots_by_agent[agent_index]
            for plate in local_plates_by_agent[agent_index]
        )

    def local_role_station(rows, agent_index, symbol):
        positions = [
            (x, y)
            for y, row in enumerate(rows)
            for x, cell in enumerate(row)
            if cell == symbol
            and _distance_switch_interaction_floors(
                (x, y), reachable[agent_index]
            )
        ]
        if len(positions) != 1:
            raise ValueError(
                f"Agent {agent_index} needs exactly one local {symbol!r} station"
            )
        return positions[0]

    phase_a_onions = tuple(
        local_role_station(rows_a, agent_index, "0") for agent_index in range(2)
    )
    phase_a_goals = tuple(
        local_role_station(rows_a, agent_index, "X") for agent_index in range(2)
    )
    phase_b_onions = tuple(
        local_role_station(rows_b, agent_index, "0") for agent_index in range(2)
    )
    phase_b_goals = tuple(
        local_role_station(rows_b, agent_index, "X") for agent_index in range(2)
    )
    phase_a_input = (
        input_cost(0, phase_a_onions[0]),
        input_cost(1, phase_a_onions[1]),
    )
    phase_a_serve = (
        serving_cost(0, phase_a_goals[0]),
        serving_cost(1, phase_a_goals[1]),
    )
    phase_b_input = (
        input_cost(0, phase_b_onions[0]),
        input_cost(1, phase_b_onions[1]),
    )
    phase_b_serve = (
        serving_cost(0, phase_b_goals[0]),
        serving_cost(1, phase_b_goals[1]),
    )

    if phase_a_input[1] + minimum_advantage > phase_a_input[0]:
        raise ValueError("Phase A needs an agent 1 onion-input advantage")
    if phase_a_serve[0] + minimum_advantage > phase_a_serve[1]:
        raise ValueError("Phase A needs an agent 0 serving advantage")
    if phase_b_input[0] + minimum_advantage > phase_b_input[1]:
        raise ValueError("Phase B needs an agent 0 onion-input advantage")
    if phase_b_serve[1] + minimum_advantage > phase_b_serve[0]:
        raise ValueError("Phase B needs an agent 1 serving advantage")


def _vertical_distance_switch_spec(width, height, extra_counters=()):
    """Build a vertical-pot-bar asymmetric-advantages variant."""
    center_x = width // 2
    bottom_y = height - 1
    return {
        "width": width,
        "height": height,
        "left_role_slots": ((0, 1), (center_x - 1, 1)),
        "right_role_slots": ((center_x + 1, 1), (width - 1, 1)),
        "pot_positions": ((center_x, 2), (center_x, height - 2)),
        "plate_positions": ((center_x - 1, bottom_y), (center_x + 1, bottom_y)),
        "agent_positions": ((center_x - 2, height - 2), (center_x + 1, height - 2)),
        "divider": tuple((center_x, y) for y in range(1, height - 1)),
        "counters": (
            (center_x - 2, 1),
            (center_x - 1, 1),
            (center_x + 1, 1),
            (center_x + 2, 1),
            *extra_counters,
        ),
        "minimum_advantage": 3,
    }


# Retain the canonical Overcooked-AI asymmetric_advantages map as Easy tag 0.
_DISTANCE_SWITCH_SPECS = (
    _vertical_distance_switch_spec(9, 5),
    {
        "width": 9,
        "height": 6,
        "pot_positions": ((4, 2), (4, 4)),
        "plate_positions": ((3, 5), (5, 5)),
        "agent_positions": ((2, 4), (6, 4)),
        "divider": tuple((4, y) for y in range(1, 5)),
        "counters": ((2, 2), (6, 2)),
        "phase_a_role_resources": (
            ((0, 2), "0"),
            ((2, 5), "X"),
            ((6, 2), "0"),
            ((8, 1), "X"),
        ),
        "phase_b_role_resources": (
            ((2, 2), "0"),
            ((0, 1), "X"),
            ((8, 2), "0"),
            ((6, 5), "X"),
        ),
        "minimum_advantage": 3,
    },
)


def _register_distance_switch_catalog():
    for variant_index, spec in enumerate(_DISTANCE_SWITCH_SPECS):
        _validate_distance_switch_spec(spec)
        phase_a = _distance_switch_grid(spec, roles_swapped=False)
        phase_b = _distance_switch_grid(spec, roles_swapped=True)
        globals()[f"distance_switch_{variant_index}"] = (
            _alternating_role_phases(phase_a, phase_b)
        )


_register_distance_switch_catalog()


# split_wide uses the selected 11x7 pillars geometry. Keep the historical
# split_wide_pillars name below for reproducibility.
split_wide = _build_split_workload(
    (
        3, 1, ((3, 3), (7, 3)),
        (("0", (0, 2)), ("P", (0, 3)), ("P", (0, 4)), ("N", (2, 2))),
        (("B", (10, 2)), ("B", (10, 4)), ("X", (10, 1)), ("X", (10, 5)),
         ("N", (8, 4))),
    ),
    width=11, height=7,
)


# A compact 7x6 Split variant. Each bay is one floor column narrower and the
# room one row shorter than the canonical 9x7 map, while preserving its workload
# and A -> B -> A doorway cycle.
split_narrow = _build_split_workload(
    (
        3, 1, ((2, 3), (4, 3)),
        (("0", (0, 2)), ("P", (0, 4)), ("P", (1, 5))),
        (("B", (6, 2)), ("B", (6, 4)), ("X", (6, 1)), ("X", (5, 5))),
    ),
    width=7, height=6,
)

split_narrow_upper = _build_split_workload(
    (
        2, 4, ((2, 2), (4, 2)),
        (("0", (0, 1)), ("P", (0, 3)), ("P", (1, 5))),
        (("B", (6, 1)), ("B", (6, 3)), ("X", (5, 0)), ("X", (5, 5))),
    ),
    width=7, height=6,
)

split_narrow_lower = _build_split_workload(
    (
        4, 2, ((2, 4), (4, 4)),
        (("0", (1, 0)), ("P", (0, 1)), ("P", (0, 3))),
        (("B", (5, 0)), ("B", (6, 1)), ("X", (6, 3)), ("X", (5, 5))),
    ),
    width=7, height=6,
)

split_narrow_diagonal = _build_split_workload(
    (
        3, 1, ((1, 2), (5, 4)),
        (("0", (2, 0)), ("P", (0, 1)), ("P", (0, 4))),
        (("B", (4, 0)), ("B", (6, 4)), ("X", (6, 1)), ("X", (5, 5))),
    ),
    width=7, height=6,
)

split_narrow_crossing = _build_split_workload(
    (
        3, 1, ((1, 2), (2, 4)),
        (("0", (0, 2)), ("P", (0, 4)), ("P", (1, 5))),
        (("B", (6, 2)), ("B", (6, 4)), ("X", (6, 1)), ("X", (5, 5))),
    ),
    width=7, height=6,
)


# Split candidates keep the same workload and timing. The selected pillars
# variant puts all stations at opposite outer walls. N obstacles cannot store
# objects, so obstacle variants change movement rather than storage capacity.
split_wide_open = _build_split_workload(
    (
        3, 1, ((3, 3), (7, 3)),
        (("0", (3, 0)), ("P", (4, 0)), ("P", (4, 6))),
        (("B", (6, 0)), ("B", (6, 6)), ("X", (8, 0)), ("X", (8, 6))),
    ),
    width=11, height=7,
)

split_wide_pillars = _build_split_workload(
    (
        3, 1, ((3, 3), (7, 3)),
        (("0", (0, 2)), ("P", (0, 3)), ("P", (0, 4)), ("N", (2, 2))),
        (("B", (10, 2)), ("B", (10, 4)), ("X", (10, 1)), ("X", (10, 5)),
         ("N", (8, 4))),
    ),
    width=11, height=7,
)

split_wide_baffles = _build_split_workload(
    (
        3, 1, ((4, 3), (8, 3)),
        (("0", (4, 0)), ("P", (5, 0)), ("P", (5, 7)),
         ("N", (2, 3)), ("N", (3, 3))),
        (("B", (7, 0)), ("B", (7, 7)), ("X", (10, 0)), ("X", (10, 7)),
         ("N", (9, 4)), ("N", (10, 4))),
    ),
    width=13, height=8,
)


def _build_wide_outage():
    # Put onion/pot stations near the center, even as the serving route grows.
    # (5, 1) accesses both the left onion and handoff (6, 1) without moving;
    # the right receiver at (7, 1) moves once to reach pot (8, 0).
    left_resources = (
        ("0", (5, 0)),
        ("P", (4, 0)),
        ("B", (4, 5)),
        ("X", (0, 1)),
    )
    right_resources = tuple(
        (symbol, (12 - x, y)) for symbol, (x, y) in left_resources
    )

    def phase(outage):
        return _role_grid(
            (
                *left_resources,
                # Extend the non-storage divider, preserving two handoffs.
                ("N", (6, 4)),
                *(
                    ("W" if outage and symbol == "0" else symbol, position)
                    for symbol, position in right_resources
                ),
            ),
            agent_positions=((3, 2), (9, 2)),
            blocker_row=3,
            recipe_row=0,
            width=13,
            height=6,
        )

    normal_grid, outage_grid = phase(False), phase(True)
    return _alternating_role_phases(normal_grid, outage_grid)


_legacy_outage_wide = _build_wide_outage()


def _build_shared_room_outage(source, missing_resource="0"):
    """Open the divider and suspend every dispenser of one resource in B.

    Existing boundary counters provide shared stockpiling space. Inventory,
    stored objects on unchanged counters, and pot contents survive the outage.
    """
    if missing_resource not in {"0", "B"}:
        raise ValueError("Shared-room outage must remove onions or plates")
    rows = [list(row) for row in source[0][0].strip("\n").splitlines()]
    center_x = len(rows[0]) // 2
    for row in rows[1:-1]:
        row[center_x] = " "
    normal = "\n" + "\n".join("".join(row) for row in rows) + "\n"
    removed_symbols = {"0", "O"} if missing_resource == "0" else {"B"}
    suspended = "".join("W" if cell in removed_symbols else cell for cell in normal)
    return _alternating_role_phases(normal, suspended)


# The canonical Outage layouts use a shared room and remove every plate
# dispenser during phase B. Wide uses an 11x6 room with staggered two-cell
# non-storage obstacles and an open central aisle. Keep the former ``_2`` names
# as aliases so existing checkpoints and experiment records remain loadable.
_SHARED_WIDE_OUTAGE_SOURCE = [["""
WWWP0R0PWWW
X         X
W ANN   A W
W     NN  W
W         W
WWWBWWWBWWW
""", _ROLE_PHASE_STEPS]]

outage = _build_shared_room_outage(outage_0, missing_resource="B")
outage_wide = _build_shared_room_outage(_SHARED_WIDE_OUTAGE_SOURCE)
outage_narrow_upper = _build_shared_room_outage([["""
W0PRP0W
B A A B
X     X
W N   W
WWBWBWW
""", _ROLE_PHASE_STEPS]])
outage_narrow_lower = _build_shared_room_outage([["""
WWBRBWW
X   N X
W     W
B A A B
W0PWP0W
""", _ROLE_PHASE_STEPS]])
outage_narrow_diagonal = _build_shared_room_outage(
    [["""
W0BRPWW
B A   X
W N N W
X   A B
WWPWB0W
""", _ROLE_PHASE_STEPS]],
    missing_resource="B",
)
outage_2 = outage
outage_wide_2 = outage_wide
outage_2_plate = _build_shared_room_outage(outage_0, missing_resource="B")
outage_wide_2_plate = _build_shared_room_outage(
    _SHARED_WIDE_OUTAGE_SOURCE, missing_resource="B"
)

def _inversion_distance_switch_detour_spec():
    """Give both roles remote stations with unequal routes to the pots.

    The upper station in each work bay is seven walking steps from a usable
    pot; the lower station is four. Onion and serving roles swap at the 75-step
    phase changes, so the useful destination changes before each switch.
    """
    return {
        "width": 13,
        "height": 6,
        "pot_positions": ((6, 1), (6, 4)),
        "plate_positions": ((5, 5), (7, 5)),
        "agent_positions": ((3, 4), (9, 4)),
        "divider": tuple((6, y) for y in range(1, 5)),
        "counters": ((2, 1), (3, 1), (3, 2), (3, 3), (4, 1),
                     (8, 1), (9, 1), (9, 2), (9, 3), (10, 1)),
        "phase_a_role_resources": (
            ((0, 1), "0"), ((1, 5), "X"),
            ((11, 5), "0"), ((12, 1), "X"),
        ),
        "phase_b_role_resources": (
            ((0, 1), "X"), ((1, 5), "0"),
            ((11, 5), "X"), ((12, 1), "0"),
        ),
        "minimum_advantage": 3,
    }


_DISTANCE_SWITCH_INVERSION_DETOUR_SPEC = _inversion_distance_switch_detour_spec()
_validate_distance_switch_spec(_DISTANCE_SWITCH_INVERSION_DETOUR_SPEC)
_distance_inversion_detour_a = _distance_switch_grid(
    _DISTANCE_SWITCH_INVERSION_DETOUR_SPEC
)
_distance_inversion_detour_b = _distance_switch_grid(
    _DISTANCE_SWITCH_INVERSION_DETOUR_SPEC, roles_swapped=True
)
distance_switch_inversion_detour = _alternating_role_phases(
    _distance_inversion_detour_a, _distance_inversion_detour_b
)


_DISTANCE_SWITCH_WIDE_SPEC = _vertical_distance_switch_spec(13, 6)
_validate_distance_switch_spec(_DISTANCE_SWITCH_WIDE_SPEC)
_distance_wide_a = _distance_switch_grid(_DISTANCE_SWITCH_WIDE_SPEC)
_distance_wide_b = _distance_switch_grid(
    _DISTANCE_SWITCH_WIDE_SPEC, roles_swapped=True
)
distance_switch_wide = _alternating_role_phases(
    _distance_wide_a, _distance_wide_b
)


# Three-map hard mode uses the existing tag-0 footprints. Entries describe
# map identities A/B/C; durations describe chronological slots, not identities.
def _hard_maps():
    split_a, split_b = split_0[0][0], split_0[1][0]
    # Reverse the closed kitchen's resource roles, keeping agent IDs/spawns.
    split_rows = split_b.strip("\n").splitlines()
    split_c = [list(row.replace("A", " ")[::-1]) for row in split_rows]
    for y, row in enumerate(split_rows):
        for x, cell in enumerate(row):
            if cell == "A":
                split_c[y][x] = "A"
    split_c = "\n".join("".join(row) for row in split_c)

    outage_a, outage_b = outage_0[0][0], outage_0[1][0]
    outage_c = "\n".join(
        "".join(
            "W" if cell in "0O" and x < len(row) // 2 else cell
            for x, cell in enumerate(row)
        )
        for row in outage_a.strip("\n").splitlines()
    )

    distance_a, distance_b = distance_switch_0[0][0], distance_switch_0[1][0]
    # B's left bay and A's right bay both have short onion-input loops and
    # long serving loops. Pots, plates, floor and starts stay in place.
    distance_c = "\n".join(
        row_b[: len(row_a) // 2] + row_a[len(row_a) // 2 :]
        for row_a, row_b in zip(
            distance_a.strip("\n").splitlines(),
            distance_b.strip("\n").splitlines(),
        )
    )
    return tuple(
        [[a, _HARD_PHASE_STEPS], [b, _HARD_PHASE_STEPS], [c, _FINAL_PHASE_STEPS]]
        for a, b, c in (
            (split_a, split_b, split_c),
            (outage_a, outage_b, outage_c),
            (distance_a, distance_b, distance_c),
        )
    )


split_hard, outage_hard, distance_switch_hard = _hard_maps()


# Preserve the displaced catalog candidates under explicit legacy names before
# assigning the six selected benchmark layouts their final numbered names.
split_centered_choke_legacy = split_1
outage_compact_legacy = outage_0
outage_adjacent_relay_legacy = outage_1
distance_relocation_legacy = distance_switch_1

# Final benchmark names. The descriptive names remain compatible aliases for
# checkpoints and experiment records produced during layout selection.
split = split_0
split_0 = split_narrow_diagonal
split_1 = split

# The Outage pair the benchmark runs -- Blackout, in the paper's name. Both ask
# what a pair does when the plates stop coming, from opposite ends: one floor
# makes a stockpile cheap to build, the other makes a plate expensive to fetch,
# so in each the countdown is worth acting on for a different reason. Each is
# a pair of whole grids: the second is the first with the plate pile gone, and
# the two alternate every role phase with the blackout held to the end, like
# the rest of the family.
#
# outage_0 puts the plate pile in a nook off the working floor: the pile sits
# behind a short wall with counters on three sides of the cell in front of it,
# so a plate can be taken and put down without a step, and a stockpile costs
# a few steps a plate rather than a round trip. The nook opens onto the floor
# at two cells, so a cook fetching cannot be shut in by the other.
_BLACKOUT_NOOK = """
WWWWWWWWW
WWWW    O
WB W    W
W A   A O
WWPWXWPWW
"""
_BLACKOUT_NOOK_SUSPENDED = """
WWWWWWWWW
WWWW    O
WW W    W
W A   A O
WWPWXWPWW
"""
# outage_1 splits the floor lengthways. Cooking is along the top, the single pot
# at one end and the onions at the other, so a soup is already a walk; the
# plates are down in the lower corridor, which the top reaches only round its
# two ends, and the pile stands in the middle and divides it.
_BLACKOUT_CORRIDOR = """
WWWWWXWWWWW
P A     A O
W WWWRWWW W
W         W
WWWWWBWWWWW
"""
_BLACKOUT_CORRIDOR_SUSPENDED = """
WWWWWXWWWWW
P A     A O
W WWWRWWW W
W         W
WWWWWWWWWWW
"""
outage_0 = _alternating_role_phases(_BLACKOUT_NOOK, _BLACKOUT_NOOK_SUSPENDED)
outage_1 = _alternating_role_phases(_BLACKOUT_CORRIDOR, _BLACKOUT_CORRIDOR_SUSPENDED)

distance_switch = distance_switch_0
distance_0_legacy = distance_switch_inversion_detour
distance_1 = distance_switch_wide


def _handoff_site_grid(supplier_right=False, deadline_gate=False):
    """Keep private work loops compact while making a late lane switch costly."""
    center, width, height = 5, 11, 7
    rows = [["N"] * width for _ in range(height)]
    for y in range(1, height - 1):
        for x in range(1, width - 1):
            if x != center:
                rows[y][x] = " "

    rows[0][center] = "R"
    rows[1][center] = "0"
    rows[5][center] = "0"
    rows[2][center] = "W"
    rows[4][center] = "W"
    rows[1][center - 1] = "N" if supplier_right else " "
    rows[1][center + 1] = "N"
    rows[5][center - 1] = "N"
    rows[5][center + 1] = " " if supplier_right else "N"

    for y, accessible in ((2, not supplier_right), (4, supplier_right)):
        for x in (center - 1, center + 1):
            rows[y][x] = " " if accessible else "N"

    for right_bay in (False, True):
        inner_x = center + 1 if right_bay else center - 1
        outer_x = width - 2 if right_bay else 1
        boundary_x = width - 1 if right_bay else 0
        gate_x = center + 2 if right_bay else center - 2
        baffle_x = center + 3 if right_bay else center - 3
        bay_xs = range(center + 1, width - 1) if right_bay else range(1, center)
        for x in bay_xs:
            rows[3][x] = "N"
        for y in (2, 3, 4):
            rows[y][baffle_x] = "N"
        rows[3][outer_x] = " "
        shortcut_open = not deadline_gate or right_bay != supplier_right
        rows[3][gate_x] = " " if shortcut_open else "N"
        rows[3][inner_x] = "P"
        rows[3][boundary_x] = "W"
        for y in (0, height - 1):
            rows[y][baffle_x] = "B"
            rows[y][gate_x] = "X"
        rows[2][gate_x] = "A"

    return "\n" + "\n".join("".join(row) for row in rows) + "\n"


def _dual_handoff_convention_grid(supplier_right=False, deadline_gate=False):
    """Provide two handoff lanes with an expensive wrong-lane detour."""
    rows = [list(row) for row in _handoff_site_grid(
        supplier_right=supplier_right, deadline_gate=True
    ).strip("\n").splitlines()]
    center = len(rows[0]) // 2
    for y in (1, 5):
        rows[y][center - 1] = "N" if supplier_right else " "
        rows[y][center + 1] = " " if supplier_right else "N"
    for y in (2, 4):
        rows[y][center - 1] = " "
        rows[y][center + 1] = " "
    for x in (center - 2, center + 2):
        rows[2][x] = " "
        if not deadline_gate:
            rows[3][x] = "N"
    rows[3][1] = "A"
    rows[3][-2] = "A"
    return "\n" + "\n".join("".join(row) for row in rows) + "\n"


def _dual_handoff_private_pots_grid(supplier_right=False):
    """Separate upper and lower pot loops in each private bay."""
    rows = [list(row) for row in _dual_handoff_convention_grid(
        supplier_right=supplier_right, deadline_gate=True
    ).strip("\n").splitlines()]
    for inner_x, outer_x in ((4, 0), (6, 10)):
        rows[3][inner_x] = "N"
        rows[1][outer_x] = "P"
        rows[5][outer_x] = "P"
    return "\n" + "\n".join("".join(row) for row in rows) + "\n"


def _dual_handoff_priority_grid(supplier_right=False):
    """Put onions in the upper lane and tomatoes in the lower lane."""
    rows = [list(row) for row in _dual_handoff_private_pots_grid(
        supplier_right=supplier_right
    ).strip("\n").splitlines()]
    rows[5][5] = "1"
    return "\n" + "\n".join("".join(row) for row in rows) + "\n"


# Alternate supplier side and recipe priority every 75 steps. Both handoff
# lanes stay viable, but a supplier must coordinate its ingredient/lane choice
# with the partner's private pot. Preserve the former 13x6 map separately.
_distance_0_priority_a = _dual_handoff_priority_grid()
_distance_0_priority_b = _dual_handoff_priority_grid(supplier_right=True)
distance_0 = [
    [grid, steps, _RECIPE_ONION_MAJOR if index % 2 == 0 else _RECIPE_TOMATO_MAJOR]
    for index, (grid, steps) in enumerate(
        _alternating_role_phases(_distance_0_priority_a, _distance_0_priority_b)
    )
]
distance_10 = distance_0  # Alias for the original map-search checkpoints.


# The single-edit variants of three benchmark kitchens, for the diagnostic that
# asks whether a change has to touch the structure the pair's work depends on
# before knowing it is coming is worth anything. Twelve kitchens: four wall
# placements on split_0, four station removals on outage_0, four positions of
# the far stations on distance_0. The grids live in ``perturbation_layouts``.
from jaxmarl.environments.overcooked_v3 import perturbation_layouts as _perturbation

for _name, (_phases, _recipes, _note) in _perturbation.build().items():
    globals()[_name] = _phases
del _name, _phases, _recipes, _note


# Inversion-2: the serving window is close to the kitchen but walled off from
# it, so in phase A a dish travels the long way round -- out of the kitchen's
# bottom exit, along the bottom corridor, up the far wall and back along the
# top to the cell above the window, 16-18 steps from a pot -- and in phase B
# the wall cell between kitchen and window opens into a shortcut of 4 steps,
# 12-14 fewer. The kitchen itself (three cells wide; two pots, two onion
# piles, one plate pile) never changes.
_distance_2_a = """
WW0BWWWWWW
W   W    W
P A W WW W
0   WXWW W
P  AWWWW W
W        W
WWWWWWWWWW
"""
_distance_2_b = """
WW0BWWWWWW
W   W    W
P A W WW W
0    XWW W
P  AWWWW W
W        W
WWWWWWWWWW
"""
distance_2 = _alternating_role_phases(_distance_2_a, _distance_2_b)


# Candidate kitchens of 10-22, appended after every existing name so none of
# those moves. Each is a compact two-bay or two-lane kitchen whose A <-> B
# change rewrites a few cells of its structure; they alternate A and B like
# the rest (the drawn schedules wrap A -> B -> A ...). A change empties any
# cell it rewrites, so what stands on such a cell is lost.
#
# Swivel-0: the two pots are built into the wall between the bays, and the
# cell in front of each is floor on one side and counter on the other. In A
# they face the left bay (onions), in B the right bay (plates, window), so the
# cook who loads, plates and passes dishes in A only passes onions in B, and
# the other way round. A pot keeps what is in it when it turns: a soup started
# in A is the other cook's to plate in B. Two counters in the wall carry the
# hand-overs; the counters in front of the pots become floor and lose what was
# put on them.
_swivel_0_a = """
WW0WWWBWW
W   PW  W
WA  W  AW
W   W   W
W   PW  X
WWWWWWWWW
"""
_swivel_0_b = """
WW0WWWBWW
W  WP   W
WA  W  AW
W   W   W
W  WP   X
WWWWWWWWW
"""
swivel_0 = _alternating_role_phases(_swivel_0_a, _swivel_0_b)

# Hatch-0: two one-wide lanes, the onions and pots along the top and the
# plates and window along the bottom, divided by a wall that holds nothing. In
# A the lanes meet round the far left end, so whatever crosses is walked round
# (plate up, dish down: 6-13 steps). In B that end is shut and a hatch opens in
# the wall under the right-hand pot, beside the window: the lanes are two
# rooms and a dish crosses in two steps, hand to hand. The cooks have to be in
# different lanes when it opens, and plates for A are best passed up through
# the hatch before it shuts (it loses what is on it).
_hatch_0_a = """
WW0WPWPWW
W  A    W
W NNNNNNW
W  A    W
WWBWWWWXW
"""
_hatch_0_b = """
WW0WPWPWW
W  A    W
WNNNNNWNW
W  A    W
WWBWWWWXW
"""
hatch_0 = _alternating_role_phases(_hatch_0_a, _hatch_0_b)

# Plug-0: a kitchen of two bays joined by a doorway, onions and a pot on the
# left, plates and the window on the right; the rest of the wall holds
# nothing. In B the doorway itself becomes a pot: the bays are cut apart and
# the soup is the only thing that crosses -- the left cook loads it, the right
# cook plates it. A pair caught on one side when it closes cannot deliver
# until it reopens; when it reopens the doorway pot is emptied, so its soup
# has to be out first.
_plug_0_a = """
WW0WWWBWW
W   N   W
PA     AX
W   N   W
WWWWWWWWW
"""
_plug_0_b = """
WW0WWWBWW
W   N   W
PA  P  AX
W   N   W
WWWWWWWWW
"""
plug_0 = _alternating_role_phases(_plug_0_a, _plug_0_b)

# Lockout-0: one room round a counter island, with two pots on the top wall.
# The right-hand pot stands in a nook one cell deep; in B the nook's mouth is
# walled up, so the pair shares the left pot and whatever is in the right one
# waits, untouched, until A reopens it.
_lockout_0_a = """
WWPWWWPWW
W A     W
0  WWW  B
W     A W
WWWWXWWWW
"""
_lockout_0_b = """
WWPWWWPWW
W A   W W
0  WWW  B
W     A W
WWWWXWWWW
"""
lockout_0 = _alternating_role_phases(_lockout_0_a, _lockout_0_b)

# Crossover-0: Swivel-0's wall, but its two pots face opposite bays and both
# turn at each change, so each cook always has one pot and every pot changes
# hands: the soup the left cook started is plated by the right one, and the
# one the right cook started (from onions passed over) needs a plate passed
# back to the left.
_crossover_0_a = """
WW0WWWBWW
W   PW  W
WA  W  AW
W   W   W
W  WP   X
WWWWWWWWW
"""
_crossover_0_b = """
WW0WWWBWW
W  WP   W
WA  W  AW
W   W   W
W   PW  X
WWWWWWWWW
"""
crossover_0 = _alternating_role_phases(_crossover_0_a, _crossover_0_b)


# Partition with a wall three cells thick (10-22, user: "3-3-3-1(문)"): split_0
# and split_1 with the dividing wall widened from one cell to three on every
# row except the doorway's, which stays one cell thick (both bays reach in to
# it). Every station stays on its side (the right-hand bay moves two columns
# out). Open (A), the doorway row is floor across; closed (B), its middle cell
# is a counter and the only place where the bays can hand anything over --
# a three-thick wall passes nothing.
_split_thick_0_a = """
WW0WRWBWW
P  NNN  X
WA WWW  W
W       W
P  WWW AB
WWWWWWWXW
"""
_split_thick_0_b = """
WW0WRWBWW
P  NNN  X
WA WWW  W
W   W   W
P  WWW AB
WWWWWWWXW
"""
split_thick_0 = _alternating_role_phases(_split_thick_0_a, _split_thick_0_b)

_split_thick_1_a = """
WWWWWRWXXBW
W   WWW   W
WA  WWW  AW
W   NNN   W
0   WWW   W
P         W
WPWWWWWBWWW
"""
_split_thick_1_b = """
WWWWWRWXXBW
W   WWW   W
WA  WWW  AW
W   NNN   W
0   WWW   W
P    W    W
WPWWWWWBWWW
"""
split_thick_1 = _alternating_role_phases(_split_thick_1_a, _split_thick_1_b)


# Family pools of 10-22 (user: "한 맵에서 여러 변환이 가능하고, 어떤 변환이
# 가능한지는 모르는거다"). The pools themselves -- every map of a family with
# its phase A and several changed kitchens, one drawn at each change -- are
# built in ``layout_pools``; the kitchens they need that were not registered
# before are added here, after every existing name so none of those moves.
# Each is registered as an ordinary A <-> B layout too (B = its first
# change), so it can be rendered or run alone.
#
# split_2 is the name the family experiment gives split_thick_0 (10-22, user):
# the same phase data under a second name. (A split_2 existed before the 08-25
# re-indexing, 664b5d0, and was removed; runs of that time named split_2
# trained on a different kitchen.)
split_2 = split_thick_0

# outage_3, the third Blackout kitchen to train on (10-22, user: "blackout은
# 맵 하나 추가"): a ring round a counter island. The plate pile is at the left
# end of the ring and the serving window at the right end, a pot and an onion
# pile on each long side, so a dish always crosses the kitchen; in B the
# plate pile goes dark, like outage_0 and outage_1.
_outage_3_a = """
WWWW0WPWWWW
W A       W
B WWWRWWW X
W       A W
WWWWPW0WWWW
"""
_outage_3_b = """
WWWW0WPWWWW
W A       W
W WWWRWWW X
W       A W
WWWWPW0WWWW
"""
outage_3 = _alternating_role_phases(_outage_3_a, _outage_3_b)

# Kitchens kept out of the family pools' training, for the unseen-map test.
#
# split_unseen: Partition across, not along -- an upper bay with the onions
# and pots over a lower one with the plates and windows, joined by a doorway
# in the dividing wall; in B the doorway closes into a counter.
_split_unseen_a = """
WW0WRWPWW
P  A    W
W       W
WWNWW WWW
W       W
B   A   X
WWWWBWXWW
"""
_split_unseen_b = """
WW0WRWPWW
P  A    W
W       W
WWNWWWWWW
W       W
B   A   X
WWWWBWXWW
"""
split_unseen = _alternating_role_phases(_split_unseen_a, _split_unseen_b)

# outage_unseen: one room round a pillar that holds nothing, the plate pile
# and the window both at its left end, the onions at its right and a pot in
# the middle of each long wall; in B the plate pile goes dark.
_outage_unseen_a = """
WWWWWPWWWWW
B A       0
W   NNN   W
X       A 0
WWWWWPWWWWW
"""
_outage_unseen_b = """
WWWWWPWWWWW
W A       0
W   NNN   W
X       A 0
WWWWWPWWWWW
"""
outage_unseen = _alternating_role_phases(_outage_unseen_a, _outage_unseen_b)

# distance_unseen: distance_1's comparative advantage turned on its side -- an
# upper and a lower room sharing the two pots in the wall between them. In A
# the upper cook has the onions beside the pots and the window far off, the
# lower cook the window beside them and the onions far off; in B the onions
# and windows trade places, so the cheap loops trade cooks.
_distance_unseen_a = """
WWWWW0WWWWW
X    A    B
W         W
WWWWPWPWWWW
W         W
0    A    B
WWWWWXWWWWW
"""
_distance_unseen_b = """
WWWWWXWWWWW
0    A    B
W         W
WWWWPWPWWWW
W         W
X    A    B
WWWWW0WWWWW
"""
distance_unseen = _alternating_role_phases(_distance_unseen_a, _distance_unseen_b)
