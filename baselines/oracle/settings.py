"""The settings the oracle is scored on, and how their environments are built.

The keyword arguments are the ones the IPPO self-play runs train and are
evaluated with: ``conf/ippo_overcooked_v3.yaml`` (random_agent_positions
false, countdown and change mask on, warning 20 steps), the scenario file
(layout, random_agent_positions false; its max_steps 450 is overridden), and
the sweep overrides of ``experiment/bernoulli_1014/hm50each_p*_alert_window_*``
(layout_mode bernoulli_schedule, max_steps 600, transition_observer both,
alert scope window, still stretch H, change probability p, still after every
change).
"""

from __future__ import annotations

MAPS = ["split_0", "split_1", "outage_0", "outage_1", "distance_0", "distance_1", "distance_2"]

#: Partition with a three-thick wall (10-22): in the closed phase the doorway counter is the only
#: hand-over point, and in the open phase no counter is shared by the bays. Kept out of MAPS so the
#: defaults (and the 35-cell tables) stay as they were.
THICK_MAPS = ["split_thick_0", "split_thick_1"]

#: name -> (change probability p, still stretch H)
SETTINGS = {
    "p01": (0.01, 0),
    "p02": (0.02, 50),
    "p04": (0.04, 75),
    "p10": (0.10, 90),
    "p100": (1.00, 99),
}

MAX_STEPS = 600

#: IPPO RNN self-play means (6 seeds x 20 episodes), the numbers to beat.
SP_TARGETS = {
    "p01": dict(split_0=311.0, split_1=420.7, outage_0=291.2, outage_1=152.7, distance_0=212.7, distance_1=626.5),
    "p02": dict(split_0=296.2, split_1=406.2, outage_0=372.7, outage_1=189.7, distance_0=207.3, distance_1=613.0,
                distance_2=289.8),
    "p04": dict(split_0=334.2, split_1=408.0, outage_0=401.3, outage_1=207.3, distance_0=206.2, distance_1=627.5),
    "p10": dict(split_0=333.3, split_1=421.5, outage_0=430.7, outage_1=201.5, distance_0=208.3, distance_1=597.7),
    "p100": dict(split_0=343.3, split_1=460.0, outage_0=480.0, outage_1=216.7, distance_0=210.0, distance_1=633.3),
}


def env_kwargs(layout: str, setting: str) -> dict:
    p, H = SETTINGS[setting]
    return dict(
        layout=layout,
        max_steps=MAX_STEPS,
        layout_mode="bernoulli_schedule",
        random_agent_positions=False,
        include_transition_countdown=True,
        include_layout_change_mask=True,
        transition_observer="both",
        transition_warning_steps=20,
        transition_alert_scope="window",
        schedule_honeymoon_steps=H,
        schedule_change_prob=p,
        schedule_still_after_change=True,
    )


def make_env(layout: str, setting: str):
    import jaxmarl

    return jaxmarl.make("overcooked_v3", **env_kwargs(layout, setting))


def reset_keys(n: int, base: int = 1000):
    """The fixed reset keys every version is scored on: PRNGKey(base + i)."""
    import jax

    return [jax.random.PRNGKey(base + i) for i in range(n)]
