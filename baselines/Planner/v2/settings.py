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

#: Palette sets (10-27, ``experiment/palette_1027``): six kitchen sets of one layout pool, scored per
#: set (pool_maps). Setting -> pool: the four trained changes per set, all six, or the two held out.
#: Kept out of MAPS / SETTINGS so the defaults (and the 35-cell tables) stay as they were.
PALETTE_MAPS = ["palette_partition_1", "palette_partition_2", "palette_blackout_1", "palette_blackout_2",
                "palette_inversion_1", "palette_inversion_2"]
#: 11-02 (user): the env names the palette sets as each family's maps 2 and 3 (palette_layout_data
#: PALETTE_SET_NAMES); the oracle keeps its names (results.jsonl rows, configs) and passes the env's.
PALETTE_POOL_MAPS = {
    "palette_partition_1": "split_2_family",
    "palette_partition_2": "split_3_family",
    "palette_blackout_1": "outage_2_family",
    "palette_blackout_2": "outage_3_family",
    "palette_inversion_1": "distance_2_family",
    "palette_inversion_2": "distance_3_family",
}
PALETTE_SETTINGS = {"pal_seen": "palette_pool", "pal_all": "palette_pool_all", "pal_unseen": "palette_pool_unseen"}
PALETTE_PERIOD = 75
#: "A first only" (10-29, env option pool_original_first_only): the same pools, kitchen A in the first
#: stretch only, then changes only (never back to A, never the change in play twice running).
PALETTE_AFIRST_SETTINGS = {"paf_seen": "palette_pool", "paf_all": "palette_pool_all",
                           "paf_unseen": "palette_pool_unseen"}

#: Family pools (10-22, ``experiment/family_pools_1022``; layout_pools.py): per family one pool of
#: three training maps, each with changes T1/T2 (T3 held out), kitchen A -> a change drawn afresh ->
#: A -> ..., a change every 75 steps, alert and change mask for the 20 steps before each. Scored per
#: map as the eval sweeps are: fam_seen = <family>_pool with pool_maps=<map> (T1/T2),
#: fam_unseen_transform = <family>_pool_unseen_transform with pool_maps=<map> (T3 only),
#: fam_unseen_map = the held-out map's own pool (T1/T2; no pool_maps, as in the sweep).
FAMILY_SEEN_MAPS = {
    "partition": ["split_0", "split_1", "split_2"],
    "blackout": ["outage_0", "outage_1", "outage_3"],
    "inversion": ["distance_0", "distance_1", "distance_2"],
}
FAMILY_UNSEEN_MAPS = {
    "split_unseen": "partition_pool_unseen_map",
    "split_thick_1": "partition_pool_near_unseen_map",
    "outage_unseen": "blackout_pool_unseen_map",
    "distance_unseen": "inversion_pool_unseen_map",
}
FAMILY_SETTINGS = ["fam_seen", "fam_unseen_transform", "fam_unseen_map"]
FAMILY_PERIOD = 75


def family_of(layout: str) -> str:
    for family, maps in FAMILY_SEEN_MAPS.items():
        if layout in maps:
            return family
    return FAMILY_UNSEEN_MAPS[layout].split("_")[0]


def family_maps(setting: str) -> list:
    """The maps a family setting is scored on (one row each)."""
    if setting == "fam_unseen_map":
        return list(FAMILY_UNSEEN_MAPS)
    return [m for maps in FAMILY_SEEN_MAPS.values() for m in maps]


#: Family sets (11-02/03, ``experiment/family_sets_1102`` and ``family_noreturn_1102``): the palette
#: sets as the RNN/FCP runs are scored on them -- 450 steps (six 75-step stretches), "seen" =
#: palette_pool (the four trained changes), "all" = palette_pool_all (all six; the user's unseen test),
#: ABABAB or noreturn (pool_original_first_only). The kwargs are the ones the eval script hands
#: jaxmarl.make (eval_wandb_crossplay_overcooked_v3.prepare_crossplay_runtime + _observation_config of
#: the training config); noreturn adds pool_original_first_only=True, the schedule the runs train on.
#: setting -> (layout, noreturn)
FAMILY_SETS_SETTINGS = {
    "fs_seen": ("palette_pool", False),
    "fs_all": ("palette_pool_all", False),
    "fsnr_seen": ("palette_pool", True),
    "fsnr_all": ("palette_pool_all", True),
}
FAMILY_SETS_MAX_STEPS = 450


def family_sets_kwargs(layout: str, setting: str) -> dict:
    pool, noreturn = FAMILY_SETS_SETTINGS[setting]
    kwargs = dict(
        layout=pool,
        max_steps=FAMILY_SETS_MAX_STEPS,
        random_agent_positions=False,
        include_transition_countdown=True,
        include_layout_change_mask=True,
        transition_observer="both",
        transition_warning_steps=20,
        transition_alert_scope="every",
        layout_mode="periodic_schedule",
        schedule_honeymoon_steps=50,
        schedule_min_gap=30,
        schedule_tail_steps=30,
        schedule_change_prob=0.01,
        schedule_period=PALETTE_PERIOD,
        schedule_still_after_change=False,
        pool_maps=_palette_pool_map(layout),
    )
    if noreturn:
        kwargs["pool_original_first_only"] = True
    return kwargs


#: IPPO RNN self-play means (6 seeds x 20 episodes), the numbers to beat.
SP_TARGETS = {
    "p01": dict(split_0=311.0, split_1=420.7, outage_0=291.2, outage_1=152.7, distance_0=212.7, distance_1=626.5),
    "p02": dict(split_0=296.2, split_1=406.2, outage_0=372.7, outage_1=189.7, distance_0=207.3, distance_1=613.0,
                distance_2=289.8),
    "p04": dict(split_0=334.2, split_1=408.0, outage_0=401.3, outage_1=207.3, distance_0=206.2, distance_1=627.5),
    "p10": dict(split_0=333.3, split_1=421.5, outage_0=430.7, outage_1=201.5, distance_0=208.3, distance_1=597.7),
    "p100": dict(split_0=343.3, split_1=460.0, outage_0=480.0, outage_1=216.7, distance_0=210.0, distance_1=633.3),
}


def _palette_pool_map(layout: str) -> str:
    """The env's name of a palette set: the new one when the env has it, else the old (as before)."""
    from jaxmarl.environments.overcooked_v3.palette_layout_data import PALETTE_SET_NAMES

    new = PALETTE_POOL_MAPS.get(layout)
    return new if new in PALETTE_SET_NAMES.values() else layout


#: Evaluation plans (11-03 17:00, user): fixed kitchen orders, 24 episodes each, the same in every
#: evaluation (layout_pools.palette_plan; env kwarg pool_episode_plan, reset(key, episode=k)). The env
#: the eval sweeps build: palette_pool_all with pool_maps=<set>, A first only, periodic 75, 450 steps.
#: The alert-length conditions change only the RL agents' observation; the planners keep the 20-step
#: change mask (the oracle may know the change times and coming kitchens of a fixed schedule), so one
#: score per (set, plan). Episode k is reset with PRNGKey(base + k), base 1000, and stepped with
#: PRNGKey(t) (t = 0 .. 449), the same convention as before.
FAMILY_PLAN_SETTINGS = {"plan_train": "train", "plan_train_test": "train_test", "plan_test": "test"}
FAMILY_PLAN_EPISODES = 24


def episode_of(setting: str, i: int):
    """The ``episode`` argument of env.reset for episode i of a setting (None: no plan)."""
    return i if setting in FAMILY_PLAN_SETTINGS else None


def env_kwargs(layout: str, setting: str) -> dict:
    if setting in FAMILY_PLAN_SETTINGS:
        kwargs = family_sets_kwargs(layout, "fsnr_all")
        kwargs["pool_episode_plan"] = FAMILY_PLAN_SETTINGS[setting]
        return kwargs
    if setting in FAMILY_SETS_SETTINGS:
        return family_sets_kwargs(layout, setting)
    if setting in PALETTE_SETTINGS or setting in PALETTE_AFIRST_SETTINGS:
        # conf/scenario/palette_pool.yaml + experiment/palette_1027/eval_*.yaml (pool_maps = the set)
        extra = {"pool_original_first_only": True} if setting in PALETTE_AFIRST_SETTINGS else {}
        return dict(
            **extra,
            layout={**PALETTE_SETTINGS, **PALETTE_AFIRST_SETTINGS}[setting],
            pool_maps=_palette_pool_map(layout),
            max_steps=MAX_STEPS,
            layout_mode="periodic_schedule",
            schedule_period=PALETTE_PERIOD,
            random_agent_positions=False,
            include_transition_countdown=True,
            include_layout_change_mask=True,
            transition_observer="both",
            transition_warning_steps=20,
            transition_alert_scope="every",
        )
    if setting in FAMILY_SETTINGS:
        # conf/scenario/<family>_pool.yaml + experiment/family_pools_1022/<family>_train.yaml (command
        # overrides) + <family>_eval_<split>.yaml (layout, env-override pool_maps)
        if setting == "fam_unseen_map":
            extra = dict(layout=FAMILY_UNSEEN_MAPS[layout])
        else:
            suffix = "_unseen_transform" if setting == "fam_unseen_transform" else ""
            extra = dict(layout=f"{family_of(layout)}_pool{suffix}", pool_maps=layout)
        return dict(
            **extra,
            max_steps=MAX_STEPS,
            layout_mode="periodic_schedule",
            schedule_period=FAMILY_PERIOD,
            random_agent_positions=False,
            include_transition_countdown=True,
            include_layout_change_mask=True,
            transition_observer="both",
            transition_warning_steps=20,
            transition_alert_scope="every",
        )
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
