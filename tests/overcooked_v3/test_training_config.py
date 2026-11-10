from copy import deepcopy
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from baselines.FCP.fcp_overcooked_v3 import _wandb_metadata as _fcp_wandb_metadata
from baselines.IPPO.ippo_overcooked_v3 import (
    _prefixed_wandb_metrics,
    _resolve_wandb_mode,
    _wandb_metadata,
)
from jaxmarl import make
from jaxmarl._env import load_project_env
from jaxmarl._experiment import experiment_folder
from jaxmarl.environments.overcooked_v3.dynamic_layouts import (
    SELECTED_BENCHMARK_LAYOUT_NAMES,
    dynamic_layouts,
)

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "conf"
SELECTED_EXPERIMENTS = {
    "split": "kitchen_split",
    "outage": "resource_outage",
    "distance": "distance",
}
SCENARIOS = {
    name: SELECTED_EXPERIMENTS[name.rsplit("_", 1)[0]]
    for name in SELECTED_BENCHMARK_LAYOUT_NAMES
}
SCENARIOS.update(
    {
        "recipe_switch_0": "recipe_switch",
        "distance_switch_0": "distance_switch",
        "distance_switch_1": "distance_switch",
    }
)


def test_default_training_config_uses_first_role_scenario():
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        config = compose(config_name="ippo_overcooked_v3")

    assert config.ENV_KWARGS.layout == "split_0"
    assert config.get("LAYOUT_VARIANT") is None
    assert config.EXPERIMENT == "kitchen_split"
    assert config.SAVES_DIR == "saves"
    assert config.ENTITY == "cilab-overcooked"
    assert config.PROJECT == "overcooked-v3-ippo_train"
    assert config.ENV_KWARGS.max_steps == 450
    assert config.ENV_KWARGS.include_transition_countdown is True
    assert config.ENV_KWARGS.include_layout_change_mask is True
    assert config.ENV_KWARGS.transition_warning_steps == 20
    assert config.get("WANDB_DIR") is None
    assert config.RECORD_FINAL_EPISODE is True
    assert config.RECORD_MAX_STEPS == 450
    assert config.RECORD_VIDEO_FPS == 10
    assert config.RECORD_VIDEO_QUALITY == 5
    assert config.upload_final_checkpoint is True


def test_recording_hydra_group_can_disable_final_video():
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        config = compose(
            config_name="ippo_overcooked_v3",
            overrides=["recording=disabled"],
        )

    assert config.RECORD_FINAL_EPISODE is False


def test_checkpoint_upload_boolean_can_disable_artifacts():
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        config = compose(
            config_name="ippo_overcooked_v3",
            overrides=["upload_final_checkpoint=false"],
        )

    assert config.upload_final_checkpoint is False


def test_hydra_scenario_group_composes_all_conditions():
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        for scenario, experiment in SCENARIOS.items():
            config = compose(
                config_name="ippo_overcooked_v3",
                overrides=[f"scenario={scenario}"],
            )
            assert config.ENV_NAME == "overcooked_v3"
            assert config.ENV_KWARGS.layout == scenario
            assert config.EXPERIMENT == experiment
            assert config.CONDITION == scenario
            assert config.wandb_mode == "online"
    revisions = set()
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        for scenario in SELECTED_BENCHMARK_LAYOUT_NAMES:
            config = compose(
                config_name="ippo_overcooked_v3",
                overrides=[f"scenario={scenario}"],
            )
            revisions.add(config.LAYOUT_REVISION)
    # Each selected kitchen carries its own revision label.
    assert len(revisions) == len(SELECTED_BENCHMARK_LAYOUT_NAMES)
    assert all(revisions)


def test_role_scenarios_use_fixed_positions_and_full_episode():
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        for scenario, experiment in SCENARIOS.items():
            config = compose(
                config_name="ippo_overcooked_v3",
                overrides=[f"scenario={scenario}"],
            )
            assert config.ENV_KWARGS.layout == scenario
            assert config.ENV_KWARGS.max_steps == 450
            assert config.ENV_KWARGS.random_agent_positions is False
            assert config.RECORD_MAX_STEPS == 450
            assert config.EXPERIMENT == experiment
            assert config.CONDITION == scenario
            assert config.WANDB_GROUP == experiment


def test_dotenv_configures_wandb_but_not_hydra_saves_dir(tmp_path, monkeypatch):
    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text(
        "WANDB_API_KEY=test-key-from-dotenv\n"
        "WANDB_ENTITY=test-entity-from-dotenv\n"
        "WANDB_PROJECT=test-project-from-dotenv\n"
        "WANDB_MODE=online\n"
        "SAVES_DIR=/tmp/test-saves-from-dotenv\n",
        encoding="utf-8",
    )
    # Set before deleting so monkeypatch also removes what the .env adds.
    for name in ("WANDB_API_KEY", "WANDB_ENTITY", "WANDB_PROJECT"):
        monkeypatch.setenv(name, "unset")
        monkeypatch.delenv(name)
    monkeypatch.setenv("SAVES_DIR", "/tmp/test-saves-from-shell")
    monkeypatch.setenv("WANDB_MODE", "offline")

    assert load_project_env(dotenv_path)

    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        config = compose(config_name="ippo_overcooked_v3")

    assert config.ENTITY == "test-entity-from-dotenv"
    assert config.PROJECT == "test-project-from-dotenv"
    assert config.wandb_mode == "offline"
    assert config.SAVES_DIR == "saves"
    assert config.get("WANDB_API_KEY") is None

    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        overridden = compose(
            config_name="ippo_overcooked_v3",
            overrides=["wandb_mode=disabled"],
        )

    assert overridden.wandb_mode == "disabled"


def test_wandb_mode_defaults_offline_without_api_key():
    assert _resolve_wandb_mode({"wandb_mode": "online"}, {}) == "offline"


def test_wandb_mode_stays_online_with_api_key():
    environ = {"WANDB_API_KEY": "test-key"}
    assert _resolve_wandb_mode({"wandb_mode": "online"}, environ) == "online"


def test_explicit_offline_and_disabled_modes_are_preserved():
    assert _resolve_wandb_mode({"wandb_mode": "offline"}, {}) == "offline"
    assert _resolve_wandb_mode({"wandb_mode": "disabled"}, {}) == "disabled"


def test_wandb_sweep_covers_scenarios_and_seeds():
    sweep = OmegaConf.to_container(
        OmegaConf.load(ROOT / "experiment" / "ippo-cnn" / "train.yaml"),
        resolve=False,
    )

    assert sweep["method"] == "grid"
    assert sweep["metric"] == {
        "goal": "maximize",
        "name": "train/episode_return",
    }
    assert sweep["parameters"]["scenario"]["values"] == list(
        SELECTED_BENCHMARK_LAYOUT_NAMES
    )
    assert "LAYOUT_VARIANT" not in sweep["parameters"]
    assert sweep["parameters"]["SEED"]["values"] == [0, 1, 2, 3, 4, 5]
    assert sweep["parameters"]["ENTITY"]["value"] == "cilab-overcooked"
    assert sweep["parameters"]["PROJECT"]["value"] == "overcooked-v3-ippo_train"
    assert sweep["parameters"]["recording"]["value"] == "enabled"
    assert "${args_no_hyphens}" in sweep["command"]


def test_ippo_eval_sweep_uses_dedicated_project_and_training_source():
    sweep = OmegaConf.to_container(
        OmegaConf.load(ROOT / "experiment" / "ippo-cnn" / "eval.yaml"),
        resolve=False,
    )

    assert sweep["parameters"]["layout"]["values"] == list(
        SELECTED_BENCHMARK_LAYOUT_NAMES
    )
    assert sweep["parameters"]["max-steps"]["value"] == 450
    assert sweep["parameters"]["entity"]["value"] == "cilab-overcooked"
    assert (
        sweep["parameters"]["output-project"]["value"]
        == "cilab-overcooked/overcooked-v3-ippo_eval"
    )
    assert "cilab-overcooked/overcooked-v3-ippo_train" in sweep["command"]


def test_wandb_metrics_are_split_into_train_and_debug_namespaces():
    metrics = _prefixed_wandb_metrics(
        {
            "returned_episode_returns": 10.0,
            "actor_loss": 0.5,
            "env_step": 100,
            "layout_index": 1,
            "layout_change_events": 2,
            "transition_countdown": 0.25,
        }
    )

    assert metrics == {
        "train/episode_return": 10.0,
        "train/actor_loss": 0.5,
        "train/env_step": 100,
        "debug/layout_index": 1,
        "debug/layout_change_events": 2,
        "debug/transition_countdown": 0.25,
    }


def test_experiment_folder_uses_only_key_experiment_parameters(tmp_path):
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        hydra_config = compose(
            config_name="ippo_overcooked_v3",
            overrides=["scenario=split_0", f"SAVES_DIR={tmp_path}"],
        )
    config = OmegaConf.to_container(hydra_config, resolve=True)

    assert experiment_folder(config) == "split_0_cnn_seed0"

    fixed_parameter_change = deepcopy(config)
    fixed_parameter_change["LR"] = config["LR"] * 2
    fixed_parameter_change["NUM_ENVS"] = config["NUM_ENVS"] * 2
    fixed_parameter_change["TOTAL_TIMESTEPS"] = config["TOTAL_TIMESTEPS"] * 2
    assert experiment_folder(fixed_parameter_change) == "split_0_cnn_seed0"

    seed_change = deepcopy(config)
    seed_change["SEED"] = 1
    assert experiment_folder(seed_change) == "split_0_cnn_seed1"

    architecture_change = deepcopy(config)
    architecture_change["ARCHITECTURE"] = "rnn"
    assert experiment_folder(architecture_change) == "split_0_rnn_seed0"

    layout_change = deepcopy(config)
    layout_change["ENV_KWARGS"]["layout"] = "outage_0"
    assert experiment_folder(layout_change) == "outage_0_cnn_seed0"


def test_custom_experiment_name_is_safe_and_precedes_seed():
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        hydra_config = compose(
            config_name="ippo_overcooked_v3",
            overrides=["scenario=outage_0"],
        )
    config = OmegaConf.to_container(hydra_config, resolve=True)
    config["EXPERIMENT_FOLDER"] = "learning rate/sweep 01"

    folder = experiment_folder(config)
    changed = deepcopy(config)
    changed["SEED"] = 1

    assert folder == "outage_0_cnn_learning-rate-sweep-01_seed0"
    assert "/" not in folder
    assert folder != experiment_folder(changed)

    config["EXPERIMENT_FOLDER"] = "양파 실험/01"
    assert experiment_folder(config) == "outage_0_cnn_양파-실험-01_seed0"


def test_tracking_parameters_do_not_change_experiment_folder():
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        hydra_config = compose(config_name="ippo_overcooked_v3")
    config = OmegaConf.to_container(hydra_config, resolve=True)
    changed = deepcopy(config)
    changed["PROJECT"] = "another-wandb-project"
    changed["wandb_mode"] = "offline"
    changed["SAVES_DIR"] = "/another/model/root"

    assert experiment_folder(config) == experiment_folder(changed)


# The diagnostic's default names a cell that is no longer registered; its
# sweeps always set ENV_KWARGS.layout (see the test report of 11-06).
STALE_DEFAULT_SCENARIOS = {"shift_diagnostic"}
SCENARIO_FILES = sorted(path.stem for path in (CONFIG_DIR / "scenario").glob("*.yaml"))


def test_selected_six_have_scenario_configs():
    assert set(SELECTED_BENCHMARK_LAYOUT_NAMES) <= set(SCENARIO_FILES)


@pytest.mark.parametrize(
    "scenario",
    [
        pytest.param(
            name,
            marks=pytest.mark.xfail(
                reason="conf/scenario/shift_diagnostic.yaml defaults to the unregistered rs_split_0_aa",
                strict=True,
            ),
        )
        if name in STALE_DEFAULT_SCENARIOS
        else name
        for name in SCENARIO_FILES
    ],
)
def test_every_scenario_config_names_a_registered_layout(scenario):
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        config = compose(
            config_name="ippo_overcooked_v3",
            overrides=[f"scenario={scenario}"],
        )
    assert config.ENV_KWARGS.layout in dynamic_layouts
    assert config.RECORD_MAX_STEPS == config.ENV_KWARGS.max_steps


def _palette_config(config_name="ippo_overcooked_v3", *overrides):
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        hydra_config = compose(
            config_name=config_name,
            overrides=["scenario=palette_pool", *overrides],
        )
    return OmegaConf.to_container(hydra_config, resolve=True)


def test_palette_scenario_changes_every_75_steps_and_narrows_to_one_set():
    config = _palette_config()
    env_kwargs = config["ENV_KWARGS"]
    assert env_kwargs["layout"] == "palette_pool"
    assert env_kwargs["layout_mode"] == "periodic_schedule"
    assert env_kwargs["schedule_period"] == 75
    assert env_kwargs["transition_alert_scope"] == "every"
    assert env_kwargs["transition_warning_steps"] == 20
    assert env_kwargs["pool_maps"] is None

    config = _palette_config(
        "ippo_overcooked_v3",
        "ENV_KWARGS.pool_maps=outage_2_family",
        "+ENV_KWARGS.pool_original_first_only=true",
    )
    env = make("overcooked_v3", **config["ENV_KWARGS"])
    assert env.pool_allowed_maps.tolist() == [env.pool_map_names.index("outage_2_family")]
    assert env.pool_original_first_only
    # 29 V2 layers, countdown, change mask, and the preview of the (fixed)
    # three-onion recipe every palette kitchen names.
    assert env.observation_space("agent_0").shape == (7, 7, 32)


def test_pool_runs_are_named_and_saved_by_their_map_set():
    config = _palette_config(
        "ippo_overcooked_v3",
        "ENV_KWARGS.pool_maps=outage_2_family",
        "ARCHITECTURE=rnn",
        "SEED=3",
    )
    name, group, _ = _wandb_metadata(config)
    assert name == "ippo_rnn_palette_pool_outage_2_family_seed3"
    assert group == "palette_pool"
    assert experiment_folder(config) == "palette_pool_rnn_outage_2_family_seed3"

    other_set = deepcopy(config)
    other_set["ENV_KWARGS"]["pool_maps"] = "split_3_family"
    assert _wandb_metadata(other_set)[0] != name
    assert experiment_folder(other_set) != experiment_folder(config)

    every_set = deepcopy(config)
    every_set["ENV_KWARGS"]["pool_maps"] = None
    assert _wandb_metadata(every_set)[0] == "ippo_rnn_palette_pool_seed3"

    population = deepcopy(config)
    population["SAVES_DIR"] = "saves/fcp_population"
    population_name, population_group, tags = _wandb_metadata(population)
    assert population_name == f"fcp-self-play-{name}"
    assert population_group == "fcp-self-play-palette_pool"
    assert "FCP-Self-Play" in tags


def test_fcp_best_response_runs_carry_the_fcp_prefix_and_map_set():
    config = _palette_config(
        "fcp_overcooked_v3", "ENV_KWARGS.pool_maps=outage_2_family", "SEED=4"
    )
    name, group, tags = _fcp_wandb_metadata(config)
    assert name == "fcp_rnn_palette_pool_outage_2_family_seed4"
    assert group == "fcp-palette_pool"
    assert "FCP" in tags
    config["RUN_NAME"] = "custom"
    assert _fcp_wandb_metadata(config)[0] == "fcp-custom"
