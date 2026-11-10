from pathlib import Path

import yaml
from hydra import compose, initialize_config_dir

from baselines.FCP.fcp_overcooked_v3 import (
    _evenly_spaced,
    discover_population_checkpoints,
)
from baselines.IPPO.ippo_overcooked_v3 import _checkpoint_update_steps
from jaxmarl.environments.overcooked_v3.dynamic_layouts import (
    SELECTED_BENCHMARK_LAYOUT_NAMES,
)

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "conf"


def _population_config(population_dir):
    return {
        "ARCHITECTURE": "rnn",
        "ENV_KWARGS": {"layout": "split_0"},
        "FCP": {
            "population_dir": str(population_dir),
            "snapshots_per_policy": 3,
            "minimum_population_size": 2,
            "max_population_size": None,
        },
    }


def test_evenly_spaced_snapshot_selection_keeps_final_item():
    assert _evenly_spaced(["early", "middle", "late", "final"], 3) == [
        "early",
        "middle",
        "final",
    ]


def test_fractional_checkpoint_schedule_uses_final_save_for_100_percent():
    config = {
        "NUM_UPDATES": 457,
        "CHECKPOINT_FRACTIONS": [0.1, 0.5, 1.0],
    }

    assert _checkpoint_update_steps(config) == (46, 229)


def test_population_discovery_selects_matching_sp_snapshots(tmp_path):
    names = [
        "ippo_rnn_overcooked_v3_split_0_seed0_vmap0_update000010.safetensors",
        "ippo_rnn_overcooked_v3_split_0_seed0_vmap0_update000020.safetensors",
        "ippo_rnn_overcooked_v3_split_0_seed0_vmap0_update000030.safetensors",
        "ippo_rnn_overcooked_v3_split_0_seed0_vmap0.safetensors",
        "ippo_rnn_overcooked_v3_split_0_seed1_vmap0.safetensors",
        "ippo_cnn_overcooked_v3_split_0_seed2_vmap0.safetensors",
        "ippo_rnn_overcooked_v3_outage_0_seed2_vmap0.safetensors",
        "fcp_rnn_overcooked_v3_split_0_seed2_vmap0.safetensors",
    ]
    for name in names:
        (tmp_path / name).write_bytes(b"checkpoint")

    selected = discover_population_checkpoints(_population_config(tmp_path))

    assert [path.name for path in selected] == [
        "ippo_rnn_overcooked_v3_split_0_seed0_vmap0_update000010.safetensors",
        "ippo_rnn_overcooked_v3_split_0_seed0_vmap0_update000020.safetensors",
        "ippo_rnn_overcooked_v3_split_0_seed0_vmap0.safetensors",
        "ippo_rnn_overcooked_v3_split_0_seed1_vmap0.safetensors",
    ]


def test_fcp_hydra_config_uses_rnn_and_default_v3_observation():
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        config = compose(config_name="fcp_overcooked_v3")

    assert config.ALGORITHM == "FCP"
    assert config.ARCHITECTURE == "rnn"
    assert config.ENTITY == "cilab-overcooked"
    assert config.PROJECT == "overcooked-v3-fcp_train"
    assert config.ENV_KWARGS.layout == "split_0"
    assert config.FCP.population_dir == "saves/fcp_population"
    assert config.FCP.snapshots_per_policy == 3


def test_fcp_eval_sweep_runs_seedwise_fcp_only():
    evaluation = yaml.safe_load(
        (ROOT / "experiment/fcp/eval.yaml").read_text(encoding="utf-8")
    )

    assert evaluation["parameters"]["algorithms"]["value"] == "FCP"
    assert evaluation["parameters"]["layout"]["values"] == list(
        SELECTED_BENCHMARK_LAYOUT_NAMES
    )
    assert evaluation["parameters"]["max-steps"]["value"] == 450
    assert (
        evaluation["parameters"]["output-project"]["value"]
        == "cilab-overcooked/overcooked-v3-fcp_eval"
    )
    assert "cilab-overcooked/overcooked-v3-fcp_train" in evaluation["command"]
    assert "--algorithms" not in evaluation["command"]
    assert evaluation["command"][-1] == "${args_no_equals}"


def test_fcp_sweeps_cover_the_selected_six_with_six_population_and_training_seeds():
    population = yaml.safe_load(
        (ROOT / "experiment/fcp/population.yaml").read_text(encoding="utf-8")
    )
    training = yaml.safe_load(
        (ROOT / "experiment/fcp/train.yaml").read_text(encoding="utf-8")
    )
    expected_layouts = list(SELECTED_BENCHMARK_LAYOUT_NAMES)

    assert population["parameters"]["scenario"]["values"] == expected_layouts
    assert population["parameters"]["SEED"]["values"] == [0, 1, 2, 3, 4, 5]
    assert population["parameters"]["ARCHITECTURE"]["value"] == "rnn"
    assert population["parameters"]["SAVES_DIR"]["value"] == "saves/fcp_population"
    assert (
        population["parameters"]["PROJECT"]["value"] == "overcooked-v3-fcp-population"
    )
    assert population["parameters"]["CHECKPOINT_INTERVAL"]["value"] == 0
    assert population["parameters"]["CHECKPOINT_FRACTIONS"]["value"] == [
        0.1,
        0.5,
        1.0,
    ]
    assert training["parameters"]["scenario"]["values"] == expected_layouts
    assert training["parameters"]["SEED"]["values"] == [0, 1, 2, 3, 4, 5]
    assert training["parameters"]["PROJECT"]["value"] == "overcooked-v3-fcp_train"


def test_population_discovery_keeps_only_the_runs_set(tmp_path):
    # 11-03: one population per family set; the file names repeat across sets.
    for folder in ("palette_pool_rnn_outage_2_family_seed10", "palette_pool_rnn_outage_2_family_seed11",
                   "palette_pool_rnn_outage_3_family_seed10", "palette_pool_rnn_split_2_family_seed10"):
        seed = folder.rsplit("seed", 1)[1]
        (tmp_path / folder).mkdir()
        (tmp_path / folder / f"ippo_rnn_overcooked_v3_palette_pool_seed{seed}_vmap0.safetensors").write_bytes(b"c")
    config = _population_config(tmp_path)
    config["ENV_KWARGS"] = {"layout": "palette_pool", "pool_maps": "outage_2_family"}

    selected = discover_population_checkpoints(config)

    assert sorted(path.parent.name for path in selected) == [
        "palette_pool_rnn_outage_2_family_seed10",
        "palette_pool_rnn_outage_2_family_seed11",
    ]
