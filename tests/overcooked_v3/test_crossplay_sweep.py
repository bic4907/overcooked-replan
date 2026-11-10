from pathlib import Path

import pytest
import yaml
from wandb.sdk.launch.sweeps.utils import create_sweep_command_args

from jaxmarl.environments.overcooked_v3.dynamic_layouts import (
    SELECTED_BENCHMARK_LAYOUT_NAMES,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
# The self-play sweeps of the selected six (experiment/self_play until 09-21).
SWEEP_DIRS = ("ippo-cnn", "ippo-rnn")


def load_yaml(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("sweep_dir", SWEEP_DIRS)
def test_crossplay_sweep_contains_all_selected_training_maps(sweep_dir):
    training = load_yaml(PROJECT_ROOT / "experiment" / sweep_dir / "train.yaml")
    crossplay = load_yaml(PROJECT_ROOT / "experiment" / sweep_dir / "eval.yaml")

    training_maps = training["parameters"]["scenario"]["values"]
    crossplay_maps = crossplay["parameters"]["layout"]["values"]

    assert training_maps == list(SELECTED_BENCHMARK_LAYOUT_NAMES)
    assert crossplay_maps == training_maps
    train_project = training["parameters"]["PROJECT"]["value"]
    assert f"cilab-overcooked/{train_project}" in crossplay["command"]


@pytest.mark.parametrize("sweep_dir", SWEEP_DIRS)
def test_crossplay_sweep_renders_argparse_compatible_flags(sweep_dir):
    sweep = load_yaml(PROJECT_ROOT / "experiment" / sweep_dir / "eval.yaml")
    assigned = {
        name: {"value": values.get("value", values.get("values", [None])[0])}
        for name, values in sweep["parameters"].items()
    }

    rendered = create_sweep_command_args({"args": assigned})["args_no_equals"]

    assert rendered[:4] == [
        "--algorithms",
        "IPPO",
        "--layout",
        "split_0",
    ]
    assert "--max-steps" in rendered
    assert rendered[rendered.index("--workers-per-gpu") + 1] == "8"
    assert "--vmap-indices" not in rendered
    assert sweep["command"][-1] == "${args_no_equals}"
