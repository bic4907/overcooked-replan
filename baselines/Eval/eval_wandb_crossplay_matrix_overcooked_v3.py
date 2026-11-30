"""Evaluate an ordered cross-play matrix from W&B checkpoint artifacts."""

import argparse
import csv
import gzip
import json
import logging
import os
import re
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")

import numpy as np
import wandb
from baselines.common.agent_reward_metrics import AGENT_REWARD_VERSION

from baselines.common.adaptation_metrics import (
    ADAPTATION_PAIR_METRIC_KEYS,
    adaptation_config_dict,
    adaptation_config_from_args,
    adaptation_result_metrics,
    adaptation_wandb_metrics,
    add_adaptation_metric_args,
)
from jaxmarl._env import load_project_env
from jaxmarl.environments.overcooked_v3 import overcooked_v3_layouts
from jaxmarl.wrappers.baselines import load_params

try:
    from .eval_wandb_crossplay_overcooked_v3 import (
        _artifact_reference,
        _source_layout,
        _transition_observer,
        evaluate_crossplay,
        evaluation_signature,
        prepare_crossplay_runtime,
        select_final_artifact,
    )
except ImportError:  # Direct execution: python baselines/Eval/<script>.py
    from eval_wandb_crossplay_overcooked_v3 import (
        _artifact_reference,
        _source_layout,
        _transition_observer,
        evaluate_crossplay,
        evaluation_signature,
        prepare_crossplay_runtime,
        select_final_artifact,
    )


from matplotlib import pyplot as plt  # noqa: E402


LOGGER = logging.getLogger("crossplay-matrix")
VMAP_PATTERN = re.compile(r"_vmap(?P<index>\d+)\.safetensors$")
ALGORITHM_CONFIG_KEYS = ("ALGORITHM", "algorithm", "ALG_NAME", "algo_name")


@dataclass
class RunCandidate:
    run: object
    artifact: object
    algorithm: str
    layout: str
    seed: int | None
    config: dict


@dataclass
class PolicyModel:
    algorithm: str
    layout: str
    seed: int | None
    run_id: str
    run_path: str
    vmap_index: int
    checkpoint: Path
    config: dict
    artifact_name: str
    source_layout: str | None = None

    @property
    def identity(self):
        return f"{self.run_path}:{self.artifact_name}:vmap{self.vmap_index}"

    @property
    def label(self):
        seed = "?" if self.seed is None else self.seed
        return f"{self.algorithm}|s{seed}"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Discover trained policies in one W&B project, evaluate the full "
            "ordered self-/cross-play matrix, and log aggregate results to a "
            "separate W&B project."
        )
    )
    parser.add_argument(
        "source_project",
        nargs="?",
        default=os.getenv("WANDB_SOURCE_PROJECT", "overcooked-v3-ippo_train"),
        help=(
            "Training project as PROJECT or ENTITY/PROJECT. Defaults to "
            "WANDB_SOURCE_PROJECT, then overcooked-v3-ippo_train."
        ),
    )
    parser.add_argument(
        "--algorithms",
        nargs="+",
        required=True,
        help=(
            "Algorithms to compare. A run matches by ALGORITHM-like config key "
            "or W&B tag (for example: IPPO)."
        ),
    )
    parser.add_argument(
        "--source-layout",
        help=(
            "Training-run layout label when it differs from --layout after a "
            "layout rename. The policy is evaluated on --layout."
        ),
    )
    parser.add_argument(
        "--layout",
        "--layouts",
        dest="layout",
        required=True,
        choices=sorted(overcooked_v3_layouts),
        help=(
            "Single training/evaluation map. --layouts is retained as a "
            "backward-compatible alias but also accepts exactly one map."
        ),
    )
    parser.add_argument(
        "--entity",
        default=os.getenv("WANDB_ENTITY", "cilab-overcooked"),
        help="Entity for a bare source project name.",
    )
    parser.add_argument(
        "--output-project",
        default=os.getenv("WANDB_EVAL_PROJECT", "overcooked-v3-ippo_eval"),
        help=(
            "Evaluation project as PROJECT or ENTITY/PROJECT. Defaults to "
            "WANDB_EVAL_PROJECT, then overcooked-v3-ippo_eval."
        ),
    )
    parser.add_argument("--output-entity", help="Entity for the evaluation project.")
    parser.add_argument(
        "--wandb-mode",
        choices=("online", "offline", "disabled"),
        default=os.getenv("WANDB_MODE", "online"),
    )
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--max-steps", type=int, default=450)
    parser.add_argument("--seed", type=int, default=0, help="Evaluation RNG seed.")
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        help="Optional training-seed filter.",
    )
    parser.add_argument(
        "--transition-observer",
        choices=("none", "agent_0", "agent_1", "both"),
        help=(
            "Optional selective transition-window condition. Required when a "
            "source project contains more than one observer condition."
        ),
    )
    parser.add_argument(
        "--vmap-indices",
        nargs="+",
        type=int,
        help="Optional checkpoint vmap-index filter. Defaults to every final model.",
    )
    parser.add_argument(
        "--artifact-alias",
        default="final",
        help="Required checkpoint artifact alias (default: final).",
    )
    parser.add_argument(
        "--run-state",
        choices=("finished", "running", "all"),
        default="finished",
    )
    parser.add_argument(
        "--cross-algorithm-only",
        action="store_true",
        help=(
            "Evaluate only the pairs of two different algorithms (11-10: FCP x IPPO with "
            "a comma-separated source_project); same-algorithm pairs are skipped."
        ),
    )
    parser.add_argument(
        "--project-labels",
        nargs="+",
        default=None,
        help=(
            "One label per comma-separated source project (11-16): runs keep being picked by "
            "--algorithms but are named after their project, so methods that share an "
            "ALGORITHM can be paired with --cross-algorithm-only."
        ),
    )
    parser.add_argument(
        "--latest-per-seed",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep only the newest run for each algorithm/layout/training seed.",
    )
    # 11-27 (user: every evaluation samples its actions): sampling is the default; --greedy plays each policy's most
    # likely action (the default before 11-27); --stochastic is still accepted and changes nothing. The resume cache
    # keys every pair by the mode, so greedy results are never reused for a sampled evaluation.
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Sample policy actions (the default since 11-27; kept for old commands).",
    )
    parser.add_argument(
        "--greedy",
        action="store_true",
        help="Play each policy's most likely action instead of sampling.",
    )
    parser.add_argument(
        "--run-label",
        help="Optional concise algorithm label used in the W&B evaluation run name.",
    )
    parser.add_argument(
        "--run-name",
        help="Full W&B evaluation run name, replacing the one built from the label and layout.",
    )
    parser.add_argument(
        "--save-adaptation-traces",
        action="store_true",
        help=(
            "Save per-episode timestep rewards and phase indices for offline "
            "adaptation-metric analysis."
        ),
    )
    parser.add_argument(
        "--gpus",
        nargs="+",
        help=(
            "CUDA device IDs for parallel pair workers, for example --gpus 0 1 2 3. "
            "One long-lived worker is started per GPU. The user-facing entrypoint "
            "defaults to the first visible GPU."
        ),
    )
    parser.add_argument(
        "--workers-per-gpu",
        type=int,
        default=8,
        help=(
            "Independent evaluation worker processes per GPU (default: 8). "
            "Adjust this to match GPU memory and utilization."
        ),
    )
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        help=(
            "Checkpoint download directory. Defaults to artifacts/ inside this "
            "evaluation run's output directory."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help=(
            "Local result/cache directory. Reusing it resumes completed pairs. "
            "Defaults to a unique run directory under saves/crossplay/."
        ),
    )
    parser.add_argument(
        "--env-override",
        help=(
            "Comma-separated ENV_KWARGS=VALUE pairs applied to both runs' configs "
            "before the environment is built, to score policies under a schedule "
            "other than the one they trained on, e.g. "
            "schedule_honeymoon_steps=75,schedule_change_prob=0.04."
        ),
    )
    parser.add_argument(
        "--source-config",
        nargs="+",
        metavar="KEY=VALUE",
        help=(
            "Keep only training runs whose config has these values (dotted keys, "
            "values read as YAML scalars), e.g. ENV_KWARGS.pool_transforms=T2+T3+T4+T5 "
            "to pick one fold of runs that share a project, layout and seed."
        ),
    )
    add_adaptation_metric_args(parser)
    args = parser.parse_args(argv)
    args.stochastic = not args.greedy
    # Policies trained on one map of a pool (11-02: one run per map set) are
    # scored on that map: --source-config ENV_KWARGS.pool_maps=X alone also
    # narrows the evaluation pool to X, also next to other overrides (ABBBBB:
    # pool_original_first_only=true) unless they name pool_maps themselves.
    pool_maps = parse_source_config(args.source_config).get("ENV_KWARGS.pool_maps")
    if pool_maps is not None and "pool_maps=" not in (args.env_override or ""):
        args.env_override = ",".join(filter(None, (args.env_override, f"pool_maps={pool_maps}")))
    return args


def parse_source_config(items):
    """``["A.b=1", "c=x"]`` -> {"A.b": 1, "c": "x"}; values are read as YAML scalars."""
    import yaml

    selectors = {}
    for item in items or ():
        key, separator, raw = str(item).partition("=")
        if not separator or not key.strip():
            raise ValueError(f"--source-config item is not KEY=VALUE: {item!r}")
        selectors[key.strip()] = yaml.safe_load(raw.strip())
    return selectors


def _config_value(config, dotted_key):
    value = config
    for part in dotted_key.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def parse_env_override(value):
    """``"a=1,b=0.5"`` -> {"a": 1, "b": 0.5}; values are read as YAML scalars."""
    import yaml

    overrides = {}
    for item in (value or "").split(","):
        if not item.strip():
            continue
        key, separator, raw = item.partition("=")
        if not separator:
            raise ValueError(f"--env-override item without '=': {item!r}")
        overrides[key.strip()] = yaml.safe_load(raw.strip())
    return overrides


def apply_env_override(config, overrides):
    """A copy of a run config with ``overrides`` written into its ENV_KWARGS."""
    if not overrides:
        return config
    config = dict(config)
    config["ENV_KWARGS"] = {**dict(config.get("ENV_KWARGS") or {}), **overrides}
    return config


def split_project_path(value, default_entity=None):
    components = value.strip("/").split("/")
    if len(components) == 2 and all(components):
        return components[0], components[1]
    if len(components) == 1 and components[0] and default_entity:
        return default_entity, components[0]
    raise ValueError(
        f"Invalid W&B project '{value}'. Use ENTITY/PROJECT or provide --entity."
    )


def _run_path(run):
    path = getattr(run, "path", None)
    if isinstance(path, (tuple, list)):
        return "/".join(path)
    if isinstance(path, str) and path:
        return path.strip("/")
    return f"{run.entity}/{run.project}/{run.id}"


def match_algorithm(run, requested_algorithms):
    """Return the requested canonical label matching a config value or run tag."""
    config = dict(getattr(run, "config", {}) or {})
    configured = [
        str(config[key]).casefold()
        for key in ALGORITHM_CONFIG_KEYS
        if config.get(key) is not None
    ]
    if configured:
        for requested in requested_algorithms:
            if requested.casefold() in configured:
                return requested
        return None

    candidates = {str(tag).casefold() for tag in (getattr(run, "tags", []) or [])}
    matches = [
        requested
        for requested in requested_algorithms
        if requested.casefold() in candidates
    ]
    if len(matches) > 1:
        raise ValueError(
            f"Run {_run_path(run)} matches multiple algorithm tags {matches}. "
            "Set ALGORITHM in its W&B config to disambiguate it."
        )
    return matches[0] if matches else None


def _training_seed(config):
    value = config.get("SEED", config.get("seed"))
    return None if value is None else int(value)


def discover_run_candidates(
    runs,
    algorithms,
    layouts,
    artifact_alias="final",
    seeds=None,
    latest_per_seed=True,
    transition_observer=None,
    config_filters=None,
    project_labels=None,
):
    """Filter W&B runs locally and retain checkpoint-bearing candidates.

    With project_labels, a run is still picked by its ALGORITHM but named after the
    source project it came from (run._project_index), so two methods that share an
    ALGORITHM (IPPO-RNN and IPPO-CNN, FCP and FCP on another population) stay apart."""
    layouts = set(layouts)
    seeds = None if seeds is None else set(seeds)
    candidates = []
    for run in runs:
        algorithm = match_algorithm(run, algorithms)
        if algorithm is None:
            continue
        if project_labels:
            algorithm = project_labels[getattr(run, "_project_index", 0)]
        config = dict(getattr(run, "config", {}) or {})
        layout = _source_layout(config)
        seed = _training_seed(config)
        observer = _transition_observer(config)
        if (
            layout not in layouts
            or (seeds is not None and seed not in seeds)
            or (transition_observer is not None and observer != transition_observer)
            or any(
                _config_value(config, key) != value
                for key, value in (config_filters or {}).items()
            )
        ):
            continue
        try:
            artifact = select_final_artifact(run, artifact_alias)
        except FileNotFoundError as error:
            LOGGER.warning("Skipping %s: %s", _run_path(run), error)
            continue
        candidates.append(
            RunCandidate(
                run=run,
                artifact=artifact,
                algorithm=algorithm,
                layout=layout,
                seed=seed,
                config=config,
            )
        )

    if latest_per_seed:
        latest = {}
        for candidate in candidates:
            seed_key = (
                candidate.seed
                if candidate.seed is not None
                else getattr(candidate.run, "id", _run_path(candidate.run))
            )
            key = (
                candidate.algorithm.casefold(),
                candidate.layout,
                _transition_observer(candidate.config),
                seed_key,
            )
            current = latest.get(key)
            candidate_time = str(getattr(candidate.run, "created_at", ""))
            current_time = (
                str(getattr(current.run, "created_at", "")) if current else ""
            )
            if current is None or candidate_time >= current_time:
                latest[key] = candidate
        candidates = list(latest.values())

    names = list(dict.fromkeys(project_labels)) if project_labels else algorithms
    algorithm_order = {name.casefold(): index for index, name in enumerate(names)}
    return sorted(
        candidates,
        key=lambda item: (
            item.layout,
            algorithm_order[item.algorithm.casefold()],
            item.seed is None,
            -1 if item.seed is None else item.seed,
            getattr(item.run, "id", ""),
        ),
    )


def resolve_vmap_checkpoints(artifact_dir, requested_indices=None):
    requested = None if requested_indices is None else set(requested_indices)
    checkpoints = {}
    for path in Path(artifact_dir).rglob("*.safetensors"):
        if "_update" in path.stem:
            continue
        match = VMAP_PATTERN.search(path.name)
        if match is None:
            continue
        index = int(match.group("index"))
        if requested is None or index in requested:
            if index in checkpoints:
                raise FileNotFoundError(
                    f"Multiple final vmap{index} checkpoints found in {artifact_dir}"
                )
            checkpoints[index] = path
    if requested is not None:
        missing = sorted(requested - checkpoints.keys())
        if missing:
            raise FileNotFoundError(
                f"Missing final vmap checkpoint(s) {missing} in {artifact_dir}"
            )
    if not checkpoints:
        raise FileNotFoundError(f"No final vmap checkpoints found in {artifact_dir}")
    return sorted(checkpoints.items())


def is_self_play(left_model_id, right_model_id):
    """Only the exact same artifact checkpoint is self-play."""
    return left_model_id == right_model_id


def summarize_records(records):
    self_play = np.asarray(
        [record["mean_return"] for record in records if record["pair_type"] == "SP"],
        dtype=float,
    )
    cross_play = np.asarray(
        [record["mean_return"] for record in records if record["pair_type"] == "XP"],
        dtype=float,
    )
    sp = float(np.mean(self_play)) if self_play.size else float("nan")
    xp = float(np.mean(cross_play)) if cross_play.size else float("nan")
    return {
        "SP": sp,
        "XP": xp,
        "SP-XP_gap": sp - xp,
        "SP_pairs": int(self_play.size),
        "XP_pairs": int(cross_play.size),
    }


def summarize_adaptation_records(records):
    """Average pair-level adaptation metrics within SP and XP groups."""
    summary = {}
    for pair_type in ("SP", "XP"):
        pair_records = [
            record for record in records if record["pair_type"] == pair_type
        ]
        averaged = {}
        for key in ADAPTATION_PAIR_METRIC_KEYS:
            values = np.asarray(
                [record[key] for record in pair_records if key in record],
                dtype=float,
            )
            values = values[np.isfinite(values)]
            if values.size:
                averaged[key] = float(np.mean(values))
        summary.update(
            adaptation_wandb_metrics(averaged, prefix=f"{pair_type}/adaptation")
        )
        summary[f"counts/{pair_type}_adaptation_pairs"] = sum(
            int(record.get("adaptation_transition_count", 0)) > 0
            for record in pair_records
        )
    return summary


def build_model_matrix(records, models):
    indices = {model.identity: index for index, model in enumerate(models)}
    matrix = np.full((len(models), len(models)), np.nan, dtype=float)
    for record in records:
        row = indices.get(record["agent_0_model_id"])
        column = indices.get(record["agent_1_model_id"])
        if row is not None and column is not None:
            matrix[row, column] = float(record["mean_return"])
    return matrix


def build_algorithm_matrix(records, algorithms):
    matrix = np.full((len(algorithms), len(algorithms)), np.nan, dtype=float)
    for row, left_algorithm in enumerate(algorithms):
        for column, right_algorithm in enumerate(algorithms):
            values = [
                record["mean_return"]
                for record in records
                if record["agent_0_algorithm"].casefold() == left_algorithm.casefold()
                and record["agent_1_algorithm"].casefold() == right_algorithm.casefold()
            ]
            if values:
                matrix[row, column] = float(np.mean(values))
    return matrix


def select_matrix_views(models, algorithms):
    """Choose non-redundant W&B matrix views for the selected policies."""
    if len(algorithms) == 1:
        return ("models",)

    model_counts = {algorithm.casefold(): 0 for algorithm in algorithms}
    for model in models:
        model_counts[model.algorithm.casefold()] += 1
    if all(count == 1 for count in model_counts.values()):
        return ("algorithms",)
    return ("models", "algorithms")


def _json_safe(value):
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _atomic_write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def _load_records(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid resume cache: {path}") from error


def _record_key(layout, left_model_id, right_model_id, args):
    adaptation_config = adaptation_config_from_args(args, layout)
    return (
        layout,
        left_model_id,
        right_model_id,
        args.episodes,
        args.max_steps,
        args.seed,
        args.stochastic,
        getattr(args, "transition_observer", None),
        *adaptation_config_dict(adaptation_config).values(),
        bool(getattr(args, "save_adaptation_traces", False)),
        AGENT_REWARD_VERSION,
    )


def _cached_record_key(record):
    return (
        record["layout"],
        record["agent_0_model_id"],
        record["agent_1_model_id"],
        record["episodes"],
        record["max_steps"],
        record["evaluation_seed"],
        record["stochastic"],
        record.get("transition_observer"),
        record.get("adaptation_metrics_version"),
        record.get("adaptation_window"),
        record.get("adaptation_horizon"),
        record.get("drop_baseline_window"),
        record.get("drop_horizon"),
        record.get("recovery_threshold"),
        record.get("recovery_persistence"),
        bool(record.get("save_adaptation_traces", False)),
        record.get("agent_reward_version"),
    )


def _matrix_table(matrix, labels):
    data = []
    for label, values in zip(labels, matrix):
        data.append(
            [label]
            + [None if not np.isfinite(value) else float(value) for value in values]
        )
    return wandb.Table(columns=["agent_0 \\ agent_1", *labels], data=data)


def _algorithm_slug(algorithms):
    cleaned = []
    for algorithm in algorithms:
        slug = "".join(
            character.lower() if character.isalnum() else "-" for character in algorithm
        ).strip("-")
        cleaned.append(slug or "alg")
    return "+".join(cleaned)[:24].rstrip("-+")


def evaluation_run_name(args):
    """Build a concise W&B run name from algorithm, map, and optional arm."""
    if getattr(args, "run_name", None):
        return args.run_name
    algorithm_label = getattr(args, "run_label", None) or _algorithm_slug(
        args.algorithms
    )
    name = f"xp-{algorithm_label}-{args.layout}"
    observer = getattr(args, "transition_observer", None)
    if observer:
        name = f"{name}-observer-{observer}"
    # Runs of one sweep that differ only by --env-override (e.g. one per map
    # of a pool, pool_maps=outage_0) would otherwise share one name.
    override = env_override_label(getattr(args, "env_override", None))
    return f"{name}-{override}" if override else name


#: Short run-name forms of the env options sweeps override; a pool's map or
#: change goes in as its bare name, anything else as key=value.
_OVERRIDE_PREFIXES = {
    "pool_maps": "",
    "pool_transforms": "",
    "schedule_honeymoon_steps": "hm",
    "schedule_change_prob": "p",
}


def env_override_label(value):
    """'pool_maps=outage_0' -> 'outage_0'; 'schedule_honeymoon_steps=50,
    schedule_change_prob=0.02' -> 'hm50-p0.02'."""
    if not value:
        return ""
    return "-".join(
        f"{_OVERRIDE_PREFIXES[key]}{item}" if key in _OVERRIDE_PREFIXES else f"{key}={item}"
        for key, item in parse_env_override(value).items()
    )


def resolve_run_paths(args, timestamp, process_id):
    """Resolve one self-contained local directory for an evaluation run."""
    run_name = evaluation_run_name(args)
    output_dir = args.output_dir or (
        Path("saves/crossplay") / f"{run_name}-{timestamp}-p{process_id}"
    )
    artifact_dir = args.artifact_dir or output_dir / "artifacts"
    return output_dir, artifact_dir


def _jsonable_args(args):
    return {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }


def write_reproducibility_bundle(output_dir, args, run_name, artifact_dir):
    """Save the command, resolved settings, and executable source snapshots."""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "command.txt").write_text(
        f"{shlex.join(sys.argv)}\n", encoding="utf-8"
    )
    _atomic_write_json(
        output_dir / "run_config.json",
        {
            **_jsonable_args(args),
            "wandb_run_name": run_name,
            "output_dir": str(output_dir),
            "artifact_dir": str(artifact_dir),
            "CUDA_VISIBLE_DEVICES": os.getenv("CUDA_VISIBLE_DEVICES"),
            "JAX_PLATFORMS": os.getenv("JAX_PLATFORMS"),
        },
    )

    source_dir = output_dir / "source"
    source_dir.mkdir(parents=True, exist_ok=True)
    script_dir = Path(__file__).resolve().parent
    for filename in (
        "eval_crossplay_overcooked_v3.py",
        "eval_crossplay_worker_overcooked_v3.py",
        "eval_wandb_crossplay_matrix_overcooked_v3.py",
    ):
        source_path = script_dir / filename
        if source_path.is_file():
            shutil.copy2(source_path, source_dir / filename)

    adaptation_metrics_path = script_dir.parent / "common" / "adaptation_metrics.py"
    if adaptation_metrics_path.is_file():
        shutil.copy2(
            adaptation_metrics_path,
            source_dir / adaptation_metrics_path.name,
        )

    sweep_path = script_dir.parents[1] / "experiment/self_play/eval.yaml"
    if sweep_path.is_file():
        shutil.copy2(sweep_path, source_dir / sweep_path.name)


#: Per-step rewards of every episode, mostly zeros: ~117 MB of JSON per copy
#: on a ten-seed palette run, under 1 MB gzipped.
_GZIP_ABOVE_BYTES = 1_000_000


def _is_resume_cache(path, output_dir):
    """pair_cache.json and worker_*_results.json repeat agent_reward_episodes.json."""
    if path.parent != output_dir:
        return False
    return path.name == "pair_cache.json" or re.fullmatch(
        r"worker_\d+_results\.json", path.name
    ) is not None


def add_run_outputs_to_artifact(result_artifact, output_dir, artifact_dir):
    """Upload results without duplicating checkpoints or W&B's local run cache.

    The resume caches are left out (their records are in
    agent_reward_episodes.json and pair_results.json), and any other file over
    1 MB goes up gzipped as <name>.gz.
    """
    excluded_roots = (artifact_dir.resolve(), (output_dir / "wandb").resolve())
    for path in sorted(output_dir.rglob("*")):
        resolved_path = path.resolve()
        if (
            not path.is_file()
            or path.suffix == ".gz"
            or any(resolved_path.is_relative_to(root) for root in excluded_roots)
            or _is_resume_cache(path, output_dir)
        ):
            continue
        name = str(path.relative_to(output_dir))
        if path.stat().st_size > _GZIP_ABOVE_BYTES:
            compressed = path.with_name(path.name + ".gz")
            with open(path, "rb") as source, gzip.open(compressed, "wb") as target:
                shutil.copyfileobj(source, target)
            result_artifact.add_file(str(compressed), name=name + ".gz")
            continue
        result_artifact.add_file(str(path), name=name)


def _save_heatmap(matrix, labels, title, path):
    size = max(6, min(18, 0.55 * len(labels) + 3))
    figure, axis = plt.subplots(figsize=(size, size))
    image = axis.imshow(matrix, cmap="viridis")
    axis.set_title(title)
    axis.set_xlabel("agent_1 policy")
    axis.set_ylabel("agent_0 policy")
    axis.set_xticks(range(len(labels)), labels=labels, rotation=45, ha="right")
    axis.set_yticks(range(len(labels)), labels=labels)
    if len(labels) <= 12:
        for row in range(len(labels)):
            for column in range(len(labels)):
                value = matrix[row, column]
                if np.isfinite(value):
                    axis.text(
                        column,
                        row,
                        f"{value:.1f}",
                        ha="center",
                        va="center",
                        color="white" if value < np.nanmean(matrix) else "black",
                        fontsize=8,
                    )
    figure.colorbar(image, ax=axis, label="mean episode return")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def _write_records_csv(path, records):
    if not records:
        return
    source_columns = list(records[0])
    if "layout" in source_columns:
        columns = ["map", *[column for column in source_columns if column != "layout"]]
        csv_records = [
            {
                "map": record["layout"],
                **{key: value for key, value in record.items() if key != "layout"},
            }
            for record in records
        ]
    else:
        columns = source_columns
        csv_records = records
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(csv_records)


def _validate_args(args):
    if not args.source_project:
        raise ValueError(
            "Set WANDB_SOURCE_PROJECT or pass the training project explicitly"
        )
    if args.episodes < 1:
        raise ValueError("--episodes must be at least 1")
    if args.max_steps < 1:
        raise ValueError("--max-steps must be at least 1")
    if len({algorithm.casefold() for algorithm in args.algorithms}) != len(
        args.algorithms
    ):
        raise ValueError("--algorithms must not contain duplicates")
    if args.gpus and len(set(args.gpus)) != len(args.gpus):
        raise ValueError("--gpus must not contain duplicates")
    if args.gpus and any("," in gpu for gpu in args.gpus):
        raise ValueError("Pass GPU IDs separated by spaces, for example --gpus 0 1")
    if args.workers_per_gpu < 1:
        raise ValueError("--workers-per-gpu must be at least 1")
    adaptation_config_from_args(args, args.layout)


def build_run_filters(
    layouts, seeds=None, run_state="finished", transition_observer=None,
    config_filters=None,
):
    """Push stable layout/seed/state selectors into the W&B API query."""
    filters = {"config.ENV_KWARGS.layout": {"$in": list(layouts)}}
    for key, value in (config_filters or {}).items():
        filters[f"config.{key}"] = value
    if seeds is not None:
        filters["config.SEED"] = {"$in": list(seeds)}
    if transition_observer is not None:
        filters["config.ENV_KWARGS.transition_observer"] = transition_observer
    if run_state != "all":
        filters["state"] = run_state
    return filters


def build_pair_task(layout, left, right, args, progress_index, total_pairs):
    adaptation_config = adaptation_config_from_args(args, layout)
    overrides = parse_env_override(getattr(args, "env_override", None))
    return {
        "layout": layout,
        "pair_type": "SP" if is_self_play(left.identity, right.identity) else "XP",
        "agent_0_model_id": left.identity,
        "agent_1_model_id": right.identity,
        "agent_0_label": left.label,
        "agent_1_label": right.label,
        "agent_0_algorithm": left.algorithm,
        "agent_1_algorithm": right.algorithm,
        "agent_0_seed": left.seed,
        "agent_1_seed": right.seed,
        "agent_0_run": left.run_path,
        "agent_1_run": right.run_path,
        "agent_0_vmap": left.vmap_index,
        "agent_1_vmap": right.vmap_index,
        "agent_0_checkpoint": str(left.checkpoint),
        "agent_1_checkpoint": str(right.checkpoint),
        "agent_0_config": apply_env_override(left.config, overrides),
        "agent_1_config": apply_env_override(right.config, overrides),
        "progress_index": progress_index,
        "total_pairs": total_pairs,
        "episodes": args.episodes,
        "max_steps": args.max_steps,
        "evaluation_seed": args.seed,
        "stochastic": args.stochastic,
        "transition_observer": args.transition_observer,
        "save_adaptation_traces": bool(
            getattr(args, "save_adaptation_traces", False)
        ),
        **adaptation_config_dict(adaptation_config),
    }


def evaluate_pair_task(task, runtime_cache=None, params_cache=None):
    """Evaluate one serializable pair task inside a sequential or GPU worker."""
    runtime_cache = {} if runtime_cache is None else runtime_cache
    params_cache = {} if params_cache is None else params_cache
    pair_args = SimpleNamespace(
        layout=task["layout"],
        episodes=task["episodes"],
        max_steps=task["max_steps"],
        seed=task["evaluation_seed"],
        stochastic=task["stochastic"],
        transition_observer=task["transition_observer"],
        adaptation_window=task["adaptation_window"],
        adaptation_horizon=task["adaptation_horizon"],
        drop_baseline_window=task["drop_baseline_window"],
        drop_horizon=task["drop_horizon"],
        recovery_threshold=task["recovery_threshold"],
        recovery_persistence=task["recovery_persistence"],
    )
    run_configs = (task["agent_0_config"], task["agent_1_config"])
    signature = evaluation_signature(run_configs, pair_args)
    runtime = runtime_cache.get(signature)
    if runtime is None:
        runtime = prepare_crossplay_runtime(run_configs, pair_args)
        runtime_cache[signature] = runtime

    checkpoint_paths = (
        task["agent_0_checkpoint"],
        task["agent_1_checkpoint"],
    )
    params = []
    for checkpoint_path in checkpoint_paths:
        if checkpoint_path not in params_cache:
            params_cache[checkpoint_path] = load_params(checkpoint_path)
        params.append(params_cache[checkpoint_path])

    result = evaluate_crossplay(
        checkpoint_paths,
        run_configs,
        pair_args,
        runtime=runtime,
        params=tuple(params),
        record_trajectory=False,
    )
    record_keys = (
        "layout",
        "pair_type",
        "agent_0_model_id",
        "agent_1_model_id",
        "agent_0_label",
        "agent_1_label",
        "agent_0_algorithm",
        "agent_1_algorithm",
        "agent_0_seed",
        "agent_1_seed",
        "agent_0_run",
        "agent_1_run",
        "agent_0_vmap",
        "agent_1_vmap",
        "episodes",
        "max_steps",
        "evaluation_seed",
        "stochastic",
        "transition_observer",
        "save_adaptation_traces",
        "adaptation_metrics_version",
        "adaptation_window",
        "adaptation_horizon",
        "drop_baseline_window",
        "drop_horizon",
        "recovery_threshold",
        "recovery_persistence",
    )
    record = {
        **{key: task[key] for key in record_keys},
        "mean_return": float(np.mean(result["returns"])),
        "std_return": float(np.std(result["returns"])),
        "mean_episode_length": float(np.mean(result["lengths"])),
        **adaptation_result_metrics(result["adaptation_metrics"]),
        **result["agent_reward_metrics"],
        "agent_reward_episodes": result["agent_reward_episodes"],
    }
    if task["save_adaptation_traces"]:
        record["adaptation_traces"] = [
            {
                "rewards": trace.rewards.tolist(),
                "phase_indices": trace.phase_indices.tolist(),
            }
            for trace in result["adaptation_traces"]
        ]
    return record


def shard_tasks(tasks, worker_count):
    """Deterministically distribute ordered pairs across long-lived workers."""
    shards = [[] for _ in range(worker_count)]
    for index, task in enumerate(tasks):
        shards[index % worker_count].append(task)
    return shards


def run_gpu_workers(tasks, gpu_ids, output_dir, workers_per_gpu=8):
    worker_slots = [
        (gpu_id, instance_index)
        for gpu_id in gpu_ids
        for instance_index in range(workers_per_gpu)
    ]
    worker_count = min(len(worker_slots), len(tasks))
    worker_slots = worker_slots[:worker_count]
    shards = shard_tasks(tasks, worker_count)
    worker_script = Path(__file__).with_name("eval_crossplay_worker_overcooked_v3.py")
    processes = []
    result_paths = []
    for worker_index, ((gpu_id, instance_index), shard) in enumerate(
        zip(worker_slots, shards)
    ):
        task_path = output_dir / f"worker_{worker_index}_tasks.json"
        result_path = output_dir / f"worker_{worker_index}_results.json"
        _atomic_write_json(task_path, shard)
        result_path.unlink(missing_ok=True)
        environment = os.environ.copy()
        environment["CUDA_VISIBLE_DEVICES"] = gpu_id
        environment["JAX_PLATFORMS"] = "cuda"
        environment.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        command = [
            sys.executable,
            "-u",
            str(worker_script),
            "--tasks",
            str(task_path),
            "--output",
            str(result_path),
            "--worker-label",
            f"gpu={gpu_id},instance={instance_index}",
        ]
        LOGGER.info(
            "Starting GPU worker %d on CUDA device %s instance %d with %d pair(s)",
            worker_index,
            gpu_id,
            instance_index,
            len(shard),
        )
        worker_label = f"gpu={gpu_id},instance={instance_index}"
        processes.append((worker_label, subprocess.Popen(command, env=environment)))
        result_paths.append(result_path)

    failures = []
    try:
        for worker_label, process in processes:
            return_code = process.wait()
            if return_code != 0:
                failures.append((worker_label, return_code))
    except KeyboardInterrupt:
        for _worker_label, process in processes:
            if process.poll() is None:
                process.terminate()
        for _worker_label, process in processes:
            process.wait()
        raise

    completed_records = []
    for result_path in result_paths:
        completed_records.extend(_load_records(result_path))
    return completed_records, failures


def recover_worker_records(output_dir, records):
    """Merge results left by workers when a previous parent run was interrupted."""
    recovered = {_cached_record_key(record): record for record in records}
    for result_path in sorted(output_dir.glob("worker_*_results.json")):
        for record in _load_records(result_path):
            recovered[_cached_record_key(record)] = record
    return list(recovered.values())


def main():
    load_project_env()
    args = parse_args()
    _validate_args(args)
    adaptation_config = adaptation_config_from_args(args, args.layout)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    # 11-10: several training projects may be pooled, "A,B" (e.g. the IPPO and FCP runs
    # of one condition); the first names the evaluation defaults.
    source_paths = [
        split_project_path(path.strip(), args.entity)
        for path in str(args.source_project).split(",")
        if path.strip()
    ]
    source_entity, source_project = source_paths[0]
    wandb_target = {}
    if not os.environ.get("WANDB_SWEEP_ID"):
        output_project_value = args.output_project or f"{source_project}-crossplay"
        output_entity, output_project = split_project_path(
            output_project_value,
            args.output_entity or source_entity,
        )
        wandb_target = {"entity": output_entity, "project": output_project}
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_name = evaluation_run_name(args)
    output_dir, artifact_root = resolve_run_paths(args, timestamp, os.getpid())
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_root.mkdir(parents=True, exist_ok=True)
    write_reproducibility_bundle(output_dir, args, run_name, artifact_root)

    file_handler = logging.FileHandler(output_dir / "run.log", encoding="utf-8")
    file_handler.setFormatter(
        logging.Formatter(
            "%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S"
        )
    )
    logging.getLogger().addHandler(file_handler)
    LOGGER.info("Run directory: %s", output_dir)
    records_path = output_dir / "pair_cache.json"

    api = wandb.Api()
    source_layout = args.source_layout or args.layout
    source_config = parse_source_config(getattr(args, "source_config", None))
    filters = build_run_filters(
        [source_layout],
        args.seeds,
        args.run_state,
        args.transition_observer,
        config_filters=source_config,
    )
    project_labels = getattr(args, "project_labels", None)
    if project_labels and len(project_labels) != len(source_paths):
        raise ValueError("--project-labels needs one label per source project")
    runs = []
    for index, (entity, project) in enumerate(source_paths):
        LOGGER.info("Scanning W&B project %s/%s", entity, project)
        for run in api.runs(f"{entity}/{project}", filters=filters):
            run._project_index = index
            runs.append(run)
    candidates = discover_run_candidates(
        runs,
        args.algorithms,
        [source_layout],
        artifact_alias=args.artifact_alias,
        seeds=args.seeds,
        latest_per_seed=args.latest_per_seed,
        transition_observer=args.transition_observer,
        config_filters=source_config,
        project_labels=project_labels,
    )
    LOGGER.info("Selected %d checkpoint artifact(s)", len(candidates))
    if project_labels:
        # from here on the models are named by their project's label
        args.algorithms = list(dict.fromkeys(project_labels))
    if not candidates:
        raise RuntimeError(
            "No matching runs with final checkpoint artifacts were found. Check "
            "--algorithms, --layout, --seeds, --transition-observer, and "
            "--artifact-alias."
        )
    selected_observers = {
        _transition_observer(candidate.config) for candidate in candidates
    }
    if len(selected_observers) > 1:
        raise RuntimeError(
            "The selected runs contain multiple transition-observer conditions "
            f"{sorted(selected_observers)}. Pass --transition-observer to evaluate "
            "one condition at a time."
        )

    with wandb.init(
        **wandb_target,
        mode=args.wandb_mode,
        name=run_name,
        dir=str(output_dir),
        group=(
            f"transition-window-{args.layout}"
            if args.transition_observer
            else "crossplay-matrix"
        ),
        job_type="cross-play-matrix-evaluation",
        config={
            "source_project": ",".join(f"{e}/{p}" for e, p in source_paths),
            "source_layout": source_layout,
            "algorithms": args.algorithms,
            "layout": args.layout,
            "transition_observer": args.transition_observer,
            "training_seeds": args.seeds,
            "vmap_indices": args.vmap_indices,
            "episodes": args.episodes,
            "max_steps": args.max_steps,
            "evaluation_seed": args.seed,
            "stochastic": args.stochastic,
            "run_label": args.run_label,
            # The ENV_KWARGS rewritten for both runs (e.g. a layout pool's
            # pool_maps), so runs that differ only in it can be told apart.
            "env_override": args.env_override,
            # Training-run selectors (--source-config), e.g. one LOTO fold.
            "source_config": source_config or None,
            "save_adaptation_traces": args.save_adaptation_traces,
            "gpus": args.gpus,
            "workers_per_gpu": args.workers_per_gpu,
            "artifact_alias": args.artifact_alias,
            "latest_per_seed": args.latest_per_seed,
            "local_run_dir": str(output_dir),
            "local_artifact_dir": str(artifact_root),
            **adaptation_config_dict(adaptation_config),
        },
    ) as evaluation_run:
        models = []
        for candidate in candidates:
            source_run = candidate.run
            artifact = candidate.artifact
            artifact_ref = _artifact_reference(artifact, source_run)
            downloadable = artifact
            if args.wandb_mode == "online":
                downloadable = evaluation_run.use_artifact(artifact_ref)
            download_root = (
                artifact_root / source_run.id / artifact.name.replace(":", "-")
            )
            artifact_dir = Path(downloadable.download(root=str(download_root)))
            for vmap_index, checkpoint in resolve_vmap_checkpoints(
                artifact_dir, args.vmap_indices
            ):
                models.append(
                    PolicyModel(
                        algorithm=candidate.algorithm,
                        layout=args.layout,
                        seed=candidate.seed,
                        run_id=source_run.id,
                        run_path=_run_path(source_run),
                        vmap_index=vmap_index,
                        checkpoint=checkpoint,
                        config=candidate.config,
                        artifact_name=artifact.name,
                        source_layout=candidate.layout,
                    )
                )
                LOGGER.info(
                    "Model %-12s source_layout=%s eval_layout=%s seed=%s run=%s vmap=%d",
                    candidate.algorithm,
                    candidate.layout,
                    args.layout,
                    candidate.seed,
                    source_run.id,
                    vmap_index,
                )

        layout_models = [model for model in models if model.layout == args.layout]
        available = {model.algorithm.casefold() for model in layout_models}
        missing = [
            algorithm
            for algorithm in args.algorithms
            if algorithm.casefold() not in available
        ]
        if missing:
            raise RuntimeError(
                f"Layout {args.layout} has no checkpoint for algorithm(s): {missing}"
            )
        if len(layout_models) < 2:
            raise RuntimeError(
                f"Layout {args.layout} needs at least two models to compute XP"
            )

        model_manifest = [
            {
                "model_id": model.identity,
                "label": model.label,
                "algorithm": model.algorithm,
                "layout": model.layout,
                "source_layout": model.source_layout or model.layout,
                "training_seed": model.seed,
                "transition_observer": _transition_observer(model.config),
                "run": model.run_path,
                "vmap_index": model.vmap_index,
                "artifact": model.artifact_name,
            }
            for model in models
        ]
        _atomic_write_json(output_dir / "models.json", model_manifest)
        evaluation_run.config.update(
            {"selected_models": model_manifest}, allow_val_change=True
        )

        records = recover_worker_records(output_dir, _load_records(records_path))
        _atomic_write_json(records_path, records)
        cached = {_cached_record_key(record): record for record in records}
        total_pairs = len(layout_models) ** 2
        complete = 0
        pending_tasks = []

        if getattr(args, "cross_algorithm_only", False):
            total_pairs = sum(
                left.algorithm.casefold() != right.algorithm.casefold()
                for left in layout_models
                for right in layout_models
            )
        for left in layout_models:
            for right in layout_models:
                if getattr(args, "cross_algorithm_only", False) and (
                    left.algorithm.casefold() == right.algorithm.casefold()
                ):
                    continue
                complete += 1
                key = _record_key(args.layout, left.identity, right.identity, args)
                if key in cached:
                    LOGGER.info(
                        "[%d/%d] cached %s %s x %s",
                        complete,
                        total_pairs,
                        cached[key]["pair_type"],
                        left.label,
                        right.label,
                    )
                    continue
                pending_tasks.append(
                    build_pair_task(
                        args.layout,
                        left,
                        right,
                        args,
                        progress_index=complete,
                        total_pairs=total_pairs,
                    )
                )

        new_records = []
        failures = []
        if args.gpus and pending_tasks:
            new_records, failures = run_gpu_workers(
                pending_tasks,
                args.gpus,
                output_dir,
                workers_per_gpu=args.workers_per_gpu,
            )
        else:
            runtime_cache = {}
            params_cache = {}
            for task in pending_tasks:
                LOGGER.info(
                    "[%d/%d] evaluating %s %s x %s",
                    task["progress_index"],
                    task["total_pairs"],
                    task["pair_type"],
                    task["agent_0_label"],
                    task["agent_1_label"],
                )
                record = evaluate_pair_task(task, runtime_cache, params_cache)
                new_records.append(record)
                LOGGER.info(
                    "[%d/%d] result mean=%.2f std=%.2f",
                    task["progress_index"],
                    task["total_pairs"],
                    record["mean_return"],
                    record["std_return"],
                )

        for record in new_records:
            key = _cached_record_key(record)
            if key in cached:
                continue
            records.append(record)
            cached[key] = record
            _atomic_write_json(records_path, records)
            wandb.log(
                {
                    "progress/completed_pairs": len(cached),
                    "pair/mean_return": record["mean_return"],
                    "pair/is_self_play": int(record["pair_type"] == "SP"),
                    **{
                        f"pair/{key}": value for key, value in record.items()
                        if key.startswith(("agent_0_mean_", "agent_1_mean_",
                                           "agent_0_std_", "agent_1_std_"))
                    },
                    **adaptation_wandb_metrics(record, prefix="pair/adaptation"),
                }
            )

        if failures:
            details = ", ".join(
                f"{worker_label}: exit {return_code}"
                for worker_label, return_code in failures
            )
            raise RuntimeError(
                f"Cross-play GPU worker failure(s): {details}. Completed pair "
                f"results were preserved in {records_path}; rerun with the same "
                "--output-dir to resume."
            )

        active_model_ids = {model.identity for model in models}
        active_records_by_key = {
            _cached_record_key(record): record
            for record in records
            if record["layout"] == args.layout
            and record["agent_0_model_id"] in active_model_ids
            and record["agent_1_model_id"] in active_model_ids
            and _cached_record_key(record)
            == _record_key(
                args.layout,
                record["agent_0_model_id"],
                record["agent_1_model_id"],
                args,
            )
        }
        active_records = list(active_records_by_key.values())
        table_records = [
            {
                key: value
                for key, value in record.items()
                if key not in ("adaptation_traces", "agent_reward_episodes")
            }
            for record in active_records
        ]
        _atomic_write_json(output_dir / "pair_results.json", table_records)
        _atomic_write_json(output_dir / "agent_reward_episodes.json", [
            {
                **{key: record[key] for key in (
                    "layout", "pair_type", "agent_0_model_id", "agent_1_model_id",
                    "agent_0_seed", "agent_1_seed", "transition_observer",
                    "evaluation_seed", "stochastic", "agent_reward_version",
                )},
                "agent_reward_episodes": record["agent_reward_episodes"],
            }
            for record in active_records
        ])
        _write_records_csv(output_dir / "agent_reward_episodes.csv", [
            {
                **{key: record[key] for key in (
                    "layout", "pair_type", "agent_0_model_id", "agent_1_model_id",
                    "agent_0_seed", "agent_1_seed", "transition_observer",
                    "evaluation_seed", "stochastic",
                )},
                "episode": episode["episode"],
                "length": episode["length"],
                "team_return": episode["team_return"],
                **{
                    f"{agent}_{kind}": episode[kind + "s"][agent]
                    for agent in ("agent_0", "agent_1")
                    for kind in ("individual_return", "shaped_return")
                },
            }
            for record in active_records
            for episode in record["agent_reward_episodes"]
        ])
        if args.save_adaptation_traces:
            _atomic_write_json(output_dir / "adaptation_traces.json", active_records)
        summary = summarize_records(active_records)
        scalar_metrics = {
            "SP": summary["SP"],
            "XP": summary["XP"],
            "SP-XP_gap": summary["SP-XP_gap"],
            "counts/SP_pairs": summary["SP_pairs"],
            "counts/XP_pairs": summary["XP_pairs"],
            **summarize_adaptation_records(active_records),
            **{
                f"{pair_type}/{agent}_mean_{kind}": float(np.mean([
                    record[f"{agent}_mean_{kind}"] for record in active_records
                    if record["pair_type"] == pair_type
                ]))
                for pair_type in ("SP", "XP")
                if any(record["pair_type"] == pair_type for record in active_records)
                for agent in ("agent_0", "agent_1")
                for kind in ("individual_return", "shaped_return")
            },
        }
        matrix_views = select_matrix_views(layout_models, args.algorithms)
        model_heatmap = output_dir / f"{args.layout}_model_matrix.png"
        algorithm_heatmap = output_dir / f"{args.layout}_algorithm_matrix.png"
        wandb_payload = {}
        if "models" in matrix_views:
            model_matrix = build_model_matrix(active_records, layout_models)
            model_labels = [model.label for model in layout_models]
            _save_heatmap(
                model_matrix,
                model_labels,
                f"{args.layout}: checkpoint payoff matrix",
                model_heatmap,
            )
            wandb_payload["matrices/models_table"] = _matrix_table(
                model_matrix, model_labels
            )
            wandb_payload["matrices/models"] = wandb.Image(str(model_heatmap))
        else:
            model_heatmap.unlink(missing_ok=True)

        if "algorithms" in matrix_views:
            algorithm_matrix = build_algorithm_matrix(active_records, args.algorithms)
            _save_heatmap(
                algorithm_matrix,
                args.algorithms,
                f"{args.layout}: algorithm payoff matrix",
                algorithm_heatmap,
            )
            wandb_payload["matrices/algorithms_table"] = _matrix_table(
                algorithm_matrix, args.algorithms
            )
            wandb_payload["matrices/algorithms"] = wandb.Image(str(algorithm_heatmap))
        else:
            algorithm_heatmap.unlink(missing_ok=True)

        pair_columns = list(table_records[0])
        wandb_payload["results/pairs"] = wandb.Table(
            columns=pair_columns,
            data=[
                [record[column] for column in pair_columns] for record in table_records
            ],
        )
        wandb.log({**scalar_metrics, **wandb_payload})
        evaluation_run.summary.update(scalar_metrics)

        summaries_path = output_dir / "summary.json"
        _atomic_write_json(
            summaries_path,
            {
                "map": args.layout,
                "transition_observer": (
                    args.transition_observer or next(iter(selected_observers))
                ),
                "overall": {
                    key: _json_safe(value)
                    for key, value in {**summary, **scalar_metrics}.items()
                },
            },
        )
        _write_records_csv(output_dir / "pair_results.csv", table_records)
        result_artifact = wandb.Artifact(
            f"crossplay-matrix-{evaluation_run.id}",
            type="crossplay-evaluation",
            metadata={
                "transition_observer": (
                    args.transition_observer or next(iter(selected_observers))
                ),
                **{
                    key: _json_safe(value) for key, value in scalar_metrics.items()
                },
            },
        )
        LOGGER.info(
            "Completed %d ordered pairs | SP=%.2f XP=%.2f SP-XP=%.2f",
            len(active_records),
            summary["SP"],
            summary["XP"],
            summary["SP-XP_gap"],
        )
        LOGGER.info("Results saved to %s", output_dir)
        file_handler.flush()
        add_run_outputs_to_artifact(result_artifact, output_dir, artifact_root)
        evaluation_run.log_artifact(result_artifact, aliases=["latest"])


if __name__ == "__main__":
    main()
