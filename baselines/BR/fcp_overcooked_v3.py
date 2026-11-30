"""Fictitious Co-Play best-response training for Overcooked V3.

Based on the V3 IPPO trainer, with frozen population partners sampled per episode.
"""

import functools
import json
import os
import re
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, NamedTuple, Sequence

import distrax
import flax.linen as nn
import hydra
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.linen.initializers import constant, orthogonal
from flax.training.train_state import TrainState
from omegaconf import OmegaConf

import jaxmarl
import wandb
from jaxmarl._env import load_project_env
from jaxmarl._experiment import experiment_folder
from jaxmarl.wrappers.baselines import LogWrapper

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # run as a script from the repo root
from baselines.common import e3t_partner_prediction as e3p  # noqa: E402


TRAIN_METRIC_NAMES = {
    "returned_episode_returns": "episode_return",
    "returned_episode_lengths": "episode_length",
    "returned_episode": "episode_completed",
    "original_reward": "sparse_reward",
    "shaped_reward": "shaped_reward",
    "combined_reward": "combined_reward",
    "anneal_factor": "reward_shaping_factor",
    "total_loss": "total_loss",
    "value_loss": "value_loss",
    "actor_loss": "actor_loss",
    "entropy": "entropy",
    "learning_rate": "learning_rate",
    "update_step": "update",
    "env_step": "env_step",
    # E3T with partner prediction (11-27): the predictor's cross-entropy and accuracy on the update's batch (both
    # seats), the ego seat's prediction at acting time (before the update), the PPO samples per update
    "predictor_loss": "predictor_loss",
    "predictor_accuracy": "predictor_accuracy",
    "predictor_rollout_ce": "predictor_rollout_ce",
    "predictor_rollout_accuracy": "predictor_rollout_accuracy",
    "ppo_samples": "ppo_samples",
}

DEBUG_METRIC_NAMES = {
    "layout_index": "layout_index",
    "layout_changed": "layout_changed_fraction",
    "layout_change_events": "layout_change_events",
    "recipe_changed": "recipe_changed_fraction",
    "recipe_change_events": "recipe_change_events",
    "recipe_onion_count": "recipe_onion_count",
    "recipe_tomato_count": "recipe_tomato_count",
    "legacy_recipe_deliveries_remaining": "legacy_recipe_deliveries_remaining",
    "steps_until_layout_change": "steps_until_layout_change",
    "transition_countdown": "transition_countdown",
    "layout_change_tile_count": "layout_change_tile_count",
    "wall_tile_count": "wall_tile_count",
    "ingredient_pile_count": "ingredient_pile_count",
    "left_workload_tile_count": "left_workload_tile_count",
    "right_workload_tile_count": "right_workload_tile_count",
    "left_ingredient_pile_count": "left_ingredient_pile_count",
    "right_ingredient_pile_count": "right_ingredient_pile_count",
    "fcp_population_index": "fcp_population_index",
    "fcp_train_agent": "fcp_train_agent",
}

_FCP_CHECKPOINT_PATTERN = re.compile(
    r"^(?P<identity>(?:ippo|pp)_(?:cnn|rnn)_overcooked_v3_.+_seed\d+_vmap\d+)"
    r"(?:_update(?P<update>\d+))?\.safetensors$"
)


def _prefixed_wandb_metrics(metric):
    """Split optimization and environment diagnostics into W&B namespaces."""
    prefixed = {
        f"train/{target}": metric[source]
        for source, target in TRAIN_METRIC_NAMES.items()
        if source in metric
    }
    prefixed.update(
        {
            f"debug/{target}": metric[source]
            for source, target in DEBUG_METRIC_NAMES.items()
            if source in metric
        }
    )
    return prefixed


def _timestamp():
    return datetime.now().strftime("%H:%M:%S")


def _resolve_wandb_mode(config, environ=None):
    """Fall back from online to offline when no API key is configured."""
    if environ is None:
        environ = os.environ
    mode = str(config.get("wandb_mode", "online")).lower()
    if mode not in {"online", "offline", "disabled"}:
        raise ValueError("wandb_mode must be online, offline, or disabled")
    if mode == "online" and not environ.get("WANDB_API_KEY", "").strip():
        return "offline"
    return mode


def _wandb_target(config, environ=None):
    """Let a sweep agent own its entity/project instead of overriding it."""
    if environ is None:
        environ = os.environ
    if environ.get("WANDB_SWEEP_ID"):
        return {}
    return {
        "entity": config.get("ENTITY") or None,
        "project": config.get("PROJECT") or None,
    }


def _architecture(config):
    architecture = config.get("ARCHITECTURE", "rnn").lower()
    if architecture not in {"cnn", "rnn"}:
        raise ValueError("ARCHITECTURE must be either 'cnn' or 'rnn'")
    return architecture


def _e3t(config):
    """E3T (Yan et al. 2023) without its partner-prediction module, as ZSC-Eval
    (2024, app. C.2) runs it for a fair comparison (11-12): no frozen population;
    the partner seat plays a soft copy of the learner (each update
    partner <- (1 - E3T_COPY) partner + E3T_COPY learner, 0.1 in the E3T code),
    its action replaced by a uniformly random one with probability E3T_EPSILON
    every step (0.5: E3T's human-proxy setting, ZSC-Eval), and only the
    learner's seat is trained, as for FCP."""
    return config.get("E3T_EPSILON") is not None or _upd(config)


def _e3t_prediction(config):
    """E3T WITH its partner-prediction module (11-27; E3T_PARTNER_PREDICTION, baselines/common/
    e3t_partner_prediction.py): the ego acts on pi_e(a | s, a_hat_p), a_hat_p its predictor's distribution of the
    partner's next action from the last 5 (own observation, partner action) pairs; the partner is the soft copy fed a
    random distribution a_hat_e (softmax of N(0, I), anew each step) in place of the prediction, mixed with a uniform
    random policy, (1 - E3T_EPSILON) pi(. | s, a_hat_e) + E3T_EPSILON / 6 (paper Alg. 1 l. 6, eq. 5). The learner
    seat is still drawn per env and episode (who predicts and who is the noisy copy), but BOTH seats are trained (as
    UPD's official JAX code; user 11-27): the copy seat's steps enter PPO with the mixture as behaviour policy, so their
    ratio pi_e(a | s, a_hat_e) / mixture(a) is off-policy and clipped as usual. The predictor is trained apart, by
    cross-entropy on both seats' (history -> the other seat's action) pairs of the update's batch, Adam at
    E3T_PRED_LR (the policy's LR), E3T_PRED_EPOCHS x E3T_PRED_MINIBATCHES (the PPO epochs and minibatches) per
    update; its parameters are saved in the policy's checkpoint."""
    return e3p.enabled(config)


def _eps_tag(eps):
    """e00 / e01 / e03 / e05 for epsilon 0.0 / 0.1 / 0.3 / 0.5 (run and project names)."""
    tenths = float(eps) * 10
    return f"e{int(round(tenths)):02d}" if abs(tenths - round(tenths)) < 1e-9 else f"e{float(eps):g}"


def _upd(config):
    """UPD (arXiv 2508.06336, Alg. 2; 11-16) on the E3T path: the partner is the
    learner's current policy mixed with a random policy, pi_p = eps * pi_r,m +
    (1 - eps) * pi_ego, with eps ~ U(0, 1) and the random policy biased by
    m ~ Dirichlet(UPD_DIRICHLET) with probability UPD_BIAS_PROB (else uniform),
    both drawn per env and episode (0.5 and 1.0 in the paper). Without UPD's
    partner model and return-variance buffer (the paper's 'w/o l' ablation), and
    only the learner's seat is trained, as for E3T here."""
    return bool(config.get("UPD", False))


def _checkpoint_prefix(config):
    if _upd(config):
        return f"upd_{_architecture(config)}"
    if _e3t_prediction(config):
        return f"e3tp_{_eps_tag(config.get('E3T_EPSILON') or 0.0)}_{_architecture(config)}"
    if _e3t(config):
        return f"e3t_{_architecture(config)}"
    mep = str(config.get("ALGORITHM", "")).upper() == "MEP"
    return f"{'mep' if mep else 'fcp'}_{_architecture(config)}"


def _snapshot_sort_key(path):
    match = _FCP_CHECKPOINT_PATTERN.match(Path(path).name)
    if match is None:
        raise ValueError(f"Unsupported FCP population checkpoint name: {path}")
    update = match.group("update")
    return float("inf") if update is None else int(update)


def _evenly_spaced(items, count):
    """Select chronological snapshots while always retaining the final policy."""
    if count <= 0 or len(items) <= count:
        return list(items)
    if count == 1:
        return [items[-1]]
    indices = [i * (len(items) - 1) // (count - 1) for i in range(count)]
    return [items[index] for index in dict.fromkeys(indices)]


def _snapshot_return(path):
    sidecar = Path(path).with_suffix(".json")
    if not sidecar.is_file():
        raise FileNotFoundError(
            f"No return recorded for {path}; train the population with "
            "CHECKPOINT_RETURNS=true"
        )
    return json.loads(sidecar.read_text())["sparse_episode_return"]


def _half_reward_snapshots(snapshots):
    """The three partners per policy of Strouse et al. (2021), sec. 2.4.

    "(1) at initialization (i.e. a low-skilled agent), (2) at the end of
    training (i.e. a fully-trained expert agent), and (3) at the middle of
    training, defined as when the agent reaches 50% of its final reward":
    update 0, the final checkpoint, and the intermediate one whose recorded
    return is closest to half the final return (the earliest on a tie).
    """
    updates = [_snapshot_sort_key(path) for path in snapshots]
    if updates[0] != 0 or updates[-1] != float("inf") or len(snapshots) < 3:
        raise ValueError(
            "FCP.selection=half_reward needs the update-0 checkpoint "
            "(CHECKPOINT_INIT=true), intermediate ones and the final one; got "
            f"{[Path(path).name for path in snapshots]}"
        )
    half = 0.5 * _snapshot_return(snapshots[-1])
    middle = min(
        snapshots[1:-1], key=lambda path: abs(_snapshot_return(path) - half)
    )
    return [snapshots[0], middle, snapshots[-1]]


def discover_population_checkpoints(config):
    """Find compatible SP snapshots and select a balanced FCP population.

    A population can also be named outright, which is what a best response to a
    single fixed partner needs: there is nothing to discover or balance, just
    one policy to sit opposite. Naming it skips the snapshot search entirely,
    including the minimum size -- a population of one is the point, not a
    shortfall.
    """
    fcp_config = dict(config.get("FCP") or {})
    named = fcp_config.get("population_checkpoints")
    if named:
        paths = [Path(path).expanduser().resolve() for path in named]
        missing = [path for path in paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                "FCP.population_checkpoints names files that do not exist: "
                f"{[str(path) for path in missing]}. Train the partner first."
            )
        return paths

    population_dir = fcp_config.get("population_dir")
    if not population_dir:
        raise ValueError(
            "FCP.population_dir must point to SP checkpoints, or "
            "FCP.population_checkpoints must name the partners outright"
        )
    population_dir = Path(population_dir).expanduser().resolve()
    if not population_dir.is_dir():
        raise FileNotFoundError(f"FCP population directory not found: {population_dir}")

    architecture = _architecture(config)
    layout = config["ENV_KWARGS"]["layout"]
    # the trainer that wrote the partners: ippo (SP populations) or pp (the PP / MEP
    # population trainer, baselines/Population), FCP.population_prefix
    population_prefix = str(fcp_config.get("population_prefix", "ippo"))
    expected_prefix = f"{population_prefix}_{architecture}_overcooked_v3_{layout}_seed"
    # One set of a pool per run (11-03, the family sets): the population is that
    # set's policies only, the save folders named <layout>_<arch>_<set>_seed<k>
    # (experiment_folder). The file names repeat across sets, so a policy is
    # its folder and file identity together.
    pool_maps = (config.get("ENV_KWARGS") or {}).get("pool_maps")
    folder_prefix = None
    if pool_maps:
        maps = pool_maps if isinstance(pool_maps, str) else "+".join(map(str, pool_maps))
        folder_prefix = f"{layout}_{architecture}_{maps}_seed"
    groups = {}
    for path in population_dir.rglob("*.safetensors"):
        match = _FCP_CHECKPOINT_PATTERN.match(path.name)
        if match is None or not path.name.startswith(expected_prefix):
            continue
        if folder_prefix is not None and not path.parent.name.startswith(folder_prefix):
            continue
        groups.setdefault((path.parent.name, match.group("identity")), []).append(path)

    if not groups:
        raise FileNotFoundError(
            f"No {architecture.upper()} SP checkpoints for {layout!r} under "
            f"{population_dir}. Train the FCP population sweep first."
        )

    selection = str(fcp_config.get("selection", "evenly_spaced"))
    snapshots_per_policy = int(fcp_config.get("snapshots_per_policy", 3))
    selected = []
    for identity in sorted(groups):
        snapshots = sorted(groups[identity], key=_snapshot_sort_key)
        if selection == "half_reward":
            selected.extend(_half_reward_snapshots(snapshots))
        elif selection == "evenly_spaced":
            selected.extend(_evenly_spaced(snapshots, snapshots_per_policy))
        else:
            raise ValueError(f"Unknown FCP.selection: {selection!r}")

    max_population_size = fcp_config.get("max_population_size")
    if max_population_size is not None:
        selected = _evenly_spaced(selected, int(max_population_size))
    minimum_population_size = int(fcp_config.get("minimum_population_size", 2))
    if len(selected) < minimum_population_size:
        raise ValueError(
            f"FCP population has {len(selected)} policies; expected at least "
            f"{minimum_population_size}"
        )
    return selected


def load_fcp_population(config):
    """Load selected safetensors checkpoints into one leading population axis."""
    from jaxmarl.wrappers.baselines import load_params

    checkpoint_paths = discover_population_checkpoints(config)
    policies = [load_params(path) for path in checkpoint_paths]
    reference_structure = jax.tree_util.tree_structure(policies[0])
    reference_shapes = [value.shape for value in jax.tree_util.tree_leaves(policies[0])]
    for path, policy in zip(checkpoint_paths[1:], policies[1:]):
        if jax.tree_util.tree_structure(policy) != reference_structure:
            raise ValueError(f"Incompatible parameter tree in {path}")
        shapes = [value.shape for value in jax.tree_util.tree_leaves(policy)]
        if shapes != reference_shapes:
            raise ValueError(f"Incompatible parameter shapes in {path}")
    population = jax.tree.map(lambda *values: jnp.stack(values), *policies)
    return population, checkpoint_paths


def _checkpoint_metadata(config):
    layout_name = config["ENV_KWARGS"]["layout"]
    experiment_name = f"{config['ENV_NAME']}_{layout_name}"
    save_dir = os.path.join(config["SAVES_DIR"], experiment_folder(config))
    return experiment_name, save_dir


def _wandb_metadata(config):
    """Build stable W&B names while keeping Hydra overrides authoritative."""
    algorithm = str(config.get("ALGORITHM", "IPPO"))
    architecture = _architecture(config)
    layout_name = config["ENV_KWARGS"]["layout"]
    condition = layout_name
    # 11-06 (user): no two runs of a project share a name -- a pool run names the maps it trains on.
    pool_maps = config["ENV_KWARGS"].get("pool_maps")
    if pool_maps:
        condition = f"{layout_name}_{pool_maps if isinstance(pool_maps, str) else '+'.join(map(str, pool_maps))}"
    experiment = config.get("EXPERIMENT", "overcooked_v3")
    tags = list(config.get("WANDB_TAGS") or [])
    tags.extend([algorithm, architecture.upper(), "OvercookedV3", experiment])
    tags = list(dict.fromkeys(tags))

    group = str(config.get("WANDB_GROUP") or experiment)
    default_name = f"{_checkpoint_prefix(config)}_{condition}_seed{config['SEED']}"
    name = str(config.get("RUN_NAME") or default_name)
    if _e3t(config):
        return name, group, tags
    if not group.casefold().startswith("fcp"):
        group = f"fcp-{group}"
    if not name.casefold().startswith("fcp"):
        name = f"fcp-{name}"
    return name, group, tags


def _log_final_checkpoint_artifact(config, checkpoint_paths, config_path):
    """Log final checkpoints and their resolved config as one W&B artifact."""
    if not config.get("upload_final_checkpoint", False):
        return None
    if wandb.run is None:
        raise RuntimeError("upload_final_checkpoint requires an active W&B run")
    if not checkpoint_paths:
        raise RuntimeError("No final checkpoints were saved for artifact upload")

    artifact_name = f"fcp-overcooked-v3-{wandb.run.id}-final-checkpoint"
    artifact = wandb.Artifact(
        artifact_name,
        type="checkpoint",
        description="Final Overcooked V3 FCP best-response checkpoint(s).",
        metadata={
            "run_id": wandb.run.id,
            "algorithm": str(config.get("ALGORITHM", "IPPO")),
            "architecture": _architecture(config),
            "layout": config["ENV_KWARGS"]["layout"],
            "seed": int(config["SEED"]),
            "num_seeds": int(config["NUM_SEEDS"]),
            "checkpoint_format": "safetensors",
            "fcp_population_size": int(config["FCP"]["population_size"]),
            "fcp_population_dir": str(config["FCP"]["population_dir"]),
        },
    )
    for checkpoint_path in checkpoint_paths:
        checkpoint_path = Path(checkpoint_path)
        artifact.add_file(str(checkpoint_path), name=checkpoint_path.name)
    if config_path is not None:
        config_path = Path(config_path)
        artifact.add_file(str(config_path), name=config_path.name)

    logged_artifact = wandb.run.log_artifact(artifact, aliases=["final"])
    wandb.run.summary["checkpoint/artifact_name"] = artifact_name
    wandb.run.summary["checkpoint/uploaded"] = True
    print(
        f"[{_timestamp()}] Queued final checkpoint artifact: {artifact_name}:final",
        flush=True,
    )
    return logged_artifact


def _record_final_episode(config, params, video_path):
    """Roll out the final shared policy once, save an MP4, and upload it."""
    from jaxmarl.environments.overcooked_v3.common import OvercookedActionsEnum
    from jaxmarl.viz.overcooked_v3_visualizer import OvercookedV3Visualizer

    max_steps = int(config.get("RECORD_MAX_STEPS", 400))
    fps = int(config.get("RECORD_VIDEO_FPS", 10))
    quality = int(config.get("RECORD_VIDEO_QUALITY", 5))
    if max_steps <= 0:
        raise ValueError("RECORD_MAX_STEPS must be greater than zero")
    if fps <= 0:
        raise ValueError("RECORD_VIDEO_FPS must be greater than zero")
    if not 0 <= quality <= 10:
        raise ValueError("RECORD_VIDEO_QUALITY must be between 0 and 10")

    env_kwargs = dict(config["ENV_KWARGS"])
    env_kwargs["max_steps"] = max_steps
    env = jaxmarl.make(config["ENV_NAME"], **env_kwargs)
    architecture = _architecture(config)
    network_class = ActorCriticRNN if architecture == "rnn" else ActorCriticCNN
    network = network_class(env.action_space(env.agents[0]).n, config=config)

    predicting = _e3t_prediction(config)
    if predicting:
        # 11-27: each seat predicts the other from its own history (both seats are this policy)
        params, predictor_variables = e3p.split_checkpoint(params)
        predictor = e3p.PartnerPredictor()

    @jax.jit
    def select_actions(params, hidden, obs, dones, history=None):
        if history is None:
            hidden, pi, _ = network.apply(params, hidden, (obs, dones))
            return hidden, pi.mode()
        partner = e3p.predict(predictor, predictor_variables, history[0], history[1], obs[0])
        hidden, pi, _ = network.apply(params, hidden, (obs, dones, partner[jnp.newaxis]))
        return hidden, pi.mode()

    env_step = jax.jit(env.step_env)
    key = jax.random.PRNGKey(int(config["SEED"]) + 1_000_000)
    key, reset_key = jax.random.split(key)
    obs, state = env.reset(reset_key)
    hidden = ScannedRNN.initialize_carry(env.num_agents, config["GRU_HIDDEN_DIM"])
    last_done = jnp.zeros((env.num_agents,), dtype=jnp.bool_)
    history = (
        e3p.fresh_history(jnp.stack([obs[agent] for agent in env.agents]))
        if predicting else None
    )

    states = [jax.device_get(state)]
    captions = ["step=0 score=0 actions=-/-"]
    episode_return = 0.0
    episode_length = 0

    for step in range(max_steps):
        obs_batch = jnp.stack([obs[agent] for agent in env.agents])
        hidden, actions = select_actions(
            params,
            hidden,
            obs_batch[jnp.newaxis, :],
            last_done[jnp.newaxis, :],
            history,
        )
        actions = actions.squeeze(0)
        if predicting:  # each seat's history gets its observation and the other seat's action
            history = e3p.push_history(*history, obs_batch, actions[::-1])
        env_actions = {agent: actions[index] for index, agent in enumerate(env.agents)}
        key, step_key = jax.random.split(key)
        obs, state, rewards, dones, _ = env_step(step_key, state, env_actions)

        episode_return += float(rewards[env.agents[0]])
        episode_length = step + 1
        action_names = [
            OvercookedActionsEnum(int(actions[index])).name
            for index in range(env.num_agents)
        ]
        states.append(jax.device_get(state))
        captions.append(
            f"step={episode_length} score={episode_return:g} "
            f"actions={'/'.join(action_names)}"
        )
        last_done = jnp.asarray([dones[agent] for agent in env.agents])
        if bool(dones["__all__"]):
            break

    video_path = Path(video_path)
    video_path.parent.mkdir(parents=True, exist_ok=True)
    visualizer = OvercookedV3Visualizer(
        tile_size=24,
        seconds_per_step=1.0 / fps,
        transition_warning_steps=env.transition_warning_steps,
    )
    visualizer.save_video(
        states,
        filename=str(video_path),
        agent_view_size=env.agent_view_size,
        captions=captions,
        fps=fps,
        quality=quality,
    )

    layout = config["ENV_KWARGS"]["layout"]
    wandb.log(
        {
            "visualization/final_episode": wandb.Video(
                str(video_path),
                format="mp4",
                caption=(
                    f"{layout} | seed={config['SEED']} | "
                    f"return={episode_return:g} | length={episode_length}"
                ),
            ),
            "eval/final_episode_return": episode_return,
            "eval/final_episode_length": episode_length,
        }
    )
    print(
        f"[{_timestamp()}] Saved and logged final episode: {video_path} "
        f"(return={episode_return:.2f}, length={episode_length})",
        flush=True,
    )
    return video_path, episode_return, episode_length


class ScannedRNN(nn.Module):
    @functools.partial(
        nn.scan,
        variable_broadcast="params",
        in_axes=0,
        out_axes=0,
        split_rngs={"params": False},
    )
    @nn.compact
    def __call__(self, carry, x):
        """Applies the module."""
        rnn_state = carry
        ins, resets = x

        new_carry = self.initialize_carry(ins.shape[0], ins.shape[1])

        rnn_state = jnp.where(
            resets[:, np.newaxis],
            new_carry,
            rnn_state,
        )
        new_rnn_state, y = nn.GRUCell(features=ins.shape[1])(rnn_state, ins)
        return new_rnn_state, y

    @staticmethod
    def initialize_carry(batch_size, hidden_size):
        # Use a dummy key since the default state init fn is just zeros.
        cell = nn.GRUCell(features=hidden_size)
        return cell.initialize_carry(jax.random.PRNGKey(0), (batch_size, hidden_size))


class CNN(nn.Module):
    output_size: int = 64
    activation: Callable[..., Any] = nn.relu

    @nn.compact
    def __call__(self, x, train=False, extra=None):
        x = nn.Conv(
            features=128,
            kernel_size=(1, 1),
            kernel_init=orthogonal(jnp.sqrt(2)),
            bias_init=constant(0.0),
        )(x)
        x = self.activation(x)
        x = nn.Conv(
            features=128,
            kernel_size=(1, 1),
            kernel_init=orthogonal(jnp.sqrt(2)),
            bias_init=constant(0.0),
        )(x)
        x = self.activation(x)
        x = nn.Conv(
            features=8,
            kernel_size=(1, 1),
            kernel_init=orthogonal(jnp.sqrt(2)),
            bias_init=constant(0.0),
        )(x)
        x = self.activation(x)

        x = nn.Conv(
            features=16,
            kernel_size=(3, 3),
            kernel_init=orthogonal(jnp.sqrt(2)),
            bias_init=constant(0.0),
        )(x)
        x = self.activation(x)

        x = nn.Conv(
            features=32,
            kernel_size=(3, 3),
            kernel_init=orthogonal(jnp.sqrt(2)),
            bias_init=constant(0.0),
        )(x)
        x = self.activation(x)

        x = nn.Conv(
            features=32,
            kernel_size=(3, 3),
            kernel_init=orthogonal(jnp.sqrt(2)),
            bias_init=constant(0.0),
        )(x)
        x = self.activation(x)

        x = x.reshape((x.shape[0], -1))
        # 11-27, E3T's partner prediction: an extra input (the partner's predicted action distribution) joins the
        # flattened conv features before the last dense layer, as the official E3T code feeds its policy
        if extra is not None:
            x = jnp.concatenate([x, extra.astype(x.dtype)], axis=-1)

        x = nn.Dense(
            features=self.output_size,
            kernel_init=orthogonal(jnp.sqrt(2)),
            bias_init=constant(0.0),
        )(x)
        x = self.activation(x)

        return x


class ActorCriticRNN(nn.Module):
    action_dim: Sequence[int]
    config: Dict

    @nn.compact
    def __call__(self, hidden, x):
        obs, dones = x[0], x[1]
        # 11-27: x = (obs, dones, partner) for an E3T policy with partner prediction (baselines/common/
        # e3t_partner_prediction.py): partner (time, batch, 6) is the predicted partner action distribution
        partner = x[2] if len(x) > 2 else None

        embedding = obs

        if self.config["ACTIVATION"] == "relu":
            activation = nn.relu
        else:
            activation = nn.tanh

        embed_model = CNN(
            output_size=self.config["GRU_HIDDEN_DIM"],
            activation=activation,
        )
        if partner is None:
            embedding = jax.vmap(embed_model)(embedding)
        else:
            embedding = jax.vmap(lambda o, p: embed_model(o, extra=p))(embedding, partner)

        embedding = nn.LayerNorm()(embedding)

        rnn_in = (embedding, dones)
        hidden, embedding = ScannedRNN()(hidden, rnn_in)

        actor_mean = nn.Dense(
            self.config["FC_DIM_SIZE"],
            kernel_init=orthogonal(2),
            bias_init=constant(0.0),
        )(embedding)
        actor_mean = nn.relu(actor_mean)
        actor_mean = nn.Dense(
            self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0)
        )(actor_mean)

        pi = distrax.Categorical(logits=actor_mean)

        critic = nn.Dense(
            self.config["FC_DIM_SIZE"],
            kernel_init=orthogonal(2),
            bias_init=constant(0.0),
        )(embedding)
        critic = nn.relu(critic)
        critic = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(
            critic
        )

        return hidden, pi, jnp.squeeze(critic, axis=-1)


class ActorCriticCNN(nn.Module):
    """Feed-forward CNN policy with the same call signature as the RNN policy."""

    action_dim: Sequence[int]
    config: Dict

    @nn.compact
    def __call__(self, hidden, x):
        obs, _dones = x

        if self.config["ACTIVATION"] == "relu":
            activation = nn.relu
        else:
            activation = nn.tanh

        embedding = jax.vmap(
            CNN(
                output_size=self.config["FC_DIM_SIZE"],
                activation=activation,
            )
        )(obs)

        actor = nn.Dense(
            self.config["FC_DIM_SIZE"],
            kernel_init=orthogonal(2),
            bias_init=constant(0.0),
        )(embedding)
        actor = activation(actor)
        logits = nn.Dense(
            self.action_dim,
            kernel_init=orthogonal(0.01),
            bias_init=constant(0.0),
        )(actor)
        pi = distrax.Categorical(logits=logits)

        critic = nn.Dense(
            self.config["FC_DIM_SIZE"],
            kernel_init=orthogonal(2),
            bias_init=constant(0.0),
        )(embedding)
        critic = activation(critic)
        critic = nn.Dense(
            1,
            kernel_init=orthogonal(1.0),
            bias_init=constant(0.0),
        )(critic)

        return hidden, pi, jnp.squeeze(critic, axis=-1)


class ActorCritic(nn.Module):
    action_dim: Sequence[int]
    activation: str = "tanh"

    @nn.compact
    def __call__(self, x):
        if self.activation == "relu":
            activation = nn.relu
        else:
            activation = nn.tanh

        embedding = CNN(self.activation)(x)

        actor_mean = nn.Dense(
            128, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0)
        )(embedding)
        actor_mean = activation(actor_mean)
        actor_mean = nn.Dense(
            self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0)
        )(embedding)
        pi = distrax.Categorical(logits=actor_mean)

        critic = nn.Dense(
            128, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0)
        )(embedding)
        critic = activation(critic)
        critic = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(
            critic
        )

        return pi, jnp.squeeze(critic, axis=-1)


class Transition(NamedTuple):
    global_done: jnp.ndarray
    done: jnp.ndarray
    action: jnp.ndarray
    value: jnp.ndarray
    reward: jnp.ndarray
    log_prob: jnp.ndarray
    obs: jnp.ndarray
    info: jnp.ndarray
    train_mask: jnp.ndarray
    # E3T with partner prediction (11-27): the partner distribution each actor's policy was fed when it acted (a_hat_p
    # of the ego seat, the random a_hat_e of the copy seat), so the update re-runs the policy on the same input
    policy_input: jnp.ndarray = None


class PredictorStep(NamedTuple):
    """Per actor and step, what the partner predictor is trained on (E3T, 11-27): which observations of the actor's
    own stream (rows of [history at the rollout start, this rollout's observations]) its history slots show, the
    partner actions in those slots, the label (the other seat's action at this step), and the ego seat's prediction
    at acting time (scored for the rollout metrics)."""
    history_index: jnp.ndarray
    history_actions: jnp.ndarray
    label: jnp.ndarray
    ego: jnp.ndarray
    rollout_nll: jnp.ndarray
    rollout_correct: jnp.ndarray


def _masked_mean(values, mask):
    mask = mask.astype(values.dtype)
    count = jnp.maximum(mask.sum(), 1.0)
    return (values * mask).sum() / count


def _masked_normalize(values, mask):
    mean = _masked_mean(values, mask)
    variance = _masked_mean(jnp.square(values - mean), mask)
    return (values - mean) / jnp.sqrt(variance + 1e-8)


def batchify(x: dict, agent_list, num_actors):
    x = jnp.stack([x[a] for a in agent_list])
    return x.reshape((num_actors, -1))


def unbatchify(x: jnp.ndarray, agent_list, num_envs, num_actors):
    x = x.reshape((num_actors, num_envs, -1))
    return {a: x[i] for i, a in enumerate(agent_list)}


def make_train(config):
    env_kwargs = dict(config["ENV_KWARGS"])
    env = jaxmarl.make(config["ENV_NAME"], **env_kwargs)
    architecture = _architecture(config)
    checkpoint_prefix = _checkpoint_prefix(config)
    population_size = int(config["FCP"]["population_size"])
    if population_size < 1:
        raise ValueError("FCP.population_size must be positive")
    e3t = _e3t(config)
    e3t_epsilon = float(config.get("E3T_EPSILON") or 0.0)
    e3t_copy = float(config.get("E3T_COPY", 0.1))
    upd = _upd(config)
    upd_bias_prob = float(config.get("UPD_BIAS_PROB", 0.5))
    upd_alpha = float(config.get("UPD_DIRICHLET", 1.0))
    predicting = _e3t_prediction(config)
    if predicting:
        if not e3t or upd or architecture != "rnn" or env.num_agents != 2:
            raise ValueError("E3T_PARTNER_PREDICTION needs the E3T path (E3T_EPSILON, not UPD), the RNN and two agents")
        if not 0.0 <= e3t_epsilon <= 1.0:
            raise ValueError("E3T_EPSILON must be in [0, 1]")
        pred_epochs = int(config.get("E3T_PRED_EPOCHS") or config["UPDATE_EPOCHS"])
        pred_minibatches = int(config.get("E3T_PRED_MINIBATCHES") or config["NUM_MINIBATCHES"])
        pred_lr = float(config.get("E3T_PRED_LR") or config["LR"])
        if (env.num_agents * config["NUM_ENVS"]) % pred_minibatches:
            raise ValueError("E3T_PRED_MINIBATCHES must divide the number of actors (2 x NUM_ENVS)")
    # Scripted partners beside the checkpoints (11-12, the partner zoo): each name
    # takes as many sampling slots as its weight, after the population's own slots;
    # the weight "population" gives it as many as the whole checkpoint population
    # (each partner type equally likely, user 11-12). Only "random" (a uniform
    # action every step) so far.
    scripted = dict(config["FCP"].get("scripted_partners") or {})
    unknown = set(scripted) - {"random"}
    if unknown:
        raise ValueError(f"Unknown FCP.scripted_partners: {sorted(unknown)}")
    random_weight = scripted.get("random", 0)
    num_random_slots = population_size if random_weight == "population" else int(random_weight)
    num_slots = population_size + num_random_slots
    # MEP stage 2 (Zhao et al. 2023, sec. 3.4; 11-16): partners the learner does worst
    # with are drawn more often, p_i ~ rank(1 / R_i)^beta with R_i an EMA (0.95 per
    # update, as ZSC-Eval) of the learner's sparse return with partner i; beta = 3
    # in the paper (app. D). None keeps the uniform draw of FCP.
    prioritized_beta = config["FCP"].get("prioritized_beta")
    prioritized = prioritized_beta is not None
    # 11-27 (user: MEP as its official code, pbt_model_pool.py:454-622): FCP.priority=official draws a (partner,
    # learner seat) pair -- 2N slots, slot = seat * N + partner -- with p ~ rank(1 / (R + 1e-6), dense)^beta and R
    # the mean sparse return of FCP.priority_eval_games (6) fresh games per slot, measured before training and every
    # FCP.priority_eval_interval updates (default (N + 1) * PPO_RUN_UPDATES: one official iteration, N + 1 PPO runs
    # of PPO_RUN_UPDATES updates; the official population also holds the learner itself). "ema" keeps the 11-16
    # draw above (per partner, ordinal ranks, an EMA of training returns from 0). The draw stays per env and episode.
    # 11-30 (user: the learner itself as a partner slot, as the official code): the official population is agent0 =
    # the learner plus the N loaded partners (pbt_model_pool.py:418-428), so partner index N here is the learner's own
    # current parameters (self-play, its seat trained only) -- 2(N + 1) slots, slot = seat * (N + 1) + partner. Its
    # priority is its own self-play return (official: by an indexing bug, metric_np[0] ends as the last partner's).
    official_priority = prioritized and str(config["FCP"].get("priority", "ema")) == "official"
    if official_priority:
        from baselines.Population.mep_official import make_slot_evaluator, prioritized_probs

        if num_random_slots or e3t or upd:
            raise ValueError("FCP.priority=official is MEP's best response: no scripted partners, E3T or UPD")
        num_partner_slots = population_size + 1  # the loaded partners and the learner itself
        priority_games = int(config["FCP"].get("priority_eval_games", 6))
        priority_interval = int(config["FCP"].get("priority_eval_interval")
                                or num_partner_slots * int(config.get("PPO_RUN_UPDATES", 3)))
        priority_episode = int(config["ENV_KWARGS"].get("max_steps") or env.max_steps)

    def sample_slots(key, slot_returns, shape):
        """FCP.priority=official: (partner index, learner seat) drawn as a pair; partner N is the learner itself."""
        slot = jax.random.choice(key, 2 * num_partner_slots, shape,
                                 p=prioritized_probs(slot_returns, float(prioritized_beta)))
        return slot % num_partner_slots, slot // num_partner_slots

    def sample_partners(key, partner_returns, shape):
        if not prioritized:
            return jax.random.randint(key, shape, 0, num_slots)
        badness = 1.0 / (partner_returns + 1e-6)
        rank = jnp.argsort(jnp.argsort(badness)) + 1.0  # the lowest return ranks highest
        weights = rank ** float(prioritized_beta)
        return jax.random.choice(key, num_slots, shape, p=weights / weights.sum())

    checkpoint_interval = int(config.get("CHECKPOINT_INTERVAL", 0))
    if checkpoint_interval < 0:
        raise ValueError("CHECKPOINT_INTERVAL must be greater than or equal to 0")
    checkpoint_enabled = checkpoint_interval > 0 and config.get("SAVES_DIR") is not None
    if checkpoint_enabled:
        experiment_name, save_dir = _checkpoint_metadata(config)

        def save_intermediate_checkpoint(params, update_step, seed_index, predictor_params=None):
            from jaxmarl.wrappers.baselines import save_params

            if predictor_params is not None:  # E3T with partner prediction: one file, policy and predictor
                params = e3p.join_checkpoint(params, predictor_params)

            update = int(update_step)
            vmap_index = int(seed_index)
            checkpoint_path = os.path.join(
                save_dir,
                f"{checkpoint_prefix}_{experiment_name}_seed{config['SEED']}_"
                f"vmap{vmap_index}_update{update:06d}.safetensors",
            )
            save_params(params, checkpoint_path)
            print(
                f"[{_timestamp()}] Saved intermediate checkpoint: {checkpoint_path}",
                flush=True,
            )

    config["NUM_ACTORS"] = env.num_agents * config["NUM_ENVS"]
    config["NUM_UPDATES"] = (
        config["TOTAL_TIMESTEPS"] // config["NUM_STEPS"] // config["NUM_ENVS"]
    )
    config["MINIBATCH_SIZE"] = (
        config["NUM_ACTORS"] * config["NUM_STEPS"] // config["NUM_MINIBATCHES"]
    )

    env = LogWrapper(env, replace_info=False)

    def create_learning_rate_fn():
        base_learning_rate = config["LR"]

        lr_warmup = config["LR_WARMUP"]
        update_steps = config["NUM_UPDATES"]
        warmup_steps = int(lr_warmup * update_steps)

        steps_per_epoch = config["NUM_MINIBATCHES"] * config["UPDATE_EPOCHS"]

        warmup_fn = optax.linear_schedule(
            init_value=0.0,
            end_value=base_learning_rate,
            transition_steps=warmup_steps * steps_per_epoch,
        )
        cosine_epochs = max(update_steps - warmup_steps, 1)

        print(f"[{_timestamp()}] Update steps: {update_steps}")
        print(f"[{_timestamp()}] Warmup epochs: {warmup_steps}")
        print(f"[{_timestamp()}] Cosine epochs: {cosine_epochs}")

        cosine_fn = optax.cosine_decay_schedule(
            init_value=base_learning_rate, decay_steps=cosine_epochs * steps_per_epoch
        )
        schedule_fn = optax.join_schedules(
            schedules=[warmup_fn, cosine_fn],
            boundaries=[warmup_steps * steps_per_epoch],
        )
        return schedule_fn

    rew_shaping_anneal = optax.linear_schedule(
        init_value=1.0, end_value=0.0, transition_steps=config["REW_SHAPING_HORIZON"]
    )

    def train(rng, seed_index, population_params):
        # INIT NETWORK
        network_class = ActorCriticRNN if architecture == "rnn" else ActorCriticCNN
        network = network_class(env.action_space(env.agents[0]).n, config=config)

        rng, _rng = jax.random.split(rng)
        init_x = (
            jnp.zeros(
                (
                    1,
                    config["NUM_ENVS"],
                    *env.observation_space(env.agents[0]).shape,
                )
            ),
            jnp.zeros((1, config["NUM_ENVS"])),
        )
        if predicting:  # the policy's third input, the partner's (predicted) action distribution
            init_x = (*init_x, jnp.zeros((1, config["NUM_ENVS"], e3p.NUM_ACTIONS)))
        init_hstate = ScannedRNN.initialize_carry(
            config["NUM_ENVS"], config["GRU_HIDDEN_DIM"]
        )

        network_params = network.init(_rng, init_hstate, init_x)
        population_leaves = jax.tree_util.tree_leaves(population_params)
        network_leaves = jax.tree_util.tree_leaves(network_params)
        if not e3t and len(population_leaves) != len(network_leaves):
            raise ValueError("FCP population parameter tree does not match the actor")
        for population_leaf, network_leaf in zip(population_leaves, network_leaves):
            if not e3t and population_leaf.shape != (population_size, *network_leaf.shape):
                raise ValueError(
                    "FCP population parameter shapes do not match the configured actor"
                )
        if config["ANNEAL_LR"]:
            learning_rate_fn = create_learning_rate_fn()
            tx = optax.chain(
                optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
                optax.adam(learning_rate_fn, eps=1e-5),
            )
        else:
            learning_rate_fn = optax.constant_schedule(config["LR"])
            tx = optax.chain(
                optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
                optax.adam(learning_rate_fn, eps=1e-5),
            )
        train_state = TrainState.create(
            apply_fn=network.apply,
            params=network_params,
            tx=tx,
        )

        # INIT ENV
        rng, _rng = jax.random.split(rng)
        reset_rng = jax.random.split(_rng, config["NUM_ENVS"])
        obsv, env_state = jax.vmap(env.reset, in_axes=(0,))(reset_rng)
        init_hstate = ScannedRNN.initialize_carry(
            config["NUM_ACTORS"], config["GRU_HIDDEN_DIM"]
        )
        init_population_hstate = ScannedRNN.initialize_carry(
            config["NUM_ACTORS"], config["GRU_HIDDEN_DIM"]
        )
        rng, train_agent_rng, population_rng = jax.random.split(rng, 3)
        init_train_agent_indices = jax.random.randint(
            train_agent_rng,
            (config["NUM_ENVS"],),
            0,
            env.num_agents,
        )
        init_partner_returns = jnp.zeros((num_slots,))
        if official_priority:
            # the learner's games with every partner in each seat before training (pbt_model_pool.py:454-498)
            evaluate_slots = make_slot_evaluator(env, network, population_params, population_size, priority_games,
                                                 priority_episode, include_self=True)
            rng, eval_rng = jax.random.split(rng)
            init_partner_returns = evaluate_slots(train_state.params, eval_rng)
        num_actions = env.action_space(env.agents[0]).n

        def draw_upd(key):
            """eps and the random policy's log-probabilities for each env's next episode."""
            k_eps, k_bias, k_m = jax.random.split(key, 3)
            eps = jax.random.uniform(k_eps, (config["NUM_ENVS"],))
            biased = jax.random.uniform(k_bias, (config["NUM_ENVS"],)) < upd_bias_prob
            m = jax.random.dirichlet(k_m, jnp.full((num_actions,), upd_alpha), (config["NUM_ENVS"],))
            m = jnp.where(biased[:, None], m, 1.0 / num_actions)
            return eps, jnp.log(m + 1e-12)

        rng, upd_rng = jax.random.split(rng)
        init_upd = draw_upd(upd_rng)
        if official_priority:
            init_population_indices, init_train_agent_indices = sample_slots(
                population_rng, init_partner_returns, (config["NUM_ENVS"],)
            )
        else:
            init_population_indices = sample_partners(
                population_rng, init_partner_returns, (config["NUM_ENVS"],)
            )

        def _make_train_mask(train_agent_indices):
            agent_indices = jnp.arange(env.num_agents)[:, jnp.newaxis]
            return (agent_indices == train_agent_indices[jnp.newaxis, :]).reshape(-1)

        obs_shape = env.observation_space(env.agents[0]).shape
        num_steps, num_actors = config["NUM_STEPS"], config["NUM_ACTORS"]
        if predicting:
            # E3T's partner predictor (11-27): its own Adam (no clipping, eps 1e-5, constant LR: official code), and
            # per actor the history of (own observation, other seat's action) pairs, fresh at the start
            predictor = e3p.PartnerPredictor()
            rng, predictor_rng = jax.random.split(rng)
            predictor_state = TrainState.create(
                apply_fn=predictor.apply,
                params=e3p.init_variables(predictor_rng, obs_shape, predictor),
                tx=optax.adam(pred_lr, eps=1e-5),
            )
            init_history = e3p.fresh_history(
                jnp.stack([obsv[a] for a in env.agents]).reshape(-1, *obs_shape)
            )
            # predictor carry: (train state, history observations (actors, k, ...), history actions (actors, k))
            init_predictor_carry = (predictor_state, *init_history)
        else:
            init_predictor_carry = jnp.zeros(())

        def _partner_inputs(predictor_params, history_obs, history_actions, obs_batch, ego_mask, key):
            """Each actor's partner distribution: the ego seat's prediction from its history, a random one for the
            copy seat (computed for the ego actors only, one per env)."""
            ego_actor = jnp.argmax(ego_mask.reshape(env.num_agents, -1), axis=0) * config["NUM_ENVS"] + jnp.arange(
                config["NUM_ENVS"]
            )
            ego_prediction = e3p.predict(
                predictor,
                predictor_params,
                history_obs[ego_actor],
                history_actions[ego_actor],
                obs_batch[ego_actor],
            )
            predicted = jnp.zeros((num_actors, e3p.NUM_ACTIONS)).at[ego_actor].set(ego_prediction)
            random_input = e3p.random_action_distribution(key, num_actors)
            return jnp.where(ego_mask[:, None], predicted, random_input)

        def _other_seat(values):
            """Per actor, the value of the other seat of its env (actors are agent-major, two agents)."""
            return jnp.roll(values, config["NUM_ENVS"], axis=0)

        def _train_predictor(predictor_state, start_history_obs, traj_obs, steps, key):
            """Cross-entropy on every actor's (history, current observation) -> the other seat's action, E3T_PRED_EPOCHS
            passes over the batch in E3T_PRED_MINIBATCHES minibatches of actors."""
            return e3p.train_epochs(
                predictor,
                predictor_state,
                start_history_obs,
                traj_obs,
                steps.history_index,
                steps.history_actions,
                steps.label,
                key,
                pred_epochs,
                pred_minibatches,
            )

        def _compute_population_actions(
            population_indices,
            population_hstate,
            obs_batch,
            last_done,
            action_rng,
            partners=None,
        ):
            # partners: FCP.priority=official's population with the learner appended (index population_size)
            actor_population_indices = jnp.tile(population_indices, env.num_agents)
            action_rngs = jax.random.split(action_rng, config["NUM_ACTORS"])
            last_partner = population_size - 1 if partners is None else population_size
            partners = population_params if partners is None else partners

            def _compute_one(policy_index, hidden, obs, done, key):
                params = jax.tree.map(
                    lambda values: values[jnp.minimum(policy_index, last_partner)],
                    partners,
                )
                next_hidden, pi, _ = network.apply(
                    params,
                    hidden[jnp.newaxis, :],
                    (
                        obs[jnp.newaxis, jnp.newaxis, ...],
                        done[jnp.newaxis, jnp.newaxis],
                    ),
                )
                key, random_key = jax.random.split(key)
                action = pi.sample(seed=key).squeeze()
                # a slot past the checkpoints is the random partner (none with FCP.priority=official, whose index
                # population_size is the learner itself)
                random_action = jax.random.randint(random_key, (), 0, pi.logits.shape[-1])
                if not official_priority:
                    action = jnp.where(policy_index >= population_size, random_action, action)
                return next_hidden.squeeze(0), action

            return jax.vmap(_compute_one)(
                actor_population_indices,
                population_hstate,
                obs_batch,
                last_done,
                action_rngs,
            )

        # TRAIN LOOP
        def _update_step(runner_state, unused):
            # FCP.priority=official: the learner as it starts this rollout is the self-play partner (index
            # population_size); its parameters stay fixed during the rollout, so it is the live learner (11-30)
            rollout_partners = (
                jax.tree.map(
                    lambda population, own: jnp.concatenate([population, own[jnp.newaxis]]),
                    population_params,
                    runner_state[0].params,
                )
                if official_priority
                else None
            )

            # COLLECT TRAJECTORIES
            def _env_step(runner_state, step_index):
                (
                    train_state,
                    env_state,
                    last_obs,
                    last_done,
                    update_step,
                    hstate,
                    population_hstate,
                    train_agent_indices,
                    population_indices,
                    rng,
                    partner_params,
                    partner_returns,
                    upd_state,
                    predictor_carry,
                ) = runner_state

                # SELECT ACTION
                rng, policy_rng, population_action_rng = jax.random.split(rng, 3)

                # obs_batch = batchify(last_obs, env.agents, config["NUM_ACTORS"])
                obs_batch = jnp.stack([last_obs[a] for a in env.agents]).reshape(
                    -1, *env.observation_space(env.agents[0]).shape
                )
                ac_in = (
                    obs_batch[np.newaxis, :],
                    last_done[np.newaxis, :],
                )
                if predicting:
                    # the ego seat's a_hat_p from its history, a random a_hat_e for the copy seat (11-27)
                    predictor_state, history_obs, history_actions, history_index = predictor_carry
                    rng, input_rng = jax.random.split(rng)
                    ego_mask = _make_train_mask(train_agent_indices)
                    policy_input = _partner_inputs(
                        predictor_state.params, history_obs, history_actions, obs_batch, ego_mask, input_rng
                    )
                    ac_in = (*ac_in, policy_input[np.newaxis, :])

                hstate, pi, value = network.apply(train_state.params, hstate, ac_in)
                policy_action = pi.sample(seed=policy_rng).squeeze(0)
                log_prob = pi.log_prob(policy_action[jnp.newaxis, :]).squeeze(0)
                if predicting:
                    # the copy seat: soft copy fed a_hat_e, mixed with a uniform random policy (E3T eq. 5); its
                    # behaviour log-probability is the mixture's, (1 - eps) pi_copy(a | s, a_hat_e) + eps / |A|
                    sample_rng, mix_rng, random_rng = jax.random.split(population_action_rng, 3)
                    population_hstate, partner_pi, _ = network.apply(
                        partner_params, population_hstate, ac_in
                    )
                    population_action = partner_pi.sample(seed=sample_rng).squeeze(0)
                    random_action = jax.random.randint(
                        random_rng, population_action.shape, 0, partner_pi.logits.shape[-1]
                    )
                    population_action = jnp.where(
                        jax.random.uniform(mix_rng, population_action.shape) < e3t_epsilon,
                        random_action,
                        population_action,
                    )
                    partner_probs = jax.nn.softmax(partner_pi.logits.squeeze(0), axis=-1)
                    mixture = (1.0 - e3t_epsilon) * jnp.take_along_axis(
                        partner_probs, population_action[:, None], axis=-1
                    ).squeeze(-1) + e3t_epsilon / partner_probs.shape[-1]
                    action = jnp.where(ego_mask, policy_action, population_action)
                    log_prob = jnp.where(
                        ego_mask,
                        pi.log_prob(action[jnp.newaxis, :]).squeeze(0),
                        jnp.log(mixture),
                    )
                elif e3t:
                    # the partner: the learner itself, mixed with a random policy
                    sample_rng, mix_rng, random_rng = jax.random.split(population_action_rng, 3)
                    population_hstate, partner_pi, _ = network.apply(
                        partner_params, population_hstate, ac_in
                    )
                    population_action = partner_pi.sample(seed=sample_rng).squeeze(0)
                    if upd:
                        # per-actor copies of the env's draws (actors are agent-major)
                        eps = jnp.tile(upd_state[0], env.num_agents)
                        logm = jnp.tile(upd_state[1], (env.num_agents, 1))
                        random_action = jax.random.categorical(random_rng, logm)
                    else:
                        eps = e3t_epsilon
                        random_action = jax.random.randint(
                            random_rng, population_action.shape, 0, partner_pi.logits.shape[-1]
                        )
                    population_action = jnp.where(
                        jax.random.uniform(mix_rng, population_action.shape) < eps,
                        random_action,
                        population_action,
                    )
                else:
                    population_hstate, population_action = _compute_population_actions(
                        population_indices,
                        population_hstate,
                        obs_batch,
                        last_done,
                        population_action_rng,
                        rollout_partners,
                    )
                train_mask = _make_train_mask(train_agent_indices)
                if predicting:  # both seats are trained (11-27)
                    train_mask = jnp.ones_like(train_mask)
                else:
                    action = jnp.where(train_mask, policy_action, population_action)
                env_act = unbatchify(
                    action, env.agents, config["NUM_ENVS"], env.num_agents
                )

                env_act = {k: v.flatten() for k, v in env_act.items()}

                # STEP ENV
                rng, _rng = jax.random.split(rng)
                rng_step = jax.random.split(_rng, config["NUM_ENVS"])

                obsv, env_state, reward, done, info = jax.vmap(
                    env.step, in_axes=(0, 0, 0)
                )(rng_step, env_state, env_act)
                original_reward = jnp.array([reward[a] for a in env.agents])

                current_timestep = (
                    update_step * config["NUM_STEPS"] * config["NUM_ENVS"]
                )
                anneal_factor = rew_shaping_anneal(current_timestep)
                reward = jax.tree.map(
                    lambda x, y: x + y * anneal_factor, reward, info["shaped_reward"]
                )

                shaped_reward = jnp.array(
                    [info["shaped_reward"][a] for a in env.agents]
                )
                combined_reward = jnp.array([reward[a] for a in env.agents])

                info["shaped_reward"] = shaped_reward
                info["original_reward"] = original_reward
                info["anneal_factor"] = jnp.full_like(shaped_reward, anneal_factor)
                info["combined_reward"] = combined_reward
                info["fcp_population_index"] = jnp.tile(
                    population_indices, (env.num_agents, 1)
                )
                info["fcp_train_agent"] = jnp.tile(
                    train_agent_indices, (env.num_agents, 1)
                )

                # The env reports per-agent sparse rewards as a dict for the
                # evaluator; stack it like shaped_reward so the batch reshape
                # below sees one array per agent, not one array per env.
                if "individual_reward" in info:
                    info["individual_reward"] = jnp.array(
                        [info["individual_reward"][agent] for agent in env.agents]
                    )
                info = jax.tree.map(lambda x: x.reshape((config["NUM_ACTORS"])), info)
                done_batch = batchify(done, env.agents, config["NUM_ACTORS"]).squeeze()
                rng, train_agent_rng, population_rng = jax.random.split(rng, 3)
                sampled_train_agents = jax.random.randint(
                    train_agent_rng,
                    (config["NUM_ENVS"],),
                    0,
                    env.num_agents,
                )
                if official_priority:
                    sampled_population, sampled_train_agents = sample_slots(
                        population_rng, partner_returns, (config["NUM_ENVS"],)
                    )
                else:
                    sampled_population = sample_partners(
                        population_rng, partner_returns, (config["NUM_ENVS"],)
                    )
                next_train_agent_indices = jnp.where(
                    done["__all__"], sampled_train_agents, train_agent_indices
                )
                next_population_indices = jnp.where(
                    done["__all__"], sampled_population, population_indices
                )
                if upd:
                    rng, upd_rng = jax.random.split(rng)
                    fresh = draw_upd(upd_rng)
                    upd_state = (
                        jnp.where(done["__all__"], fresh[0], upd_state[0]),
                        jnp.where(done["__all__"][:, None], fresh[1], upd_state[1]),
                    )
                transition = Transition(
                    jnp.tile(done["__all__"], env.num_agents),
                    last_done,
                    action,
                    value.squeeze(),
                    batchify(reward, env.agents, config["NUM_ACTORS"]).squeeze(),
                    log_prob,
                    obs_batch,
                    info,
                    train_mask,
                    policy_input if predicting else None,
                )
                if predicting:
                    # what the predictor learns from at this step, then the histories move on: each actor's own
                    # observation and its partner's executed action; a finished episode starts the next one from a
                    # fresh history (its first observation repeated, stay), the ego seat drawn anew
                    label = _other_seat(action)
                    ego_nll = -jnp.log(
                        jnp.take_along_axis(policy_input, label[:, None], axis=-1).squeeze(-1) + 1e-8
                    )
                    predictor_step = PredictorStep(
                        history_index,
                        history_actions,
                        label,
                        ego_mask,
                        ego_nll,
                        (jnp.argmax(policy_input, axis=-1) == label).astype(jnp.float32),
                    )
                    history_obs, history_actions, history_index = e3p.advance_history(
                        history_obs,
                        history_actions,
                        history_index,
                        obs_batch,
                        label,
                        step_index + e3p.HISTORY,
                        done_batch,
                        jnp.stack([obsv[a] for a in env.agents]).reshape(-1, *obs_shape),
                    )
                    predictor_carry = (predictor_state, history_obs, history_actions, history_index)
                runner_state = (
                    train_state,
                    env_state,
                    obsv,
                    done_batch,
                    update_step,
                    hstate,
                    population_hstate,
                    next_train_agent_indices,
                    next_population_indices,
                    rng,
                    partner_params,
                    partner_returns,
                    upd_state,
                    predictor_carry,
                )
                if predicting:
                    return runner_state, (transition, predictor_step)
                return runner_state, transition

            initial_hstate = runner_state[5]
            if predicting:
                # history slots index each actor's stream [history at the rollout start (k rows), this rollout's
                # observations]: at the start they are the first k rows
                predictor_state, history_obs, history_actions = runner_state[13][:3]
                start_history_obs = history_obs
                runner_state = (
                    *runner_state[:13],
                    (
                        predictor_state,
                        history_obs,
                        history_actions,
                        e3p.start_index(num_actors),
                    ),
                )
                runner_state, (traj_batch, predictor_steps) = jax.lax.scan(
                    _env_step, runner_state, jnp.arange(num_steps)
                )
            else:
                runner_state, traj_batch = jax.lax.scan(
                    _env_step, runner_state, None, config["NUM_STEPS"]
                )

            # CALCULATE ADVANTAGE
            (
                train_state,
                env_state,
                last_obs,
                last_done,
                update_step,
                hstate,
                population_hstate,
                train_agent_indices,
                population_indices,
                rng,
                partner_params,
                partner_returns,
                upd_state,
                predictor_carry,
            ) = runner_state
            last_obs_batch = jnp.stack([last_obs[a] for a in env.agents]).reshape(
                -1, *env.observation_space(env.agents[0]).shape
            )
            ac_in = (
                last_obs_batch[np.newaxis, :],
                last_done[np.newaxis, :],
            )
            if predicting:  # the bootstrap value sees the inputs its seat would act on next
                predictor_state, history_obs, history_actions, _ = predictor_carry
                predictor_carry = (predictor_state, history_obs, history_actions)
                rng, input_rng = jax.random.split(rng)
                last_input = _partner_inputs(
                    predictor_state.params,
                    history_obs,
                    history_actions,
                    last_obs_batch,
                    _make_train_mask(train_agent_indices),
                    input_rng,
                )
                ac_in = (*ac_in, last_input[np.newaxis, :])
            _, _, last_val = network.apply(train_state.params, hstate, ac_in)
            last_val = last_val.squeeze()

            def _calculate_gae(traj_batch, last_val):
                def _get_advantages(gae_and_next_value, transition):
                    gae, next_value = gae_and_next_value
                    done, value, reward = (
                        transition.global_done,
                        transition.value,
                        transition.reward,
                    )
                    delta = reward + config["GAMMA"] * next_value * (1 - done) - value
                    gae = (
                        delta
                        + config["GAMMA"] * config["GAE_LAMBDA"] * (1 - done) * gae
                    )
                    return (gae, value), gae

                _, advantages = jax.lax.scan(
                    _get_advantages,
                    (jnp.zeros_like(last_val), last_val),
                    traj_batch,
                    reverse=True,
                    unroll=16,
                )
                return advantages, advantages + traj_batch.value

            advantages, targets = _calculate_gae(traj_batch, last_val)

            # UPDATE NETWORK
            def _update_epoch(update_state, unused):
                def _update_minbatch(train_state, batch_info):
                    init_hstate, traj_batch, advantages, targets = batch_info

                    def _loss_fn(params, init_hstate, traj_batch, gae, targets):
                        train_mask = jax.lax.stop_gradient(traj_batch.train_mask)
                        # RERUN NETWORK
                        inputs = (traj_batch.obs, traj_batch.done)
                        if traj_batch.policy_input is not None:  # E3T with partner prediction: same inputs as acting
                            inputs = (*inputs, traj_batch.policy_input)
                        _, pi, value = network.apply(
                            params,
                            init_hstate.squeeze(),
                            inputs,
                        )

                        log_prob = pi.log_prob(traj_batch.action)

                        # CALCULATE VALUE LOSS
                        value_pred_clipped = traj_batch.value + (
                            value - traj_batch.value
                        ).clip(-config["CLIP_EPS"], config["CLIP_EPS"])
                        value_losses = jnp.square(value - targets)
                        value_losses_clipped = jnp.square(value_pred_clipped - targets)
                        value_loss = 0.5 * _masked_mean(
                            jnp.maximum(value_losses, value_losses_clipped),
                            train_mask,
                        )

                        # CALCULATE ACTOR LOSS
                        ratio = jnp.exp(log_prob - traj_batch.log_prob)
                        gae = _masked_normalize(gae, train_mask)
                        loss_actor1 = ratio * gae
                        loss_actor2 = (
                            jnp.clip(
                                ratio,
                                1.0 - config["CLIP_EPS"],
                                1.0 + config["CLIP_EPS"],
                            )
                            * gae
                        )
                        loss_actor = -jnp.minimum(loss_actor1, loss_actor2)
                        loss_actor = _masked_mean(loss_actor, train_mask)
                        entropy = _masked_mean(pi.entropy(), train_mask)

                        total_loss = (
                            loss_actor
                            + config["VF_COEF"] * value_loss
                            - config["ENT_COEF"] * entropy
                        )
                        return total_loss, (value_loss, loss_actor, entropy)

                    grad_fn = jax.value_and_grad(_loss_fn, has_aux=True)
                    total_loss, grads = grad_fn(
                        train_state.params, init_hstate, traj_batch, advantages, targets
                    )
                    train_state = train_state.apply_gradients(grads=grads)
                    return train_state, total_loss

                train_state, init_hstate, traj_batch, advantages, targets, rng = (
                    update_state
                )
                rng, _rng = jax.random.split(rng)

                init_hstate = jnp.reshape(init_hstate, (1, config["NUM_ACTORS"], -1))
                batch = (
                    init_hstate,
                    traj_batch,
                    advantages.squeeze(),
                    targets.squeeze(),
                )
                permutation = jax.random.permutation(_rng, config["NUM_ACTORS"])

                shuffled_batch = jax.tree.map(
                    lambda x: jnp.take(x, permutation, axis=1), batch
                )

                minibatches = jax.tree.map(
                    lambda x: jnp.swapaxes(
                        jnp.reshape(
                            x,
                            [x.shape[0], config["NUM_MINIBATCHES"], -1]
                            + list(x.shape[2:]),
                        ),
                        1,
                        0,
                    ),
                    shuffled_batch,
                )

                train_state, total_loss = jax.lax.scan(
                    _update_minbatch, train_state, minibatches
                )
                update_state = (
                    train_state,
                    init_hstate.squeeze(),
                    traj_batch,
                    advantages,
                    targets,
                    rng,
                )
                return update_state, total_loss

            if predicting:
                # the partner predictor first (official order), on this batch, apart from the policy (11-27)
                rng, predictor_rng = jax.random.split(rng)
                predictor_state, predictor_loss, predictor_accuracy = _train_predictor(
                    predictor_carry[0], start_history_obs, traj_batch.obs, predictor_steps, predictor_rng
                )
                predictor_carry = (predictor_state, *predictor_carry[1:])

            update_state = (
                train_state,
                initial_hstate,
                traj_batch,
                advantages,
                targets,
                rng,
            )
            update_state, loss_info = jax.lax.scan(
                _update_epoch, update_state, None, config["UPDATE_EPOCHS"]
            )
            train_state = update_state[0]
            total_loss, (value_loss, actor_loss, entropy) = loss_info
            metric = {
                **traj_batch.info,
                "layout_index": traj_batch.info["layout_index"][-1],
                "recipe_changed": traj_batch.info["recipe_changed"][-1],
                "recipe_onion_count": traj_batch.info["recipe_onion_count"][-1],
                "recipe_tomato_count": traj_batch.info["recipe_tomato_count"][-1],
                "legacy_recipe_deliveries_remaining": traj_batch.info[
                    "legacy_recipe_deliveries_remaining"
                ][-1],
                "steps_until_layout_change": traj_batch.info[
                    "steps_until_layout_change"
                ][-1],
                "transition_countdown": traj_batch.info["transition_countdown"][-1],
                "layout_change_tile_count": traj_batch.info["layout_change_tile_count"][
                    -1
                ],
                "wall_tile_count": traj_batch.info["wall_tile_count"][-1],
                "ingredient_pile_count": traj_batch.info["ingredient_pile_count"][-1],
                "left_workload_tile_count": traj_batch.info["left_workload_tile_count"][
                    -1
                ],
                "right_workload_tile_count": traj_batch.info[
                    "right_workload_tile_count"
                ][-1],
                "left_ingredient_pile_count": traj_batch.info[
                    "left_ingredient_pile_count"
                ][-1],
                "right_ingredient_pile_count": traj_batch.info[
                    "right_ingredient_pile_count"
                ][-1],
                "total_loss": total_loss,
                "value_loss": value_loss,
                "actor_loss": actor_loss,
                "entropy": entropy,
                "learning_rate": jnp.asarray(learning_rate_fn(
                    update_step * config["NUM_MINIBATCHES"] * config["UPDATE_EPOCHS"]
                )),
                "layout_change_events": (
                    traj_batch.info["layout_changed"].sum() / env.num_agents
                ),
                "recipe_change_events": (
                    traj_batch.info["recipe_changed"].sum() / env.num_agents
                ),
            }
            if predicting:
                ego = predictor_steps.ego.astype(jnp.float32)
                metric.update(
                    predictor_loss=predictor_loss,
                    predictor_accuracy=predictor_accuracy,
                    predictor_rollout_ce=(predictor_steps.rollout_nll * ego).sum() / ego.sum(),
                    predictor_rollout_accuracy=(predictor_steps.rollout_correct * ego).sum() / ego.sum(),
                    ppo_samples=traj_batch.train_mask.sum().astype(jnp.float32),
                )
            rng = update_state[-1]

            def callback(metric):
                wandb.log(_prefixed_wandb_metrics(metric))
                update = int(metric["update_step"])
                log_interval = int(config.get("LOG_INTERVAL", 10))
                if (
                    update == 1
                    or update % log_interval == 0
                    or update == config["NUM_UPDATES"]
                ):
                    env_step = int(metric["env_step"])
                    progress = 100.0 * update / config["NUM_UPDATES"]
                    sparse_episode_return = float(metric["returned_episode_returns"])
                    sparse_step_reward = float(metric["original_reward"])
                    print(
                        f"[{_timestamp()}] "
                        f"update={update}/{config['NUM_UPDATES']} "
                        f"env_step={env_step} progress={progress:.1f}% "
                        f"sparse_episode_return={sparse_episode_return:.2f} "
                        f"sparse_step_reward={sparse_step_reward:.4f}"
                        + (
                            f" predictor_loss={float(metric['predictor_loss']):.4f}"
                            f" predictor_accuracy={float(metric['predictor_accuracy']):.3f}"
                            f" predictor_rollout_accuracy={float(metric['predictor_rollout_accuracy']):.3f}"
                            if "predictor_loss" in metric else ""
                        ),
                        flush=True,
                    )

            update_step = update_step + 1
            metric = jax.tree.map(lambda x: x.mean(), metric)
            metric["update_step"] = update_step
            metric["env_step"] = update_step * config["NUM_STEPS"] * config["NUM_ENVS"]
            jax.debug.callback(callback, metric)

            if checkpoint_enabled:
                should_save = jnp.logical_and(
                    update_step % checkpoint_interval == 0,
                    update_step < config["NUM_UPDATES"],
                )

                def checkpoint_branch(_):
                    jax.debug.callback(
                        save_intermediate_checkpoint,
                        train_state.params,
                        update_step,
                        seed_index,
                        predictor_carry[0].params if predicting else None,
                        ordered=True,
                    )
                    return jnp.int32(0)

                jax.lax.cond(
                    should_save,
                    checkpoint_branch,
                    lambda _: jnp.int32(0),
                    operand=None,
                )

            if official_priority:
                # fresh games every official iteration (pbt_model_pool.py:564-622)
                rng, eval_rng = jax.random.split(rng)
                partner_returns = jax.lax.cond(
                    update_step % priority_interval == 0,
                    lambda: evaluate_slots(train_state.params, eval_rng),
                    lambda: partner_returns,
                )
            elif prioritized:
                # this update's finished episodes, per partner, once per env: the
                # LogWrapper fields come env-major (env, agent), the partner index
                # agent-major (agent, env)
                steps = traj_batch.info["returned_episode"].shape[0]
                ended = traj_batch.info["returned_episode"].reshape(steps, config["NUM_ENVS"], -1)[..., 0]
                ret = traj_batch.info["returned_episode_returns"].reshape(steps, config["NUM_ENVS"], -1)[..., 0]
                who = traj_batch.info["fcp_population_index"][:, : config["NUM_ENVS"]].astype(jnp.int32)
                total = jax.ops.segment_sum((ret * ended).reshape(-1), who.reshape(-1), num_slots)
                count = jax.ops.segment_sum(ended.reshape(-1).astype(jnp.float32), who.reshape(-1), num_slots)
                partner_returns = jnp.where(
                    count > 0,
                    0.95 * partner_returns + 0.05 * total / jnp.maximum(count, 1.0),
                    partner_returns,
                )
            if e3t:
                # the partner follows the learner as a soft copy (E3T code / ZSC-Eval: alpha 0.1 per update)
                partner_params = jax.tree.map(
                    lambda partner, ego: partner * (1.0 - e3t_copy) + ego * e3t_copy,
                    partner_params,
                    train_state.params,
                )
            runner_state = (
                train_state,
                env_state,
                last_obs,
                last_done,
                update_step,
                hstate,
                population_hstate,
                train_agent_indices,
                population_indices,
                rng,
                partner_params,
                partner_returns,
                upd_state,
                predictor_carry,
            )
            return runner_state, metric

        rng, _rng = jax.random.split(rng)
        runner_state = (
            train_state,
            env_state,
            obsv,
            jnp.zeros((config["NUM_ACTORS"]), dtype=bool),
            0,
            init_hstate,
            init_population_hstate,
            init_train_agent_indices,
            init_population_indices,
            _rng,
            network_params if e3t else jnp.zeros(()),
            init_partner_returns,
            init_upd,
            init_predictor_carry,
        )
        runner_state, metric = jax.lax.scan(
            _update_step, runner_state, None, config["NUM_UPDATES"]
        )
        return {"runner_state": runner_state, "metrics": metric}

    return train


def run(config):
    config = OmegaConf.to_container(config, resolve=True)
    requested_wandb_mode = str(config.get("wandb_mode", "online")).lower()
    config["wandb_mode"] = _resolve_wandb_mode(config)
    if requested_wandb_mode == "online" and config["wandb_mode"] == "offline":
        print(
            f"[{_timestamp()}] WANDB_API_KEY is not set; using offline W&B mode",
            flush=True,
        )

    layout_name = config["ENV_KWARGS"]["layout"]
    num_seeds = config["NUM_SEEDS"]
    architecture = _architecture(config)
    checkpoint_prefix = _checkpoint_prefix(config)
    if _e3t(config):
        # no frozen partners: the learner plays its own mixed copy
        population_params, population_checkpoints = jnp.zeros(()), []
        config["FCP"]["population_size"] = 1
        config["FCP"]["selected_checkpoints"] = []
        if _upd(config):
            print(f"[{_timestamp()}] UPD: partner = own policy mixed with a random one, eps ~ U(0,1), "
                  f"bias prob {config.get('UPD_BIAS_PROB', 0.5)}", flush=True)
        elif _e3t_prediction(config):
            print(f"[{_timestamp()}] E3T with partner prediction: partner = own soft copy fed a random a_hat_e, "
                  f"epsilon {config['E3T_EPSILON']}, both seats trained", flush=True)
        else:
            print(f"[{_timestamp()}] E3T: partner = own policy, epsilon {config['E3T_EPSILON']}", flush=True)
    else:
        population_params, population_checkpoints = load_fcp_population(config)
        config["FCP"]["population_size"] = len(population_checkpoints)
        config["FCP"]["selected_checkpoints"] = [
            str(path) for path in population_checkpoints
        ]
        print(
            f"[{_timestamp()}] Loaded {len(population_checkpoints)} frozen "
            f"{architecture.upper()} partner policies for {layout_name}",
            flush=True,
        )
    save_dir = None
    config_path = None

    upload_requested = bool(config.get("upload_final_checkpoint", True))
    wandb_enabled = str(config.get("wandb_mode", "disabled")).lower() != "disabled"
    upload_final_checkpoint = upload_requested and wandb_enabled
    if upload_final_checkpoint and config.get("SAVES_DIR") is None:
        raise ValueError("upload_final_checkpoint requires SAVES_DIR")

    if config.get("SAVES_DIR") is not None:
        experiment_name, save_dir = _checkpoint_metadata(config)
        os.makedirs(save_dir, exist_ok=True)
        config_path = os.path.join(
            save_dir,
            f"{checkpoint_prefix}_{experiment_name}_seed{config['SEED']}_config.yaml",
        )
        OmegaConf.save(OmegaConf.create(config), config_path)

    wandb_name, wandb_group, wandb_tags = _wandb_metadata(config)
    wandb.init(
        **_wandb_target(config),
        tags=wandb_tags,
        config=config,
        mode=config["wandb_mode"],
        name=wandb_name,
        group=wandb_group,
        job_type="train",
        notes=config.get("NOTES"),
    )
    wandb.define_metric("train/env_step")
    wandb.define_metric("train/*", step_metric="train/env_step")
    wandb.define_metric("debug/*", step_metric="train/env_step")
    wandb.define_metric("eval/*")

    with jax.disable_jit(False):
        rng = jax.random.PRNGKey(config["SEED"])
        rngs = jax.random.split(rng, num_seeds)
        seed_indices = jnp.arange(num_seeds)
        train_jit = jax.jit(make_train(config))
        train_vmap = jax.vmap(train_jit, in_axes=(0, 0, None))
        out = jax.block_until_ready(train_vmap(rngs, seed_indices, population_params))

    model_state = out["runner_state"][0]
    # E3T with partner prediction (11-27): the predictor's parameters go into the same checkpoint file
    predictor_params = out["runner_state"][13][0].params if _e3t_prediction(config) else None

    def final_params(i):
        params = jax.tree.map(lambda x: x[i], model_state.params)
        if predictor_params is not None:
            params = e3p.join_checkpoint(params, jax.tree.map(lambda x: x[i], predictor_params))
        return params

    checkpoint_paths = []
    if save_dir is not None:
        from jaxmarl.wrappers.baselines import save_params

        for i in range(num_seeds):
            params = final_params(i)
            checkpoint_path = os.path.join(
                save_dir,
                f"{checkpoint_prefix}_{experiment_name}_seed{config['SEED']}_"
                f"vmap{i}.safetensors",
            )
            save_params(params, checkpoint_path)
            checkpoint_paths.append(Path(checkpoint_path))
            print(f"[{_timestamp()}] Saved checkpoint: {checkpoint_path}")

    if upload_final_checkpoint:
        _log_final_checkpoint_artifact(config, checkpoint_paths, config_path)

    recording_enabled = bool(config.get("RECORD_FINAL_EPISODE", True))
    if recording_enabled and wandb_enabled:
        params = final_params(0)
        video_filename = (
            f"{checkpoint_prefix}_{layout_name}_seed{config['SEED']}_"
            "vmap0_final_episode.mp4"
        )
        try:
            if save_dir is not None:
                _record_final_episode(
                    config,
                    params,
                    Path(save_dir) / video_filename,
                )
            else:
                with tempfile.TemporaryDirectory(
                    prefix="overcooked-v3-final-episode-"
                ) as temp_dir:
                    _record_final_episode(
                        config,
                        params,
                        Path(temp_dir) / video_filename,
                    )
        except Exception as error:
            print(
                f"[{_timestamp()}] WARNING: final episode recording failed: {error}",
                flush=True,
            )
            wandb.log({"debug/final_video_failed": 1})
            if wandb.run is not None:
                wandb.run.summary["visualization/final_episode_error"] = str(error)

    wandb.finish()


@hydra.main(
    version_base=None, config_path="../../conf", config_name="fcp_overcooked_v3"
)
def main(config):
    run(config)


def entrypoint():
    if load_project_env():
        print(f"[{_timestamp()}] Loaded project .env")
    main()


if __name__ == "__main__":
    entrypoint()
