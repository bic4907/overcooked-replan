"""Cross-play two Overcooked V3 policies downloaded from W&B run artifacts."""

import argparse
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import wandb

import jaxmarl
from baselines.common.agent_reward_metrics import (
    summarize_agent_rewards,
    write_agent_reward_episodes,
)
from baselines.common.adaptation_metrics import (
    adaptation_config_dict,
    adaptation_config_from_args,
    adaptation_wandb_metrics,
    add_adaptation_metric_args,
    canonical_phase_mapping,
    summarize_adaptation_traces,
)
from jaxmarl._env import load_project_env
from jaxmarl.environments.overcooked_v3 import overcooked_v3_layouts
from jaxmarl.viz.overcooked_v3_visualizer import OvercookedV3Visualizer
from jaxmarl.wrappers.baselines import load_params
from baselines.common import e3t_partner_prediction as e3p

try:
    from .eval_ippo_overcooked_v3 import evaluate_episode
    from baselines.IPPO.ippo_overcooked_v3 import ActorCriticCNN, ActorCriticRNN, ScannedRNN
except ImportError:  # Direct execution: python baselines/Eval/<script>.py
    from eval_ippo_overcooked_v3 import evaluate_episode
    from baselines.IPPO.ippo_overcooked_v3 import ActorCriticCNN, ActorCriticRNN, ScannedRNN


ARTIFACT_TYPE = "checkpoint"


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Download final checkpoints from two W&B training runs, evaluate "
            "cross-play, and log the result as a separate W&B run."
        )
    )
    parser.add_argument(
        "--run-ids",
        nargs=2,
        required=True,
        metavar=("AGENT_0_RUN_ID", "AGENT_1_RUN_ID"),
        help=(
            "Two W&B run IDs. A value may be a bare run ID or a full "
            "entity/project/run_id path."
        ),
    )
    parser.add_argument(
        "--entity",
        default=os.getenv("WANDB_ENTITY", "cilab-overcooked"),
        help="Source and evaluation W&B entity for bare run IDs.",
    )
    parser.add_argument(
        "--source-project",
        default=os.getenv("WANDB_SOURCE_PROJECT", "overcooked-v3-ippo_train"),
        help="Training project containing bare --run-ids.",
    )
    parser.add_argument(
        "--project",
        default=os.getenv("WANDB_EVAL_PROJECT", "overcooked-v3-ippo_eval"),
        help="Project used for cross-play evaluation runs.",
    )
    parser.add_argument(
        "--wandb-mode",
        choices=("online", "offline", "disabled"),
        default=os.getenv("WANDB_MODE", "online"),
    )
    parser.add_argument("--layout", choices=sorted(overcooked_v3_layouts))
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=450)
    parser.add_argument("--seed", type=int, default=0)
    # 11-27 (user: every evaluation samples its actions): sampling is the default; --greedy plays each policy's most
    # likely action (the default before 11-27); --stochastic is still accepted and changes nothing.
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
        "--artifact-alias",
        default="final",
        help="Required alias on the checkpoint artifact (default: final).",
    )
    parser.add_argument(
        "--agent-vmap-indices",
        nargs=2,
        type=int,
        default=(0, 0),
        metavar=("AGENT_0_VMAP", "AGENT_1_VMAP"),
    )
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=Path("evaluation/overcooked_v3/wandb_artifacts"),
    )
    parser.add_argument(
        "--video",
        type=Path,
        help="Output MP4 path. Defaults under evaluation/overcooked_v3/crossplay.",
    )
    parser.add_argument("--video-fps", type=int, default=10)
    parser.add_argument("--video-quality", type=int, choices=range(0, 11), default=5)
    parser.add_argument(
        "--metrics-json",
        type=Path,
        help=(
            "Optional machine-readable summary path used by the live cross-play "
            "matrix viewer."
        ),
    )
    parser.add_argument(
        "--env-override",
        default=None,
        help=(
            "Comma-separated KEY=VALUE written into both runs' ENV_KWARGS before "
            "the environment is built, e.g. pool_maps=distance_2_family."
        ),
    )
    add_adaptation_metric_args(parser)
    args = parser.parse_args()
    args.stochastic = not args.greedy
    return args


def qualify_run_path(run_id, entity, project):
    """Return entity/project/run_id while accepting already-qualified IDs."""
    components = run_id.strip("/").split("/")
    if len(components) == 3:
        return "/".join(components)
    if len(components) != 1:
        raise ValueError(
            f"Invalid W&B run ID '{run_id}'; expected run_id or entity/project/run_id"
        )
    if not entity or not project:
        raise ValueError("Bare W&B run IDs require --entity and --source-project")
    return f"{entity}/{project}/{components[0]}"


def select_final_artifact(source_run, alias="final"):
    """Select this run's checkpoint artifact carrying the requested alias."""
    checkpoints = [
        artifact
        for artifact in source_run.logged_artifacts()
        if getattr(artifact, "type", None) == ARTIFACT_TYPE
    ]
    matching = [
        artifact
        for artifact in checkpoints
        if alias in set(getattr(artifact, "aliases", []) or [])
    ]
    if not matching:
        available = [getattr(artifact, "name", "<unnamed>") for artifact in checkpoints]
        raise FileNotFoundError(
            f"Run {source_run.path} has no '{ARTIFACT_TYPE}' artifact with alias "
            f"'{alias}'. Available checkpoint artifacts: {available}. Train with "
            "upload_final_checkpoint=true."
        )
    if len(matching) > 1:
        names = [getattr(artifact, "name", "<unnamed>") for artifact in matching]
        raise RuntimeError(
            f"Run {source_run.path} has multiple checkpoint artifacts aliased "
            f"'{alias}': {names}"
        )
    return matching[0]


def resolve_vmap_checkpoint(artifact_dir, vmap_index):
    """Find one final safetensors checkpoint for a vmap index."""
    artifact_dir = Path(artifact_dir)
    pattern = re.compile(rf"_vmap{vmap_index}\.safetensors$")
    candidates = [
        path
        for path in artifact_dir.rglob("*.safetensors")
        if "_update" not in path.stem and pattern.search(path.name)
    ]
    if len(candidates) != 1:
        raise FileNotFoundError(
            f"Expected one final vmap{vmap_index} checkpoint in {artifact_dir}, "
            f"found {len(candidates)}: {candidates}"
        )
    return candidates[0]


def _artifact_reference(artifact, source_run):
    qualified_name = getattr(artifact, "qualified_name", None)
    if qualified_name:
        return qualified_name
    return f"{source_run.entity}/{source_run.project}/{artifact.name}"


def _architecture(run_config):
    """Which trunk a run trained, named by the run or by its algorithm.

    Some projects hold reference runs that carry the layout, the seed and a
    checkpoint but no hyper-parameters -- the recurrent 0915 benchmark runs
    are the case in hand. Taken as the feed-forward default their recurrent
    weights load without complaint into a network that never reads them,
    and the policy stands still for a score of zero. The algorithm name says
    what was trained; :func:`assert_architecture_matches` then checks it
    against the weights themselves.
    """
    named = run_config.get("ARCHITECTURE")
    if named is not None:
        return str(named).lower()
    algorithm = str(
        run_config.get("ALGORITHM") or run_config.get("algorithm") or ""
    ).lower()
    if "rnn" in algorithm or algorithm.startswith("fcp"):
        return "rnn"
    return "cnn"


def _policy_config(run_config):
    config = {
        "ARCHITECTURE": _architecture(run_config),
        "ACTIVATION": run_config.get("ACTIVATION", "relu"),
        "FC_DIM_SIZE": int(run_config.get("FC_DIM_SIZE", 128)),
        "GRU_HIDDEN_DIM": int(run_config.get("GRU_HIDDEN_DIM", 128)),
    }
    # 11-27: E3T with its partner-prediction module (the key only when on, so every other run keeps its signature)
    if e3p.enabled(run_config):
        config[e3p.CONFIG_KEY] = True
    return config


def assert_architecture_matches(policy_config, params, label=""):
    """Fail when a checkpoint's trunk is not the one the config asks for.

    A recurrent checkpoint carries ``ScannedRNN_0`` and a feed-forward one
    does not; flax ignores the leftover weights either way, so without this
    check the mismatch shows up only as a policy that scores nothing.
    """
    recurrent = "ScannedRNN_0" in params.get("params", params)
    if recurrent != (policy_config["ARCHITECTURE"] == "rnn"):
        where = f" for {label}" if label else ""
        raise ValueError(
            f"Checkpoint{where} holds "
            f"{'recurrent' if recurrent else 'feed-forward'} weights but the run "
            f"config asks for {policy_config['ARCHITECTURE']}. Pass the run that "
            "trained these weights, or set ARCHITECTURE on it."
        )


def _transition_observer(run_config):
    """Read the selective warning-window condition with legacy compatibility."""

    env_kwargs = dict(run_config.get("ENV_KWARGS") or {})
    return str(
        env_kwargs.get(
            "transition_observer",
            run_config.get("TRANSITION_OBSERVER", "both"),
        )
    )


def _observation_config(run_config):
    env_kwargs = dict(run_config.get("ENV_KWARGS") or {})
    return {
        "include_transition_countdown": bool(
            env_kwargs.get("include_transition_countdown", True)
        ),
        "include_layout_change_mask": bool(
            env_kwargs.get("include_layout_change_mask", True)
        ),
        "transition_observer": _transition_observer(run_config),
        "transition_warning_steps": int(env_kwargs.get("transition_warning_steps", 20)),
        "transition_alert_scope": env_kwargs.get("transition_alert_scope", "every"),
        # A randomly timed schedule (random_schedule or bernoulli_schedule)
        # is part of what the policy was trained on,
        # so it is evaluated under the same draw rule. Other modes keep the
        # authored schedule, as before: an episode_random (multimap) policy is
        # still scored on the switching kitchen.
        **(
            {
                "layout_mode": env_kwargs.get("layout_mode"),
                "schedule_honeymoon_steps": int(env_kwargs.get("schedule_honeymoon_steps", 50)),
                "schedule_min_gap": int(env_kwargs.get("schedule_min_gap", 30)),
                "schedule_tail_steps": int(env_kwargs.get("schedule_tail_steps", 30)),
                "schedule_change_prob": float(env_kwargs.get("schedule_change_prob", 0.01)),
                "schedule_period": int(env_kwargs.get("schedule_period", 100)),
                "schedule_still_after_change": bool(env_kwargs.get("schedule_still_after_change", False)),
            }
            if env_kwargs.get("layout_mode") in ("random_schedule", "bernoulli_schedule", "periodic_schedule")
            else {}
        ),
        # A layout pool's narrowing (10-22), e.g. --env-override
        # pool_maps=split_0 or pool_transforms=T1; forwarded only when set,
        # so every other run keeps its signature.
        **{
            key: (
                tuple(env_kwargs[key])
                if isinstance(env_kwargs[key], (list, tuple))
                else env_kwargs[key]
            )
            for key in ("pool_maps", "pool_transforms")
            if env_kwargs.get(key) is not None
        },
        # A-first schedules (10-28 palette_afirst, 11-02 noreturn): A only in the
        # first stretch, then changes only. Dropped until 11-03, so those runs
        # were scored on the alternating schedule; forwarded only when on.
        **(
            {"pool_original_first_only": True}
            if env_kwargs.get("pool_original_first_only")
            else {}
        ),
        # Alert-length runs (11-03): drawn alert lengths, the countdown's fixed
        # scale, and the fixed evaluation orders; forwarded only when set.
        **(
            {"transition_warning_range": tuple(int(v) for v in env_kwargs["transition_warning_range"])}
            if env_kwargs.get("transition_warning_range") is not None
            else {}
        ),
        **{
            key: env_kwargs[key]
            for key in ("transition_countdown_scale", "pool_episode_plan", "pool_target_change")
            if env_kwargs.get(key) is not None
        },
    }


def _source_layout(run_config):
    return (run_config.get("ENV_KWARGS") or {}).get("layout")


def _target_layout(run_configs, requested_layout):
    source_layouts = tuple(_source_layout(config) for config in run_configs)
    if requested_layout is not None:
        return requested_layout
    if source_layouts[0] != source_layouts[1] or source_layouts[0] is None:
        raise ValueError(
            "--layout is required when source runs were trained on different layouts"
        )
    return source_layouts[0]


def evaluation_signature(run_configs, args):
    """Return a hashable signature for sharing one compiled evaluation runtime."""
    return (
        _target_layout(run_configs, args.layout),
        int(args.max_steps),
        bool(args.stochastic),
        tuple(tuple(sorted(_policy_config(config).items())) for config in run_configs),
        tuple(
            tuple(sorted(_observation_config(config).items())) for config in run_configs
        ),
    )


class PredictorSeatState(NamedTuple):
    """The recurrent state of a seat that plays E3T with partner prediction (11-27): its GRU state, its history of
    (own observation, partner action) pairs, the observation it last acted on (paired with the partner's action by
    observe) and the pairs recorded this episode (0: fresh, the history is the current observation repeated)."""

    gru: jnp.ndarray
    history_obs: jnp.ndarray
    history_actions: jnp.ndarray
    pending_obs: jnp.ndarray
    steps: jnp.ndarray


class SeatPolicies:
    """select_action for a pair with an E3T partner-predicting seat. Called as the plain jitted function is; besides,
    initial_hidden() gives each seat's starting state and observe(hidden, actions) records the step's EXECUTED joint
    action, so each predicting seat sees what its partner really did (a scripted partner that overrides the seat's
    action included)."""

    def __init__(self, select, observe, initial_hidden):
        self._select = jax.jit(select)
        self.observe = jax.jit(observe)
        self.initial_hidden = initial_hidden

    def __call__(self, params, hidden, obs, dones, action_key):
        return self._select(params, hidden, obs, dones, action_key)


@dataclass
class CrossplayRuntime:
    layout: str
    env: object
    env_step: object
    policy: object
    hidden_sizes: tuple[int, int]

    def initial_hidden(self):
        """Each seat's state at an episode start (a GRU state, or a PredictorSeatState)."""
        initial = getattr(self.policy, "initial_hidden", None)
        if initial is not None:
            return initial()
        return tuple(ScannedRNN.initialize_carry(1, size) for size in self.hidden_sizes)

    def observe(self, hidden, actions):
        """Record the executed joint action (2,) for the partner-predicting seats; the identity otherwise."""
        observe = getattr(self.policy, "observe", None)
        return hidden if observe is None else observe(hidden, actions)


def prepare_crossplay_runtime(run_configs, args):
    """Build and JIT the environment/policies shared by compatible model pairs."""
    policy_configs = tuple(_policy_config(config) for config in run_configs)
    observation_configs = tuple(_observation_config(config) for config in run_configs)
    if observation_configs[0] != observation_configs[1]:
        raise ValueError(
            "The two runs use incompatible observation configurations: "
            f"{observation_configs}"
        )

    layout = _target_layout(run_configs, args.layout)
    env = jaxmarl.make(
        "overcooked_v3",
        layout=layout,
        max_steps=args.max_steps,
        random_agent_positions=False,
        **observation_configs[0],
    )
    networks = tuple(
        (ActorCriticRNN if config["ARCHITECTURE"] == "rnn" else ActorCriticCNN)(
            env.action_space(agent).n, config=config
        )
        for agent, config in zip(env.agents, policy_configs)
    )
    # 11-27: a seat of E3T with partner prediction runs its own predictor on its partner's real history each step
    predicting = tuple(e3p.enabled(config) for config in policy_configs)
    predictor = e3p.PartnerPredictor()

    def select_action(params, hidden, obs, dones, action_key):
        action_keys = jax.random.split(action_key, env.num_agents)
        next_hidden = []
        actions = []
        for agent_index in range(env.num_agents):
            agent_obs = obs[:, agent_index : agent_index + 1]
            agent_dones = dones[:, agent_index : agent_index + 1]
            if predicting[agent_index]:
                state = hidden[agent_index]
                own_obs = agent_obs[0].astype(jnp.float32)  # (1, H, W, C)
                start = (state.steps == 0) | agent_dones[0]
                fresh_obs, fresh_actions = e3p.fresh_history(own_obs)
                history_obs = jnp.where(start[:, None, None, None, None], fresh_obs, state.history_obs)
                history_actions = jnp.where(start[:, None], fresh_actions, state.history_actions)
                policy_params, predictor_params = e3p.split_checkpoint(params[agent_index])
                partner = e3p.predict(predictor, predictor_params, history_obs, history_actions, own_obs)
                gru, pi, _ = networks[agent_index].apply(
                    policy_params, state.gru, (agent_obs, agent_dones, partner[jnp.newaxis])
                )
                agent_hidden = PredictorSeatState(
                    gru, history_obs, history_actions, own_obs, jnp.where(start, 0, state.steps)
                )
            else:
                agent_hidden, pi, _ = networks[agent_index].apply(
                    params[agent_index],
                    hidden[agent_index],
                    (agent_obs, agent_dones),
                )
            action = (
                pi.sample(seed=action_keys[agent_index])
                if args.stochastic
                else pi.mode()
            )
            next_hidden.append(agent_hidden)
            actions.append(action)
        return tuple(next_hidden), jnp.concatenate(actions, axis=1)

    def observe(hidden, actions):
        actions = jnp.reshape(actions, (-1,))
        hidden = list(hidden)
        for agent_index in range(env.num_agents):
            if predicting[agent_index]:
                state = hidden[agent_index]
                partner_action = actions[env.num_agents - 1 - agent_index][None]
                history_obs, history_actions = e3p.push_history(
                    state.history_obs, state.history_actions, state.pending_obs, partner_action
                )
                hidden[agent_index] = state._replace(
                    history_obs=history_obs, history_actions=history_actions, steps=state.steps + 1
                )
        return tuple(hidden)

    obs_shape = env.observation_space(env.agents[0]).shape

    def initial_hidden():
        return tuple(
            PredictorSeatState(
                ScannedRNN.initialize_carry(1, config["GRU_HIDDEN_DIM"]),
                jnp.zeros((1, e3p.HISTORY) + tuple(obs_shape), jnp.float32),
                jnp.full((1, e3p.HISTORY), e3p.STAY, jnp.int32),
                jnp.zeros((1,) + tuple(obs_shape), jnp.float32),
                jnp.zeros((1,), jnp.int32),
            )
            if predicting[index]
            else ScannedRNN.initialize_carry(1, config["GRU_HIDDEN_DIM"])
            for index, config in enumerate(policy_configs)
        )

    return CrossplayRuntime(
        layout=layout,
        env=env,
        env_step=jax.jit(env.step_env),
        policy=(
            SeatPolicies(select_action, observe, initial_hidden)
            if any(predicting)
            else jax.jit(select_action)
        ),
        hidden_sizes=tuple(config["GRU_HIDDEN_DIM"] for config in policy_configs),
    )


def write_metrics_json(path, run_paths, run_ids, layout, summary):
    """Atomically write one ordered-pair result for the matrix viewer."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "agent_0_run": run_paths[0],
        "agent_1_run": run_paths[1],
        "agent_0_id": run_ids[0],
        "agent_1_id": run_ids[1],
        "layout": layout,
        **summary,
    }
    temporary_path = path.with_suffix(f"{path.suffix}.tmp")
    temporary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary_path.replace(path)


def evaluate_crossplay(
    checkpoints,
    run_configs,
    args,
    runtime=None,
    params=None,
    episode_callback=None,
    record_trajectory=True,
):
    runtime = runtime or prepare_crossplay_runtime(run_configs, args)
    if params is None:
        params = tuple(load_params(checkpoint) for checkpoint in checkpoints)
    for seat, (config, seat_params) in enumerate(zip(run_configs, params)):
        assert_architecture_matches(
            _policy_config(config), seat_params, f"agent_{seat} ({checkpoints[seat]})"
        )
        e3p.check_checkpoint(config, seat_params, f"agent_{seat} ({checkpoints[seat]})")
    key = jax.random.PRNGKey(args.seed)
    returns = []
    lengths = []
    first_states = None
    first_captions = None
    adaptation_traces = []
    agent_reward_episodes = []

    for episode in range(args.episodes):
        agent_reward_episode = {"episode": episode + 1}
        episode_return, length, states, captions, key, adaptation_trace = (
            evaluate_episode(
                runtime.policy,
                params,
                runtime.env_step,
                runtime.env,
                key,
                runtime.hidden_sizes,
                record_trajectory=record_trajectory,
                collect_adaptation=True,
                agent_reward_episode=agent_reward_episode,
                episode_index=episode,
            )
        )
        returns.append(episode_return)
        agent_reward_episodes.append(agent_reward_episode)
        lengths.append(length)
        adaptation_traces.append(adaptation_trace)
        if record_trajectory and first_states is None:
            first_states = states
            first_captions = captions
        if episode_callback is not None:
            episode_callback(
                {
                    "eval/episode": episode + 1,
                    "eval/episode_return": episode_return,
                    "eval/episode_length": length,
                    **{
                        f"eval/{agent}/{kind}": agent_reward_episode[kind + "s"][agent]
                        for agent in runtime.env.agents
                        for kind in ("individual_return", "shaped_return")
                    },
                }
            )
        if record_trajectory:
            print(f"episode={episode + 1} return={episode_return:.2f} length={length}")

    adaptation_config = adaptation_config_from_args(args, runtime.layout)
    phase_mapping = canonical_phase_mapping(
        runtime.layout, len(runtime.env.dynamic_layout.phases)
    )
    adaptation_metrics = summarize_adaptation_traces(
        adaptation_traces,
        adaptation_config,
        phase_mapping,
    )
    return {
        "layout": runtime.layout,
        "returns": np.asarray(returns),
        "lengths": np.asarray(lengths),
        "states": first_states,
        "captions": first_captions,
        "env": runtime.env,
        "adaptation_traces": adaptation_traces,
        "adaptation_metrics": adaptation_metrics,
        "agent_reward_episodes": agent_reward_episodes,
        "agent_reward_metrics": summarize_agent_rewards(agent_reward_episodes),
    }


def main():
    load_project_env()
    args = parse_args()
    if args.episodes < 1:
        raise ValueError("--episodes must be at least 1")
    if args.max_steps < 1:
        raise ValueError("--max-steps must be at least 1")
    if args.video_fps < 1:
        raise ValueError("--video-fps must be at least 1")
    run_paths = tuple(
        qualify_run_path(run_id, args.entity, args.source_project)
        for run_id in args.run_ids
    )
    api = wandb.Api()
    source_runs = tuple(api.run(run_path) for run_path in run_paths)
    artifacts = tuple(
        select_final_artifact(source_run, args.artifact_alias)
        for source_run in source_runs
    )
    run_configs = tuple(dict(source_run.config) for source_run in source_runs)
    if args.env_override:
        import yaml

        overrides = {}
        for item in args.env_override.split(","):
            key, _, raw = item.partition("=")
            overrides[key.strip()] = yaml.safe_load(raw.strip())
        run_configs = tuple(
            {**config, "ENV_KWARGS": {**dict(config.get("ENV_KWARGS") or {}), **overrides}}
            for config in run_configs
        )
    source_layouts = tuple(_source_layout(config) for config in run_configs)
    target_layout = args.layout or (
        source_layouts[0] if source_layouts[0] == source_layouts[1] else "cross-layout"
    )
    adaptation_config = adaptation_config_from_args(args, target_layout)
    short_ids = tuple(source_run.id for source_run in source_runs)
    run_name = f"{target_layout}_{short_ids[0]}-x-{short_ids[1]}"

    with wandb.init(
        entity=args.entity,
        project=args.project,
        mode=args.wandb_mode,
        name=run_name,
        group=target_layout,
        job_type="cross-play-evaluation",
        config={
            "agent_0_source_run": run_paths[0],
            "agent_1_source_run": run_paths[1],
            "agent_0_vmap_index": args.agent_vmap_indices[0],
            "agent_1_vmap_index": args.agent_vmap_indices[1],
            "layout": args.layout,
            "episodes": args.episodes,
            "max_steps": args.max_steps,
            "seed": args.seed,
            "stochastic": args.stochastic,
            "env_override": args.env_override,
            **adaptation_config_dict(adaptation_config),
        },
    ) as evaluation_run:
        checkpoints = []
        for source_run, artifact, vmap_index in zip(
            source_runs, artifacts, args.agent_vmap_indices
        ):
            artifact_ref = _artifact_reference(artifact, source_run)
            # With --wandb-mode disabled the run cannot use an artifact; fetch
            # the checkpoint through the public API instead, so a local look
            # (a video, a GIF) leaves no run or project behind in W&B.
            used_artifact = (
                artifact if args.wandb_mode == "disabled"
                else evaluation_run.use_artifact(artifact_ref)
            )
            download_root = (
                args.artifact_dir / source_run.id / artifact.name.replace(":", "-")
            )
            artifact_dir = Path(used_artifact.download(root=str(download_root)))
            checkpoint = resolve_vmap_checkpoint(artifact_dir, vmap_index)
            checkpoints.append(checkpoint)
            print(f"Using {source_run.id} checkpoint: {checkpoint}")

        result = evaluate_crossplay(
            tuple(checkpoints),
            run_configs,
            args,
            episode_callback=wandb.log,
        )
        returns = result["returns"]
        lengths = result["lengths"]
        summary = {
            "eval/mean_return": float(np.mean(returns)),
            "eval/std_return": float(np.std(returns)),
            "eval/min_return": float(np.min(returns)),
            "eval/max_return": float(np.max(returns)),
            "eval/mean_episode_length": float(np.mean(lengths)),
            **adaptation_wandb_metrics(result["adaptation_metrics"]),
            **{f"eval/{key}": value for key, value in result["agent_reward_metrics"].items()},
        }
        wandb.log(summary)
        evaluation_run.summary.update(summary)
        reward_path = (
            args.metrics_json.with_name(args.metrics_json.stem + "_agent_rewards.json")
            if args.metrics_json is not None else
            Path(f"evaluation/overcooked_v3/crossplay/{run_name}_agent_rewards.json")
        )
        write_agent_reward_episodes(
            reward_path, result["agent_reward_episodes"], layout=result["layout"],
            agent_0_run=run_paths[0], agent_1_run=run_paths[1],
            evaluation_seed=args.seed, stochastic=args.stochastic,
            transition_observer=_transition_observer(run_configs[0]),
        )
        reward_artifact = wandb.Artifact(
            f"agent-rewards-{evaluation_run.id}", type="evaluation-rewards"
        )
        reward_artifact.add_file(str(reward_path))
        evaluation_run.log_artifact(reward_artifact)

        if args.metrics_json is not None:
            write_metrics_json(
                args.metrics_json,
                run_paths,
                short_ids,
                result["layout"],
                summary,
            )

        video_path = args.video or Path(
            f"evaluation/overcooked_v3/crossplay/{run_name}.mp4"
        )
        video_path.parent.mkdir(parents=True, exist_ok=True)
        env = result["env"]
        visualizer = OvercookedV3Visualizer(
            tile_size=24,
            seconds_per_step=1.0 / args.video_fps,
            transition_warning_steps=env.transition_warning_steps,
            # A one-step alert carries no count: draw it as a lamp above the
            # kitchen, lit while it is on, with nothing on the tiles.
            countdown_numbers=getattr(env, "transition_alert_scope", "every") == "every",
            alert_lamp=getattr(env, "transition_alert_scope", "every") in ("once", "window"),
        )
        # The renderer draws its warning from the true schedule
        # (steps_until_layout_change); draw instead the alert the policies were
        # shown: none without an observer, and under the "once" / "window"
        # scope only where that alert is on (drawn as a lamp, see above).
        states = result["states"]
        if getattr(env, "transition_observer", "both") == "none":
            states = [
                s.replace(steps_until_layout_change=jnp.zeros_like(s.steps_until_layout_change),
                          layout_change_mask=jnp.zeros_like(s.layout_change_mask))
                for s in states
            ]
        elif getattr(env, "transition_alert_scope", "every") in ("once", "window"):
            states = [
                s.replace(
                    steps_until_layout_change=jnp.where(
                        env.scope_alert_active(s.step, s.schedule_ends), env.transition_warning_steps, 0
                    ).astype(s.steps_until_layout_change.dtype),
                    layout_change_mask=s.layout_change_mask & env.scope_alert_active(s.step, s.schedule_ends),
                )
                for s in states
            ]
        visualizer.save_video(
            states,
            filename=str(video_path),
            agent_view_size=env.agent_view_size,
            captions=result["captions"],
            fps=args.video_fps,
            quality=args.video_quality,
        )
        wandb.log(
            {
                "visualization/crossplay_episode": wandb.Video(
                    str(video_path),
                    format="mp4",
                    caption=f"{run_paths[0]} x {run_paths[1]} on {result['layout']}",
                )
            }
        )
        print(
            f"mean_return={summary['eval/mean_return']:.2f} "
            f"std_return={summary['eval/std_return']:.2f} "
            f"mean_length={summary['eval/mean_episode_length']:.2f}"
        )
        print(f"Saved cross-play video: {video_path}")


if __name__ == "__main__":
    main()
