"""Evaluate CNN or RNN IPPO checkpoints on Overcooked V3."""

import argparse
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

import jaxmarl
from baselines.common.agent_reward_metrics import write_agent_reward_episodes
from baselines.common.adaptation_metrics import (
    EpisodeAdaptationTrace,
    adaptation_config_from_args,
    adaptation_wandb_metrics,
    add_adaptation_metric_args,
    canonical_phase_mapping,
    summarize_adaptation_traces,
)
from jaxmarl.environments.overcooked_v3 import overcooked_v3_layouts
from jaxmarl.environments.overcooked_v3.common import OvercookedActionsEnum
from jaxmarl.viz.overcooked_v3_visualizer import OvercookedV3Visualizer
from jaxmarl.wrappers.baselines import load_params

try:
    from baselines.IPPO.ippo_overcooked_v3 import ActorCriticCNN, ActorCriticRNN, ScannedRNN
except ImportError:  # Direct execution: python baselines/Eval/<script>.py
    from baselines.IPPO.ippo_overcooked_v3 import ActorCriticCNN, ActorCriticRNN, ScannedRNN


def parse_args(default_architecture="cnn"):
    parser = argparse.ArgumentParser(
        description="Evaluate an IPPO CNN or RNN checkpoint on Overcooked V3."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help=(
            "Checkpoint to evaluate. If omitted, the most recently modified "
            "checkpoint for --layout is selected automatically."
        ),
    )
    parser.add_argument(
        "--agent-seeds",
        type=int,
        nargs=2,
        metavar=("AGENT_0_SEED", "AGENT_1_SEED"),
        help=(
            "Training seeds for the policies assigned to agent_0 and agent_1. "
            "For example, '0 0' evaluates a same-seed pair and '0 1' evaluates "
            "a cross-seed pair. Cannot be combined with --checkpoint."
        ),
    )
    parser.add_argument(
        "--saves-dir",
        "--models-dir",
        dest="saves_dir",
        type=Path,
        default=Path("saves"),
        help=(
            "Experiment root used for automatic checkpoint selection "
            "(default: saves). --models-dir is a deprecated alias."
        ),
    )
    parser.add_argument(
        "--architecture",
        choices=("cnn", "rnn"),
        default=default_architecture,
        help=f"Policy architecture (default: {default_architecture}).",
    )
    parser.add_argument(
        "--layout",
        choices=sorted(overcooked_v3_layouts),
        required=True,
    )
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=450)
    parser.add_argument("--activation", choices=("relu", "tanh"), default="relu")
    parser.add_argument("--fc-dim-size", type=int, default=128)
    parser.add_argument("--gru-hidden-dim", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--metrics-json",
        type=Path,
        help=(
            "Reward output path (default: evaluation/overcooked_v3/local/"
            "<architecture>_<layout>_seed<seed>.json)."
        ),
    )
    # 11-27 (user: every evaluation samples its actions): sampling is the default; --greedy selects the
    # highest-probability action (the default before 11-27); --stochastic is still accepted and changes nothing.
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Sample actions (the default since 11-27; kept for old commands).",
    )
    parser.add_argument(
        "--greedy",
        action="store_true",
        help="Select the highest-probability action instead of sampling.",
    )
    parser.add_argument(
        "--gif",
        type=Path,
        help="Optional path for an animation of the first evaluation episode.",
    )
    parser.add_argument(
        "--render",
        action="store_true",
        help="Replay the first evaluation episode in a live window.",
    )
    parser.add_argument("--render-delay", type=float, default=0.2)
    parser.add_argument(
        "--legacy-observation",
        "--no-transition-countdown",
        dest="legacy_observation",
        action="store_true",
        help="Use the 29-channel observation without transition features.",
    )
    parser.add_argument(
        "--no-layout-change-mask",
        action="store_true",
        help="Use the 30-channel countdown-only observation.",
    )
    add_adaptation_metric_args(parser)
    args = parser.parse_args()
    args.stochastic = not args.greedy
    return args


def resolve_checkpoint(
    checkpoint,
    saves_dir,
    layout,
    architecture,
    training_seed=None,
):
    if checkpoint is not None:
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
        return checkpoint

    experiment_name = f"overcooked_v3_{layout}"
    checkpoint_prefix = f"ippo_{architecture}"
    checkpoint_dir = saves_dir
    seed_pattern = "*" if training_seed is None else str(training_seed)
    pattern = (
        f"{checkpoint_prefix}_{experiment_name}_seed{seed_pattern}_vmap*.safetensors"
    )
    candidates = [
        path for path in checkpoint_dir.rglob(pattern) if "_update" not in path.stem
    ]
    if not candidates:
        raise FileNotFoundError(
            f"No checkpoints found in {checkpoint_dir} matching {pattern}. "
            "Pass --checkpoint explicitly or train this layout first."
        )

    return max(candidates, key=lambda path: (path.stat().st_mtime_ns, path.name))


def evaluate_episode(
    policy,
    params,
    env_step,
    env,
    key,
    hidden_size,
    record_trajectory=True,
    collect_adaptation=False,
    agent_reward_episode=None,
    episode_index=None,
):
    key, reset_key = jax.random.split(key)
    if getattr(env, "pool_episode_plan", None) is not None:
        # A fixed evaluation order (11-03): episode k plays the plan's order k.
        obs, state = env.reset(reset_key, episode=episode_index)
    else:
        obs, state = env.reset(reset_key)
    # 11-27: a pair with an E3T partner-predicting seat (eval_wandb_crossplay_overcooked_v3.SeatPolicies) starts each
    # seat from its own state and records every executed joint action (observe); other policies have neither
    initial_hidden = getattr(policy, "initial_hidden", None)
    observe = getattr(policy, "observe", None)
    if initial_hidden is not None:
        hidden = initial_hidden()
    elif isinstance(hidden_size, (tuple, list)):
        hidden = tuple(
            ScannedRNN.initialize_carry(1, agent_hidden_size)
            for agent_hidden_size in hidden_size
        )
    else:
        hidden = ScannedRNN.initialize_carry(env.num_agents, hidden_size)
    last_done = jnp.zeros((env.num_agents,), dtype=jnp.bool_)

    state_seq = [state] if record_trajectory else None
    captions = ["step=0 score=0 actions=-/-"] if record_trajectory else None
    episode_return = 0.0
    step_rewards = [] if collect_adaptation else None
    phase_indices = [] if collect_adaptation else None
    if agent_reward_episode is not None:
        agent_reward_episode.update({
            "individual_returns": {agent: 0.0 for agent in env.agents},
            "shaped_returns": {agent: 0.0 for agent in env.agents},
            "team_rewards": [],
            "individual_rewards": {agent: [] for agent in env.agents},
            "shaped_rewards": {agent: [] for agent in env.agents},
            "phase_indices": [],
        })

    def episode_result(length):
        if agent_reward_episode is not None:
            agent_reward_episode.update(team_return=episode_return, length=length)
        result = (episode_return, length, state_seq, captions, key)
        if collect_adaptation:
            result += (
                EpisodeAdaptationTrace(
                    rewards=np.asarray(step_rewards),
                    phase_indices=np.asarray(phase_indices),
                ),
            )
        return result

    for step in range(env.max_steps):
        if collect_adaptation:
            phase_indices.append(int(state.layout_index))
        if agent_reward_episode is not None:
            agent_reward_episode["phase_indices"].append(int(state.layout_index))
        key, action_key, step_key = jax.random.split(key, 3)
        obs_batch = jnp.stack([obs[agent] for agent in env.agents])
        hidden, action = policy(
            params,
            hidden,
            obs_batch[jnp.newaxis, :],
            last_done[jnp.newaxis, :],
            action_key,
        )
        action = action.squeeze(0)
        if observe is not None:
            hidden = observe(hidden, action)
        actions = {agent: action[i] for i, agent in enumerate(env.agents)}

        obs, state, reward, done, info = env_step(step_key, state, actions)
        team_reward = float(reward["agent_0"])
        episode_return += team_reward
        if agent_reward_episode is not None:
            agent_reward_episode["team_rewards"].append(team_reward)
            for agent in env.agents:
                # Do not substitute shared reward when attribution is unavailable.
                individual = float(info["individual_reward"][agent])
                shaped = float(info["shaped_reward"][agent])
                agent_reward_episode["individual_returns"][agent] += individual
                agent_reward_episode["shaped_returns"][agent] += shaped
                agent_reward_episode["individual_rewards"][agent].append(individual)
                agent_reward_episode["shaped_rewards"][agent].append(shaped)
        if collect_adaptation:
            step_rewards.append(team_reward)
        if record_trajectory:
            state_seq.append(state)
            action_names = [
                OvercookedActionsEnum(int(action[i])).name for i in range(2)
            ]
            captions.append(
                f"step={step + 1} score={episode_return:g} "
                f"actions={action_names[0]}/{action_names[1]}"
            )
        last_done = jnp.asarray([done[agent] for agent in env.agents])

        if bool(done["__all__"]):
            return episode_result(step + 1)

    return episode_result(env.max_steps)


def main(default_architecture="cnn"):
    args = parse_args(default_architecture)
    if args.episodes < 1:
        raise ValueError("--episodes must be at least 1")
    if args.render_delay < 0:
        raise ValueError("--render-delay must be non-negative")
    if args.checkpoint is not None and args.agent_seeds is not None:
        raise ValueError("--checkpoint and --agent-seeds cannot be used together")
    adaptation_config = adaptation_config_from_args(args, args.layout)

    if args.agent_seeds is None:
        checkpoint = resolve_checkpoint(
            args.checkpoint,
            args.saves_dir,
            args.layout,
            args.architecture,
        )
        checkpoints = (checkpoint, checkpoint)
    else:
        checkpoints = tuple(
            resolve_checkpoint(
                None,
                args.saves_dir,
                args.layout,
                args.architecture,
                training_seed=training_seed,
            )
            for training_seed in args.agent_seeds
        )
    for agent, checkpoint in zip(("agent_0", "agent_1"), checkpoints):
        print(f"Using {agent} checkpoint: {checkpoint}")

    env = jaxmarl.make(
        "overcooked_v3",
        layout=args.layout,
        max_steps=args.max_steps,
        random_agent_positions=False,
        include_transition_countdown=not args.legacy_observation,
        include_layout_change_mask=(
            not args.legacy_observation and not args.no_layout_change_mask
        ),
    )
    config = {
        "ACTIVATION": args.activation,
        "FC_DIM_SIZE": args.fc_dim_size,
        "GRU_HIDDEN_DIM": args.gru_hidden_dim,
    }
    network_class = ActorCriticRNN if args.architecture == "rnn" else ActorCriticCNN
    network = network_class(env.action_space(env.agents[0]).n, config=config)
    params = tuple(load_params(checkpoint) for checkpoint in checkpoints)

    def select_action(params, hidden, obs, dones, action_key):
        action_keys = jax.random.split(action_key, env.num_agents)
        next_hidden = []
        actions = []
        for agent_index in range(env.num_agents):
            agent_hidden, pi, _ = network.apply(
                params[agent_index],
                hidden[agent_index : agent_index + 1],
                (
                    obs[:, agent_index : agent_index + 1],
                    dones[:, agent_index : agent_index + 1],
                ),
            )
            action = (
                pi.sample(seed=action_keys[agent_index])
                if args.stochastic
                else pi.mode()
            )
            next_hidden.append(agent_hidden)
            actions.append(action)
        return jnp.concatenate(next_hidden), jnp.concatenate(actions, axis=1)

    policy = jax.jit(select_action)
    env_step = jax.jit(env.step_env)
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
                policy,
                params,
                env_step,
                env,
                key,
                args.gru_hidden_dim,
                collect_adaptation=True,
                agent_reward_episode=agent_reward_episode,
            )
        )
        returns.append(episode_return)
        agent_reward_episodes.append(agent_reward_episode)
        lengths.append(length)
        adaptation_traces.append(adaptation_trace)
        if first_states is None:
            first_states = states
            first_captions = captions
        print(f"episode={episode + 1} return={episode_return:.2f} length={length}")

    print(
        f"mean_return={np.mean(returns):.2f} "
        f"std_return={np.std(returns):.2f} "
        f"mean_length={np.mean(lengths):.2f}"
    )
    phase_mapping = canonical_phase_mapping(args.layout, len(env.dynamic_layout.phases))
    metrics_path = args.metrics_json or Path(
        f"evaluation/overcooked_v3/local/{args.architecture}_{args.layout}_seed{args.seed}.json"
    )
    write_agent_reward_episodes(
        metrics_path, agent_reward_episodes, layout=args.layout,
        checkpoints=[str(path) for path in checkpoints],
        evaluation_seed=args.seed, stochastic=args.stochastic,
        mean_return=float(np.mean(returns)), std_return=float(np.std(returns)),
    )
    print(f"Saved per-agent reward results: {metrics_path}")
    adaptation_summary = summarize_adaptation_traces(
        adaptation_traces,
        adaptation_config,
        phase_mapping,
    )
    for name, value in adaptation_wandb_metrics(adaptation_summary).items():
        print(f"{name}={value}")

    if args.gif is not None:
        args.gif.parent.mkdir(parents=True, exist_ok=True)
        viz = OvercookedV3Visualizer(
            transition_warning_steps=env.transition_warning_steps,
        )
        viz.animate(
            first_states,
            agent_view_size=env.agent_view_size,
            filename=str(args.gif),
            captions=first_captions,
        )
        print(f"Saved animation: {args.gif}")

    if args.render:
        viz = OvercookedV3Visualizer(
            transition_warning_steps=env.transition_warning_steps,
        )
        window = viz._lazy_init_window()
        for state, caption in zip(first_states, first_captions):
            viz.render(
                state,
                agent_view_size=env.agent_view_size,
                caption=caption,
            )
            time.sleep(args.render_delay)
            if viz.window is not None and viz.window.closed:
                break
        if viz.window is not None and not viz.window.closed:
            viz.show(block=True)


if __name__ == "__main__":
    main()
