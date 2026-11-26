"""Piece A of the hierarchical agent (11-20, user): the option policy -- one goal-conditioned recurrent policy that
carries out the seven ordinary high-level actions (the interaction types; user: type only, no target cell).

The ego (seat drawn per env and episode, so both seats) is trained with PPO next to a FROZEN baseline IPPO-RNN of the
same set (the ten seeds of the alert-20 baseline, one per env group and episode; common.grouped_policy), in the
baseline's own setting (palette_pool A + B-E, a change every 75 steps, alert 20, 450 steps; F, G never seen). Each
step the ego plays the goal it was given (policies.GoalActorCriticRNN): +1 when it completes an interaction of the
goal's type, after which a new goal is drawn uniformly among the types feasible from where it stands; the rules
(feasibility from the ego's reachable region, partner-accessible puts, what ends an option and what it costs) are
common.py's. Kitchen changes keep happening, so the options are learned across A and B-E.

GAE treats each option as its own episode (no bootstrap past the step an option ends; 11-20 decision): the value is
"will this option succeed", and the policy gains nothing by steering which goal is drawn next. The GRU is not reset
between options (it keeps what it learned about the partner and the kitchen), only at episode starts.

Logged per update (option/<type>/...): success rate among success / wrong / timeout (aborted -- became infeasible not
by the ego, or cut by the episode end -- left out, as never-feasible goals are never drawn), mean steps to success,
the outcome counts, the share of the ego's puts that the partner can reach, the share of steps with no feasible goal,
and the team's sparse episode return (the IPPO partner with an ego following drawn goals: not a score to maximise).

    PYTHONPATH=. python baselines/HighLevel/option_train.py SET=split_2_family SEED=0 [NUM_ENVS=... TOTAL_TIMESTEPS=...]
Run name hl_option_<set>_seed<k>; checkpoint <SAVES_DIR>/hl_option_<set>_seed<k>_vmap0.safetensors + _config.yaml,
uploaded as the run's final checkpoint artifact (as the IPPO runs, so select_final_artifact finds it).
"""

import sys
from pathlib import Path as _Path

# 11-24: run as a plain script (local_dispatch.sh sets no PYTHONPATH), the repository root must be importable
sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import os
import time
from pathlib import Path
from typing import NamedTuple

import hydra
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.training.train_state import TrainState
from omegaconf import OmegaConf

import jaxmarl
import wandb
from baselines.HighLevel import common as C
from baselines.HighLevel.policies import initial_hidden, option_network, prep_network, save_policy
from baselines.IPPO.ippo_overcooked_v3 import (
    _log_final_checkpoint_artifact,
    _resolve_wandb_mode,
    _timestamp,
    _wandb_target,
)
from baselines.ZSCEval.events import base_state
from jaxmarl._env import load_project_env


class Transition(NamedTuple):
    cut: jnp.ndarray  # the option ended after this step (no bootstrap)
    last_done: jnp.ndarray  # episode start, fed to the GRU
    action: jnp.ndarray
    value: jnp.ndarray
    reward: jnp.ndarray
    log_prob: jnp.ndarray
    obs: jnp.ndarray
    goal: jnp.ndarray
    mask: jnp.ndarray  # a goal was set (no-goal steps are left out of the loss)


def masked_mean(x, mask):
    return (x * mask).sum() / jnp.maximum(mask.sum(), 1.0)


def lr_schedule(config, num_updates):
    """Linear warm-up over LR_WARMUP of the updates, then cosine to 0 (the IPPO trainer's schedule)."""
    per_update = config["NUM_MINIBATCHES"] * config["UPDATE_EPOCHS"]
    if not config["ANNEAL_LR"]:
        return optax.constant_schedule(config["LR"])
    warmup = int(config["LR_WARMUP"] * num_updates) * per_update
    return optax.join_schedules(
        [optax.linear_schedule(0.0, config["LR"], max(warmup, 1)),
         optax.cosine_decay_schedule(config["LR"], max(num_updates * per_update - warmup, 1))], [warmup])


def ppo_update(network, train_state, traj, advantages, targets, init_hidden, apply_inputs, config, rng):
    """UPDATE_EPOCHS x NUM_MINIBATCHES masked PPO steps over sequences [T, B] (B split into minibatches)."""
    batch = traj.obs.shape[1]

    def loss_fn(params, h0, tr, gae, targ):
        _, pi, value = network.apply(params, h0, apply_inputs(tr))
        log_prob = pi.log_prob(tr.action)
        m = tr.mask.astype(jnp.float32)
        v_clip = tr.value + (value - tr.value).clip(-config["CLIP_EPS"], config["CLIP_EPS"])
        value_loss = 0.5 * masked_mean(jnp.maximum(jnp.square(value - targ), jnp.square(v_clip - targ)), m)
        ratio = jnp.exp(log_prob - tr.log_prob)
        mu = masked_mean(gae, m)
        sd = jnp.sqrt(masked_mean(jnp.square(gae - mu), m)) + 1e-8
        gae = (gae - mu) / sd
        actor = -jnp.minimum(ratio * gae, jnp.clip(ratio, 1 - config["CLIP_EPS"], 1 + config["CLIP_EPS"]) * gae)
        actor_loss = masked_mean(actor, m)
        entropy = masked_mean(pi.entropy(), m)
        total = actor_loss + config["VF_COEF"] * value_loss - config["ENT_COEF"] * entropy
        return total, (value_loss, actor_loss, entropy)

    def epoch(carry, _):
        train_state, rng = carry
        rng, sub = jax.random.split(rng)
        perm = jax.random.permutation(sub, batch)
        nmb = config["NUM_MINIBATCHES"]

        def split(x, axis):
            x = jnp.take(x, perm, axis=axis)
            x = x.reshape(*x.shape[:axis], nmb, -1, *x.shape[axis + 1:])
            return jnp.moveaxis(x, axis, 0)

        mbs = (split(init_hidden, 0), jax.tree.map(lambda x: split(x, 1), traj), split(advantages, 1), split(targets, 1))

        def minibatch(train_state, mb):
            h0, tr, gae, targ = mb
            (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(train_state.params, h0, tr, gae, targ)
            return train_state.apply_gradients(grads=grads), (loss, *aux)

        train_state, losses = jax.lax.scan(minibatch, train_state, mbs)
        return (train_state, rng), losses

    (train_state, _), losses = jax.lax.scan(epoch, (train_state, rng), None, config["UPDATE_EPOCHS"])
    return train_state, jax.tree.map(jnp.mean, losses)


def make_train(config, env, num_frozen):
    n, groups, t_steps = config["NUM_ENVS"], config["PARTNER_GROUPS"], config["NUM_STEPS"]
    if n % groups or n % config["NUM_MINIBATCHES"]:
        raise ValueError("NUM_ENVS must be a multiple of PARTNER_GROUPS and NUM_MINIBATCHES")
    num_updates = int(config["TOTAL_TIMESTEPS"]) // t_steps // n
    config["NUM_UPDATES"] = num_updates
    num_actions = env.action_space(env.agents[0]).n
    network = option_network(config, num_actions)
    partner_net = prep_network(config, num_actions)  # the frozen IPPO's network
    timeout, wrong_pen, timeout_pen = config["OPTION_TIMEOUT"], config["WRONG_PENALTY"], config["TIMEOUT_PENALTY"]
    agents = env.agents

    def reset(key):
        k_env, k_seat, k_group, k_goal = jax.random.split(key, 4)
        obs, state = jax.vmap(env.reset)(jax.random.split(k_env, n))
        seat = jax.random.randint(k_seat, (n,), 0, 2)
        seeds = jax.random.randint(k_group, (groups,), 0, num_frozen)
        feasible, touch = C.batch_context(state, seat)
        return obs, state, seat, seeds, touch, C.draw_goal(k_goal, feasible)

    def train(rng, frozen, params):
        tx = optax.chain(optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
                         optax.adam(lr_schedule(config, num_updates), eps=1e-5))
        train_state = TrainState.create(apply_fn=network.apply, params=params, tx=tx)
        rng, sub = jax.random.split(rng)
        obs, state, seat, seeds, touch, goal = reset(sub)
        runner = (train_state, state, obs, jnp.ones((n,), bool), initial_hidden(n, config), initial_hidden(n, config),
                  seat, seeds, goal, jnp.zeros((n,), jnp.int32), touch, jnp.zeros((n,)), jnp.int32(0), rng)

        def update(runner, _):
            def env_step(runner, _):
                (ts, state, obs, last_done, ego_h, part_h, seat, seeds, goal, age, touch, ret, upd, rng) = runner
                rng, k_ego, k_part, k_step, k_reset, k_goal = jax.random.split(rng, 6)
                ego_obs, part_obs = C.seat_obs(obs, seat)
                ego_h, pi, value = network.apply(ts.params, ego_h, (ego_obs[None], last_done[None], goal[None]))
                action = pi.sample(seed=k_ego)
                log_prob = pi.log_prob(action)[0]
                action = action[0]
                part_h, part_action = C.grouped_policy(partner_net, frozen, seeds, part_h, part_obs, last_done, k_part)
                acts = C.seat_actions(action, part_action, seat)
                nobs, nstate, reward, dones, info = jax.vmap(env.step_env)(jax.random.split(k_step, n), state, acts)
                kind, faced = C.interactions(base_state(state), base_state(nstate),
                                             jnp.stack([acts[a] for a in agents], 1),
                                             jnp.stack([info["individual_reward"][a] for a in agents], 1))
                idx = jnp.arange(n)
                ended = dones["__all__"]
                ret = ret + reward[agents[0]]
                # all episodes are 450 steps and start together: they end together
                nobs, nstate, nseat, nseeds, ntouch, _ = jax.lax.cond(
                    ended.any(), lambda: reset(k_reset), lambda: (nobs, nstate, seat, seeds, touch, goal))
                feasible, ntouch = C.batch_context(nstate, nseat)
                flags = C.option_transition(goal, age, touch, kind[idx, seat], faced[idx, seat], feasible, ended,
                                            k_goal, timeout)
                r = (flags["success"].astype(jnp.float32) - wrong_pen * flags["wrong"]
                     - timeout_pen * flags["timeout"])
                tr = Transition(flags["terminate"] | ended, last_done, action, value[0], r, log_prob, ego_obs, goal,
                                goal < C.NONE_GOAL)
                stats = C.option_stats(goal, flags)
                stats["episode_return"] = (ret * ended).sum()
                stats["episodes"] = ended.sum()
                ret = jnp.where(ended, 0.0, ret)
                runner = (ts, nstate, nobs, ended, ego_h, part_h, nseat, nseeds, flags["goal"], flags["age"], ntouch,
                          ret, upd, rng)
                return runner, (tr, stats)

            init_h = runner[4]
            runner, (traj, stats) = jax.lax.scan(env_step, runner, None, t_steps)
            (ts, state, obs, last_done, ego_h, part_h, seat, seeds, goal, age, touch, ret, upd, rng) = runner
            ego_obs, _ = C.seat_obs(obs, seat)
            _, _, last_val = network.apply(ts.params, ego_h, (ego_obs[None], last_done[None], goal[None]))

            def gae_step(carry, tr):
                gae, next_value = carry
                keep = 1.0 - tr.cut
                delta = tr.reward + config["GAMMA"] * next_value * keep - tr.value
                gae = delta + config["GAMMA"] * config["GAE_LAMBDA"] * keep * gae
                return (gae, tr.value), gae

            _, adv = jax.lax.scan(gae_step, (jnp.zeros((n,)), last_val[0]), traj, reverse=True, unroll=16)
            rng, sub = jax.random.split(rng)
            ts, losses = ppo_update(network, ts, traj, adv, adv + traj.value, init_h,
                                    lambda tr: (tr.obs, tr.last_done, tr.goal), config, sub)
            upd = upd + 1
            metric = jax.tree.map(lambda x: x.sum(0), stats)
            metric.update(total_loss=losses[0], value_loss=losses[1], actor_loss=losses[2], entropy=losses[3],
                          update=upd, env_step=upd * t_steps * n, reward=traj.reward.mean(),
                          mask_fraction=traj.mask.mean())
            jax.debug.callback(log_callback, metric, ordered=True)
            return (ts, state, obs, last_done, ego_h, part_h, seat, seeds, goal, age, touch, ret, upd, rng), None

        runner, _ = jax.lax.scan(update, runner, None, num_updates)
        return runner[0].params

    def log_callback(metric):
        metric = jax.tree.map(np.asarray, metric)
        update = int(metric["update"])
        summary = C.summarize_options({k: metric[k] for k in
                                       (*C.OUTCOMES, "success_steps", "puts", "accessible_puts")})
        episodes = float(metric["episodes"])
        log = {f"option/{k}": float(v) for k, v in summary.items()}
        log.update({f"train/{k}": float(metric[k]) for k in
                    ("total_loss", "value_loss", "actor_loss", "entropy", "reward", "mask_fraction")})
        log["option/no_goal_fraction"] = float(metric["no_goal_steps"]) / (t_steps * n)
        log["train/env_step"] = int(metric["env_step"])
        log["train/update"] = update
        if episodes:
            log["train/episode_return"] = float(metric["episode_return"]) / episodes
        if wandb.run is not None:
            wandb.log(log)
        if update == 1 or update % config["LOG_INTERVAL"] == 0 or update == num_updates:
            rates = " ".join(f"{t}={summary[f'{t}/success_rate']:.2f}" for t in C.TYPES)
            print(f"[{_timestamp()}] update {update}/{num_updates} step {log['train/env_step']} "
                  f"success {summary['all/success_rate']:.3f} ({rates}) steps {summary['all/mean_steps']:.1f} "
                  f"put_ok {summary['put/accessible_share']:.2f} no_goal {log['option/no_goal_fraction']:.3f} "
                  f"return {log.get('train/episode_return', float('nan')):.1f} loss {log['train/total_loss']:.3f} "
                  f"entropy {log['train/entropy']:.3f}", flush=True)

    return train


def setup(config):
    """Frozen partners, env, initial parameters, run name -- shared by the trainers' run()."""
    seeds = tuple(int(s) for s in config["FROZEN_SEEDS"])
    frozen, frozen_config, run_ids = C.frozen_ippo(config["SET"], config["FROZEN_COND"], seeds)
    kwargs = C.env_kwargs(frozen_config)
    if kwargs.get("layout") != "palette_pool" or kwargs.get("pool_maps") != config["SET"]:
        raise ValueError(f"frozen runs trained on {kwargs.get('layout')} / {kwargs.get('pool_maps')}")
    env = jaxmarl.make(frozen_config.get("ENV_NAME", "overcooked_v3"), **kwargs)
    for key in ("ACTIVATION", "FC_DIM_SIZE", "GRU_HIDDEN_DIM"):
        config[key] = frozen_config.get(key, config.get(key))
    config["ENV_KWARGS"] = kwargs
    config["FROZEN_RUN_IDS"] = {str(k): v for k, v in run_ids.items()}
    init_seed = config.get("INIT_SEED")
    config["INIT_SEED"] = seeds[int(config["SEED"]) % len(seeds)] if init_seed is None else int(init_seed)
    return frozen, env, seeds


def finish(config, params, kind):
    """Save the final checkpoint, upload it as the run's final artifact, close the run."""
    path = Path(config["SAVES_DIR"]) / f"{config['RUN_NAME']}_vmap0.safetensors"
    path, config_path = save_policy(jax.device_get(params), config, path)
    print(f"[{_timestamp()}] Saved {kind} checkpoint: {path}", flush=True)
    if config.get("upload_final_checkpoint") and wandb.run is not None and config["wandb_mode"] != "disabled":
        _log_final_checkpoint_artifact(config, [path], config_path)
    if wandb.run is not None:
        wandb.finish()
    return path


def start_wandb(config, kind):
    config["wandb_mode"] = _resolve_wandb_mode(config)
    # 11-06 (user): run names unique in a project -- set and seed in the name
    # 11-24: RUN_NAME_SUFFIX keeps variants' names unique in the project (e.g. the long preparation runs: ..._long)
    suffix = f"_{config['RUN_NAME_SUFFIX']}" if config.get("RUN_NAME_SUFFIX") else ""
    config["RUN_NAME"] = config.get("RUN_NAME") or f"hl_{kind}_{config['SET']}_seed{config['SEED']}{suffix}"
    wandb.init(**_wandb_target(config), config=config, mode=config["wandb_mode"], name=config["RUN_NAME"],
               group=config.get("WANDB_GROUP") or f"hl_{kind}", job_type="train",
               tags=list(dict.fromkeys([*(config.get("WANDB_TAGS") or []), "HighLevel", kind, config["SET"]])),
               notes=config.get("NOTES"))
    wandb.define_metric("train/env_step")
    for prefix in ("train/*", "option/*", "prep/*"):
        wandb.define_metric(prefix, step_metric="train/env_step")


def run(config):
    config = OmegaConf.to_container(config, resolve=True)
    frozen, env, seeds = setup(config)
    num_actions = env.action_space(env.agents[0]).n
    network = option_network(config, num_actions)
    rng = jax.random.PRNGKey(int(config["SEED"]))
    rng, init_rng = jax.random.split(rng)
    obs_shape = env.observation_space(env.agents[0]).shape
    params = network.init(init_rng, initial_hidden(1, config),
                          (jnp.zeros((1, 1, *obs_shape)), jnp.zeros((1, 1), bool), jnp.zeros((1, 1), jnp.int32)))
    if config["INIT_FROM_IPPO"]:
        params = C.graft_params(params, C.take_params(frozen, seeds.index(config["INIT_SEED"])))
    train = make_train(config, env, len(seeds))
    start_wandb(config, "option")
    print(f"[{_timestamp()}] option policy {config['RUN_NAME']}: {config['NUM_ENVS']} envs x {config['NUM_STEPS']} "
          f"steps, {int(config['TOTAL_TIMESTEPS'])} steps, partners = IPPO seeds {list(seeds)} "
          f"({config['PARTNER_GROUPS']} groups), init {'IPPO seed %d' % config['INIT_SEED'] if config['INIT_FROM_IPPO'] else 'random'}",
          flush=True)
    t0 = time.time()
    params = jax.block_until_ready(jax.jit(train)(rng, frozen, params))
    print(f"[{_timestamp()}] trained in {time.time() - t0:.0f} s", flush=True)
    return finish(config, params, "option")


@hydra.main(version_base=None, config_path="../../conf", config_name="hl_option_overcooked_v3")
def main(config):
    run(config)


if __name__ == "__main__":
    if load_project_env():
        print(f"[{_timestamp()}] Loaded project .env")
    main()
