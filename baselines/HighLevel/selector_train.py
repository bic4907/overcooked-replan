"""The hierarchical agent's high-level selector (11-24, user; ledger item 8): trained so that the whole 450-step episode
is played by its high-level choices, executed by the frozen low-level policies of pieces A and B (selector.py has the
actions, masks, decision points and inputs).

Setting: the baseline's own (palette_pool A + B-E, a change every 75 steps, alert 20, 450 steps; F, G never seen),
the env built from the frozen IPPO-RNN runs of the set (option_train.setup). Partner: a frozen baseline IPPO-RNN, seeds
FROZEN_SEEDS (0-6; 7-9 kept for the evaluation), one per env group and episode, the ego's seat drawn per env and
episode. Low level (11-24, user): the option policy hl_option_<set>_seed<LOW_SEED> and the preparation policy
hl_prep_<set>_seed<LOW_SEED>[_long] (PREP_VARIANT auto: the long run when it finished, else the short one), local
checkpoint or the W&B run's final artifact; their resolved names are written into the run config.

SMDP PPO over decision points (11-24, user): the reward of a decision is the TEAM sparse reward summed from its step
until the next decision (REWARD_SCALE, default 1/20 = soups; steps with nothing valid, the no-goal fallback, belong to
the decision before them), discounted by the elapsed steps k: delta = R + GAMMA^k V(next) - V, GAE with GAMMA^k *
GAE_LAMBDA per decision; the episode's end is terminal. One update = one whole 450-step episode per env (all envs start
together, as prep_train.py), so there is no bootstrap at a rollout's end; PPO recomputes the gated recurrence from the
episode start (minibatches over envs).

Logged per update: the team episode score (the headline), decisions per episode and their reasons, the choice shares
(all, and inside the alert windows: PREPARE's share there is the preparation the selector buys), the masks' check
(sel/invalid_choices, sel/prepare_outside_window, sel/infeasible_type must stay 0), the reward bookkeeping check
(check/unowned_reward = team points before an episode's first decision; the decisions' rewards add up to the score
minus it), and the selected options' outcomes as option_train.py logs them.

    PYTHONPATH=. python baselines/HighLevel/selector_train.py SET=split_2_family SEED=0 [PARTNER_PRED=false]
Run name hl_selector_<set>_seed<k> (PARTNER_PRED false: ..._nopred); checkpoint <SAVES_DIR>/<name>_vmap0.safetensors
({selector, predictor} parameters, so the run is self-contained) + _config.yaml, uploaded as the final artifact.
"""

import sys
from pathlib import Path as _Path

# 11-24: run as a plain script (local_dispatch.sh sets no PYTHONPATH), the repository root must be importable
sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import time
from typing import NamedTuple

import hydra
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.training.train_state import TrainState
from omegaconf import OmegaConf

import wandb
from baselines.HighLevel import common as C
from baselines.HighLevel import selector as S
from baselines.HighLevel.option_train import finish, lr_schedule, ppo_update, setup, start_wandb
from baselines.HighLevel.policies import initial_hidden, prep_network
from baselines.IPPO.ippo_overcooked_v3 import _timestamp
from jaxmarl._env import load_project_env


class SelTransition(NamedTuple):
    obs: jnp.ndarray
    extra: jnp.ndarray
    valid: jnp.ndarray
    decide: jnp.ndarray
    last_done: jnp.ndarray
    action: jnp.ndarray
    value: jnp.ndarray
    log_prob: jnp.ndarray
    mask: jnp.ndarray  # a decision was taken (the only steps in the loss)
    reward: jnp.ndarray
    ended: jnp.ndarray


def smdp_gae(traj, gamma, lam):
    """Advantages at the decision steps of [T, N] step sequences (0 elsewhere), and the reward each decision owns."""

    def body(carry, tr):
        acc, k, next_v, next_adv = carry
        end = tr.ended.astype(jnp.float32)  # nothing follows the episode's last step
        acc, k, next_v, next_adv = acc * (1 - end), k * (1 - end), next_v * (1 - end), next_adv * (1 - end)
        acc, k = acc + tr.reward, k + 1.0
        disc = gamma ** k
        delta = acc + disc * next_v - tr.value
        adv = delta + disc * lam * next_adv
        d = tr.mask.astype(jnp.float32)
        owned = acc * d
        carry = (acc * (1 - d), k * (1 - d), jnp.where(tr.mask, tr.value, next_v), jnp.where(tr.mask, adv, next_adv))
        return carry, (adv * d, owned)

    n = traj.reward.shape[1]
    z = jnp.zeros((n,))
    _, (adv, owned) = jax.lax.scan(body, (z, z, z, z), traj, reverse=True)
    return adv, owned


def make_train(config, env, num_frozen):
    n, groups = config["NUM_ENVS"], config["PARTNER_GROUPS"]
    if n % groups or n % config["NUM_MINIBATCHES"]:
        raise ValueError("NUM_ENVS must be a multiple of PARTNER_GROUPS and NUM_MINIBATCHES")
    max_steps = int(env.max_steps)
    num_updates = int(config["TOTAL_TIMESTEPS"]) // (n * max_steps)
    config["NUM_UPDATES"] = num_updates
    config["NUM_STEPS"] = max_steps
    num_actions = env.action_space(env.agents[0]).n
    sel_net = S.selector_network(config)
    partner_net = prep_network(config, num_actions)
    init_agent, act, after = S.make_agent(env, config, num_actions)
    scale = float(config["REWARD_SCALE"])
    agents = env.agents

    def train(rng, frozen, params, low):
        opt_p, prep_p, pred_p = low
        tx = optax.chain(optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
                         optax.adam(lr_schedule(config, num_updates), eps=1e-5))
        train_state = TrainState.create(apply_fn=sel_net.apply, params=params, tx=tx)

        def update(carry, _):
            ts, upd, rng = carry
            rng, k_env, k_seat, k_part, k_run, k_ppo = jax.random.split(rng, 6)
            obs, state = jax.vmap(env.reset)(jax.random.split(k_env, n))
            seat = jax.random.randint(k_seat, (n,), 0, 2)
            seeds = jax.random.randint(k_part, (groups,), 0, num_frozen)
            bundle = (ts.params, opt_p, prep_p, pred_p)

            def step(c, t):
                state, obs, agent, part_h, last_done, rng = c
                rng, k_a, k_p, k_s, k_o = jax.random.split(rng, 5)
                ego_obs, part_obs = C.seat_obs(obs, seat)
                agent, ego_action, rec = act(bundle, agent, ego_obs, t, k_a)
                part_h, part_action = C.grouped_policy(partner_net, frozen, seeds, part_h, part_obs, last_done, k_p)
                acts = C.seat_actions(ego_action, part_action, seat)
                nobs, nstate, reward, dones, info = jax.vmap(env.step_env)(jax.random.split(k_s, n), state, acts)
                ended = dones["__all__"]
                agent, ostats = after(agent, state, nstate, jnp.stack([acts[a] for a in agents], 1),
                                      jnp.stack([info["individual_reward"][a] for a in agents], 1), seat, ended, t, k_o)
                r = reward[agents[0]]
                tr = SelTransition(rec["obs"], rec["extra"], rec["valid"], rec["decide"], rec["last_done"],
                                   rec["choice"], rec["value"], rec["log_prob"], rec["decide"], r * scale, ended)
                stats = {**S.decision_stats(rec), **ostats, "reward": r.sum()}
                return (nstate, nobs, agent, part_h, ended, rng), (tr, stats)

            init = (state, obs, init_agent(n, state, seat), initial_hidden(n, config), jnp.ones((n,), bool), k_run)
            _, (traj, stats) = jax.lax.scan(step, init, jnp.arange(max_steps))
            adv, owned = smdp_gae(traj, config["GAMMA"], config["GAE_LAMBDA"])
            ts, losses = ppo_update(sel_net, ts, traj, adv, adv + traj.value, initial_hidden(n, config),
                                    lambda tr: (tr.obs, tr.extra, tr.valid, tr.decide, tr.last_done), config, k_ppo)
            upd = upd + 1
            metric = jax.tree.map(lambda x: x.sum(0), stats)
            metric.update(total_loss=losses[0], value_loss=losses[1], actor_loss=losses[2], entropy=losses[3],
                          update=upd, env_step=upd * n * max_steps, owned_reward=owned.sum() / scale,
                          value=(traj.value * traj.mask).sum() / jnp.maximum(traj.mask.sum(), 1))
            jax.debug.callback(log_callback, metric, ordered=True)
            return (ts, upd, rng), None

        (train_state, _, _), _ = jax.lax.scan(update, (train_state, jnp.int32(0), rng), None, num_updates)
        return train_state.params

    def log_callback(metric):
        m = jax.tree.map(np.asarray, metric)
        update = int(m["update"])
        log = summarize(m, n)
        log.update({f"train/{k}": float(m[k]) for k in ("total_loss", "value_loss", "actor_loss", "entropy", "value")})
        log["train/env_step"] = int(m["env_step"])
        log["train/update"] = update
        if wandb.run is not None:
            wandb.log(log)
        if update == 1 or update % config["LOG_INTERVAL"] == 0 or update == num_updates:
            shares = " ".join(f"{a}={log[f'sel/choice/{a}']:.2f}" for a in ACTION_NAMES)
            print(f"[{_timestamp()}] update {update}/{num_updates} step {log['train/env_step']} score "
                  f"{log['train/episode_return']:.1f} decisions/ep {log['sel/decisions_per_episode']:.1f} ({shares}) "
                  f"prepare-in-window {log['sel/window_choice/prepare']:.2f} option success "
                  f"{log['option/all/success_rate']:.2f} invalid {int(log['sel/invalid_choices'])} "
                  f"loss {log['train/total_loss']:.3f} entropy {log['train/entropy']:.3f}", flush=True)

    return train


ACTION_NAMES = (*C.TYPES, "prepare")


def summarize(m, episodes):
    """The logged numbers of one update's (or one evaluation's) summed statistics m over `episodes` episodes."""
    log = {"train/episode_return": float(m["reward"]) / episodes,
           "sel/decisions_per_episode": float(m["decisions"]) / episodes,
           "sel/invalid_choices": float(m["invalid"]), "sel/prepare_outside_window": float(m["prepare_outside"]),
           "sel/infeasible_type": float(m["infeasible_type"]),
           "sel/interrupted_per_episode": float(m["interrupted"]) / episodes,
           "sel/prepare_steps_per_episode": float(m["prepare_steps"]) / episodes,
           "sel/no_action_steps_per_episode": float(m["no_goal_steps"] - m["prepare_steps"]) / episodes,
           "check/unowned_reward": float(m["reward"] - m["owned_reward"]) if "owned_reward" in m else float("nan")}
    total, in_window = max(float(m["decisions"]), 1.0), max(float(m["decisions_window"]), 1.0)
    for i, a in enumerate(ACTION_NAMES):
        log[f"sel/choice/{a}"] = float(m["choices"][i]) / total
        log[f"sel/window_choice/{a}"] = float(m["choices_window"][i]) / in_window
    for i, r in enumerate(S.REASONS):
        log[f"sel/reason/{r}"] = float(m["reasons"][i]) / total
    summary = C.summarize_options({k: m[k] for k in (*C.OUTCOMES, "success_steps", "puts", "accessible_puts")})
    log.update({f"option/{k}": float(v) for k, v in summary.items()})
    return log


def resolve_low(config):
    """Load the frozen low level and write the resolved names into the config."""
    low_seed = int(config["SEED"] if config.get("LOW_SEED") is None else config["LOW_SEED"])
    config["LOW_SEED"] = low_seed
    opt_p, opt_cfg, opt_name = S.resolve_low_level("option", config["SET"], low_seed, config["LOW_PROJECT"])
    prep_p, prep_cfg, prep_name = S.resolve_low_level("prep", config["SET"], low_seed, config["LOW_PROJECT"],
                                                      config["PREP_VARIANT"])
    for name, cfg in ((opt_name, opt_cfg), (prep_name, prep_cfg)):
        if cfg is not None and (cfg.get("SET") != config["SET"] or cfg.get("ENV_KWARGS") != config["ENV_KWARGS"]):
            raise SystemExit(f"{name}: trained on {cfg.get('SET')} / {cfg.get('ENV_KWARGS')}, not this setting")
    config["OPTION_RUN"], config["PREP_RUN"] = opt_name, prep_name
    if config.get("OPTION_TIMEOUT") is None:  # the option policy's own timeout
        config["OPTION_TIMEOUT"] = int((opt_cfg or {}).get("OPTION_TIMEOUT", 40))
    pred_p = None
    if config["PARTNER_PRED"]:
        if not _Path(config["PRED_PATH"]).exists():
            raise SystemExit(f"{config['PRED_PATH']}: missing (results/ is not rsynced to the servers: copy it)")
        pred_p = S.load_predictor(config["PRED_PATH"])
    return opt_p, prep_p, pred_p


def run(config):
    config = OmegaConf.to_container(config, resolve=True)
    if not config["PARTNER_PRED"]:  # 11-24 (user): the ablation's run names stay unique in the project
        config["RUN_NAME_SUFFIX"] = "_".join(x for x in ("nopred", config.get("RUN_NAME_SUFFIX")) if x)
    frozen, env, seeds = setup(config)
    low = resolve_low(config)
    rng = jax.random.PRNGKey(int(config["SEED"]))
    rng, init_rng = jax.random.split(rng)
    obs_shape = env.observation_space(env.agents[0]).shape
    params = S.init_selector(config, obs_shape, init_rng,
                             C.take_params(frozen, seeds.index(config["INIT_SEED"])) if config["SEL_INIT_CNN"] else None)
    train = make_train(config, env, len(seeds))
    start_wandb(config, "selector")
    print(f"[{_timestamp()}] selector {config['RUN_NAME']}: {config['NUM_ENVS']} envs, {config['NUM_UPDATES']} updates "
          f"of one episode each; low level {config['OPTION_RUN']} + {config['PREP_RUN']}; partner prediction "
          f"{config['PRED_PATH'] if config['PARTNER_PRED'] else 'off (zeros)'}; partners IPPO seeds {list(seeds)}",
          flush=True)
    t0 = time.time()
    params = jax.block_until_ready(jax.jit(train)(rng, frozen, params, low))
    print(f"[{_timestamp()}] trained in {time.time() - t0:.0f} s", flush=True)
    bundle = {"selector": params, **({"predictor": low[2]} if low[2] is not None else {})}
    return finish(config, bundle, "selector")


@hydra.main(version_base=None, config_path="../../conf", config_name="hl_selector_overcooked_v3")
def main(config):
    run(config)


if __name__ == "__main__":
    if load_project_env():
        print(f"[{_timestamp()}] Loaded project .env")
    main()
