"""Piece B of the hierarchical agent (11-20, user): the coordination-preparation (협응 대비) high-level action. Its
low-level policy acts only in the alert windows, the 20 steps before each change (decisions at steps 55-74, 130-149,
205-224, 280-299, 355-374 of the 450-step palette episode).

Outside the windows the ego seat is played by a frozen baseline IPPO-RNN of the set (user: "일단은 고정 IPPO"; the
ego's own ordinary options later -- the ego's out-of-window player is the ego_seeds / ippo_net pair of make_train,
the one place to swap). Its GRU sees every step, the window steps included, so it takes over after a window with an
up-to-date state. Partner = a frozen IPPO-RNN of the same set, another or the same seed (PARTNER_OTHER_SEED). Seat,
ego seed and partner seed are drawn per env group and episode (common.grouped_policy); F, G are never seen.

Reward of a window (user: "전환 후 평범하게 agent 플레이를 진행해서, 점수를 reward로"): the TEAM points scored from the
change on while the ego plays normally (IPPO), over POST_STEPS steps -- default 55, the steps until the next window
opens (11-20 decision: the same horizon for all five windows, the last one included, which would otherwise run 75
steps to the episode's end; the policy does not see which window it is in, so a uniform horizon keeps the return
comparable across windows; -1 gives the user's literal rule, until the next window or the episode's end). It is
paid at the window's last step (REWARD_SCALE, default 1/20 = soups), and each window is its own PPO episode (no
bootstrap past it). The preparation policy's GRU runs on every step (the context before the window), and PPO
recomputes each window from the hidden state it had at the window's first step.

One update = one whole episode per env (all envs start together; NUM_STEPS is the episode). With COUNTERFACTUAL the
same episodes are played again with the same keys and IPPO also in the windows: up to the first window the two runs
are identical, so the post-change scores of both (and the episode totals) measure the gain of preparation during
training (prep/score vs prep/score_ippo, prep/gain, per window prep/window<k>/...). REWARD_BASELINE=counterfactual
pays the difference instead of the raw score (lower variance; default none, the user's raw score).

    PYTHONPATH=. python baselines/HighLevel/prep_train.py SET=split_2_family SEED=0 [NUM_ENVS=... TOTAL_TIMESTEPS=...]
Run name hl_prep_<set>_seed<k>; checkpoint <SAVES_DIR>/hl_prep_<set>_seed<k>_vmap0.safetensors + _config.yaml.
"""

import sys
from pathlib import Path as _Path

# 11-24: run as a plain script (local_dispatch.sh sets no PYTHONPATH), the repository root must be importable
sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import time

import hydra
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.training.train_state import TrainState
from omegaconf import OmegaConf

import wandb
from baselines.HighLevel import common as C
from baselines.HighLevel.option_train import Transition, finish, lr_schedule, ppo_update, setup, start_wandb
from baselines.HighLevel.policies import initial_hidden, prep_network
from baselines.IPPO.ippo_overcooked_v3 import _timestamp
from jaxmarl._env import load_project_env


def post_horizons(changes, alert, period, max_steps, post_steps):
    """Steps of team score after each change that pay its window."""
    if post_steps is None or post_steps < 0:
        return tuple(min(period - alert, max_steps - c) if k + 1 < len(changes) else max_steps - c
                     for k, c in enumerate(changes))
    return tuple(min(int(post_steps), max_steps - c) for c in changes)


def make_train(config, env, num_frozen, init_index=None):
    n, groups = config["NUM_ENVS"], config["PARTNER_GROUPS"]
    changes, alert, period = C.window_layout(env)
    max_steps = int(env.max_steps)
    windows = len(changes)
    outside, tail = period - alert, max_steps - windows * period
    horizons = post_horizons(changes, alert, period, max_steps, config["POST_STEPS"])
    if n % groups or (windows * n) % config["NUM_MINIBATCHES"]:
        raise ValueError("NUM_ENVS must be a multiple of PARTNER_GROUPS, and 5 * NUM_ENVS of NUM_MINIBATCHES")
    num_updates = int(config["TOTAL_TIMESTEPS"]) // (n * max_steps)
    config["NUM_UPDATES"] = num_updates
    config["NUM_STEPS"] = max_steps
    config["POST_HORIZONS"] = list(horizons)
    num_actions = env.action_space(env.agents[0]).n
    network = prep_network(config, num_actions)
    ippo_net = prep_network(config, num_actions)  # the frozen IPPO-RNN (same module)
    counterfactual = bool(config["COUNTERFACTUAL"])
    baseline = config["REWARD_BASELINE"]
    if baseline == "counterfactual" and not counterfactual:
        raise ValueError("REWARD_BASELINE=counterfactual needs COUNTERFACTUAL=true")
    scale = float(config["REWARD_SCALE"])
    agents = env.agents

    def train(rng, frozen, params):
        tx = optax.chain(optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
                         optax.adam(lr_schedule(config, num_updates), eps=1e-5))
        train_state = TrainState.create(apply_fn=network.apply, params=params, tx=tx)

        def update(carry, _):
            train_state, upd, rng = carry
            rng, k_env, k_seat, k_ego, k_part, k_run, k_ppo = jax.random.split(rng, 7)
            obs, state = jax.vmap(env.reset)(jax.random.split(k_env, n))
            seat = jax.random.randint(k_seat, (n,), 0, 2)
            ego_seeds = jax.random.randint(k_ego, (groups,), 0, num_frozen)
            if config.get("EGO_INIT_SEED_ONLY") and init_index is not None:  # 11-23 (review): the window policy's own seed
                ego_seeds = jnp.full((groups,), init_index, jnp.int32)
            if config["PARTNER_OTHER_SEED"]:
                part_seeds = (ego_seeds + jax.random.randint(k_part, (groups,), 1, num_frozen)) % num_frozen
            else:
                part_seeds = jax.random.randint(k_part, (groups,), 0, num_frozen)
            zeros = initial_hidden(n, config)
            start = jnp.ones((n,), bool)
            prep_u = (state, obs, start, zeros, zeros, zeros)
            ippo_u = (state, obs, start, zeros, zeros, zeros) if counterfactual else None
            params = train_state.params

            def play(u, keys, window, prep):
                state, obs, last_done, ego_h, part_h, prep_h = u
                k_e, k_p, k_s, k_a = keys
                ego_obs, part_obs = C.seat_obs(obs, seat)
                # the out-of-window ego (frozen IPPO now; the agent's own options later) sees every step
                ego_h, ippo_action = C.grouped_policy(ippo_net, frozen, ego_seeds, ego_h, ego_obs, last_done, k_e)
                part_h, part_action = C.grouped_policy(ippo_net, frozen, part_seeds, part_h, part_obs, last_done, k_p)
                record = None
                action = ippo_action
                if prep:
                    prep_h, pi, value = network.apply(params, prep_h, (ego_obs[None], last_done[None]))
                    prep_action = pi.sample(seed=k_a)
                    record = (ego_obs, last_done, prep_action[0], pi.log_prob(prep_action)[0], value[0],
                              prep_action[0] == ippo_action)
                    if window:
                        action = prep_action[0]
                acts = C.seat_actions(action, part_action, seat)
                obs, state, reward, dones, _ = jax.vmap(env.step_env)(jax.random.split(k_s, n), state, acts)
                return (state, obs, dones["__all__"], ego_h, part_h, prep_h), reward[agents[0]], record

            def step(window):
                def body(c, _):
                    prep_u, ippo_u, rng = c
                    rng, *keys = jax.random.split(rng, 5)  # the same keys in both runs
                    prep_u, r_prep, record = play(prep_u, keys, window, True)
                    r_ippo = jnp.zeros_like(r_prep)
                    if counterfactual:
                        ippo_u, r_ippo, _ = play(ippo_u, keys, window, False)
                    return (prep_u, ippo_u, rng), (r_prep, r_ippo, record if window else None)
                return body

            def stretch(c, _):
                c, (r_out, q_out, _) = jax.lax.scan(step(False), c, None, outside)
                h0 = c[0][5]
                c, (r_win, q_win, rec) = jax.lax.scan(step(True), c, None, alert)
                return c, (jnp.concatenate([r_out, r_win]), jnp.concatenate([q_out, q_win]), rec, h0)

            c, (r_str, q_str, rec, h0) = jax.lax.scan(stretch, (prep_u, ippo_u, k_run), None, windows)
            c, (r_tail, q_tail, _) = jax.lax.scan(step(False), c, None, tail)
            rewards = jnp.concatenate([r_str.reshape(windows * period, n), r_tail])  # [max_steps, n], team points
            rewards_ippo = jnp.concatenate([q_str.reshape(windows * period, n), q_tail])
            score = jnp.stack([rewards[c_:c_ + h].sum(0) for c_, h in zip(changes, horizons)])  # [windows, n]
            score_ippo = jnp.stack([rewards_ippo[c_:c_ + h].sum(0) for c_, h in zip(changes, horizons)])
            paid = score - score_ippo if baseline == "counterfactual" else score

            # the window transitions as sequences [alert, windows * n]
            obs_w, done_w, act_w, logp_w, val_w, agree_w = jax.tree.map(
                lambda x: jnp.moveaxis(x, 0, 1).reshape(alert, windows * n, *x.shape[3:]), rec)
            reward_w = jnp.zeros((alert, windows * n)).at[-1].set(paid.reshape(-1) * scale)
            cut = jnp.zeros((alert, windows * n), bool).at[-1].set(True)
            traj = Transition(cut, done_w, act_w, val_w, reward_w, logp_w, obs_w,
                              jnp.zeros((alert, windows * n), jnp.int32), jnp.ones((alert, windows * n), bool))

            def gae_step(carry, tr):
                gae, next_value = carry
                keep = 1.0 - tr.cut
                delta = tr.reward + config["GAMMA"] * next_value * keep - tr.value
                gae = delta + config["GAMMA"] * config["GAE_LAMBDA"] * keep * gae
                return (gae, tr.value), gae

            _, adv = jax.lax.scan(gae_step, (jnp.zeros((windows * n,)), jnp.zeros((windows * n,))), traj, reverse=True)
            train_state, losses = ppo_update(network, train_state, traj, adv, adv + traj.value,
                                             h0.reshape(windows * n, -1), lambda tr: (tr.obs, tr.last_done),
                                             config, k_ppo)
            upd = upd + 1
            metric = {"score": score.mean(1), "score_ippo": score_ippo.mean(1), "episode": rewards.sum(0).mean(),
                      "episode_ippo": rewards_ippo.sum(0).mean(), "agree": agree_w.mean(),
                      "value": val_w.mean(), "total_loss": losses[0], "value_loss": losses[1],
                      "actor_loss": losses[2], "entropy": losses[3], "update": upd, "env_step": upd * n * max_steps}
            jax.debug.callback(log_callback, metric, ordered=True)
            return (train_state, upd, rng), None

        (train_state, _, _), _ = jax.lax.scan(update, (train_state, jnp.int32(0), rng), None, num_updates)
        return train_state.params

    def log_callback(metric):
        m = jax.tree.map(np.asarray, metric)
        update = int(m["update"])
        log = {"train/env_step": int(m["env_step"]), "train/update": update}
        log.update({f"train/{k}": float(m[k]) for k in ("total_loss", "value_loss", "actor_loss", "entropy")})
        log["prep/score"] = float(m["score"].mean())
        log["prep/value"] = float(m["value"])
        log["prep/agreement_with_ippo"] = float(m["agree"])
        log["prep/episode_return"] = float(m["episode"])
        for k in range(windows):
            log[f"prep/window{k}/score"] = float(m["score"][k])
        if counterfactual:
            log["prep/score_ippo"] = float(m["score_ippo"].mean())
            log["prep/gain"] = log["prep/score"] - log["prep/score_ippo"]
            log["prep/episode_return_ippo"] = float(m["episode_ippo"])
            log["prep/episode_gain"] = log["prep/episode_return"] - log["prep/episode_return_ippo"]
            for k in range(windows):
                log[f"prep/window{k}/score_ippo"] = float(m["score_ippo"][k])
                log[f"prep/window{k}/gain"] = float(m["score"][k] - m["score_ippo"][k])
        if wandb.run is not None:
            wandb.log(log)
        if update == 1 or update % config["LOG_INTERVAL"] == 0 or update == num_updates:
            cf = (f" (IPPO {log['prep/score_ippo']:.2f}, gain {log['prep/gain']:+.2f}; episode "
                  f"{log['prep/episode_return']:.1f} vs {log['prep/episode_return_ippo']:.1f})") if counterfactual else ""
            print(f"[{_timestamp()}] update {update}/{num_updates} step {log['train/env_step']} post-change score "
                  f"{log['prep/score']:.2f}{cf} agree {log['prep/agreement_with_ippo']:.2f} "
                  f"loss {log['train/total_loss']:.3f} entropy {log['train/entropy']:.3f}", flush=True)

    return train


def run(config):
    config = OmegaConf.to_container(config, resolve=True)
    frozen, env, seeds = setup(config)
    num_actions = env.action_space(env.agents[0]).n
    network = prep_network(config, num_actions)
    rng = jax.random.PRNGKey(int(config["SEED"]))
    rng, init_rng = jax.random.split(rng)
    obs_shape = env.observation_space(env.agents[0]).shape
    params = network.init(init_rng, initial_hidden(1, config), (jnp.zeros((1, 1, *obs_shape)), jnp.zeros((1, 1), bool)))
    if config["INIT_FROM_IPPO"]:
        params = C.graft_params(params, C.take_params(frozen, seeds.index(config["INIT_SEED"])))
    train = make_train(config, env, len(seeds),
                       seeds.index(config["INIT_SEED"]) if config["INIT_FROM_IPPO"] else None)
    start_wandb(config, "prep")
    print(f"[{_timestamp()}] preparation policy {config['RUN_NAME']}: {config['NUM_ENVS']} envs, "
          f"{config['NUM_UPDATES']} updates of one episode each, windows paid by {config['POST_HORIZONS']} steps, "
          f"counterfactual {config['COUNTERFACTUAL']}, init "
          f"{'IPPO seed %d' % config['INIT_SEED'] if config['INIT_FROM_IPPO'] else 'random'}", flush=True)
    t0 = time.time()
    params = jax.block_until_ready(jax.jit(train)(rng, frozen, params))
    print(f"[{_timestamp()}] trained in {time.time() - t0:.0f} s", flush=True)
    return finish(config, params, "preparation")


@hydra.main(version_base=None, config_path="../../conf", config_name="hl_prep_overcooked_v3")
def main(config):
    run(config)


if __name__ == "__main__":
    if load_project_env():
        print(f"[{_timestamp()}] Loaded project .env")
    main()
