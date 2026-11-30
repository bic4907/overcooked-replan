"""Population Play (PP) for Overcooked V3 (11-12, the partner zoo).

PP_SIZE policies train together in one run: every episode pairs two members of
the population at random and both learn from it. Built on the V3 IPPO trainer
(networks, PPO loss, logging) with the actors laid out by member:

  the NUM_ENVS envs are cut into PP_SIZE groups of G envs; in group g, seat 0 is
  member g and seat 1 is member (g + shift) % PP_SIZE, so member k plays seat 0
  of group k and seat 1 of group (k - shift) % PP_SIZE -- 2G actors each.

``shift`` is drawn again whenever the episodes end (fixed-length episodes that
all start at reset end together), so the pairing holds for a whole episode and
a member's recurrent state is reset whenever its seat changes owner. shift = 0
is self-play. The whole run costs one self-play run; each member sees 1/PP_SIZE
of its data, so TOTAL_TIMESTEPS is per population. Each member is saved as
``..._vmap<k>.safetensors``, the layout every evaluator reads.

MEP stage 1 (Zhao et al., AAAI 2023, 11-16): PP_SELF_PLAY pairs every member
with itself (shift 0, as MEP trains its population), and MEP_ALPHA > 0 adds the
population-entropy bonus to the reward, r + alpha * -log pi_bar(a|o) with
pi_bar the mean of all members' policies at the same observation (alg. 1,
eq. 5; alpha 0.01, N = 5 in the paper). Each member's policy is run on every
member's trajectory with its own recurrent state. CHECKPOINT_INIT /
CHECKPOINT_FRACTIONS / CHECKPOINT_RETURNS save every member at those updates
with its own return, as the IPPO trainer does, so the MEP best response can
take FCP's three partners per member.

PBT (Jaderberg et al. 2017, as Carroll et al. 2019 run it for Overcooked; 11-16):
PBT_INTERVAL > 0 gives every member its own LR scale, entropy and value
coefficients, clip range and GAE lambda; every PBT_INTERVAL updates the member
with the lowest fitness (an EMA of its sparse training return) takes the best
member's weights, optimiser state and hyperparameters, and each of those
hyperparameters is then multiplied by 0.75 or 1.25 with probability 1/3 (lambda
moved by +-min(lambda, 1 - lambda) / 2), as human_aware_rl's pbt.py does. The
epoch count stays fixed (it sets array shapes), and fitness is the training
return instead of a separate round of evaluation games.

MEP and PBT as their papers and official code run them (11-27, user; conf/baseline/mep_population_paper.yaml,
pbt_paper.yaml): MEP_OFFICIAL_CHECKPOINTS keeps each MEP member's official stage-2 partners (after iteration 1,
the middle iteration and the best one, an iteration being PPO_RUN_UPDATES updates; _mep_official_files), and
PBT_SCHEDULE=pairs is Carroll et al.'s PBT (make_train_pbt_pairs: one member trains at a time against a fixed
partner, selection by separate evaluation games). Both off by default, the trainer otherwise unchanged.

ZSC-Eval's biased partners (HSP stage 1, as ZSC-Eval's train_bias_agent.py runs it; 11-18):
ZSC_W0 = one w0 of baselines/ZSCEval/events.py (a weight per OLD_EVENTS event, then
the sparse weight) with PP_SIZE=2. Member 0 is the biased agent, rewarded w0 . (its own
event counts) + w0[-1] * sparse and no shaping; member 1 its partner, rewarded as usual
(sparse + annealed shaping, ZSC-Eval's w1). The two always play each other: half the envs
put member 0 in seat 0, half in seat 1 (ZSC-Eval draws the seat per episode).

    PYTHONPATH=. python baselines/Population/pp_overcooked_v3.py scenario=palette_pool PP_SIZE=4 ...
"""

import json
import os
import sys
from pathlib import Path

import hydra
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.training.train_state import TrainState
from omegaconf import OmegaConf

import jaxmarl
import wandb
from jaxmarl._env import load_project_env
from jaxmarl.wrappers.baselines import LogWrapper

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # run as a script from the repo root
from baselines.IPPO.ippo_overcooked_v3 import (
    ActorCriticCNN,
    ActorCriticRNN,
    ScannedRNN,
    Transition,
    _architecture,
    _checkpoint_metadata,
    _checkpoint_update_steps,
    _log_final_checkpoint_artifact,
    _pool_mix_metrics,
    _prefixed_wandb_metrics,
    _resolve_wandb_mode,
    _timestamp,
    _wandb_metadata,
    _wandb_target,
)


def _checkpoint_prefix(config):
    return f"pp_{_architecture(config)}"


def member_index(num_envs, size, shift):
    """Flat actor index (seat a of env e is a * num_envs + e) of each member's
    2G actors: its seat-0 envs in group k, then its seat-1 envs in group
    (k - shift) % size."""
    group = num_envs // size
    k = jnp.arange(size)[:, None]
    seat0 = k * group + jnp.arange(group)[None, :]
    seat1 = num_envs + ((k - shift) % size) * group + jnp.arange(group)[None, :]
    return jnp.concatenate([seat0, seat1], axis=1)


def make_train(config):
    if str(config.get("PBT_SCHEDULE") or "").lower() == "pairs":
        return make_train_pbt_pairs(config)
    env = jaxmarl.make(config["ENV_NAME"], **dict(config["ENV_KWARGS"]))
    architecture = _architecture(config)
    size = int(config["PP_SIZE"])
    num_envs = int(config["NUM_ENVS"])
    if size < 2 or num_envs % size:
        raise ValueError("PP_SIZE must be at least 2 and divide NUM_ENVS")
    if int(config["NUM_MINIBATCHES"]) % size:
        raise ValueError("PP_SIZE must divide NUM_MINIBATCHES")

    config["NUM_ACTORS"] = env.num_agents * num_envs
    member_actors = config["NUM_ACTORS"] // size
    # a member's minibatches keep the self-play minibatch size
    member_minibatches = int(config["NUM_MINIBATCHES"]) // size
    config["NUM_UPDATES"] = config["TOTAL_TIMESTEPS"] // config["NUM_STEPS"] // num_envs
    config["MINIBATCH_SIZE"] = member_actors * config["NUM_STEPS"] // member_minibatches

    self_play = bool(config.get("PP_SELF_PLAY", False))
    pbt_interval = int(config.get("PBT_INTERVAL", 0))
    HP_KEYS = ("lr_scale", "ent_coef", "vf_coef", "clip_eps", "gae_lambda")
    mep_alpha = float(config.get("MEP_ALPHA", 0.0))
    group = num_envs // size
    zsc_w0 = config.get("ZSC_W0")
    if zsc_w0 is not None:
        from baselines.ZSCEval.events import OLD_EVENTS, PREP_EVENTS, base_state, prep_events, prep_tables, step_events

        zsc_w0 = jnp.asarray([float(v) for v in str(zsc_w0).split(",")], dtype=jnp.float32)
        # 11-20: a w0 of the preparation extension carries the two preparation events after OLD_EVENTS
        zsc_prep = prep_tables(env.phase_static_objects) if zsc_w0.shape[0] == len(PREP_EVENTS) + 1 else None
        if zsc_prep is None and zsc_w0.shape[0] != len(OLD_EVENTS) + 1:
            raise ValueError(f"ZSC_W0 needs {len(OLD_EVENTS)} (or {len(PREP_EVENTS)}) event weights and the sparse weight")
        if size != 2 or self_play or pbt_interval > 0 or mep_alpha > 0:
            raise ValueError("ZSC_W0 trains a biased agent and its partner: PP_SIZE=2, no self-play, PBT or MEP")

    checkpoint_updates = _checkpoint_update_steps(config)
    # 11-27 (user: MEP as its paper and official code): the official stage 1 saves each member after
    # PBT iteration 1, after iteration NUM_PBT_ITER // 2 and its best iteration (the highest self-play
    # return), the three partners of stage 2 (pbt_model_pool_entropy_parallel.py:464-491). An iteration
    # here is PPO_RUN_UPDATES updates (one official PPO run per member); see _mep_official_files.
    mep_official = bool(config.get("MEP_OFFICIAL_CHECKPOINTS", False))
    if mep_official:
        run_updates = int(config.get("PPO_RUN_UPDATES", 1))
        num_iterations = int(config["NUM_UPDATES"]) // max(run_updates, 1)
        if not self_play or pbt_interval > 0 or zsc_w0 is not None or run_updates < 1 or num_iterations < 2:
            raise ValueError("MEP_OFFICIAL_CHECKPOINTS needs PP_SELF_PLAY=true (no PBT / ZSC_W0), "
                             "PPO_RUN_UPDATES >= 1 and at least two iterations")
        config["MEP_ITERATIONS"] = num_iterations
        config["MEP_FIRST_UPDATE"] = run_updates
        config["MEP_MIDDLE_UPDATE"] = (num_iterations // 2) * run_updates
        checkpoint_updates = tuple(sorted(set(checkpoint_updates) | {
            u for u in (config["MEP_FIRST_UPDATE"], config["MEP_MIDDLE_UPDATE"]) if u < config["NUM_UPDATES"]}))
    checkpoint_init = bool(config.get("CHECKPOINT_INIT", False))
    checkpoint_returns = bool(config.get("CHECKPOINT_RETURNS", False))
    checkpoint_enabled = bool(checkpoint_updates or checkpoint_init) and config.get("SAVES_DIR") is not None
    if checkpoint_enabled:
        experiment_name, save_dir = _checkpoint_metadata(config)
        os.makedirs(save_dir, exist_ok=True)

        def member_path(k, update=None):
            tail = "" if update is None else f"_update{int(update):06d}"
            return os.path.join(
                save_dir,
                f"{_checkpoint_prefix(config)}_{experiment_name}_seed{config['SEED']}_vmap{k}{tail}.safetensors",
            )

        def write_return(path, update, value):
            if checkpoint_returns:
                value = float(value)
                with open(os.path.splitext(path)[0] + ".json", "w") as file:
                    json.dump({"update": int(update), "num_updates": int(config["NUM_UPDATES"]),
                               "sparse_episode_return": None if np.isnan(value) else value}, file)

        def save_members(params, update, returns):
            from jaxmarl.wrappers.baselines import save_params

            for k in range(size):
                path = member_path(k, update)
                save_params(jax.tree.map(lambda x: x[k], params), path)
                write_return(path, update, returns[k])
            print(f"[{_timestamp()}] Saved members at update {int(update)}", flush=True)

        def record_final(returns):
            # the final checkpoints are written after training; their returns are known here
            for k in range(size):
                write_return(member_path(k), config["NUM_UPDATES"], returns[k])

    env = LogWrapper(env, replace_info=False)
    obs_shape = env.observation_space(env.agents[0]).shape

    def create_learning_rate_fn():
        update_steps = config["NUM_UPDATES"]
        warmup_steps = int(config["LR_WARMUP"] * update_steps)
        steps_per_epoch = member_minibatches * config["UPDATE_EPOCHS"]
        warmup_fn = optax.linear_schedule(0.0, config["LR"], warmup_steps * steps_per_epoch)
        cosine_fn = optax.cosine_decay_schedule(
            config["LR"], max(update_steps - warmup_steps, 1) * steps_per_epoch
        )
        return optax.join_schedules([warmup_fn, cosine_fn], [warmup_steps * steps_per_epoch])

    learning_rate_fn = (
        create_learning_rate_fn() if config["ANNEAL_LR"] else optax.constant_schedule(config["LR"])
    )
    rew_shaping_anneal = optax.linear_schedule(
        init_value=1.0, end_value=0.0, transition_steps=config["REW_SHAPING_HORIZON"]
    )

    def train(rng):
        network_class = ActorCriticRNN if architecture == "rnn" else ActorCriticCNN
        network = network_class(env.action_space(env.agents[0]).n, config=config)
        tx = optax.chain(
            optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
            optax.adam(learning_rate_fn, eps=1e-5),
        )

        def init_member(key):
            init_x = (jnp.zeros((1, member_actors, *obs_shape)), jnp.zeros((1, member_actors)))
            params = network.init(
                key, ScannedRNN.initialize_carry(member_actors, config["GRU_HIDDEN_DIM"]), init_x
            )
            return TrainState.create(apply_fn=network.apply, params=params, tx=tx)

        rng, _rng = jax.random.split(rng)
        train_state = jax.vmap(init_member)(jax.random.split(_rng, size))
        if checkpoint_enabled and checkpoint_init:
            jax.debug.callback(save_members, train_state.params, jnp.int32(0),
                               jnp.full((size,), jnp.nan), ordered=True)

        rng, _rng = jax.random.split(rng)
        obsv, env_state = jax.vmap(env.reset)(jax.random.split(_rng, num_envs))
        init_hstate = jnp.stack(
            [ScannedRNN.initialize_carry(member_actors, config["GRU_HIDDEN_DIM"])] * size
        )
        rng, _rng = jax.random.split(rng)
        init_shift = (jnp.int32(0) if self_play else jnp.int32(1) if zsc_w0 is not None
                      else jax.random.randint(_rng, (), 0, size))
        # every member's recurrent state on every member's actors (evaluator, owner, M, H), for pi_bar
        init_pop_hstate = jnp.stack([init_hstate] * size)
        # per-member hyperparameters (all equal unless PBT mutates them) and PBT fitness
        init_hp = {"lr_scale": jnp.ones(size), "ent_coef": jnp.full(size, float(config["ENT_COEF"])),
                   "vf_coef": jnp.full(size, float(config["VF_COEF"])),
                   "clip_eps": jnp.full(size, float(config["CLIP_EPS"])),
                   "gae_lambda": jnp.full(size, float(config["GAE_LAMBDA"]))}
        init_pbt = (init_hp, jnp.zeros(size))

        def flat_obs(obs):
            return jnp.stack([obs[a] for a in env.agents]).reshape(-1, *obs_shape)

        def apply_members(params, hstate, obs, done):
            # obs [N, M, ...], done [N, M] -> one time step through each member
            return jax.vmap(lambda p, h, o, d: network.apply(p, h, (o[None], d[None])))(
                params, hstate, obs, done
            )

        def mean_policy_bonus(params, pop_hstate, obs, done, action):
            """-log pi_bar(a|o) for each member's actors: every member's policy (with its
            own recurrent state) on the same observations, averaged."""
            def one_evaluator(p, h):
                return jax.vmap(lambda hk, o, d: network.apply(p, hk, (o[None], d[None]))[:2])(h, obs, done)

            pop_hstate, pis = jax.vmap(one_evaluator)(params, pop_hstate)
            probs = jax.nn.softmax(pis.logits, axis=-1).mean(axis=0)  # [N, 1, M, A]
            chosen = jnp.take_along_axis(probs, action[..., None], axis=-1).squeeze(-1)
            return pop_hstate, -jnp.log(chosen.squeeze(1) + 1e-8)

        def _env_step(runner_state, unused):
            (train_state, env_state, last_obs, last_done, update_step, hstate, pop_hstate, shift,
             rng, pbt, mep_best) = runner_state
            idx = member_index(num_envs, size, shift)
            rng, _rng = jax.random.split(rng)
            obs_batch = flat_obs(last_obs)[idx]  # [N, M, ...]
            hstate, pi, value = apply_members(train_state.params, hstate, obs_batch, last_done)
            action = pi.sample(seed=_rng)  # [N, 1, M]
            log_prob = pi.log_prob(action)
            if mep_alpha > 0:
                pop_hstate, bonus = mean_policy_bonus(train_state.params, pop_hstate, obs_batch,
                                                      last_done, action)
            else:
                bonus = jnp.zeros(idx.shape)
            flat_action = jnp.zeros(config["NUM_ACTORS"], action.dtype).at[idx.reshape(-1)].set(
                action.reshape(-1)
            )
            env_act = {a: flat_action[i * num_envs:(i + 1) * num_envs] for i, a in enumerate(env.agents)}

            rng, _rng = jax.random.split(rng)
            prev_env_state = env_state
            obsv, env_state, reward, done, info = jax.vmap(env.step)(
                jax.random.split(_rng, num_envs), env_state, env_act
            )
            original_reward = jnp.array([reward[a] for a in env.agents])
            if zsc_w0 is not None:
                # the biased agent's reward from each seat's events this step, seat-major like the actors
                events = jax.vmap(step_events)(
                    base_state(prev_env_state), base_state(env_state),
                    jnp.stack([env_act[a] for a in env.agents], axis=1),
                    jnp.stack([info["individual_reward"][a] for a in env.agents], axis=1),
                )  # [E, seats, events]
                if zsc_prep is not None:
                    events = jnp.concatenate([events, jax.vmap(lambda a, b: prep_events(a, b, zsc_prep))(
                        base_state(prev_env_state), base_state(env_state))], axis=-1)
                # the step that ends an episode returns the reset state: no events across it
                events = events * (1.0 - done["__all__"].astype(jnp.float32))[:, None, None]
                biased_reward = (events @ zsc_w0[:-1] + zsc_w0[-1] * original_reward.T).T.reshape(-1)
            anneal_factor = rew_shaping_anneal(update_step * config["NUM_STEPS"] * num_envs)
            reward = jax.tree.map(lambda x, y: x + y * anneal_factor, reward, info["shaped_reward"])
            info["shaped_reward"] = jnp.array([info["shaped_reward"][a] for a in env.agents])
            info["original_reward"] = original_reward
            info["anneal_factor"] = jnp.full_like(info["shaped_reward"], anneal_factor)
            info["combined_reward"] = jnp.array([reward[a] for a in env.agents])
            if "individual_reward" in info:
                info["individual_reward"] = jnp.array([info["individual_reward"][a] for a in env.agents])
            info = jax.tree.map(lambda x: x.reshape((config["NUM_ACTORS"])), info)
            info["mep_bonus"] = jnp.zeros(config["NUM_ACTORS"]).at[idx.reshape(-1)].set(bonus.reshape(-1))

            flat_reward = jnp.concatenate([reward[a] for a in env.agents])
            flat_done = jnp.concatenate([done[a] for a in env.agents])
            global_done = jnp.tile(done["__all__"], env.num_agents)
            member_reward = flat_reward[idx] + mep_alpha * bonus
            if zsc_w0 is not None:
                member_reward = member_reward.at[0].set(biased_reward[idx[0]])
                info["zsc_biased_reward"] = jnp.zeros(config["NUM_ACTORS"]).at[idx[0]].set(biased_reward[idx[0]])
            transition = Transition(
                global_done[idx],
                last_done,
                action.squeeze(1),
                value.squeeze(1),
                member_reward,
                log_prob.squeeze(1),
                obs_batch,
                {},
            )
            # the episodes end together: a new pairing for the next one
            rng, _rng = jax.random.split(rng)
            if not self_play and zsc_w0 is None:
                shift = jnp.where(done["__all__"][0], jax.random.randint(_rng, (), 0, size), shift)
            next_done = flat_done[member_index(num_envs, size, shift)]
            runner_state = (train_state, env_state, obsv, next_done, update_step, hstate, pop_hstate,
                            shift, rng, pbt, mep_best)
            return runner_state, (transition, info)

        def played_returns(info):
            # each member's mean sparse return over the episodes that ended in this rollout (NaN if none), i.e.
            # the games its parameters at the start of the rollout played (whole games when NUM_STEPS is the
            # episode length); self-play only (a member's games are its env group)
            ended = info["returned_episode"].reshape(config["NUM_STEPS"], size, group, env.num_agents)[..., 0]
            returns = info["returned_episode_returns"].reshape(config["NUM_STEPS"], size, group, env.num_agents)[..., 0]
            count = ended.sum(axis=(0, 2))
            return jnp.where(count > 0, (returns * ended).sum(axis=(0, 2)) / jnp.maximum(count, 1), jnp.nan)

        def _update_step(runner_state, unused):
            initial_hstate = runner_state[5]
            params_before = runner_state[0].params
            runner_state, (traj_batch, info) = jax.lax.scan(
                _env_step, runner_state, None, config["NUM_STEPS"]
            )
            (train_state, env_state, last_obs, last_done, update_step, hstate, pop_hstate, shift,
             rng, pbt, mep_best) = runner_state
            hp, fitness = pbt
            idx = member_index(num_envs, size, shift)
            _, _, last_val = apply_members(train_state.params, hstate, flat_obs(last_obs)[idx], last_done)
            last_val = last_val.squeeze(1)  # [N, M]

            def _get_advantages(gae_and_next_value, transition):
                gae, next_value = gae_and_next_value
                done, value, reward = transition.global_done, transition.value, transition.reward
                delta = reward + config["GAMMA"] * next_value * (1 - done) - value
                gae = delta + config["GAMMA"] * hp["gae_lambda"][:, None] * (1 - done) * gae
                return (gae, value), gae

            _, advantages = jax.lax.scan(
                _get_advantages, (jnp.zeros_like(last_val), last_val), traj_batch, reverse=True, unroll=16
            )
            targets = advantages + traj_batch.value

            def _loss_fn(params, init_hstate, traj_batch, gae, targets, h):
                _, pi, value = network.apply(params, init_hstate.squeeze(), (traj_batch.obs, traj_batch.done))
                log_prob = pi.log_prob(traj_batch.action)
                value_pred_clipped = traj_batch.value + (value - traj_batch.value).clip(
                    -h["clip_eps"], h["clip_eps"]
                )
                value_loss = 0.5 * jnp.maximum(
                    jnp.square(value - targets), jnp.square(value_pred_clipped - targets)
                ).mean()
                ratio = jnp.exp(log_prob - traj_batch.log_prob)
                gae = (gae - gae.mean()) / (gae.std() + 1e-8)
                loss_actor = -jnp.minimum(
                    ratio * gae, jnp.clip(ratio, 1.0 - h["clip_eps"], 1.0 + h["clip_eps"]) * gae
                ).mean()
                entropy = pi.entropy().mean()
                total_loss = loss_actor + h["vf_coef"] * value_loss - h["ent_coef"] * entropy
                return total_loss, (value_loss, loss_actor, entropy)

            def update_member(train_state, init_hstate, traj_batch, advantages, targets, rng, h):
                # one member's PPO epochs; its batch is [T, M, ...]; h its hyperparameters
                def _update_epoch(update_state, unused):
                    def _update_minbatch(train_state, idx):
                        # gather this minibatch's actors here rather than shuffling the whole batch first: the
                        # same minibatches, without a second copy of the trajectory (PBT / MEP ran out of memory on
                        # a 2080 Ti, 11-17)
                        batch_info = jax.tree.map(lambda x: jnp.take(x, idx, axis=1), batch)
                        grad_fn = jax.value_and_grad(_loss_fn, has_aux=True)
                        total_loss, grads = grad_fn(train_state.params, *batch_info, h)
                        updates, opt_state = train_state.tx.update(grads, train_state.opt_state, train_state.params)
                        updates = jax.tree.map(lambda u: u * h["lr_scale"], updates)
                        return train_state.replace(step=train_state.step + 1,
                                                   params=optax.apply_updates(train_state.params, updates),
                                                   opt_state=opt_state), total_loss

                    train_state, rng = update_state
                    rng, _rng = jax.random.split(rng)
                    batch = (init_hstate[None], traj_batch, advantages, targets)
                    permutation = jax.random.permutation(_rng, member_actors)
                    minibatch_idx = permutation.reshape(member_minibatches, -1)
                    train_state, total_loss = jax.lax.scan(_update_minbatch, train_state, minibatch_idx)
                    return (train_state, rng), total_loss

                (train_state, _), loss_info = jax.lax.scan(
                    _update_epoch, (train_state, rng), None, config["UPDATE_EPOCHS"]
                )
                return train_state, loss_info

            member_first = lambda x: jnp.swapaxes(x, 0, 1)  # [T, N, ...] -> [N, T, ...]
            rng, _rng = jax.random.split(rng)
            train_state, loss_info = jax.vmap(update_member)(
                train_state,
                initial_hstate,
                jax.tree.map(member_first, traj_batch),
                member_first(advantages),
                member_first(targets),
                jax.random.split(_rng, size),
                hp,
            )
            total_loss, (value_loss, actor_loss, entropy) = loss_info
            metric = {
                **info,
                "total_loss": total_loss,
                "value_loss": value_loss,
                "actor_loss": actor_loss,
                "entropy": entropy,
                # asarray: optax's constant schedule returns a Python float (ANNEAL_LR=false)
                "learning_rate": jnp.asarray(learning_rate_fn(
                    update_step * member_minibatches * config["UPDATE_EPOCHS"]
                )),
                "layout_change_events": info["layout_changed"].sum() / env.num_agents,
                **_pool_mix_metrics(env, info),
            }

            def callback(metric):
                wandb.log(_prefixed_wandb_metrics(metric))
                update = int(metric["update_step"])
                if update == 1 or update % int(config.get("LOG_INTERVAL", 10)) == 0 or update == config["NUM_UPDATES"]:
                    print(
                        f"[{_timestamp()}] update={update}/{config['NUM_UPDATES']} "
                        f"env_step={int(metric['env_step'])} "
                        f"progress={100.0 * update / config['NUM_UPDATES']:.1f}% "
                        f"sparse_episode_return={float(metric['returned_episode_returns']):.2f} "
                        f"sparse_step_reward={float(metric['original_reward']):.4f}"
                        + ("" if "pbt/fitness_spread" not in metric else
                           " pbt member0 " + " ".join(f"{k}={float(metric[f'pbt/{k}_member0']):.4g}" for k in HP_KEYS)
                           + f" fitness_spread={float(metric['pbt/fitness_spread']):.2f}"),
                        flush=True,
                    )

            # each member's sparse return this update: the env-major LogWrapper field of
            # its seat-0 env group (all of its games under PP_SELF_PLAY)
            member_returns = info["returned_episode_returns"].reshape(
                config["NUM_STEPS"], size, group, env.num_agents
            )[..., 0].mean(axis=(0, 2))
            update_step = update_step + 1
            if pbt_interval > 0:
                fitness = 0.9 * fitness + 0.1 * member_returns

                def exploit_explore(args):
                    train_state, hp, fitness, key = args
                    best, worst = jnp.argmax(fitness), jnp.argmin(fitness)
                    train_state = jax.tree.map(lambda x: x.at[worst].set(x[best]), train_state)
                    hp = {k: v.at[worst].set(v[best]) for k, v in hp.items()}
                    keys = jax.random.split(key, 2 * len(HP_KEYS))
                    for i, k in enumerate(HP_KEYS):
                        mutate = jax.random.uniform(keys[2 * i]) < 1.0 / 3.0
                        up = jax.random.uniform(keys[2 * i + 1]) < 0.5
                        v = hp[k][worst]
                        if k == "gae_lambda":
                            step = jnp.minimum(v, 1.0 - v) / 2.0
                            new = jnp.where(up, v + step, v - step)
                        else:
                            new = v * jnp.where(up, 1.25, 0.75)
                        hp[k] = hp[k].at[worst].set(jnp.where(mutate, new, v))
                    return train_state, hp, fitness.at[worst].set(fitness[best]), key

                rng, pbt_key = jax.random.split(rng)
                # no exploit while every member has the same fitness (best == worst would mutate one in place)
                train_state, hp, fitness, _ = jax.lax.cond(
                    jnp.logical_and(update_step % pbt_interval == 0, jnp.argmax(fitness) != jnp.argmin(fitness)),
                    exploit_explore, lambda args: args, (train_state, hp, fitness, pbt_key))
                metric.update({f"pbt/{k}_member0": hp[k][0] for k in HP_KEYS})
                metric["pbt/fitness_spread"] = fitness.max() - fitness.min()
            metric = jax.tree.map(lambda x: x.mean(), metric)
            if mep_official:
                # the best iteration (official: the highest mean sparse return of 6 fresh self-play games after
                # each iteration, kept on a strict improvement). Here: the parameters at an iteration boundary,
                # scored by the self-play games they play in the next rollout (the member's G envs)
                played = played_returns(info)
                played_update = update_step - 1  # the updates behind params_before
                best_params, best_return, best_update = mep_best
                at_boundary = jnp.logical_and(played_update > 0, played_update % int(config.get("PPO_RUN_UPDATES", 1)) == 0)
                improve = jnp.logical_and(at_boundary, played > best_return)
                best_params = jax.tree.map(
                    lambda b, p: jnp.where(improve.reshape((-1,) + (1,) * (p.ndim - 1)), p, b),
                    best_params, params_before)
                mep_best = (best_params, jnp.where(improve, played, best_return),
                            jnp.where(improve, played_update, best_update))
                metric["mep/played_return"] = played
                metric["mep/played_update"] = played_update
            metric["update_step"] = update_step
            metric["env_step"] = update_step * config["NUM_STEPS"] * num_envs
            jax.debug.callback(callback, metric)
            if checkpoint_enabled:
                due = (jnp.any(update_step == jnp.asarray(checkpoint_updates)) if checkpoint_updates
                       else jnp.bool_(False))
                jax.lax.cond(
                    jnp.logical_and(due, update_step < config["NUM_UPDATES"]),
                    lambda _: jax.debug.callback(save_members, train_state.params, update_step,
                                                 member_returns, ordered=True) or jnp.int32(0),
                    lambda _: jnp.int32(0), operand=None)
                jax.lax.cond(
                    update_step == config["NUM_UPDATES"],
                    lambda _: jax.debug.callback(record_final, member_returns, ordered=True) or jnp.int32(0),
                    lambda _: jnp.int32(0), operand=None)
            runner_state = (train_state, env_state, last_obs, last_done, update_step, hstate, pop_hstate,
                            shift, rng, (hp, fitness), mep_best)
            return runner_state, metric

        rng, _rng = jax.random.split(rng)
        runner_state = (
            train_state,
            env_state,
            obsv,
            jnp.zeros((size, member_actors), dtype=bool),
            0,
            init_hstate,
            init_pop_hstate,
            init_shift,
            _rng,
            init_pbt,
            # MEP_OFFICIAL_CHECKPOINTS: each member's best boundary parameters, their return and update
            (train_state.params, jnp.full(size, -jnp.inf), jnp.full(size, -1, jnp.int32)) if mep_official else (),
        )
        runner_state, metric = jax.lax.scan(_update_step, runner_state, None, config["NUM_UPDATES"])
        out = {"runner_state": runner_state, "metrics": metric}
        if mep_official:
            # the final parameters' own games: one more rollout, no update (official: the last iteration's evaluation)
            _, (_, final_info) = jax.lax.scan(_env_step, runner_state, None, config["NUM_STEPS"])
            out["mep_final_return"] = played_returns(final_info)
        return out

    return train


# Carroll's HYPERPARAMS_TO_MUTATE (pbt.py:185), in its order: LAM, CLIPPING, LR, STEPS_PER_UPDATE, ENTROPY, VF_COEF
CARROLL_MUTATED = ("gae_lambda", "clip_eps", "lr_scale", "epochs", "ent_coef", "vf_coef")


def carroll_exploit_explore(train_state, hp, runs, best, worst, key, resample_prob=0.33, max_epochs=20):
    """pbt.py:111-140 + 529: the worst member takes the best one's weights (overwrite_model copies the trainable
    variables only, so the worst keeps its own Adam state and step count), PPO-run count and hyperparameters, each
    of CARROLL_MUTATED then multiplied by 0.75 or 1.25 with probability resample_prob (epochs: int(v * f) >= 1,
    at most max_epochs; lambda: +- min((1 - lambda) / 2, lambda / 2)). best == worst mutates that member in place."""
    train_state = train_state.replace(params=jax.tree.map(lambda x: x.at[worst].set(x[best]), train_state.params))
    runs = runs.at[worst].set(runs[best])
    hp = {k: v.at[worst].set(v[best]) for k, v in hp.items()}
    keys = jax.random.split(key, 2 * len(CARROLL_MUTATED))
    for n, k in enumerate(CARROLL_MUTATED):
        draw = jax.random.uniform(keys[2 * n]) < resample_prob
        up = jax.random.uniform(keys[2 * n + 1]) < 0.5
        v = hp[k][worst]
        if k == "gae_lambda":
            eps = jnp.minimum((1.0 - v) / 2.0, v / 2.0)
            new = jnp.where(up, v + eps, v - eps)
        elif k == "epochs":
            new = jnp.clip(jnp.floor(v * jnp.where(up, 1.25, 0.75)).astype(jnp.int32), 1, max_epochs)
        else:
            new = v * jnp.where(up, 1.25, 0.75)
        hp[k] = hp[k].at[worst].set(jnp.where(draw, new, v))
    return train_state, hp, runs


def make_train_pbt_pairs(config):
    """PBT as Carroll et al. (2019) ran it for Overcooked (human_aware_rl neurips2019, pbt/pbt.py; 11-27).

    PBT_SCHEDULE=pairs. Every PBT iteration trains each ordered pair (i, j) once, in a random order and
    i == j included (pbt.py:443-465): member j runs PPO_RUN_UPDATES PPO updates on NUM_ENVS fresh envs
    against member i held fixed (j's own parameters as they train when i == j), j in a seat drawn per
    episode (the gym env draws agent_idx at every reset) and only j's seat trained. Then the selection
    phase (pbt.py:475-537): every pair i <= j plays PBT_SELECTION_GAMES games, i in seat 0, scored by
    reward per step with the current shaping factor, sum(sparse + factor * shaped of both seats) /
    sum(lengths); a member's fitness is the mean over its pairs (its self pair once). The worst
    (argmin, the first on a tie) takes the best's (argmax) weights -- not its Adam state, which
    overwrite_model leaves -- its PPO-run count and its hyperparameters, each of lambda, clipping, LR,
    epochs, entropy and value coefficient then mutated with probability PBT_RESAMPLE_PROB (0.33) by
    x0.75 or x1.25 (epochs int(v * f) >= 1, lambda +- min(lambda, 1 - lambda) / 2), pbt.py:111-140; when
    every fitness ties, best == worst and that member only mutates, as in pbt.py.

    Ours, as for every method: the RNN actor-critic, the env (450-step episodes, per-agent shaped rewards;
    Carroll's shaped reward is the team's) and the step budget. TOTAL_TIMESTEPS counts all env steps,
    PP_SIZE x a member's trainee steps (a member trains on 1 / PP_SIZE of them, Carroll's
    TOTAL_STEPS_PER_AGENT); member j's shaping factor anneals with PP_SIZE x its trainee steps against
    REW_SHAPING_HORIZON (this trainer's population-step convention), fixed within a PPO run as in pbt.py.
    Epochs are capped at PBT_MAX_EPOCHS (array shapes; Carroll has no cap). The learning rate is constant
    (Carroll's; PBT scales it). Only the final members are saved (Carroll's evaluation takes agent0's
    last iteration).
    """
    env = jaxmarl.make(config["ENV_NAME"], **dict(config["ENV_KWARGS"]))
    architecture = _architecture(config)
    size = int(config["PP_SIZE"])
    num_envs, num_steps = int(config["NUM_ENVS"]), int(config["NUM_STEPS"])
    run_updates = int(config.get("PPO_RUN_UPDATES", 3))
    minibatches = int(config["NUM_MINIBATCHES"])
    games = int(config.get("PBT_SELECTION_GAMES", 6))
    resample_prob = float(config.get("PBT_RESAMPLE_PROB", 0.33))
    max_epochs = int(config.get("PBT_MAX_EPOCHS") or 4 * int(config["UPDATE_EPOCHS"]))
    if size < 2 or num_envs % minibatches or run_updates < 1 or games < 1:
        raise ValueError("PBT_SCHEDULE=pairs needs PP_SIZE >= 2, NUM_MINIBATCHES dividing NUM_ENVS, "
                         "PPO_RUN_UPDATES >= 1 and PBT_SELECTION_GAMES >= 1")
    if (config.get("PP_SELF_PLAY") or float(config.get("MEP_ALPHA", 0.0)) > 0 or config.get("ZSC_W0") is not None
            or int(config.get("PBT_INTERVAL", 0)) > 0 or config.get("MEP_OFFICIAL_CHECKPOINTS")):
        raise ValueError("PBT_SCHEDULE=pairs is Carroll's PBT alone: no PP_SELF_PLAY, MEP_ALPHA, ZSC_W0, "
                         "PBT_INTERVAL or MEP_OFFICIAL_CHECKPOINTS")
    if config["ANNEAL_LR"]:
        raise ValueError("PBT_SCHEDULE=pairs keeps Carroll's constant learning rate (PBT mutates it): ANNEAL_LR=false")
    if config.get("CHECKPOINT_FRACTIONS") or config.get("CHECKPOINT_INIT") or int(config.get("CHECKPOINT_INTERVAL", 0)):
        raise ValueError("PBT_SCHEDULE=pairs saves the final members only")
    if not 1 <= int(config["UPDATE_EPOCHS"]) <= max_epochs:
        raise ValueError("UPDATE_EPOCHS must be between 1 and PBT_MAX_EPOCHS")
    num_pairs = size * size
    run_steps = run_updates * num_steps * num_envs
    num_iterations = int(config["TOTAL_TIMESTEPS"]) // (num_pairs * run_steps)
    if num_iterations < 1:
        raise ValueError(f"TOTAL_TIMESTEPS is less than one PBT iteration ({num_pairs * run_steps} env steps)")
    config["NUM_PBT_ITER"] = num_iterations
    config["NUM_UPDATES"] = num_iterations * num_pairs * run_updates
    config["NUM_ACTORS"] = env.num_agents * num_envs
    config["MINIBATCH_SIZE"] = num_envs * num_steps // minibatches
    episode_steps = int(getattr(env, "max_steps", 0) or (config["ENV_KWARGS"] or {}).get("max_steps") or 0)
    if episode_steps < 1:
        raise ValueError("PBT_SCHEDULE=pairs needs the episode length (env.max_steps) for the selection games")

    env = LogWrapper(env, replace_info=False)
    agents = env.agents
    obs_shape = env.observation_space(agents[0]).shape
    hidden = config["GRU_HIDDEN_DIM"]
    rew_shaping_anneal = optax.linear_schedule(1.0, 0.0, config["REW_SHAPING_HORIZON"])
    mutated = CARROLL_MUTATED
    # the selection games: pairs i <= j (pbt.py:493), PBT_SELECTION_GAMES envs each, i in seat 0
    eval_pairs = [(i, j) for i in range(size) for j in range(i, size)]
    seat0_member = jnp.asarray(np.repeat([i for i, _ in eval_pairs], games))
    seat1_member = jnp.asarray(np.repeat([j for _, j in eval_pairs], games))
    membership = jnp.asarray([[float(k in pair) for pair in eval_pairs] for k in range(size)])
    eval_envs = len(eval_pairs) * games

    def train(rng):
        network_class = ActorCriticRNN if architecture == "rnn" else ActorCriticCNN
        network = network_class(env.action_space(agents[0]).n, config=config)
        tx = optax.chain(optax.clip_by_global_norm(config["MAX_GRAD_NORM"]), optax.adam(config["LR"], eps=1e-5))

        def init_member(key):
            init_x = (jnp.zeros((1, num_envs, *obs_shape)), jnp.zeros((1, num_envs)))
            params = network.init(key, ScannedRNN.initialize_carry(num_envs, hidden), init_x)
            return TrainState.create(apply_fn=network.apply, params=params, tx=tx)

        rng, _rng = jax.random.split(rng)
        train_state = jax.vmap(init_member)(jax.random.split(_rng, size))
        hp = {"lr_scale": jnp.ones(size), "ent_coef": jnp.full(size, float(config["ENT_COEF"])),
              "vf_coef": jnp.full(size, float(config["VF_COEF"])),
              "clip_eps": jnp.full(size, float(config["CLIP_EPS"])),
              "gae_lambda": jnp.full(size, float(config["GAE_LAMBDA"])),
              "epochs": jnp.full(size, int(config["UPDATE_EPOCHS"]), jnp.int32)}
        runs = jnp.zeros(size, jnp.int32)  # each member's PPO runs as the trainee (Carroll's num_ppo_runs)

        def shaping(member_runs):
            return rew_shaping_anneal(member_runs * run_steps * size)

        def by_seat(seat, a, b):
            # per env: a where the trainee sits in seat 0, else b
            return jnp.where((seat == 0).reshape((-1,) + (1,) * (a.ndim - 1)), a, b)

        def _env_step(carry, unused):
            trainee, partner, factor, env_state, last_obs, last_done, h_t, h_p, seat, rng = carry
            obs0, obs1 = last_obs[agents[0]], last_obs[agents[1]]
            obs_t, obs_p = by_seat(seat, obs0, obs1), by_seat(seat, obs1, obs0)
            h_t, pi_t, value = network.apply(trainee, h_t, (obs_t[None], last_done[None]))
            h_p, pi_p, _ = network.apply(partner, h_p, (obs_p[None], last_done[None]))
            rng, k_t, k_p, k_env, k_seat = jax.random.split(rng, 5)
            action = pi_t.sample(seed=k_t)
            log_prob = pi_t.log_prob(action)
            a_t, a_p = action[0], pi_p.sample(seed=k_p)[0]
            env_act = {agents[0]: jnp.where(seat == 0, a_t, a_p), agents[1]: jnp.where(seat == 0, a_p, a_t)}
            obsv, env_state, reward, done, info = jax.vmap(env.step)(
                jax.random.split(k_env, num_envs), env_state, env_act)
            sparse = jnp.stack([reward[a] for a in agents], axis=1)  # [E, seats]
            shaped = jnp.stack([info["shaped_reward"][a] for a in agents], axis=1)
            combined = sparse + factor * shaped
            ep_done = done["__all__"]
            transition = Transition(ep_done, last_done, a_t, value[0],
                                    jnp.take_along_axis(combined, seat[:, None], axis=1)[:, 0], log_prob[0], obs_t, {})
            info["shaped_reward"] = shaped.T
            info["original_reward"] = sparse.T
            info["anneal_factor"] = jnp.full_like(info["shaped_reward"], factor)
            info["combined_reward"] = combined.T
            if "individual_reward" in info:
                info["individual_reward"] = jnp.array([info["individual_reward"][a] for a in agents])
            info = jax.tree.map(lambda x: x.reshape((config["NUM_ACTORS"],)), info)
            # the trainee's seat for each env's next episode
            seat = jnp.where(ep_done, jax.random.randint(k_seat, (num_envs,), 0, 2), seat)
            return (trainee, partner, factor, env_state, obsv, ep_done, h_t, h_p, seat, rng), (transition, info)

        def _loss_fn(params, init_h, traj, gae, targets, h):
            _, pi, value = network.apply(params, init_h, (traj.obs, traj.done))
            log_prob = pi.log_prob(traj.action)
            value_pred_clipped = traj.value + (value - traj.value).clip(-h["clip_eps"], h["clip_eps"])
            value_loss = 0.5 * jnp.maximum(jnp.square(value - targets), jnp.square(value_pred_clipped - targets)).mean()
            ratio = jnp.exp(log_prob - traj.log_prob)
            gae = (gae - gae.mean()) / (gae.std() + 1e-8)
            loss_actor = -jnp.minimum(ratio * gae, jnp.clip(ratio, 1.0 - h["clip_eps"], 1.0 + h["clip_eps"]) * gae).mean()
            entropy = pi.entropy().mean()
            return loss_actor + h["vf_coef"] * value_loss - h["ent_coef"] * entropy, (value_loss, loss_actor, entropy)

        def ppo_update(ts, init_h, traj, advantages, targets, rng, h):
            """The trainee's h["epochs"] epochs (of PBT_MAX_EPOCHS slots) of NUM_MINIBATCHES minibatches of envs."""
            def epoch(carry, e):
                def run_epoch(carry):
                    ts, rng = carry
                    rng, key = jax.random.split(rng)
                    order = jax.random.permutation(key, num_envs).reshape(minibatches, -1)

                    def minibatch(ts, idx):
                        batch = (init_h[idx], jax.tree.map(lambda x: jnp.take(x, idx, axis=1), traj),
                                 advantages[:, idx], targets[:, idx])
                        (loss, aux), grads = jax.value_and_grad(_loss_fn, has_aux=True)(ts.params, *batch, h)
                        updates, opt_state = ts.tx.update(grads, ts.opt_state, ts.params)
                        updates = jax.tree.map(lambda u: u * h["lr_scale"], updates)
                        ts = ts.replace(step=ts.step + 1, params=optax.apply_updates(ts.params, updates),
                                        opt_state=opt_state)
                        return ts, (loss, *aux)

                    ts, losses = jax.lax.scan(minibatch, ts, order)
                    return (ts, rng), losses

                def skip(carry):
                    return carry, tuple(jnp.zeros(minibatches) for _ in range(4))

                return jax.lax.cond(e < h["epochs"], run_epoch, skip, carry)

            (ts, _), losses = jax.lax.scan(epoch, (ts, rng), jnp.arange(max_epochs))
            active = (jnp.arange(max_epochs) < h["epochs"]).astype(jnp.float32)[:, None]
            return ts, tuple((x * active).sum() / (active.sum() * minibatches) for x in losses)

        def callback(metric):
            wandb.log(_prefixed_wandb_metrics(metric))
            update = int(metric["update_step"])
            if update == 1 or update % int(config.get("LOG_INTERVAL", 10)) == 0 or update == config["NUM_UPDATES"]:
                print(f"[{_timestamp()}] update={update}/{config['NUM_UPDATES']} env_step={int(metric['env_step'])} "
                      f"progress={100.0 * update / config['NUM_UPDATES']:.1f}% "
                      f"sparse_episode_return={float(metric['returned_episode_returns']):.2f} "
                      f"sparse_step_reward={float(metric['original_reward']):.4f} "
                      f"trainee={int(metric['pbt/trainee'])} partner={int(metric['pbt/partner'])}", flush=True)

        def _update(carry, unused):
            ts, frozen, i, j, h, factor, env_state, last_obs, last_done, h_t, h_p, seat, rng, update_step = carry
            # the partner: member i as the run started, or the trainee itself as it trains (i == j)
            partner = jax.tree.map(lambda live, fixed: jnp.where(i == j, live, fixed), ts.params, frozen)
            init_h = h_t
            (_, _, _, env_state, last_obs, last_done, h_t, h_p, seat, rng), (traj, info) = jax.lax.scan(
                _env_step, (ts.params, partner, factor, env_state, last_obs, last_done, h_t, h_p, seat, rng),
                None, num_steps)
            obs_t = by_seat(seat, last_obs[agents[0]], last_obs[agents[1]])
            last_val = network.apply(ts.params, h_t, (obs_t[None], last_done[None]))[2][0]

            def _get_advantages(gae_and_next_value, transition):
                gae, next_value = gae_and_next_value
                delta = transition.reward + config["GAMMA"] * next_value * (1 - transition.global_done) - transition.value
                gae = delta + config["GAMMA"] * h["gae_lambda"] * (1 - transition.global_done) * gae
                return (gae, transition.value), gae

            _, advantages = jax.lax.scan(_get_advantages, (jnp.zeros_like(last_val), last_val), traj,
                                         reverse=True, unroll=16)
            targets = advantages + traj.value
            rng, key = jax.random.split(rng)
            ts, (total_loss, value_loss, actor_loss, entropy) = ppo_update(ts, init_h, traj, advantages, targets, key, h)
            update_step = update_step + 1
            # the sparse return of the episodes that ended in this rollout (LogWrapper fields are env-major)
            ended = info["returned_episode"].reshape(num_steps, num_envs, -1)[..., 0]
            returns = info["returned_episode_returns"].reshape(num_steps, num_envs, -1)[..., 0]
            metric = {**info, "total_loss": total_loss, "value_loss": value_loss, "actor_loss": actor_loss,
                      "entropy": entropy, "learning_rate": config["LR"] * h["lr_scale"],
                      "layout_change_events": info["layout_changed"].sum() / env.num_agents,
                      **_pool_mix_metrics(env, info)}
            metric = jax.tree.map(lambda x: x.mean(), metric)
            metric["returned_episode_returns"] = jnp.where(
                ended.sum() > 0, (returns * ended).sum() / jnp.maximum(ended.sum(), 1), jnp.nan)
            metric.update({"pbt/trainee": j, "pbt/partner": i, "update_step": update_step,
                           "env_step": update_step * num_steps * num_envs})
            jax.debug.callback(callback, metric)
            return (ts, frozen, i, j, h, factor, env_state, last_obs, last_done, h_t, h_p, seat, rng, update_step), metric

        def _pairing(carry, pair):
            """One PPO run of trainee j against member i (pbt.py:445-471)."""
            train_state, hp, runs, rng, update_step = carry
            i, j = pair[0], pair[1]
            rng, k_reset, k_seat = jax.random.split(rng, 3)
            obsv, env_state = jax.vmap(env.reset)(jax.random.split(k_reset, num_envs))
            h0 = ScannedRNN.initialize_carry(num_envs, hidden)
            run = (jax.tree.map(lambda x: x[j], train_state), jax.tree.map(lambda x: x[i], train_state.params), i, j,
                   {k: v[j] for k, v in hp.items()}, shaping(runs[j]), env_state, obsv,
                   jnp.zeros(num_envs, dtype=bool), h0, h0, jax.random.randint(k_seat, (num_envs,), 0, 2), rng,
                   update_step)
            run, metric = jax.lax.scan(_update, run, None, run_updates)
            ts, rng, update_step = run[0], run[12], run[13]
            train_state = jax.tree.map(lambda stacked, one: stacked.at[j].set(one), train_state, ts)
            return (train_state, hp, runs.at[j].add(1), rng, update_step), metric

        def evaluate(params, factor, key):
            """The selection games (pbt.py:484-506): per pair i <= j, PBT_SELECTION_GAMES episodes with i in seat 0.
            Returns each member's fitness (mean reward per step over its pairs) and mean sparse return."""
            key, k_reset = jax.random.split(key)
            obs, state = jax.vmap(env.reset)(jax.random.split(k_reset, eval_envs))
            h = jnp.stack([ScannedRNN.initialize_carry(eval_envs, hidden)] * size)
            envs = jnp.arange(eval_envs)

            def step(c, unused):
                state, obs, done, h0, h1, key, sparse, shaped, length, alive = c
                # every member on every env, then each env's own seat-0 / seat-1 member
                h0, pi0, _ = jax.vmap(lambda p, hh: network.apply(p, hh, (obs[agents[0]][None], done[None])))(params, h0)
                h1, pi1, _ = jax.vmap(lambda p, hh: network.apply(p, hh, (obs[agents[1]][None], done[None])))(params, h1)
                key, k0, k1, k_env = jax.random.split(key, 4)
                act = {agents[0]: pi0.sample(seed=k0)[:, 0][seat0_member, envs],
                       agents[1]: pi1.sample(seed=k1)[:, 0][seat1_member, envs]}
                obs, state, reward, d, info = jax.vmap(env.step)(jax.random.split(k_env, eval_envs), state, act)
                sparse = sparse + alive * reward[agents[0]]
                shaped = shaped + alive * (info["shaped_reward"][agents[0]] + info["shaped_reward"][agents[1]])
                length = length + alive
                alive = alive * (1.0 - d["__all__"])
                return (state, obs, d["__all__"], h0, h1, key, sparse, shaped, length, alive), None

            zeros = jnp.zeros(eval_envs)
            c, _ = jax.lax.scan(step, (state, obs, jnp.zeros(eval_envs, dtype=bool), h, h, key, zeros, zeros, zeros,
                                       jnp.ones(eval_envs)), None, episode_steps)
            sparse, shaped, length = c[6], c[7], c[8]
            pairs_shape = (len(eval_pairs), games)
            per_step = ((sparse + factor * shaped).reshape(pairs_shape).sum(1)
                        / jnp.maximum(length.reshape(pairs_shape).sum(1), 1.0))
            pair_sparse = sparse.reshape(pairs_shape).mean(1)
            return membership @ per_step / membership.sum(1), membership @ pair_sparse / membership.sum(1)

        def selection_callback(record):
            update = int(record["update_step"])
            wandb.log({"train/env_step": update * num_steps * num_envs,
                       **{f"pbt/{name}_member{k}": float(record[name][k]) for name in ("fitness", "sparse_return",
                          *mutated) for k in range(size)},
                       "pbt/best": int(record["best"]), "pbt/worst": int(record["worst"])})
            print(f"[{_timestamp()}] PBT iteration {int(record['iteration'])}/{num_iterations}: fitness "
                  + " ".join(f"{float(v):.4f}" for v in record["fitness"]) + " sparse "
                  + " ".join(f"{float(v):.1f}" for v in record["sparse_return"])
                  + f" -> member {int(record['worst'])} takes member {int(record['best'])}; epochs "
                  + " ".join(str(int(v)) for v in record["epochs"]), flush=True)

        def _iteration(carry, iteration):
            rng = carry[3]
            rng, key = jax.random.split(rng)
            order = jax.random.permutation(key, num_pairs)
            (train_state, hp, runs, rng, update_step), metric = jax.lax.scan(
                _pairing, (carry[0], carry[1], carry[2], rng, carry[4]),
                jnp.stack([order // size, order % size], axis=1))  # (partner i, trainee j)
            # selection with the shaping factor of the last PPO run (pbt.py's reward_shaping_param)
            rng, key = jax.random.split(rng)
            fitness, sparse_return = evaluate(train_state.params, shaping(runs.max() - 1), key)
            best, worst = jnp.argmax(fitness), jnp.argmin(fitness)
            rng, key = jax.random.split(rng)
            train_state, hp, runs = carroll_exploit_explore(train_state, hp, runs, best, worst, key,
                                                            resample_prob, max_epochs)
            record = {"iteration": iteration + 1, "update_step": update_step, "fitness": fitness,
                      "sparse_return": sparse_return, "best": best, "worst": worst, **hp}
            jax.debug.callback(selection_callback, record)
            return (train_state, hp, runs, rng, update_step), (metric, record)

        rng, _rng = jax.random.split(rng)
        carry, (metric, selection) = jax.lax.scan(
            _iteration, (train_state, hp, runs, _rng, jnp.int32(0)), jnp.arange(num_iterations))
        return {"runner_state": carry, "metrics": metric, "selection": selection}

    return train


def _mep_official_files(config, out, save_dir, experiment_name, prefix):
    """Write the official MEP stage-1 partners of each member after training (11-27).

    The official code keeps pbt_iter1/, pbt_iter{NUM_PBT_ITER // 2}/ and best/ for stage 2
    (pbt_model_pool_entropy_parallel.py:464-491, paper app. D "the beginner model, the middle model,
    and the best model"). Here, with an iteration = PPO_RUN_UPDATES updates:
      first  = after update PPO_RUN_UPDATES (iteration 1), saved during training;
      middle = after update (NUM_ITERATIONS // 2) * PPO_RUN_UPDATES, saved during training;
      best   = the iteration-boundary parameters (or the final ones) with the highest mean sparse
               self-play return over the games they played in the following rollout (the member's
               NUM_ENVS / PP_SIZE envs; the final parameters get one extra rollout) -- official: 6 fresh
               self-play games after every iteration; strict improvement, so the earliest on a tie.
    Every file's .json gets that return ("sparse_episode_return"), "roles" and "return_source"; the best
    is written as its own _update<k> checkpoint unless it is the first, middle or final one (then that
    file carries the role). experiment/palette_1103/scripts/fcp_pick_population.py --selection mep_official
    copies the three per member.
    """
    from jaxmarl.wrappers.baselines import save_params

    jax.effects_barrier()  # the checkpoint callbacks have written their files
    size, num_updates = int(config["PP_SIZE"]), int(config["NUM_UPDATES"])
    first, middle = int(config["MEP_FIRST_UPDATE"]), int(config["MEP_MIDDLE_UPDATE"])
    played = np.asarray(out["metrics"]["mep/played_return"])  # [update, member]: the games of the params after it
    final_return = np.asarray(out["mep_final_return"])
    best_params, best_return, best_update = out["runner_state"][10]
    best_return, best_update = np.asarray(best_return), np.asarray(best_update)

    def path(k, update):
        tail = "" if update == num_updates else f"_update{int(update):06d}"
        return os.path.join(save_dir, f"{prefix}_{experiment_name}_seed{config['SEED']}_vmap{k}{tail}.safetensors")

    def as_float(value):
        value = float(value)
        return None if np.isnan(value) else value

    picks = []
    for k in range(size):
        returns = {first: played[first, k], middle: played[middle, k], num_updates: final_return[k]}
        roles = {first: ["first"], num_updates: ["final"]}
        roles.setdefault(middle, []).append("middle")
        best = int(best_update[k])
        if best < 0 or (not np.isnan(final_return[k]) and final_return[k] > best_return[k]):
            best = num_updates  # no boundary scored, or the final parameters play best
        else:
            returns[best] = best_return[k]
            if best not in roles:
                save_params(jax.tree.map(lambda x: x[k], best_params), path(k, best))
        roles.setdefault(best, []).append("best")
        for update, names in roles.items():
            with open(os.path.splitext(path(k, update))[0] + ".json", "w") as file:
                json.dump({"update": int(update), "num_updates": num_updates,
                           "sparse_episode_return": as_float(returns[update]), "roles": names,
                           "iteration": int(update) // int(config["PPO_RUN_UPDATES"]),
                           "num_iterations": int(config["MEP_ITERATIONS"]),
                           "return_source": "mean sparse self-play return of the games these parameters played "
                                            "in the next training rollout (final: one extra rollout)"}, file)
        picks.append({"member": k, "first": first, "middle": middle, "best": best,
                      "returns": {name: as_float(returns[u]) for u, names in roles.items() for name in names}})
        print(f"[{_timestamp()}] MEP partners of member {k}: first={first} middle={middle} best={best} "
              f"returns={picks[-1]['returns']}", flush=True)
    return picks


def run(config):
    config = OmegaConf.to_container(config, resolve=True)
    config["wandb_mode"] = _resolve_wandb_mode(config)
    size = int(config["PP_SIZE"])
    prefix = _checkpoint_prefix(config)
    save_dir = config_path = None
    wandb_enabled = str(config.get("wandb_mode", "disabled")).lower() != "disabled"
    upload_final_checkpoint = bool(config.get("upload_final_checkpoint", True)) and wandb_enabled
    if config.get("SAVES_DIR") is not None:
        experiment_name, save_dir = _checkpoint_metadata(config)
        os.makedirs(save_dir, exist_ok=True)
        config_path = os.path.join(save_dir, f"{prefix}_{experiment_name}_seed{config['SEED']}_config.yaml")
        OmegaConf.save(OmegaConf.create(config), config_path)

    name, group, tags = _wandb_metadata(config)
    if not config.get("RUN_NAME"):
        name = name.replace("ippo_", "pp_", 1)
    wandb.init(
        **_wandb_target(config),
        tags=list(dict.fromkeys([*tags, "PP"])),
        config=config,
        mode=config["wandb_mode"],
        name=name,
        group=group,
        job_type="train",
        notes=config.get("NOTES"),
    )
    wandb.define_metric("train/env_step")
    wandb.define_metric("train/*", step_metric="train/env_step")
    wandb.define_metric("debug/*", step_metric="train/env_step")

    out = jax.block_until_ready(jax.jit(make_train(config))(jax.random.PRNGKey(config["SEED"])))
    params = out["runner_state"][0].params
    checkpoint_paths = []
    if save_dir is not None:
        from jaxmarl.wrappers.baselines import save_params

        for k in range(size):
            path = os.path.join(save_dir, f"{prefix}_{experiment_name}_seed{config['SEED']}_vmap{k}.safetensors")
            save_params(jax.tree.map(lambda x: x[k], params), path)
            checkpoint_paths.append(Path(path))
            print(f"[{_timestamp()}] Saved checkpoint: {path}", flush=True)
        if config.get("MEP_OFFICIAL_CHECKPOINTS"):
            picks = _mep_official_files(config, out, save_dir, experiment_name, prefix)
            # the stage-2 partners travel with the final checkpoints (the population trains on another machine)
            for pick in picks:
                for update in {pick["first"], pick["middle"], pick["best"]} - {config["NUM_UPDATES"]}:
                    stem = f"{prefix}_{experiment_name}_seed{config['SEED']}_vmap{pick['member']}_update{update:06d}"
                    checkpoint_paths += [Path(save_dir) / f"{stem}.safetensors", Path(save_dir) / f"{stem}.json"]
            checkpoint_paths += [Path(save_dir) / f"{prefix}_{experiment_name}_seed{config['SEED']}_vmap{k}.json"
                                 for k in range(size)]
    if upload_final_checkpoint:
        _log_final_checkpoint_artifact(config, checkpoint_paths, config_path)
    wandb.finish()


@hydra.main(version_base=None, config_path="../../conf", config_name="pp_overcooked_v3")
def main(config):
    run(config)


if __name__ == "__main__":
    if load_project_env():
        print(f"[{_timestamp()}] Loaded project .env")
    main()
