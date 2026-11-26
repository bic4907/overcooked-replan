"""The hierarchical agent's high-level selector (11-24, user; ledger item 8): the whole 450-step episode is played by
the selector's high-level choices, each executed by an already-trained low-level policy.

High-level actions (SEL_ACTIONS, 8): the seven ordinary types (common.TYPES, onion_pile ... take_counter), executed by
the option policy hl_option_<set>_seed<k> (piece A) with that type as its goal, and PREPARE (협응 대비), executed by the
preparation policy hl_prep_<set>_seed<k>[_long] (piece B). Masks (user 11-24): an ordinary type only when feasible for
the ego (common.option_context, the rule the option policy was trained under), PREPARE only inside an alert window
(common.window_mask, steps 55-74, 130-149, ... of the 450-step palette episode); masked choices get logit -1e9.

Decision points (user 11-24): the running ordinary option ends (success / wrong / timeout / aborted, exactly
common.option_transition), an alert window starts (the running option is interrupted so that PREPARE can be chosen),
PREPARE's window ends (the change step), and the episode start. With nothing valid (no feasible type outside a window)
the ego has no goal: the option policy plays its no-goal behaviour (goal index 7, as in its training) and a decision is
retried every step, without a recorded decision. Both low-level GRUs (and the predictor's) see every step, whatever
runs, so either takes over with an up-to-date state (as prep_train.py's out-of-window IPPO).

Inputs at a decision: the ego's grid observation (the selector's own CNN; with SEL_INIT_CNN the IPPO trunk of the
option policy's INIT_SEED), and a vector (SelectorRNN extra): the FROZEN six-set partner predictor's softmax over the
partner's next_type (8) and prep_room (4) (baselines/PartnerPred/train.py Predictor, history 0, results/partner_pred/
runs/sets_h0_s0.msgpack, run online on the ego's own observation stream with its own GRU state, reset at episode
starts and, PRED_RESET pre_change, 25 steps before every change -- pred_reset_mask), the validity mask (8), the current high-level action (one-hot over the 8 + none) and its age / OPTION_TIMEOUT.
PARTNER_PRED false (the ablation, run name ..._nopred) feeds zeros in the predictor's 12 slots (the predictor is not
run): the input width is the same in both arms (11-24, as the alert-off arms keep their channels at 0).

The selector's GRU advances only at decision points (GatedRNN: a recurrent actor-critic over decisions; reset at
episode starts), so PPO recomputes the same recurrence over the step sequence with the decision flags.
"""

import functools
from pathlib import Path
from typing import Dict

import distrax
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization
from flax.linen.initializers import constant, orthogonal
from flax.traverse_util import flatten_dict, unflatten_dict

from baselines.HighLevel import common as C
from baselines.HighLevel.policies import initial_hidden, option_network, prep_network
from baselines.IPPO.ippo_overcooked_v3 import CNN
from baselines.PartnerPred.train import HEADS as PRED_HEADS

SEL_ACTIONS = C.NUM_TYPES + 1  # 7 ordinary types + PREPARE
PREPARE = C.NUM_TYPES  # 7
NO_ACTION = SEL_ACTIONS  # 8: nothing valid, the option policy's no-goal behaviour
PRED_DIM = PRED_HEADS["next_type"] + PRED_HEADS["prep_room"]  # 12
EXTRA_DIM = PRED_DIM + SEL_ACTIONS + (SEL_ACTIONS + 1) + 1  # predictor, valid mask, current action, age = 30
MASKED = -1e9  # a finite logit: -inf would make the entropy NaN
REASONS = ("start", "option_end", "window_start", "prepare_end", "retry")
LOW_DIR = Path("saves/highlevel_1120")


# ---------------------------------------------------------------- networks

class GatedRNN(nn.Module):
    """A GRU over decision points: the state is reset at episode starts and advances only where decide is set."""

    @functools.partial(nn.scan, variable_broadcast="params", in_axes=0, out_axes=0, split_rngs={"params": False})
    @nn.compact
    def __call__(self, carry, x):
        ins, resets, decide = x
        carry = jnp.where(resets[:, None], jnp.zeros_like(carry), carry)
        new, _ = nn.GRUCell(features=ins.shape[1])(carry, ins)
        carry = jnp.where(decide[:, None], new, carry)
        return carry, carry


class SelectorRNN(nn.Module):
    """obs [T, B, H, W, C], extra [T, B, EXTRA_DIM], valid [T, B, 8], decide [T, B], dones [T, B] ->
    (hidden, masked Categorical over the 8 high-level actions, value). The extra vector also feeds the heads directly,
    so a changed mask or prediction acts at once."""

    config: Dict

    @nn.compact
    def __call__(self, hidden, x):
        obs, extra, valid, decide, dones = x
        activation = nn.relu if self.config["ACTIVATION"] == "relu" else nn.tanh
        embedding = jax.vmap(CNN(output_size=self.config["GRU_HIDDEN_DIM"], activation=activation))(obs)
        embedding = nn.LayerNorm()(embedding)
        embedding = jnp.concatenate([embedding, extra], axis=-1)
        embedding = activation(nn.Dense(self.config["GRU_HIDDEN_DIM"], kernel_init=orthogonal(np.sqrt(2)),
                                        bias_init=constant(0.0))(embedding))
        hidden, embedding = GatedRNN()(hidden, (embedding, dones, decide))
        embedding = jnp.concatenate([embedding, extra], axis=-1)

        actor = nn.relu(nn.Dense(self.config["FC_DIM_SIZE"], kernel_init=orthogonal(2), bias_init=constant(0.0))(embedding))
        logits = nn.Dense(SEL_ACTIONS, kernel_init=orthogonal(0.01), bias_init=constant(0.0))(actor)
        logits = jnp.where(valid, logits, MASKED)
        critic = nn.relu(nn.Dense(self.config["FC_DIM_SIZE"], kernel_init=orthogonal(2), bias_init=constant(0.0))(embedding))
        critic = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(critic)
        return hidden, distrax.Categorical(logits=logits), jnp.squeeze(critic, axis=-1)


class PredictorStep(nn.Module):
    """One online step of baselines/PartnerPred/train.py Predictor with history 0 (same parameter names: Conv_0,
    Conv_1, Dense_0, GRUCell_0, the heads): obs [B, 7, 7, C], carry [B, 128] -> (carry, {head: logits [B, n]})."""

    hidden: int = 128

    @nn.compact
    def __call__(self, carry, obs):
        b = obs.shape[0]
        x = obs.astype(jnp.float32)
        x = nn.relu(nn.Conv(32, (3, 3))(x))
        x = nn.relu(nn.Conv(32, (3, 3))(x))
        x = nn.relu(nn.Dense(self.hidden)(x.reshape(b, -1)))
        carry, y = nn.GRUCell(self.hidden)(carry, x)
        return carry, {k: nn.Dense(n, name=k)(y) for k, n in PRED_HEADS.items()}


def load_predictor(path):
    """The frozen predictor's parameters (train.py writes them with flax.serialization.to_bytes)."""
    params = serialization.msgpack_restore(Path(path).read_bytes())
    if "Dense_1" in params["params"]:
        raise ValueError(f"{path}: a predictor with action history; the selector runs the history-0 one")
    return params


def selector_network(config):
    from baselines.HighLevel.policies import network_config

    return SelectorRNN(config=network_config(config))


def init_selector(config, obs_shape, key, ippo_params=None):
    """Fresh selector parameters; with ippo_params the CNN trunk and its LayerNorm copied from that IPPO-RNN."""
    net = selector_network(config)
    t = lambda *s, d=jnp.float32: jnp.zeros((1, 1, *s), d)  # noqa: E731
    params = net.init(key, initial_hidden(1, config),
                      (t(*obs_shape), t(EXTRA_DIM), t(SEL_ACTIONS, d=bool), t(d=bool), t(d=bool)))
    if ippo_params is not None:
        flat, src = flatten_dict(dict(params)), flatten_dict(dict(ippo_params))
        for path in flat:
            if len(path) > 1 and path[1] in ("CNN_0", "LayerNorm_0"):
                if src[path].shape != flat[path].shape:
                    raise ValueError(f"cannot copy {path}: {src[path].shape} vs {flat[path].shape}")
                flat[path] = jnp.asarray(src[path])
        params = unflatten_dict(flat)
    return params


# ---------------------------------------------------------------- the frozen low level

def low_level_name(kind, set_, seed, variant="short"):
    return f"hl_{kind}_{set_}_seed{seed}" + ("_long" if variant == "long" else "")


def _finished_run_exists(name, project):
    import wandb

    from baselines.HighLevel.evaluate import ENTITY

    return any(r.state == "finished" for r in
               wandb.Api(timeout=180).runs(f"{ENTITY}/{project}", filters={"display_name": name}))


def resolve_low_level(kind, set_, seed, project, variant="short"):
    """(params, config, name) of an option / preparation policy: the local checkpoint <LOW_DIR>/<kind>/<name>_vmap0
    (written only when its run finished) or the finished W&B run's final artifact. variant (prep, 11-24 user): long |
    short | auto = the long run if it finished, else the short one."""
    from baselines.HighLevel.evaluate import resolve_policy

    if variant == "auto":
        long_name = low_level_name(kind, set_, seed, "long")
        local = LOW_DIR / kind / f"{long_name}_vmap0.safetensors"
        variant = "long" if local.exists() or _finished_run_exists(long_name, project) else "short"
    name = low_level_name(kind, set_, seed, variant)
    local = LOW_DIR / kind / f"{name}_vmap0.safetensors"
    params, config, _ = resolve_policy(str(local) if local.exists() else name, project)
    return params, config, name


def load_bundle(config):
    """(option params, prep params, predictor params or None) named in a selector run config (its resolved names)."""
    from baselines.HighLevel.evaluate import resolve_policy

    def get(kind, name):
        local = LOW_DIR / kind / f"{name}_vmap0.safetensors"
        return resolve_policy(str(local) if local.exists() else name, config["LOW_PROJECT"])[0]

    pred = load_predictor(config["PRED_PATH"]) if config["PARTNER_PRED"] else None
    return get("option", config["OPTION_RUN"]), get("prep", config["PREP_RUN"]), pred


# ---------------------------------------------------------------- the agent (shared by training and evaluation)

def pred_reset_mask(env, config):
    """[max_steps] bool, the steps before which the predictor's GRU state is reset (besides episode starts). 11-24
    (coordinator, conservative): PRED_RESET pre_change resets it PRED_PRE_STEPS (25) steps before every kitchen change
    (50, 125, 200, 275, 350 at 75 / 450; the changes from the env's schedule), so every predictor sequence looks like
    its training episodes (collect.py: 25 steps before the change + 75 after); none keeps one state over the episode."""
    mask = np.zeros(int(env.max_steps), dtype=bool)
    mode = config.get("PRED_RESET", "pre_change")
    if mode == "pre_change":
        changes, _, _ = C.window_layout(env)
        for c in changes:
            if c - int(config.get("PRED_PRE_STEPS", 25)) > 0:
                mask[c - int(config.get("PRED_PRE_STEPS", 25))] = True
    elif mode != "none":
        raise ValueError(f"PRED_RESET {mode}: none | pre_change")
    return mask


def make_agent(env, config, num_actions, greedy=False):
    """The selector agent's per-step functions, batched over envs (B), for the ego in seat [B]:

        carry = init(n, state, seat)                      at an episode start (state: the env state, batched)
        carry, action, rec = act(bundle, carry, ego_obs, t, key)
        carry, stats = after(carry, state, next_state, actions [B, 2], sparse [B, 2], seat, ended, t, key)

    bundle = (selector params, option params, prep params, predictor params or None); t = the step acted at
    (state.step, 0 .. max_steps - 1); next_state is the state the next act sees (after a reset when ended; seat its
    seat). rec holds what PPO needs at the step (obs, extra, valid, decide, last_done, choice, log_prob, value)."""
    window = jnp.asarray(np.append(C.window_mask(env), False))  # [max_steps + 1]
    opt_net, prep_net = option_network(config, num_actions), prep_network(config, num_actions)
    sel_net, pred_net = selector_network(config), PredictorStep()
    use_pred = bool(config["PARTNER_PRED"])
    pred_reset = jnp.asarray(pred_reset_mask(env, config))  # [max_steps]
    timeout = int(config["OPTION_TIMEOUT"])
    hdim = int(config["GRU_HIDDEN_DIM"])
    agents = env.agents

    def init(n, state, seat):
        feasible, touch = C.batch_context(state, seat)
        z = jnp.zeros((n, hdim))
        return {"cur": jnp.full((n,), NO_ACTION, jnp.int32), "age": jnp.zeros((n,), jnp.int32),
                "need": jnp.ones((n,), bool), "reason": jnp.zeros((n,), jnp.int32), "feasible": feasible,
                "touch": touch, "opt_h": z, "prep_h": z, "pred_h": z, "sel_h": z, "last_done": jnp.ones((n,), bool)}

    def act(bundle, carry, obs, t, key):
        sel_p, opt_p, prep_p, pred_p = bundle
        k_sel, k_opt, k_prep = jax.random.split(key, 3)
        n = obs.shape[0]
        done = carry["last_done"]
        if use_pred:
            pred_h = jnp.where((done | pred_reset[t])[:, None], 0.0, carry["pred_h"])
            pred_h, out = pred_net.apply(pred_p, pred_h, obs)
            feat = jnp.concatenate([jax.nn.softmax(out["next_type"]), jax.nn.softmax(out["prep_room"])], -1)
        else:
            pred_h, feat = carry["pred_h"], jnp.zeros((n, PRED_DIM))
        valid = jnp.concatenate([carry["feasible"], jnp.broadcast_to(window[t], (n, 1))], -1)
        decide = carry["need"] & valid.any(-1)
        extra = jnp.concatenate([feat, valid.astype(jnp.float32), jax.nn.one_hot(carry["cur"], SEL_ACTIONS + 1),
                                 (carry["age"] / timeout)[:, None].astype(jnp.float32)], -1)
        sel_h, pi, value = sel_net.apply(sel_p, carry["sel_h"],
                                         (obs[None], extra[None], valid[None], decide[None], done[None]))
        choice = (pi.mode() if greedy else pi.sample(seed=k_sel))[0]
        log_prob = pi.log_prob(choice[None])[0]
        cur = jnp.where(decide, choice, jnp.where(carry["need"], NO_ACTION, carry["cur"])).astype(jnp.int32)
        age = jnp.where(carry["need"], 0, carry["age"])
        goal = jnp.where(cur < PREPARE, cur, C.NONE_GOAL)
        opt_h, opi, _ = opt_net.apply(opt_p, carry["opt_h"], (obs[None], done[None], goal[None]))
        prep_h, ppi, _ = prep_net.apply(prep_p, carry["prep_h"], (obs[None], done[None]))
        pick = (lambda p, k: p.mode()) if greedy else (lambda p, k: p.sample(seed=k))
        action = jnp.where(cur == PREPARE, pick(ppi, k_prep)[0], pick(opi, k_opt)[0])
        carry = {**carry, "cur": cur, "age": age, "opt_h": opt_h, "prep_h": prep_h, "pred_h": pred_h, "sel_h": sel_h}
        rec = {"obs": obs, "extra": extra, "valid": valid, "decide": decide, "last_done": done, "choice": choice,
               "log_prob": log_prob, "value": value[0], "invalid": decide & ~jnp.take_along_axis(
                   valid, choice[:, None], 1)[:, 0], "reason": carry["reason"], "in_window": window[t]}
        return carry, action, rec

    def after(carry, state, next_state, actions, sparse, seat, ended, t, key):
        n = actions.shape[0]
        idx = jnp.arange(n)
        kind, faced = C.interactions(C.base_state(state), C.base_state(next_state), actions, sparse)
        feasible, touch = C.batch_context(next_state, seat)
        cur = carry["cur"]
        ordinary = cur < PREPARE
        goal = jnp.where(ordinary, cur, C.NONE_GOAL)
        flags = C.option_transition(goal, carry["age"], carry["touch"], kind[idx, seat], faced[idx, seat], feasible,
                                    ended, key, timeout)
        option_end = ordinary & flags["terminate"]
        window_start = window[t + 1] & ~window[t]
        prepare_end = (cur == PREPARE) & ~window[t + 1]
        retry = cur == NO_ACTION
        need = ended | option_end | window_start | prepare_end | retry
        # the first reason that applies, in REASONS order (start = a new episode)
        reason = jnp.select([ended, option_end, window_start, prepare_end, retry],
                            [jnp.full((n,), i, jnp.int32) for i in range(len(REASONS))], 0)
        stats = C.option_stats(goal, flags)  # the ordinary options the selector ran (goal 7 = none: not counted)
        stats["interrupted"] = (ordinary & ~option_end & window_start & ~ended).sum()
        stats["prepare_steps"] = (cur == PREPARE).sum()
        carry = {**carry, "cur": jnp.where(ended, NO_ACTION, cur).astype(jnp.int32),
                 "age": jnp.where(ordinary, flags["age"], carry["age"] + 1).astype(jnp.int32),
                 "need": need, "reason": reason.astype(jnp.int32), "feasible": feasible, "touch": touch,
                 "last_done": ended}
        return carry, stats

    return init, act, after


def decision_stats(rec):
    """Per-step sums of the decisions in rec (summed over envs): per action, in / out of window, reasons, invalid."""
    d = rec["decide"]
    onehot = jax.nn.one_hot(rec["choice"], SEL_ACTIONS) * d[:, None]
    return {"choices": onehot.sum(0), "choices_window": (onehot * rec["in_window"]).sum(0),
            "decisions": d.sum(), "decisions_window": (d & rec["in_window"]).sum(),
            "reasons": (jax.nn.one_hot(rec["reason"], len(REASONS)) * d[:, None]).sum(0),
            "invalid": rec["invalid"].sum(), "prepare_outside": (d & (rec["choice"] == PREPARE) & ~rec["in_window"]).sum(),
            "infeasible_type": (d & (rec["choice"] < PREPARE) & ~jnp.take_along_axis(
                rec["valid"], jnp.minimum(rec["choice"], PREPARE)[:, None], 1)[:, 0]).sum()}
