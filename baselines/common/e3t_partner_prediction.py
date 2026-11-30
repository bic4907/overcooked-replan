"""E3T's partner-prediction module (Yan et al., NeurIPS 2023, sec. 4.2, Eq. 6-7, Table 4), added 11-27.

The ego policy acts on its observation and a predicted action distribution of its partner, pi_e(a | s_t, a_hat_p).
The prediction a_hat_p = F(s_t, E_c(tau_t)) comes from
  E_c, a context encoder over the last k = 5 (state, partner action) pairs tau_t: per pair a state encoder
      (3 x (Conv2D + LeakyReLU), 25 channels, kernels 5, 3, 3) and an action embedding (one-hot -> linear), concatenated,
      then (FC + LeakyReLU) x 3, width 64; the five pair embeddings concatenated (64 x 5), (FC + LeakyReLU) x 3, 64, and
      FC + Tanh, 64 -> z_c;
  F, the prediction network: its own state encoder (same shape) on the current observation s_t, concatenated with z_c,
      (FC + LeakyReLU) x 3, 64, and FC 6 -> logits; softmax gives a_hat_p.
It is trained apart from the policy, by cross-entropy against the partner's actual actions (Eq. 7), on each update's
batch; the policy gradient does not reach it (the policy sees a_hat_p as data).

Choices where the paper is silent, taken from the official code (github.com/yanxue7/E3T-Overcooked,
baselines/ppo2/encoder_runner.py, baselines/common/encoder_policies.py):
  * the states of the context and s_t are the EGO's own observations (the partner's are never used), the actions the
    partner's executed actions (after its random mixing);
  * the history at an episode start is the first observation repeated k times with the stay action (official:
    obs0_pre = tile(obs0), action1 = 4), no mask; it is reset at every episode start;
  * LeakyReLU slope 0.2 (tf.nn.leaky_relu's default, used there);
  * the last conv layer is 3x3 VALID (5x5 and 3x3 SAME before it), so a 7x7 kitchen gives 5x5x25 features.
Checkpoints: the predictor's parameters are saved in the same safetensors file as the policy, under the top-level key
CHECKPOINT_KEY beside the policy's "params" (split_checkpoint / join_checkpoint).
"""

import jax
import jax.numpy as jnp
import flax.linen as nn
import numpy as np
from flax.linen.initializers import constant, orthogonal

HISTORY = 5  # k, the (state, partner action) pairs of the context
NUM_ACTIONS = 6
STAY = 4  # OvercookedActionsEnum.stay: the action of a padded history slot
LEAKY_SLOPE = 0.2
CHECKPOINT_KEY = "e3t_predictor"
CONFIG_KEY = "E3T_PARTNER_PREDICTION"


def enabled(config):
    """Whether a run config trains (or a checkpoint of it needs) the partner predictor."""
    return bool((config or {}).get(CONFIG_KEY, False))


def _leaky(x):
    return nn.leaky_relu(x, negative_slope=LEAKY_SLOPE)


def _dense(features, scale=np.sqrt(2)):
    return nn.Dense(features, kernel_init=orthogonal(scale), bias_init=constant(0.0))


class StateEncoder(nn.Module):
    """3 x (Conv2D + LeakyReLU), 25 channels, kernels 5, 3, 3; (..., H, W, C) -> (..., features)."""

    channels: int = 25

    @nn.compact
    def __call__(self, obs):
        lead = obs.shape[:-3]
        x = obs.reshape((-1,) + obs.shape[-3:]).astype(jnp.float32)
        for kernel, padding in ((5, "SAME"), (3, "SAME"), (3, "VALID")):
            x = nn.Conv(
                self.channels,
                (kernel, kernel),
                padding=padding,
                kernel_init=orthogonal(np.sqrt(2)),
                bias_init=constant(0.0),
            )(x)
            x = _leaky(x)
        return x.reshape(lead + (-1,))


class PartnerPredictor(nn.Module):
    num_actions: int = NUM_ACTIONS
    width: int = 64
    channels: int = 25

    def setup(self):
        self.context_state = StateEncoder(self.channels)
        self.action_embedding = _dense(self.num_actions, 1.0)
        self.pair_layers = [_dense(self.width) for _ in range(3)]
        self.context_layers = [_dense(self.width) for _ in range(3)]
        self.context_out = _dense(self.width)
        self.current_state = StateEncoder(self.channels)
        self.head_layers = [_dense(self.width) for _ in range(3)]
        self.head_out = _dense(self.num_actions, 0.01)

    def state_features(self, obs):
        return self.context_state(obs)

    def pair_embeddings(self, features, actions):
        """One (state, partner action) pair -> 64: [state features, action embedding], (FC + LeakyReLU) x 3."""
        action = self.action_embedding(jax.nn.one_hot(actions, self.num_actions))
        x = jnp.concatenate([features, action], axis=-1)
        for layer in self.pair_layers:
            x = _leaky(layer(x))
        return x

    def logits_from_pairs(self, pairs, obs):
        """pairs (..., k, 64) and the current observation (..., H, W, C) -> the partner's action logits (..., 6)."""
        x = pairs.reshape(pairs.shape[:-2] + (-1,))
        for layer in self.context_layers:
            x = _leaky(layer(x))
        z = jnp.tanh(self.context_out(x))
        x = jnp.concatenate([self.current_state(obs), z], axis=-1)
        for layer in self.head_layers:
            x = _leaky(layer(x))
        return self.head_out(x)

    def __call__(self, history_obs, history_actions, obs):
        """history_obs (..., k, H, W, C), history_actions (..., k) int, obs (..., H, W, C) -> logits (..., 6)."""
        pairs = self.pair_embeddings(self.state_features(history_obs), history_actions)
        return self.logits_from_pairs(pairs, obs)

    def shared_history_logits(self, sequence_obs, history_index, history_actions, obs):
        """The same for a whole rollout without copying the history observations: sequence_obs (S, B, H, W, C) holds
        each stream's observations in time order, history_index (T, B, k) the row of sequence_obs each history slot
        shows, history_actions (T, B, k), obs (T, B, H, W, C) -> logits (T, B, 6). Each observation is encoded once."""
        features = self.state_features(sequence_obs)
        streams = jnp.arange(features.shape[1])[None, :, None]
        history = features[history_index, streams]
        pairs = self.pair_embeddings(history, history_actions)
        return self.logits_from_pairs(pairs, obs)


def init_variables(key, obs_shape, predictor=None):
    predictor = predictor or PartnerPredictor()
    return predictor.init(
        key,
        jnp.zeros((1, HISTORY) + tuple(obs_shape)),
        jnp.zeros((1, HISTORY), dtype=jnp.int32),
        jnp.zeros((1,) + tuple(obs_shape)),
    )


def fresh_history(obs):
    """The history at an episode start: obs (B, H, W, C) repeated k times, the stay action."""
    history_obs = jnp.repeat(obs[:, None], HISTORY, axis=1)
    history_actions = jnp.full(obs.shape[:1] + (HISTORY,), STAY, dtype=jnp.int32)
    return history_obs, history_actions


def push_history(history_obs, history_actions, obs, partner_action):
    """Drop the oldest pair, append (obs, the partner's action at that step)."""
    history_obs = jnp.concatenate([history_obs[:, 1:], obs[:, None].astype(history_obs.dtype)], axis=1)
    history_actions = jnp.concatenate(
        [history_actions[:, 1:], partner_action[:, None].astype(jnp.int32)], axis=1
    )
    return history_obs, history_actions


def start_index(batch):
    """History slots at a rollout start: the first k rows of each stream (the history carried in)."""
    return jnp.broadcast_to(jnp.arange(HISTORY, dtype=jnp.int32), (batch, HISTORY))


def advance_history(history_obs, history_actions, history_index, obs, partner_action, row, done, next_obs):
    """One rollout step of the per-stream histories: append (obs, the partner's action at this step), obs being row
    `row` of each stream ([history at the rollout start (k rows), the rollout's observations]); a stream whose episode
    ended (done) restarts from next_obs (row + 1: the new episode's first observation) repeated, with stay."""
    history_obs, history_actions = push_history(history_obs, history_actions, obs, partner_action)
    history_index = jnp.concatenate(
        [history_index[:, 1:], jnp.full((history_index.shape[0], 1), row, dtype=history_index.dtype)], axis=1
    )
    fresh_obs, fresh_actions = fresh_history(next_obs)
    history_obs = jnp.where(done.reshape((-1,) + (1,) * (history_obs.ndim - 1)), fresh_obs, history_obs)
    history_actions = jnp.where(done[:, None], fresh_actions, history_actions)
    history_index = jnp.where(done[:, None], jnp.asarray(row + 1, history_index.dtype), history_index)
    return history_obs, history_actions, history_index


def train_epochs(predictor, state, start_history_obs, obs, history_index, history_actions, label, key, epochs, minibatches):
    """Eq. 7 on one rollout: cross-entropy of the prediction against the actual partner actions, `epochs` passes over
    the streams in `minibatches` minibatches of streams (Adam steps on state, a flax TrainState).
    start_history_obs (B, k, ...): each stream's history at the rollout start; obs (T, B, ...); history_index and
    history_actions (T, B, k) as advance_history kept them; label (T, B). Returns (state, loss (epochs, minibatches),
    accuracy (epochs, minibatches))."""
    import optax

    streams = obs.shape[1]
    per_batch = streams // minibatches

    def _epoch(carry, unused):
        state, key = carry
        key, permutation_key = jax.random.split(key)
        order = jax.random.permutation(permutation_key, streams)

        def by_stream(x, axis):  # (..., B, ...) -> (minibatch, ..., B / minibatch, ...)
            x = jnp.take(x, order, axis=axis)
            x = x.reshape(x.shape[:axis] + (minibatches, per_batch) + x.shape[axis + 1:])
            return jnp.moveaxis(x, axis, 0)

        batches = (
            by_stream(start_history_obs, 0),
            by_stream(obs, 1),
            by_stream(history_index, 1),
            by_stream(history_actions, 1),
            by_stream(label, 1),
        )

        def _minibatch(state, batch):
            start_obs, obs, index, actions, label = batch

            def _loss(params):
                sequence = jnp.concatenate([jnp.swapaxes(start_obs, 0, 1).astype(obs.dtype), obs], axis=0)
                logits = predictor.apply(
                    params, sequence, index, actions, obs, method=PartnerPredictor.shared_history_logits
                )
                loss = optax.softmax_cross_entropy_with_integer_labels(logits, label).mean()
                return loss, (jnp.argmax(logits, -1) == label).mean()

            (loss, accuracy), grads = jax.value_and_grad(_loss, has_aux=True)(state.params)
            return state.apply_gradients(grads=grads), (loss, accuracy)

        state, losses = jax.lax.scan(_minibatch, state, batches)
        return (state, key), losses

    (state, _), (loss, accuracy) = jax.lax.scan(_epoch, (state, key), None, epochs)
    return state, loss, accuracy


def predict(predictor, variables, history_obs, history_actions, obs):
    """a_hat_p (B, 6), the predicted partner action distribution."""
    return jax.nn.softmax(predictor.apply(variables, history_obs, history_actions, obs), axis=-1)


def random_action_distribution(key, batch, num_actions=NUM_ACTIONS):
    """The a_hat_e fed to the partner copy: softmax of standard normal noise (official code: context1 =
    np.random.normal(size=(num_envs, 6)), softmaxed in the graph, drawn anew every step)."""
    return jax.nn.softmax(jax.random.normal(key, (batch, num_actions)), axis=-1)


def split_checkpoint(variables):
    """(policy variables, predictor variables or None) of a loaded checkpoint."""
    if CHECKPOINT_KEY not in variables:
        return variables, None
    policy = {key: value for key, value in variables.items() if key != CHECKPOINT_KEY}
    return policy, {"params": variables[CHECKPOINT_KEY]}


def join_checkpoint(policy_variables, predictor_variables):
    """One checkpoint tree: the policy's variables and the predictor's parameters under CHECKPOINT_KEY."""
    return {**policy_variables, CHECKPOINT_KEY: predictor_variables["params"]}


def check_checkpoint(config, variables, label=""):
    """Fail when a run config and its checkpoint disagree about the predictor (a silent mismatch would either drop
    the prediction or feed the policy an input it never had)."""
    has = CHECKPOINT_KEY in variables
    if has != enabled(config):
        where = f" for {label}" if label else ""
        raise ValueError(
            f"Checkpoint{where} {'holds' if has else 'lacks'} E3T partner-predictor weights but the run config has "
            f"{CONFIG_KEY}={enabled(config)}. Pass the run that trained these weights."
        )
