"""The low-level policies of the hierarchical agent (11-20, user) and the calls a high-level selector drives them by.

Option policy (piece A): one recurrent policy for the seven ordinary high-level actions, the interaction types of
baselines/PartnerPred/labels.py TYPES (onion_pile ... take_counter), the goal given as its index (common.TYPES; 7 or
more = no goal). It is the IPPO-RNN network (ActorCriticRNN: CNN -> LayerNorm -> GRU -> actor / critic heads) with
the goal fed twice (11-20 decision):
  * as seven broadcast input channels (one-hot over the grid): the first, 1x1 convolutions see per cell "this is a
    pot" and "the goal is into_pot" together, so the trunk can light up the stations of the commanded type before the
    3x3 layers and the GRU route to them;
  * concatenated to the GRU output before both heads: a new goal changes the action at once, not only through what
    the recurrent state carries over (the goal switches mid-episode, the GRU state does not reset with it).
With INIT_FROM_IPPO the trunk and actor start from a frozen baseline IPPO-RNN of the set and the goal weights at zero
(common.graft_params), so the untrained option policy plays exactly that IPPO and is then specialised by goal.

Preparation policy (piece B): the IPPO-RNN network itself (ActorCriticRNN), same observation, no goal; it acts in
the alert windows only (the 20 steps before each change).

The calls a selector uses (11-20, user: "act(params, obs, goal, hidden, key) -> (action, hidden)"):
    option = load_policy("saves/.../hl_option_<set>_seed<k>_vmap0.safetensors")   # (params, config)
    act = make_option_act(config, num_actions)
    action, hidden = act(params, obs, goal, hidden, key[, done])     # obs [B, H, W, C], goal [B] int, hidden [B, 128]
    prep_act = make_prep_act(config, num_actions)
    action, hidden = prep_act(params, obs, hidden, key[, done])
initial_hidden(batch, config) gives the zero state; done marks the first step of an episode (resets the state).
"""

from pathlib import Path
from typing import Dict, Sequence

import distrax
import flax.linen as nn
import jax
import jax.numpy as jnp
from flax.linen.initializers import constant, orthogonal
from omegaconf import OmegaConf

from baselines.IPPO.ippo_overcooked_v3 import CNN, ActorCriticRNN, ScannedRNN
from jaxmarl.wrappers.baselines import load_params, save_params

NUM_GOALS = 7  # common.TYPES; an index >= NUM_GOALS is "no goal" (an all-zero one-hot)


class GoalActorCriticRNN(nn.Module):
    """ActorCriticRNN with a goal (module names as there, so IPPO weights graft onto it)."""

    action_dim: Sequence[int]
    config: Dict
    num_goals: int = NUM_GOALS

    @nn.compact
    def __call__(self, hidden, x):
        obs, dones, goals = x  # [T, B, H, W, C], [T, B], [T, B] int
        goal = jax.nn.one_hot(goals, self.num_goals)  # out of range (no goal) -> zeros
        planes = jnp.broadcast_to(goal[..., None, None, :], (*obs.shape[:-1], self.num_goals))
        embedding = jnp.concatenate([obs, planes.astype(obs.dtype)], axis=-1)

        activation = nn.relu if self.config["ACTIVATION"] == "relu" else nn.tanh
        embed_model = CNN(output_size=self.config["GRU_HIDDEN_DIM"], activation=activation)
        embedding = jax.vmap(embed_model)(embedding)
        embedding = nn.LayerNorm()(embedding)
        hidden, embedding = ScannedRNN()(hidden, (embedding, dones))
        embedding = jnp.concatenate([embedding, goal], axis=-1)

        actor_mean = nn.Dense(self.config["FC_DIM_SIZE"], kernel_init=orthogonal(2), bias_init=constant(0.0))(embedding)
        actor_mean = nn.relu(actor_mean)
        actor_mean = nn.Dense(self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0))(actor_mean)
        pi = distrax.Categorical(logits=actor_mean)

        critic = nn.Dense(self.config["FC_DIM_SIZE"], kernel_init=orthogonal(2), bias_init=constant(0.0))(embedding)
        critic = nn.relu(critic)
        critic = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(critic)
        return hidden, pi, jnp.squeeze(critic, axis=-1)


def network_config(config):
    """The four keys the networks read (the frozen IPPO runs': relu, 128, 128)."""
    return {"ACTIVATION": config.get("ACTIVATION", "relu"), "FC_DIM_SIZE": int(config.get("FC_DIM_SIZE", 128)),
            "GRU_HIDDEN_DIM": int(config.get("GRU_HIDDEN_DIM", 128)), "ARCHITECTURE": "rnn"}


def option_network(config, num_actions):
    return GoalActorCriticRNN(num_actions, config=network_config(config))


def prep_network(config, num_actions):
    return ActorCriticRNN(num_actions, config=network_config(config))


def initial_hidden(batch, config):
    return ScannedRNN.initialize_carry(batch, network_config(config)["GRU_HIDDEN_DIM"])


def make_option_act(config, num_actions, greedy=False):
    """jit act(params, obs [B, ...], goal [B], hidden [B, D], key, done [B] = False) -> (action [B], hidden)."""
    network = option_network(config, num_actions)

    @jax.jit
    def act(params, obs, goal, hidden, key, done=None):
        done = jnp.zeros(obs.shape[:1], dtype=bool) if done is None else done
        hidden, pi, _ = network.apply(params, hidden, (obs[None], done[None], goal[None]))
        action = pi.mode() if greedy else pi.sample(seed=key)
        return action[0], hidden

    return act


def make_prep_act(config, num_actions, greedy=False):
    """jit act(params, obs [B, ...], hidden [B, D], key, done [B] = False) -> (action [B], hidden)."""
    network = prep_network(config, num_actions)

    @jax.jit
    def act(params, obs, hidden, key, done=None):
        done = jnp.zeros(obs.shape[:1], dtype=bool) if done is None else done
        hidden, pi, _ = network.apply(params, hidden, (obs[None], done[None]))
        action = pi.mode() if greedy else pi.sample(seed=key)
        return action[0], hidden

    return act


def save_policy(params, config, path):
    """<path>.safetensors and <path stem>_config.yaml beside it (the trainers' final checkpoints)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_params(params, path)
    config_path = path.with_name(path.stem.replace("_vmap0", "") + "_config.yaml")
    OmegaConf.save(OmegaConf.create(config), config_path)
    return path, config_path


def load_policy(path):
    """(params, config) of a checkpoint written by save_policy (config None when the yaml is missing)."""
    path = Path(path)
    config_path = path.with_name(path.stem.replace("_vmap0", "") + "_config.yaml")
    config = OmegaConf.to_container(OmegaConf.load(config_path)) if config_path.exists() else None
    return load_params(path), config
