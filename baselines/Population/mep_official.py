"""MEP as its official code runs it (Zhao et al., AAAI 2023, arXiv 2112.11701; 11-27, user).

Code: github.com/ruizhaogit/maximum_entropy_population_based_training, human_aware_rl/pbt/.

Stage 1 partners (official_partners). The official population run keeps, per member, pbt_iter1/ (after the first
PBT iteration), pbt_iter{NUM_PBT_ITER // 2}/ and best/ (the iteration whose 6 fresh self-play games had the highest
mean sparse return, kept on a strict improvement) -- pbt_model_pool_entropy_parallel.py:464-491; app. D: "the
beginner model, the middle model, and the best model of each agent". From one member's checkpoints:

* a run of conf/baseline/mep_population_paper.yaml (MEP_OFFICIAL_CHECKPOINTS): the files whose .json "roles" name
  first / middle / best (written by pp_overcooked_v3._mep_official_files);
* an older run (conf/baseline/mep_population.yaml: update 0, every 1 %, final): first = the earliest checkpoint after
  update 0; middle = the one closest to half the updates (the earlier on a tie); best = the highest recorded
  "sparse_episode_return" among the checkpoints after update 0 and the final one (the earliest on a tie). That
  return is the member's training return at the update that saved it: the mean over the update's rollout steps of
  the last finished episode's sparse return (LogWrapper), i.e. its own self-play training games, played by its
  parameters of up to an update earlier -- not 6 fresh games.

Stage 2 priorities (prioritized_probs, make_slot_evaluator). pbt_model_pool.py:503-521 draws a (partner, learner
seat) pair -- 2N slots, slot = seat * N + partner -- with p ~ rank(1 / (R + 1e-6))^beta, rank = scipy rankdata
'dense' (ties share a rank) and R the mean sparse return of NUM_SELECTION_GAMES = 6 fresh games of the learner with
that partner in that seat, measured before training and after every iteration (pbt_model_pool.py:454-498, 564-622).
N counts the learner itself (11-30, user: as the official code, whose population is agent0 = the learner plus the
loaded partners): its self-play slot is evaluated and drawn like the others (make_slot_evaluator include_self).
"""

import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp

ROLES = ("first", "middle", "best")


def checkpoint_info(path):
    """The .json sidecar beside a checkpoint ({} when there is none)."""
    sidecar = Path(path).with_suffix(".json")
    return json.loads(sidecar.read_text()) if sidecar.is_file() else {}


def official_partners(snapshots, update_of):
    """One member's three stage-2 partners, [first, middle, best] (a file in two roles appears once).

    snapshots: that member's checkpoint paths; update_of(path): its update, float("inf") for the final one.
    """
    snapshots = sorted(snapshots, key=update_of)
    infos = {path: checkpoint_info(path) for path in snapshots}
    if any(info.get("roles") for info in infos.values()):
        picks = []
        for role in ROLES:
            match = [path for path in snapshots if role in (infos[path].get("roles") or ())]
            if len(match) != 1:
                raise ValueError(f"expected one {role!r} checkpoint, found {[Path(p).name for p in match]}")
            picks.append(match[0])
        return list(dict.fromkeys(picks))

    if not snapshots or update_of(snapshots[-1]) != float("inf"):
        raise ValueError(f"no final checkpoint among {[Path(p).name for p in snapshots]}")
    trained = [path for path in snapshots if update_of(path) != 0]
    intermediate = trained[:-1]
    if not intermediate:
        raise ValueError(f"no checkpoint between update 0 and the final one: {[Path(p).name for p in snapshots]}")
    num_updates = infos[snapshots[-1]].get("num_updates") or max(int(update_of(p)) for p in intermediate)
    first = intermediate[0]
    middle = min(intermediate, key=lambda path: (abs(update_of(path) - num_updates / 2), update_of(path)))

    def recorded(path):
        value = infos[path].get("sparse_episode_return")
        return -math.inf if value is None or math.isnan(value) else float(value)

    best = max(trained, key=recorded)  # max keeps the first (earliest) of equal returns
    return list(dict.fromkeys([first, middle, best]))


def dense_rank(values):
    """scipy.stats.rankdata(values, method='dense') in JAX: 1 for the smallest, equal values share a rank, no gaps."""
    ordered = jnp.sort(values)
    distinct = jnp.concatenate([jnp.ones(1, dtype=jnp.int32), (ordered[1:] != ordered[:-1]).astype(jnp.int32)])
    return jnp.cumsum(distinct)[jnp.searchsorted(ordered, values, side="left")]


def prioritized_probs(returns, beta, epsilon=1e-6):
    """pbt_model_pool.py:507-519: rank(1 / (R + eps), dense)^beta, normalised -- the lowest return the likeliest."""
    rank = dense_rank(1.0 / (returns + epsilon)).astype(jnp.float32)
    weights = (rank / rank.sum()) ** beta
    return weights / weights.sum()


def make_slot_evaluator(env, network, population_params, num_partners, games, episode_steps, include_self=False):
    """The official stage-2 evaluation: for every (partner, learner seat) slot (slot = seat * N + partner),
    `games` episodes of the learner with that partner, each policy sampling its actions; returns each slot's mean
    sparse episode return. env: the (LogWrapper-ed) two-player env; network: the shared actor-critic class instance,
    network.apply(params, hidden, (obs[None], done[None])) -> (hidden, pi, value); population_params: the partners'
    parameters stacked on a leading axis of num_partners. include_self (11-30, the official population's agent0):
    partner index num_partners is the learner itself (its self-play games, pbt_model_pool.py:564-596 j = 0), so
    N = num_partners + 1 and there are 2 (num_partners + 1) slots."""
    from baselines.IPPO.ippo_overcooked_v3 import ScannedRNN

    agents = env.agents
    num_partners = num_partners + 1 if include_self else num_partners
    num_slots = 2 * num_partners
    num_envs = num_slots * games
    slot = jnp.repeat(jnp.arange(num_slots), games)
    partner, seat = slot % num_partners, slot // num_partners
    hidden_size = network.config["GRU_HIDDEN_DIM"]

    def by_seat(a, b):
        # per env: a where the learner sits in seat 0, else b
        return jnp.where((seat == 0).reshape((-1,) + (1,) * (a.ndim - 1)), a, b)

    def evaluate(learner_params, key):
        partners = population_params
        if include_self:
            partners = jax.tree.map(lambda population, own: jnp.concatenate([population, own[None]]),
                                    population_params, learner_params)

        def partner_step(index, hidden, obs, done, key):
            params = jax.tree.map(lambda values: values[index], partners)
            hidden, pi, _ = network.apply(params, hidden[None], (obs[None, None], done[None, None]))
            return hidden[0], pi.sample(seed=key)[0, 0]

        key, reset_key = jax.random.split(key)
        obs, state = jax.vmap(env.reset)(jax.random.split(reset_key, num_envs))
        hidden = ScannedRNN.initialize_carry(num_envs, hidden_size)

        def step(carry, unused):
            state, obs, done, h_learner, h_partner, key, sparse, alive = carry
            obs_learner = by_seat(obs[agents[0]], obs[agents[1]])
            obs_partner = by_seat(obs[agents[1]], obs[agents[0]])
            key, learner_key, partner_key, env_key = jax.random.split(key, 4)
            h_learner, pi, _ = network.apply(learner_params, h_learner, (obs_learner[None], done[None]))
            learner_action = pi.sample(seed=learner_key)[0]
            h_partner, partner_action = jax.vmap(partner_step)(
                partner, h_partner, obs_partner, done, jax.random.split(partner_key, num_envs))
            action = {agents[0]: jnp.where(seat == 0, learner_action, partner_action),
                      agents[1]: jnp.where(seat == 0, partner_action, learner_action)}
            obs, state, reward, ended, _ = jax.vmap(env.step)(jax.random.split(env_key, num_envs), state, action)
            sparse = sparse + alive * reward[agents[0]]
            alive = alive * (1.0 - ended["__all__"])
            return (state, obs, ended["__all__"], h_learner, h_partner, key, sparse, alive), None

        carry = (state, obs, jnp.zeros(num_envs, dtype=bool), hidden, hidden, key, jnp.zeros(num_envs),
                 jnp.ones(num_envs))
        carry, _ = jax.lax.scan(step, carry, None, episode_steps)
        return carry[6].reshape(num_slots, games).mean(axis=1)

    return evaluate
