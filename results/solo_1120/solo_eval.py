"""Evaluation of the one-cook PPO runs (11-20; sweep aj7nnar2): each finished run of the project plays the plan's 24
fixed episodes (layout_pools.palette_plan: train = A B C D E B..., train_test = A x F y G z, test = A F G F G F) on its
own set from solo_pool_all, 450 steps, actions sampled; per episode the return of every 75-step stretch.
    PYTHONPATH=. python results/solo_1120/solo_eval.py [--plans train train_test test] [--project ...]
Writes results/solo_1120/eval/<plan>/<run name>.json (skips those there): stretches [episode][6], the kitchen
letters of each episode, and the run's set and seed.
"""

import argparse
import json
import re
from pathlib import Path

import jax
import jax.numpy as jnp
import jaxmarl
import numpy as np
import wandb

from baselines.Eval.eval_wandb_crossplay_overcooked_v3 import _observation_config, _policy_config
from baselines.IPPO.ippo_overcooked_v3 import ActorCriticRNN, ScannedRNN
from baselines.ZSCEval.br_prox import run_params
from jaxmarl._env import load_project_env
from jaxmarl.environments.overcooked_v3.layout_pools import PALETTE_PLAN_EPISODES, palette_plan
from jaxmarl.environments.overcooked_v3.solo_layout_data import SOLO_TEST, SOLO_TRAIN

ENTITY = "cilab-overcooked"
PROJECT = "overcooked-v3-solo-1120-alert-20-train"
OUT = Path("results/solo_1120/eval")
STRETCH = 75


def make_rollout(env, config):
    network = ActorCriticRNN(env.action_space(env.agents[0]).n, config=config)

    def run(params, key):
        keys = jax.random.split(key, PALETTE_PLAN_EPISODES + 1)
        obs, state = jax.vmap(lambda k, e: env.reset(k, episode=e))(keys[1:], jnp.arange(PALETTE_PLAN_EPISODES))
        hidden = ScannedRNN.initialize_carry(PALETTE_PLAN_EPISODES, config["GRU_HIDDEN_DIM"])
        done = jnp.zeros((PALETTE_PLAN_EPISODES,), dtype=jnp.bool_)

        def step(carry, _):
            obs, state, hidden, done, key = carry
            key, ka, ks = jax.random.split(key, 3)
            hidden, pi, _ = network.apply(params, hidden, (obs[env.agents[0]][None], done[None]))
            action = pi.sample(seed=ka)[0]
            nobs, nstate, reward, dones, info = jax.vmap(env.step_env)(
                jax.random.split(ks, PALETTE_PLAN_EPISODES), state, {env.agents[0]: action})
            sparse = info["individual_reward"][env.agents[0]] * (1.0 - done.astype(jnp.float32))
            return (nobs, nstate, hidden, done | dones["__all__"], key), sparse

        _, sparse = jax.lax.scan(step, (obs, state, hidden, done, keys[0]), None, env.max_steps)
        return sparse.T  # [episode, step]

    return jax.jit(run)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plans", nargs="+", default=["train", "train_test", "test"])
    ap.add_argument("--project", default=PROJECT)
    a = ap.parse_args()
    load_project_env()
    api = wandb.Api(timeout=180)
    runs = [r for r in api.runs(f"{ENTITY}/{a.project}") if r.state == "finished"]
    cache = {}
    for r in sorted(runs, key=lambda r: r.name):
        m = re.fullmatch(r"ippo_rnn_solo_pool_(solo_\w+?)_seed(\d+)", r.name)
        if not m:
            continue
        set_, seed = m.group(1), int(m.group(2))
        todo = [p for p in a.plans if not (OUT / p / f"{r.name}.json").exists()]
        if not todo:
            continue
        config = dict(r.config)
        params = run_params(r, 0)
        for plan in todo:
            key = (set_, plan)
            if key not in cache:
                env_kwargs = {**config["ENV_KWARGS"], "layout": "solo_pool_all", "pool_maps": set_,
                              "pool_episode_plan": plan, "pool_original_first_only": False}
                env = jaxmarl.make("overcooked_v3", **{**_observation_config({"ENV_KWARGS": env_kwargs}),
                                                       **{k: v for k, v in env_kwargs.items()
                                                          if k not in ("random_agent_positions",)},
                                                       "random_agent_positions": False})
                cache[key] = make_rollout(env, _policy_config(config))
            sparse = np.asarray(jax.device_get(cache[key](params, jax.random.PRNGKey(seed))))
            stretches = sparse.reshape(PALETTE_PLAN_EPISODES, -1, STRETCH).sum(-1)
            out = OUT / plan / f"{r.name}.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps({
                "run": r.id, "name": r.name, "set": set_, "seed": seed, "plan": plan,
                "orders": ["".join(o) for o in palette_plan(plan, SOLO_TRAIN, SOLO_TEST)],
                "stretches": stretches.tolist(), "mean_return": float(stretches.sum(1).mean())}, indent=1))
            print(f"{r.name} {plan}: {stretches.sum(1).mean():.1f} per episode, stretches {stretches.mean(0).round(1)}",
                  flush=True)


if __name__ == "__main__":
    main()
