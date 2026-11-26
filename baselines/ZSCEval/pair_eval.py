"""ZSC-Eval's pair evaluation of the biased candidates (11-20; memory zsc-eval-original-rules).

Each candidate is a biased agent (member 0, vmap0) trained with its own partner (member 1, vmap1). ZSC-Eval plays
every such pair in both seat orders and keeps, per pair, the sparse return (a pair at or below 10 is dropped) and
the partner's event counts (its w1 side), which the DPP selection compares. Here: the plan's 24 fixed episodes
(train_test unless --plan says otherwise, user 11-18), both seat orders, actions sampled (stochastic, as the
original). Per candidate: the episode returns per seat order and both members' mean event counts per episode
(baselines/ZSCEval/events.py OLD_EVENTS, then the sparse reward). The final checkpoints come from the W&B artifact
zsc-candidate-<set>-seed<k> (sweep_job.sh) unless the picked folder is here.
    PYTHONPATH=. python baselines/ZSCEval/pair_eval.py [--sets split_2_family ...] [--plan train_test]
Writes results/family_sets_1103/zsceval/pair_eval/<plan>/<set>/cand<k>.json (skips those already there).
--prep (11-20, the preparation extension): every original candidate (cand<k>) and every preparation candidate
(prep<k>, events.py prep_candidates, artifact zsc-prep-candidate-<set>-seed<k>) with PREP_EVENTS (OLD_EVENTS, then
PREP_ZONE and PREP_STOCK as pp_overcooked_v3.py counts them in training), into .../pair_eval_prep/<plan>/<set>/, so the
extended population is selected from both on the same event columns.
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import wandb
from omegaconf import OmegaConf

from baselines.Eval.eval_wandb_crossplay_overcooked_v3 import _policy_config, prepare_crossplay_runtime
from baselines.IPPO.ippo_overcooked_v3 import ActorCriticRNN, ScannedRNN
from baselines.ZSCEval.events import (OLD_EVENTS, PREP_EVENTS, SET_W0, base_state, prep_candidates, prep_events,
                                      prep_tables, step_events, weight_candidates)
from jaxmarl._env import load_project_env
from jaxmarl.wrappers.baselines import load_params

ENTITY = "cilab-overcooked"
PROJECT = "overcooked-v3-palette-1103-alert-20-zsceval-train"
PICKED = Path("saves/palette_1103_zsc/alert-20/candidates/picked")
CACHE = Path("evaluation/overcooked_v3/wandb_artifacts/zsc_candidates")
OUT = Path("results/family_sets_1103/zsceval/pair_eval")
PICKED_PREP = Path("saves/palette_1103_zsc/alert-20/candidates_prep/picked")
CACHE_PREP = Path("evaluation/overcooked_v3/wandb_artifacts/zsc_prep_candidates")
OUT_PREP = Path("results/family_sets_1103/zsceval/pair_eval_prep")
SETS = ("split_2_family", "split_3_family", "outage_2_family", "outage_3_family", "distance_2_family", "distance_3_family")
EPISODES = 24


def candidate_dir(api, set_, k, prep=False):
    """The picked folder of candidate k (a preparation candidate with prep): here, or downloaded from its artifact."""
    picked, cache, name = (PICKED_PREP, CACHE_PREP, "zsc-prep-candidate") if prep else (PICKED, CACHE, "zsc-candidate")
    local = picked / f"palette_pool_all_rnn_{set_}_seed{k}"
    if list(local.glob("*_vmap1.safetensors")):
        return local
    root = cache / f"{set_}_seed{k}"
    if not list(root.glob("*_vmap1.safetensors")):
        api.artifact(f"{ENTITY}/{PROJECT}/{name}-{set_}-seed{k}:latest").download(root=str(root))
    return root


def selected_partners(api, set_, plan, population="orig"):
    """({name: params}, run config) of a set's evaluation partners: each selected candidate's final and mid biased
    checkpoint. population "orig": selection/<plan>/ (candidate numbers, names "<k>_final" / "<k>_mid"); "prep" (11-24,
    the extended population of the preparation extension): selection_prep/<plan>/ (stems cand<k> / prep<k>, names
    "<stem>_final" / "<stem>_mid")."""
    folder = "selection_prep" if population == "prep" else "selection"
    selected = json.loads((OUT.parent / folder / plan / f"{set_}.json").read_text())["selected"]
    partners, config = {}, None
    for k in selected:
        stem = str(k)
        d = candidate_dir(api, set_, int(stem[4:]) if population == "prep" else k, prep=stem.startswith("prep"))
        mid = json.loads((d / "zsc_pick.json").read_text())["mid"]
        partners[f"{stem}_final"] = load_params(next(d.glob("*_vmap0.safetensors")))
        partners[f"{stem}_mid"] = load_params(d / f"{mid}.safetensors")
        config = config or OmegaConf.to_container(OmegaConf.load(next(d.glob("*_config.yaml"))))
    return partners, config, selected


def make_rollout(env, config, prep=False):
    """jit(params0, params1, key) -> (team return per episode, event counts [episode, agent, event]) over the plan's
    episodes, seat 0 played by params0, seat 1 by params1, actions sampled; with prep the two preparation events
    follow OLD_EVENTS."""
    tables = prep_tables(env.phase_static_objects) if prep else None
    network = ActorCriticRNN(env.action_space(env.agents[0]).n, config=config)
    hidden_dim = config["GRU_HIDDEN_DIM"]

    def run(params0, params1, key):
        keys = jax.random.split(key, EPISODES + 1)
        obs, state = jax.vmap(lambda k, e: env.reset(k, episode=e))(keys[1:], jnp.arange(EPISODES))
        hidden = (ScannedRNN.initialize_carry(EPISODES, hidden_dim), ScannedRNN.initialize_carry(EPISODES, hidden_dim))
        done = jnp.zeros((EPISODES,), dtype=jnp.bool_)

        def step(carry, _):
            obs, state, hidden, done, key = carry
            key, k0, k1, ks = jax.random.split(key, 4)
            acts, new_hidden = [], []
            for seat, (params, k) in enumerate(((params0, k0), (params1, k1))):
                h, pi, _ = network.apply(params, hidden[seat], (obs[env.agents[seat]][None], done[None]))
                acts.append(pi.sample(seed=k)[0])
                new_hidden.append(h)
            actions = jnp.stack(acts, axis=1)
            nobs, nstate, reward, dones, info = jax.vmap(env.step_env)(
                jax.random.split(ks, EPISODES), state, {ag: actions[:, i] for i, ag in enumerate(env.agents)})
            sparse = jnp.stack([info["individual_reward"][ag] for ag in env.agents], axis=1)
            events = jax.vmap(step_events)(base_state(state), base_state(nstate), actions, sparse)
            if prep:
                events = jnp.concatenate([events, jax.vmap(lambda a, b: prep_events(a, b, tables))(
                    base_state(state), base_state(nstate))], axis=-1)
            events = jnp.concatenate([events, sparse[..., None]], axis=-1)  # (PREP_)EVENTS, then the sparse reward
            events = events * (1.0 - done.astype(jnp.float32))[:, None, None]
            team = reward[env.agents[0]] * (1.0 - done.astype(jnp.float32))
            return (nobs, nstate, tuple(new_hidden), done | dones["__all__"], key), (team, events)

        _, (team, events) = jax.lax.scan(step, (obs, state, hidden, done, keys[0]), None, env.max_steps)
        return team.sum(0), events.sum(0)

    return jax.jit(run)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="*", default=list(SETS))
    ap.add_argument("--plan", default="train_test")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reverse", action="store_true", help="candidates last to first (a second process on the set)")
    # 11-20 (user: ZSC-Eval on train only / test only too): just the partners already selected on that plan's
    # selection file (the train_test ones), for the BR-Prox denominators
    ap.add_argument("--selected-only", action="store_true", help="only the candidates in selection/<plan>/<set>.json")
    ap.add_argument("--prep", action="store_true", help="original and preparation candidates with PREP_EVENTS")
    a = ap.parse_args()
    names = PREP_EVENTS if a.prep else OLD_EVENTS
    load_project_env()
    api = wandb.Api(timeout=180)
    for set_ in a.sets:
        w0s = weight_candidates(SET_W0[set_])
        out_dir = (OUT_PREP if a.prep else OUT) / a.plan / set_
        out_dir.mkdir(parents=True, exist_ok=True)
        rollout = env = None
        ks = range(len(w0s))
        if a.selected_only:
            ks = json.loads((OUT.parent / "selection" / a.plan / f"{set_}.json").read_text())["selected"]
        # (file stem, candidate, preparation candidate?, w0 over the events + sparse)
        jobs = [(f"cand{k}", k, False, list(w0s[k])) for k in ks]
        if a.prep:  # the original candidates' w0 carry no preparation weights: 0 there
            n = len(OLD_EVENTS)
            jobs = [(f, k, p, w[:n] + [0.0, 0.0] + w[n:]) for f, k, p, w in jobs]
            jobs += [(f"prep{k}", k, True, list(w)) for k, w in enumerate(prep_candidates(set_))]
        for stem, k, is_prep, w0 in (reversed(jobs) if a.reverse else jobs):
            out = out_dir / f"{stem}.json"
            if out.exists():
                continue
            try:
                d = candidate_dir(api, set_, k, prep=is_prep)
            except Exception as exc:  # not trained / uploaded yet
                print(f"{set_} {k}: no checkpoints ({exc})", flush=True)
                continue
            config = OmegaConf.to_container(OmegaConf.load(next(d.glob("*_config.yaml"))))
            if rollout is None:
                run_config = dict(config)
                run_config["ENV_KWARGS"] = {**config["ENV_KWARGS"], "pool_episode_plan": a.plan}
                rt = prepare_crossplay_runtime((run_config, run_config), SimpleNamespace(
                    layout="palette_pool_all", max_steps=config["ENV_KWARGS"]["max_steps"], stochastic=True))
                env = rt.env
                rollout = make_rollout(env, _policy_config(config), prep=a.prep)
            biased = load_params(next(d.glob("*_vmap0.safetensors")))
            partner = load_params(next(d.glob("*_vmap1.safetensors")))
            key = jax.random.PRNGKey(a.seed)
            result = {"set": set_, "candidate": k, "prep": is_prep, "plan": a.plan, "episodes": EPISODES,
                      "stochastic": True, "w0": [float(v) for v in w0], "event_names": list(names) + ["sparse"],
                      "seats": {}}
            for name, (p0, p1, biased_seat) in {"biased0": (biased, partner, 0), "biased1": (partner, biased, 1)}.items():
                key, sub = jax.random.split(key)
                returns, events = jax.device_get(rollout(p0, p1, sub))
                result["seats"][name] = {
                    "returns": [float(x) for x in returns],
                    # per member, mean count per episode of each event (names + sparse)
                    "biased_events": np.asarray(events[:, biased_seat]).mean(0).tolist(),
                    "partner_events": np.asarray(events[:, 1 - biased_seat]).mean(0).tolist(),
                }
            ret = np.mean([np.mean(s["returns"]) for s in result["seats"].values()])
            result["mean_return"] = float(ret)
            tmp = out.with_suffix(".tmp")
            tmp.write_text(json.dumps(result, indent=1))
            tmp.replace(out)
            print(f"{set_} {stem}: mean return {ret:.1f}", flush=True)


if __name__ == "__main__":
    main()
