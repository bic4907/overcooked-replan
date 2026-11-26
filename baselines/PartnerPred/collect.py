"""Rollouts for the partner high-level prediction check (11-19 user; WORK_QUEUE 6): a policy plays itself in the
specialist's episode (split_2_family, 25 steps in A, C, D or E, then B for 75, alert 20, random starts in the rooms),
and every step is kept for both seats: the observation, the action, the event counts (baselines/ZSCEval/events.py
OLD_EVENTS), position, facing, held object, the kitchen played. Labels are made from these by labels.py.
    PYTHONPATH=. python baselines/PartnerPred/collect.py --kind specialist --seed 1 [--target F] [--episodes 128]
    kind specialist: run specialist_rnn_split_2_family_B_seed<k> (...-alert-20-specialist-train)
    kind generalist: run ippo_rnn_palette_pool_all_split_2_family_seed<k> (pool-trained IPPO, ...-alert-20-train_full)
    kind rnn / fcppaper / e3t / upd / pbt / mep (11-20, user: "it must work on algorithms it has not seen"): seed <k> of
      the baseline on split_2_family (partner_eval.py METHODS; trained on A + B-E, so F and G are unseen to them)
11-20 (user: "check the unseen kitchens too"): --target F or G plays the test change after the first 25 steps (the
previous kitchen drawn from A and B-E), on palette_pool_all.
11-23 (user: the predictor must drive a high-level selector on all six palette sets): --set plays the same episode on
any of the six sets (labels.SETS; split_2_family by default, as before): 25 steps in A or another training change, then
--target (B-E, or F / G on palette_pool_all) for 75. Every kind has its runs on every set except the specialist (B of
split_2_family only).
    PYTHONPATH=. python baselines/PartnerPred/collect.py --kind rnn --seed 0 --set outage_3_family --target C
Writes results/partner_pred/data/<kind>_<target>_seed<k>.npz (the first runs of 11-20, specialist / generalist with B:
<kind>_seed<k>.npz); on another set <kind>_<set>_<target>_seed<k>.npz (labels.data_name).
"""

import argparse
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import jaxmarl
import numpy as np
import wandb

from baselines.Eval.eval_wandb_crossplay_overcooked_v3 import _observation_config, _policy_config
from baselines.IPPO.ippo_overcooked_v3 import ActorCriticRNN, ScannedRNN
from baselines.ZSCEval.br_prox import run_params
from baselines.ZSCEval.events import OLD_EVENTS, base_state, step_events
from baselines.PartnerPred.labels import DEFAULT_SET, SETS, data_name
from jaxmarl._env import load_project_env
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "results" / "family_sets_1103" / "scripts"))
from partner_eval import METHODS, runs_of  # noqa: E402
from jaxmarl.environments.overcooked_v3.dynamic_layouts import dynamic_layouts
from jaxmarl.environments.overcooked_v3.layout_pools import PALETTE_TRAIN

ENTITY = "cilab-overcooked"
RUNS = {
    "specialist": ("overcooked-v3-palette-1103-alert-20-specialist-train", "specialist_rnn_{set}_B_seed{seed}"),
    "generalist": ("overcooked-v3-palette-1103-alert-20-train_full", "ippo_rnn_palette_pool_all_{set}_seed{seed}"),
}
# the specialist's episode (palette_1103_args.sh spB)
EPISODE = dict(layout="palette_pool", max_steps=100, random_agent_positions=True, layout_mode="periodic_schedule",
               schedule_period=25, pool_maps="split_2_family", pool_original_first_only=False, pool_target_change="B",
               transition_observer="both", transition_warning_steps=20, transition_alert_scope="every",
               transition_countdown_scale=20)
OUT = Path("results/partner_pred/data")


def find_run(api, kind, seed, set_=DEFAULT_SET):
    if kind in METHODS:
        runs = runs_of(api, "alert-20", kind, set_)
        if seed not in runs:
            raise SystemExit(f"{kind} seed {seed}: no finished run on {set_}")
        return runs[seed]
    project, name = RUNS[kind]
    name = name.format(set=set_, seed=seed)
    runs = [r for r in api.runs(f"{ENTITY}/{project}", filters={"display_name": name}) if r.state == "finished"]
    if len(runs) != 1:
        raise SystemExit(f"{kind} seed {seed}: {len(runs)} finished runs named {name}")
    return runs[0]


def make_collect(env, config, episodes):
    network = ActorCriticRNN(env.action_space(env.agents[0]).n, config=config)
    hidden_dim = config["GRU_HIDDEN_DIM"]

    def run(params, key):
        keys = jax.random.split(key, episodes + 1)
        obs, state = jax.vmap(env.reset)(keys[1:])
        hidden = tuple(ScannedRNN.initialize_carry(episodes, hidden_dim) for _ in env.agents)
        done = jnp.zeros((episodes,), dtype=jnp.bool_)

        def step(carry, _):
            obs, state, hidden, done, key = carry
            key, k0, k1, ks = jax.random.split(key, 4)
            acts, new_hidden = [], []
            for seat, k in enumerate((k0, k1)):
                h, pi, _ = network.apply(params, hidden[seat], (obs[env.agents[seat]][None], done[None]))
                acts.append(pi.sample(seed=k)[0])
                new_hidden.append(h)
            actions = jnp.stack(acts, axis=1)
            nobs, nstate, reward, dones, info = jax.vmap(env.step_env)(
                jax.random.split(ks, episodes), state, {ag: actions[:, i] for i, ag in enumerate(env.agents)})
            sparse = jnp.stack([info["individual_reward"][ag] for ag in env.agents], axis=1)
            before = base_state(state)
            events = jax.vmap(step_events)(before, base_state(nstate), actions, sparse)
            record = {
                "obs": jnp.stack([obs[ag] for ag in env.agents], axis=1).astype(jnp.float16),
                "actions": actions.astype(jnp.int8),
                "events": events.astype(jnp.int8),
                "pos": jnp.stack([before.agents.pos.x, before.agents.pos.y], axis=-1).astype(jnp.int8),
                "dir": before.agents.dir.astype(jnp.int8),
                "inventory": before.agents.inventory.astype(jnp.int16),
                "layout": before.layout_index.astype(jnp.int8),
                "reward": reward[env.agents[0]],
                "valid": ~done,
            }
            return (nobs, nstate, tuple(new_hidden), done | dones["__all__"], key), record

        _, records = jax.lax.scan(step, (obs, state, hidden, done, keys[0]), None, env.max_steps)
        return jax.tree.map(lambda x: jnp.swapaxes(x, 0, 1), records)  # [episode, step, ...]

    return jax.jit(run)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=[*RUNS, *METHODS])
    ap.add_argument("--target", default="B", help="the change after the first 25 steps (B as the specialist; F, G unseen)")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--episodes", type=int, default=128)
    ap.add_argument("--set", default=DEFAULT_SET, choices=SETS, help="the palette set played (11-23)")
    a = ap.parse_args()
    load_project_env()
    out = OUT / data_name(a.kind, a.set, a.target, a.seed)
    episode = dict(EPISODE, pool_maps=a.set, pool_target_change=a.target)
    if a.target != "B":  # a test change is only in the full pool; the previous kitchen from A and the training changes
        # (C-E as targets too, as on 11-20: the same draws as on palette_pool, other phase numbers)
        episode.update(layout="palette_pool_all",
                       pool_transforms="+".join(f"{a.set}:{c}" for c in (*PALETTE_TRAIN, a.target)))
    if out.exists():
        print(f"{out}: done"); return
    api = wandb.Api(timeout=180)
    run = find_run(api, a.kind, a.seed, a.set)
    config = dict(run.config)
    obs_config = _observation_config({"ENV_KWARGS": {**config["ENV_KWARGS"], **episode}})
    env = jaxmarl.make("overcooked_v3", **{**obs_config, **episode})
    params = run_params(run, METHODS[a.kind][3][0] if a.kind in METHODS else 0)
    records = jax.device_get(make_collect(env, _policy_config(config), a.episodes)(params, jax.random.PRNGKey(a.seed)))
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".tmp.npz")
    np.savez_compressed(tmp, **records, static=np.asarray(env.phase_static_objects),
                        phase_names=np.asarray([phase.name for phase in dynamic_layouts[episode["layout"]].phases]),
                        event_names=np.asarray(OLD_EVENTS), run_id=run.id)
    tmp.replace(out)
    ret = (records["reward"] * records["valid"]).sum(1)
    where = a.target if a.set == DEFAULT_SET else f"{a.set} {a.target}"
    print(f"{a.kind} {where} seed {a.seed} ({run.id}): {a.episodes} episodes, mean return {ret.mean():.1f}; wrote {out}")


if __name__ == "__main__":
    main()
