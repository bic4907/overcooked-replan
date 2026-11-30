"""Rollouts with a scripted partner for the partner prediction check (11-24, user: test the six-set predictor on two
partners it never saw): the GREEDY planner (BR (heuristic), --kind br) or H0 (the same planner taking the stay action
with probability 0.5 each step, --kind h0) plays with a held-out IPPO-RNN seed (--observer-seed 7, 8 or 9 of the set, as
collect.py's kind rnn loads it) in collect.py's episode: 25 steps in A or another training change, then --target for 75,
alert 20, random starts. The planner plays as planner_eval.py / br_prox_planner.py run it (make_controller: its per-set
options of the train_test plan, the real env state each step via PoolSim.from_jax); the RNN samples its actions as in
collect.py. The planner's seat alternates by episode (even episodes seat 1, odd seat 0).
    JAX_PLATFORMS=cpu PYTHONPATH=. python baselines/PartnerPred/collect_planner.py --kind h0 --observer-seed 7 \\
        --set outage_3_family --target F [--episodes 32]
Writes results/partner_pred/data/<kind>_..._seed<observer seed>.npz (labels.data_name with kind br / h0, the seed being
the observer's) with collect.py's arrays, both seats recorded, plus partner_seat [episode]: the planner's seat. train.load
then reads such a file with the RNN as the observer only (the labels are the planner's), not both ways as collect.py's.
"""

import argparse
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import jaxmarl
import numpy as np
import wandb

from baselines.Eval.eval_wandb_crossplay_overcooked_v3 import _observation_config, _policy_config
from baselines.IPPO.ippo_overcooked_v3 import ActorCriticRNN, ScannedRNN
from baselines.PartnerPred.collect import EPISODE, OUT, find_run
from baselines.PartnerPred.labels import DEFAULT_SET, SETS, data_name
from baselines.Planner.v2.pool import PoolSim
from baselines.ZSCEval.br_prox import run_params
from baselines.ZSCEval.events import OLD_EVENTS, base_state, step_events
from jaxmarl._env import load_project_env
from jaxmarl.environments.overcooked_v3.dynamic_layouts import dynamic_layouts
from jaxmarl.environments.overcooked_v3.layout_pools import PALETTE_TRAIN

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "results" / "family_sets_1103" / "scripts"))
from partner_eval import METHODS  # noqa: E402
from planner_eval import SET_OF, STAY, make_controller  # noqa: E402

STAY_P = {"br": 0.0, "h0": 0.5}
PLAN = "train_test"  # the planner's per-set options (br_prox_planner.py's default plan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=list(STAY_P))
    ap.add_argument("--observer-seed", type=int, required=True, help="the held-out IPPO-RNN seed (7-9) of the set")
    ap.add_argument("--target", default="B", help="the change after the first 25 steps (B; F, G unseen)")
    ap.add_argument("--set", default=DEFAULT_SET, choices=SETS)
    ap.add_argument("--episodes", type=int, default=32)
    ap.add_argument("--batch", type=int, default=16, help="episodes stepped together (the planners loop in Python)")
    ap.add_argument("--out-dir", default=str(OUT), help="another folder for a smoke test")
    a = ap.parse_args()
    load_project_env()
    out = Path(a.out_dir) / data_name(a.kind, a.set, a.target, a.observer_seed)
    if out.exists():
        print(f"{out}: done"); return
    episode = dict(EPISODE, pool_maps=a.set, pool_target_change=a.target)
    if a.target != "B":  # as collect.py: a test change is only in the full pool
        episode.update(layout="palette_pool_all",
                       pool_transforms="+".join(f"{a.set}:{c}" for c in (*PALETTE_TRAIN, a.target)))
    t0 = time.time()
    run = find_run(wandb.Api(timeout=180), "rnn", a.observer_seed, a.set)
    config = dict(run.config)
    obs_config = _observation_config({"ENV_KWARGS": {**config["ENV_KWARGS"], **episode}})
    env = jaxmarl.make("overcooked_v3", **{**obs_config, **episode})
    params = run_params(run, METHODS["rnn"][3][0])
    pconf = _policy_config(config)
    network = ActorCriticRNN(env.action_space(env.agents[0]).n, config=pconf)
    sim = PoolSim(env)
    layout = SET_OF[a.set]
    rng = np.random.default_rng(a.observer_seed)

    @jax.jit
    def policy(hidden, obs, done, key):
        h, pi, _ = network.apply(params, hidden, (obs[None], done[None]))
        return h, pi.sample(seed=key)[0]

    @jax.jit
    def step(state, actions, key):
        n = actions.shape[0]
        nobs, nstate, reward, dones, info = jax.vmap(env.step_env)(
            jax.random.split(key, n), state, {ag: actions[:, i] for i, ag in enumerate(env.agents)})
        sparse = jnp.stack([info["individual_reward"][ag] for ag in env.agents], axis=1)
        events = jax.vmap(step_events)(base_state(state), base_state(nstate), actions, sparse)
        return nobs, nstate, reward[env.agents[0]], dones["__all__"], events

    reset = jax.jit(jax.vmap(env.reset))
    chunks = []
    key = jax.random.PRNGKey(a.observer_seed)
    for start in range(0, a.episodes, a.batch):
        n = min(a.batch, a.episodes - start)
        seat = (np.arange(start, start + n) + 1) % 2  # the planner's seat: 1 on even episodes, 0 on odd
        key, rk = jax.random.split(key)
        obs, state = reset(jax.random.split(rk, n))
        host = jax.device_get(state)
        ctrls = []
        for i in range(n):
            ctrl = make_controller(sim, layout, PLAN)
            ctrl.reset(sim.observe(sim.from_jax(jax.tree.map(lambda x: x[i], host))))
            ctrls.append(ctrl)
        hidden = ScannedRNN.initialize_carry(n, pconf["GRU_HIDDEN_DIM"])
        done = jnp.zeros((n,), dtype=jnp.bool_)
        rec = {k: [] for k in ("obs", "actions", "events", "pos", "dir", "inventory", "layout", "reward", "valid")}
        for t in range(env.max_steps):
            key, ak, sk = jax.random.split(key, 3)
            both = jnp.stack([obs[ag] for ag in env.agents], axis=1)  # [n, 2, ...]
            own = both[jnp.arange(n), 1 - seat]  # the RNN's (observer's) observation
            hidden, rnn_act = policy(hidden, own, done, ak)
            rnn_act = np.asarray(rnn_act)
            acts = np.zeros((n, 2), dtype=np.int32)
            for i in range(n):
                plan = ctrls[i].act(sim.observe(sim.from_jax(jax.tree.map(lambda x: x[i], host))))
                acts[i, seat[i]] = STAY if rng.random() < STAY_P[a.kind] else int(plan[seat[i]])
                acts[i, 1 - seat[i]] = rnn_act[i]
            before = host
            obs, state, reward, dones, events = step(state, jnp.asarray(acts), sk)
            host = jax.device_get(state)
            bs = base_state(before)
            rec["obs"].append(np.asarray(both, dtype=np.float16))
            rec["actions"].append(acts.astype(np.int8))
            rec["events"].append(np.asarray(events, dtype=np.int8))
            rec["pos"].append(np.stack([bs.agents.pos.x, bs.agents.pos.y], axis=-1).astype(np.int8))
            rec["dir"].append(np.asarray(bs.agents.dir, dtype=np.int8))
            rec["inventory"].append(np.asarray(bs.agents.inventory, dtype=np.int16))
            rec["layout"].append(np.asarray(bs.layout_index, dtype=np.int8))
            rec["reward"].append(np.asarray(reward))
            rec["valid"].append(~np.asarray(done))
            done = done | dones
        chunk = {k: np.stack(v, axis=1) for k, v in rec.items()}  # [episode, step, ...]
        chunk["partner_seat"] = seat.astype(np.int8)
        chunks.append(chunk)
        print(f"  episodes {start + n}/{a.episodes} ({time.time() - t0:.0f} s)", flush=True)
    records = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".tmp.npz")
    np.savez_compressed(tmp, **records, static=np.asarray(env.phase_static_objects),
                        phase_names=np.asarray([phase.name for phase in dynamic_layouts[episode["layout"]].phases]),
                        event_names=np.asarray(OLD_EVENTS), run_id=run.id, partner_kind=a.kind,
                        stay=STAY_P[a.kind], planner_options=f"plan_{PLAN}:{layout}")
    tmp.replace(out)
    ret = (records["reward"] * records["valid"]).sum(1)
    print(f"{a.kind} x rnn seed {a.observer_seed} ({run.id}) {a.set} {a.target}: {a.episodes} episodes, mean return "
          f"{ret.mean():.1f}, {time.time() - t0:.0f} s; wrote {out}")


if __name__ == "__main__":
    main()
