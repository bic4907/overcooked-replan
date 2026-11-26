"""ZSC-Eval's BR-Prox games for the scripted players (11-20, user: "heuristic, h0도 진행해야 한다"): the GREEDY planner
(BR (heuristic), --ego br) or H0 (it taking the stay action with probability 0.5, --ego h0) as the ego against the set's
20 selected partners (br_prox.py), both seats, the plan's 24 fixed episodes, the partners' actions sampled as in
br_prox.py. The planner plays as planner_eval.py runs it (its per-set options, the real env each step).
    JAX_PLATFORMS=cpu PYTHONPATH=. python baselines/ZSCEval/br_prox_planner.py --ego br --set split_2_family
Writes results/family_sets_1103/zsceval/br_prox/<plan>/<ego>/<set>.json in br_prox.py's layout (seed "planner"), so
br_prox_score.py scores it with the same denominators.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import wandb
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "results" / "family_sets_1103" / "scripts"))
from planner_eval import SET_OF, STAY, make_controller  # noqa: E402

from baselines.Eval.eval_wandb_crossplay_overcooked_v3 import prepare_crossplay_runtime  # noqa: E402
from baselines.IPPO.ippo_overcooked_v3 import ScannedRNN  # noqa: E402
from baselines.Planner.v2.pool import PoolSim  # noqa: E402
from baselines.ZSCEval.pair_eval import EPISODES, candidate_dir, selected_partners  # noqa: E402
from jaxmarl._env import load_project_env  # noqa: E402
from jaxmarl.wrappers.baselines import load_params  # noqa: E402

ROOT = Path("results/family_sets_1103/zsceval")
STAY_P = {"br": 0.0, "h0": 0.5}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ego", required=True, choices=list(STAY_P))
    ap.add_argument("--set", required=True)
    ap.add_argument("--plan", default="train_test")
    ap.add_argument("--selection", default="selection", help="the selection folder (the extension's own later)")
    ap.add_argument("--out-name", default=None, help="the result folder (default: br_planner / h0)")
    ap.add_argument("--population", default="orig", choices=["orig", "prep"], help="11-24: prep = selection_prep/")
    ap.add_argument("--partner-index", type=int, default=None,
                    help="11-25 (CPU jobs on w06, in parallel): only the partner at this place of the selection, into "
                         "<set>.parts/<index>.json beside the result; the last part to finish writes the result")
    a = ap.parse_args()
    load_project_env()
    name = a.out_name or {"br": "br_planner", "h0": "h0"}[a.ego]
    out = ROOT / ("br_prox_prep" if a.population == "prep" else "br_prox") / a.plan / name / f"{a.set}.json"
    if out.exists():
        print(f"{out}: done"); return
    api = wandb.Api(timeout=180)
    partners, config, _ = selected_partners(api, a.set, a.plan, a.population)
    run_config = dict(config)
    run_config["ENV_KWARGS"] = {**config["ENV_KWARGS"], "pool_episode_plan": a.plan}
    max_steps = config["ENV_KWARGS"]["max_steps"]
    rt = prepare_crossplay_runtime((run_config, run_config), SimpleNamespace(
        layout="palette_pool_all", max_steps=max_steps, stochastic=True))
    env = rt.env
    sim = PoolSim(env)
    layout = SET_OF[a.set]
    rng = np.random.default_rng(0)
    items = list(partners.items())
    if a.partner_index is not None:
        # every episode runs max_steps steps and each step draws once, so skipping the earlier partners' draws
        # (2 seats x EPISODES x max_steps each) gives this partner the draws of the one-process run
        rng.random(a.partner_index * 2 * EPISODES * max_steps)
        items = items[a.partner_index:a.partner_index + 1]
    returns = {}
    for partner, params in items:
        for seat in (0, 1):  # the ego's seat; the partner sits in 1 - seat
            key = jax.random.PRNGKey(0)
            rets = []
            for e in range(EPISODES):
                key, rk = jax.random.split(key)
                obs, state = env.reset(rk, episode=e)
                ctrl = make_controller(sim, layout, a.plan)
                ctrl.reset(sim.observe(sim.from_jax(state)))
                hidden = tuple(ScannedRNN.initialize_carry(1, h) for h in rt.hidden_sizes)
                done = jnp.zeros((env.num_agents,), bool)
                ret = 0.0
                for _ in range(max_steps):
                    key, ak, sk = jax.random.split(key, 3)
                    plan_acts = [int(x) for x in ctrl.act(sim.observe(sim.from_jax(state)))]
                    obs_b = jnp.stack([obs[ag] for ag in env.agents])[jnp.newaxis]
                    hidden, act = rt.policy((params, params), hidden, obs_b, done[jnp.newaxis], ak)
                    act = act.squeeze(0)
                    act = act.at[seat].set(STAY if rng.random() < STAY_P[a.ego] else plan_acts[seat])
                    obs, state, rew, d, _ = rt.env_step(sk, state, {ag: act[i] for i, ag in enumerate(env.agents)})
                    ret += float(rew[env.agents[0]])
                    done = jnp.asarray([d[ag] for ag in env.agents])
                    if bool(d["__all__"]):
                        break
                rets.append(ret)
            returns[f"planner/{partner}/{seat}"] = rets
            print(f"{a.ego} {a.set} x {partner} seat {seat}: {np.mean(rets):.1f}", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    if a.partner_index is not None:
        parts = out.parent / f"{a.set}.parts"
        parts.mkdir(exist_ok=True)
        part = parts / f"{a.partner_index}.json"
        part.with_suffix(".tmp").write_text(json.dumps(returns))
        part.with_suffix(".tmp").replace(part)
        print("wrote", part)
        files = [parts / f"{i}.json" for i in range(len(partners))]
        if not all(f.exists() for f in files):
            return
        returns = {k: v for f in files for k, v in json.loads(f.read_text()).items()}
    tmp = out.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps({"method": name, "set": a.set, "plan": a.plan, "partners": list(partners),
                               "episodes": EPISODES, "stochastic": True, "stay": STAY_P[a.ego],
                               "returns": returns}, indent=1))
    tmp.replace(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
