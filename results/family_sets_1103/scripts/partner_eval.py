"""Trained policies against a fixed partner (11-11): every seed of a method (rnn: IPPO-RNN on A + B-E, fcp: the split-population
FCP best responses) plays the evaluation's fixed episodes (palette_pool_all, the plan's 24 episodes, sampled actions -- greedy with --greedy, the mode before 11-27 -- seed 0)
with a scripted partner in the other seat, both seat orders. Partners:
  random   a uniformly random action every step
Writes data/partner_eval/<partner>/<method>/<cond>/<plan>/<set>.json: per seed and seat the episode returns.
    JAX_PLATFORMS=cpu PYTHONPATH=. python results/family_sets_1103/scripts/partner_eval.py \\
        --partner random --method rnn --cond alert-20 --set split_2_family --plan train_test"""
import argparse, json, sys
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import wandb

sys.path.insert(0, "baselines/IPPO")
sys.path.insert(0, "baselines/Eval")  # the shared evaluation scripts (moved out of IPPO 11-18)
from eval_wandb_crossplay_overcooked_v3 import prepare_crossplay_runtime, resolve_vmap_checkpoint, select_final_artifact  # noqa: E402
from ippo_overcooked_v3 import ScannedRNN  # noqa: E402
from jaxmarl._env import load_project_env  # noqa: E402
from jaxmarl.wrappers.baselines import load_params  # noqa: E402

HERE = "results/family_sets_1103"
# method -> train project suffix, run filter, training seeds, members per run (vmap indices)
# 11-16: the FCP paper's held-out format -- every baseline and the paper FCP (fcp-train) against the random partner
_POOL = lambda c: (c.get("ENV_KWARGS") or {}).get("layout") == "palette_pool"
METHODS = {"rnn": ("train", lambda c: c.get("ALGORITHM") in (None, "IPPO") and _POOL(c), range(10), [0]),
           # 11-16 (user): split-population FCP dropped
           "fcp": ("fcp-split-train", lambda c: c.get("ALGORITHM") == "FCP", range(10), [0]),
           "fcppaper": ("fcp-train", lambda c: c.get("ALGORITHM") == "FCP", range(10), [0]),
           "cnn": ("cnn-train", lambda c: c.get("ALGORITHM") in (None, "IPPO") and _POOL(c), range(10), [0]),
           "e3t": ("e3t-train", lambda c: c.get("ALGORITHM") == "E3T", range(10), [0]),
           "pp": ("pp-train", lambda c: c.get("ALGORITHM") == "PP", (20, 21), [0, 1, 2, 3]),
           "upd": ("upd-train", lambda c: c.get("ALGORITHM") == "UPD", range(10), [0]),
           # PBT: member 0 of each run, as Carroll et al. evaluate (agent_idx 0)
           "pbt": ("pbt-train", lambda c: c.get("ALGORITHM") == "PBT", range(10), [0]),
           # MEP stage 2 (the population runs in the same project are ALGORITHM PP)
           "mep": ("mep-train", lambda c: c.get("ALGORITHM") == "MEP", range(10), [0]),
           # 11-26 (user: H0 beside SK / SP / XP in the single-kitchen figure): IPPO trained on every kitchen, A + B-G
           # (the pall runs ippo_rnn_palette_pool_all_<set>_seed<k>; named as their evaluation cache rnn-full)
           "rnn-full": ("train_full", lambda c: c.get("ALGORITHM") in (None, "IPPO")
                        and (c.get("ENV_KWARGS") or {}).get("layout") == "palette_pool_all", range(10), [0]),
           # 11-27 (user: E3T's H0 beside its SK): E3T trained on every kitchen (pe3all, e3t-train_full)
           "e3t-full": ("e3t-train_full", lambda c: c.get("ALGORITHM") == "E3T", range(10), [0]),
           # 11-27 (user): E3T WITH partner prediction, one project per partner noise eps (palette_1103_args.sh
           # pe3pall<k> on every kitchen, pe3p<k> on A + B-E): e3tp<eps x 10, two digits>[-full]
           **{f"e3tp{k}{full}": (f"e3tp-e{k}-train{'_full' if full else ''}",
                                 lambda c: c.get("ALGORITHM") == "E3T" and bool(c.get("E3T_PARTNER_PREDICTION")),
                                 range(10), [0])
              for k in ("00", "01", "03", "05") for full in ("", "-full")},
           # 11-30 (user): MEP and PBT as their papers on every kitchen (palette_1103_args.sh mboall / pboall). MEP: the
           # stage-2 best responses (FCP block; their per-seed populations, seeds 0-9 too, are ALGORITHM MEP-POP);
           # PBT: member 0 of each run
           "mep-paper-full": ("mep-paper-train_full", lambda c: c.get("ALGORITHM") == "MEP" and bool(c.get("FCP")),
                              range(10), [0]),
           "pbt-paper-full": ("pbt-paper-train_full", lambda c: c.get("ALGORITHM") == "PBT", range(10), [0])}


def plan_folder(plan, stochastic):
    """11-27: the result folder of a plan -- sampled evaluations (the default since 11-27) apart from greedy ones."""
    return f"{plan}_sampled" if stochastic else plan


def runs_of(api, cond, method, set_):
    suffix, ok, seeds, _ = METHODS[method]
    out = {}
    for r in api.runs(f"cilab-overcooked/overcooked-v3-palette-1103-{cond}-{suffix}", per_page=200):
        c = dict(r.config)
        if r.state == "finished" and (c.get("ENV_KWARGS") or {}).get("pool_maps") == set_ and ok(c) and int(c["SEED"]) in seeds:
            out[int(c["SEED"])] = r
    return dict(sorted(out.items()))


def main():
    load_project_env()
    ap = argparse.ArgumentParser()
    ap.add_argument("--partner", default="random", choices=["random"])
    ap.add_argument("--method", default="rnn", choices=METHODS)
    ap.add_argument("--cond", required=True); ap.add_argument("--set", required=True); ap.add_argument("--plan", default="train_test")
    ap.add_argument("--episodes", type=int, default=24); ap.add_argument("--max-steps", type=int, default=450)
    # 11-27 (user: every evaluation samples): the trained policy samples its actions unless --greedy (the mode before
    # 11-27); --stochastic is accepted and changes nothing. Sampled results go to <plan>_sampled/ (greedy: <plan>/).
    ap.add_argument("--greedy", action="store_true"); ap.add_argument("--stochastic", action="store_true")
    a = ap.parse_args()
    stochastic = not a.greedy
    # 11-16: methods dropped by the user (outputs/monitor_scripts/partner_eval_skip.txt, e.g. pp) are skipped
    skip = Path("outputs/monitor_scripts/partner_eval_skip.txt")
    if skip.exists() and a.method in skip.read_text().split():
        print(f"{a.method}: skipped (partner_eval_skip.txt)"); return
    out = Path(HERE, "data", "partner_eval", a.partner, a.method, a.cond, plan_folder(a.plan, stochastic), f"{a.set}.json")
    runs = runs_of(wandb.Api(timeout=120), a.cond, a.method, a.set)
    cfg = dict(next(iter(runs.values())).config)
    cfg["ENV_KWARGS"] = {**(cfg.get("ENV_KWARGS") or {}), "pool_original_first_only": True, "pool_episode_plan": a.plan}
    rt = prepare_crossplay_runtime((cfg, cfg), SimpleNamespace(layout="palette_pool_all", max_steps=a.max_steps, stochastic=stochastic))
    env = rt.env; n_act = env.action_space(env.agents[0]).n
    res = {}
    members = [(seed, r, k) for seed, r in runs.items() for k in METHODS[a.method][3]]
    for seed, r, k in members:
        art = select_final_artifact(r, "final")
        root = Path("evaluation/overcooked_v3/wandb_artifacts", r.id, art.name.replace(":", "-"))
        params = load_params(resolve_vmap_checkpoint(art.download(root=str(root)), k))
        name = seed if len(METHODS[a.method][3]) == 1 else f"{seed}m{k}"  # PP: one policy per member
        for seat in (0, 1):
            key = jax.random.PRNGKey(0); rets = []
            for e in range(a.episodes):
                key, rk = jax.random.split(key)
                obs, state = env.reset(rk, episode=e)
                hidden = rt.initial_hidden()  # 11-27: an E3T predicting seat's history too
                done = jnp.zeros((env.num_agents,), bool); ret = 0.0
                for t in range(a.max_steps):
                    key, ak, pk, sk = jax.random.split(key, 4)
                    obs_b = jnp.stack([obs[ag] for ag in env.agents])[jnp.newaxis]
                    # both seats run the trained policy (its hidden state needs the steps); the partner's seat is overwritten
                    hidden, act = rt.policy((params, params), hidden, obs_b, done[jnp.newaxis], ak)
                    act = act.squeeze(0)
                    act = act.at[1 - seat].set(jax.random.randint(pk, (), 0, n_act))
                    hidden = rt.observe(hidden, act)  # the E3T predictor sees the partner's real action
                    obs, state, rew, d, _ = rt.env_step(sk, state, {ag: act[i] for i, ag in enumerate(env.agents)})
                    ret += float(rew[env.agents[0]]); done = jnp.asarray([d[ag] for ag in env.agents])
                    if bool(d["__all__"]):
                        break
                rets.append(ret)
            res[f"{name}/{seat}"] = rets
            print(f"policy {name} seat {seat}: mean {np.mean(rets):.1f}", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"partner": a.partner, "method": a.method, "cond": a.cond, "plan": a.plan, "set": a.set,
               "stochastic": stochastic, "returns": res}, open(out, "w"), indent=1)
    print("wrote", out)
    try:  # 11-16 (user): every partner evaluation is also recorded in W&B
        from partner_wandb import upload
        print("W&B run", upload(out, {"max_steps": a.max_steps}), flush=True)
    except Exception as exc:  # the JSON is kept; upload it later with partner_wandb.py
        print("W&B upload failed:", exc, flush=True)


if __name__ == "__main__":
    main()
