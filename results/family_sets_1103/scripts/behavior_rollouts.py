"""Record what the agents do, step by step, for the behaviour metrics (11-10): replays pairs of trained palette 1103
policies the way the cross-play evaluation does (palette_pool_all, the fixed episode plan, sampled actions -- greedy with --greedy, the mode before 11-27 -- seed 0) and keeps
per step the two agents' cells, facing and inventory, the phase, the static grid and the items lying on it.
One file per (condition, method, plan, set): data/behavior/<cond>/<method>/<plan>/<set>.npz with arrays
  pos (P, E, T+1, 2, 2)  agent x, y     dir (P, E, T+1, 2)   inv (P, E, T+1, 2)   phase (P, E, T+1)
  static (P, E, T+1, H, W) grid channel 0   items (P, E, T+1, H, W) grid channel 1   reward (P, E, T)
  action (P, E, T, 2) 0-3 move/turn right down left up, 4 stay, 5 interact
  warn (P, E, K) the alert length of each of the K changes (drawn per change under the random alert)
and pairs (P, 2) seeds, pair_type (P,) "SP"/"XP", phase_names.
    JAX_PLATFORMS=cpu PYTHONPATH=. python results/family_sets_1103/scripts/behavior_rollouts.py \\
        --cond alert-20 --set split_2_family --plan train_test [--method rnn] [--xp-pairs 20] [--episodes 24]"""
import argparse, sys
from pathlib import Path
from types import SimpleNamespace

import jax
import numpy as np
import wandb

sys.path.insert(0, "baselines/IPPO")
sys.path.insert(0, "baselines/Eval")  # the shared evaluation scripts (moved out of IPPO 11-18)
from eval_wandb_crossplay_overcooked_v3 import (prepare_crossplay_runtime, resolve_vmap_checkpoint,  # noqa: E402
                                                 select_final_artifact)
from eval_ippo_overcooked_v3 import evaluate_episode  # noqa: E402
from jaxmarl._env import load_project_env  # noqa: E402
from jaxmarl.wrappers.baselines import load_params  # noqa: E402

HERE = "results/family_sets_1103"
ACTIONS = {"right": 0, "down": 1, "left": 2, "up": 3, "stay": 4, "interact": 5}
# method -> (train project suffix, layout the runs were trained on)
METHODS = {"rnn": ("train", "palette_pool"), "fcp": ("fcp-train", None), "full": ("train_full", "palette_pool_all"),
           # 11-26 (user: SK against the same method on all kitchens): the all-kitchen FCP / E3T (fbrall / pe3all, not
           # trained yet; E3T not run through this script before)
           "fcp_full": ("fcp-train_full", "palette_pool_all"), "e3t_full": ("e3t-train_full", "palette_pool_all"),
           # 11-27 (user: the behaviour metrics by method instead of by alert, the B-E evaluation first): the baselines
           # trained on A + B-E (the runs of the 11-17 evaluation; PBT member 0, MEP its stage 2), recorded on the plan train
           "e3t": ("e3t-train", "palette_pool"), "upd": ("upd-train", None), "pbt": ("pbt-train", None),
           "mep": ("mep-train", None),
           # and the same on every kitchen (A + B-G; pudall / pbtall / mbrall), for PLAN all once trained
           "upd_full": ("upd-train_full", "palette_pool_all"), "pbt_full": ("pbt-train_full", "palette_pool_all"),
           "mep_full": ("mep-train_full", "palette_pool_all"),
           # 11-27 (user): E3T WITH partner prediction, one project per partner noise eps (pe3pall<k> / pe3p<k>)
           **{f"e3tp{k}{full}": (f"e3tp-e{k}-train{'_full' if full else ''}", "palette_pool_all" if full else "palette_pool")
              for k in ("00", "01", "03", "05") for full in ("", "_full")}}
# the algorithm a method's runs must have (projects that also hold other runs: FCP / MEP populations)
ALGORITHM = {"fcp": "FCP", "fcp_full": "FCP", "e3t": "E3T", "e3t_full": "E3T", "upd": "UPD", "pbt": "PBT", "mep": "MEP",
             "upd_full": "UPD", "pbt_full": "PBT", "mep_full": "MEP",
             **{f"e3tp{k}{full}": "E3T" for k in ("00", "01", "03", "05") for full in ("", "_full")}}


def runs_of(api, cond, method, set_):
    suffix, layout = METHODS[method]
    runs = {}
    for r in api.runs(f"cilab-overcooked/overcooked-v3-palette-1103-{cond}-{suffix}", per_page=200):
        env = r.config.get("ENV_KWARGS") or {}
        if r.state != "finished" or env.get("pool_maps") != set_:
            continue
        if layout and env.get("layout") != layout:
            continue
        if method in ALGORITHM and r.config.get("ALGORITHM") != ALGORITHM[method]:
            continue
        runs[int(r.config["SEED"])] = r
    return dict(sorted(runs.items()))


def main():
    load_project_env()
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", required=True); ap.add_argument("--set", required=True)
    ap.add_argument("--plan", default="train_test"); ap.add_argument("--method", default="rnn", choices=METHODS)
    ap.add_argument("--episodes", type=int, default=24); ap.add_argument("--xp-pairs", type=int, default=20)
    ap.add_argument("--max-steps", type=int, default=450)
    # 11-27 (user: every evaluation samples): actions sampled unless --greedy (the mode before 11-27); --stochastic is
    # accepted and changes nothing. Sampled records go to <plan>_sampled/ (greedy: <plan>/), with a stochastic flag.
    ap.add_argument("--greedy", action="store_true"); ap.add_argument("--stochastic", action="store_true")
    a = ap.parse_args()
    stochastic = not a.greedy
    out = Path(HERE, "data", "behavior", a.cond, a.method, f"{a.plan}_sampled" if stochastic else a.plan, f"{a.set}.npz")
    api = wandb.Api(timeout=120)
    runs = runs_of(api, a.cond, a.method, a.set)
    seeds = list(runs)
    if not seeds:
        raise SystemExit(f"no finished runs for {a.cond} {a.method} {a.set}")
    # SP: every seed with itself; XP: the first --xp-pairs ordered pairs of distinct seeds in a fixed shuffle
    rng = np.random.default_rng(0)
    xp = [(i, j) for i in seeds for j in seeds if i != j]
    xp = [xp[k] for k in rng.permutation(len(xp))[: a.xp_pairs]]
    pairs = [(s, s) for s in seeds] + xp
    ckpt = {}
    for s, r in runs.items():
        art = select_final_artifact(r, "final")
        root = Path("evaluation/overcooked_v3/wandb_artifacts", r.id, art.name.replace(":", "-"))
        ckpt[s] = load_params(resolve_vmap_checkpoint(art.download(root=str(root)), 0))
    cfg = {**dict(runs[seeds[0]].config)}
    cfg["ENV_KWARGS"] = {**(cfg.get("ENV_KWARGS") or {}), "pool_original_first_only": True, "pool_episode_plan": a.plan}
    args = SimpleNamespace(layout="palette_pool_all", max_steps=a.max_steps, stochastic=stochastic)
    rt = prepare_crossplay_runtime((cfg, cfg), args)
    env = rt.env
    names = [p.name for p in env.dynamic_layout.phases]
    rec = {k: [] for k in ("pos", "dir", "inv", "phase", "static", "items", "reward", "action", "warn")}
    for n, (i, j) in enumerate(pairs):
        key = jax.random.PRNGKey(0)
        per = {k: [] for k in rec}
        for e in range(a.episodes):
            ep = {}
            _, _, states, captions, key = evaluate_episode(rt.policy, (ckpt[i], ckpt[j]), rt.env_step, env, key, rt.hidden_sizes,
                                                    record_trajectory=True, agent_reward_episode=ep, episode_index=e)
            per["pos"].append([np.stack([np.asarray(s.agents.pos.x), np.asarray(s.agents.pos.y)], -1) for s in states])
            per["dir"].append([np.asarray(s.agents.dir).reshape(-1) for s in states])
            per["inv"].append([np.asarray(s.agents.inventory).reshape(-1) for s in states])
            per["phase"].append([int(s.layout_index) for s in states])
            per["static"].append([np.asarray(s.grid[:, :, 0], np.uint8) for s in states])
            per["items"].append([np.asarray(s.grid[:, :, 1], np.int16) for s in states])
            per["reward"].append(ep["team_rewards"])
            per["warn"].append(np.asarray(states[0].warning_steps).reshape(-1))
            per["action"].append([[ACTIONS[n] for n in c.split("actions=")[1].split("/")] for c in captions[1:]])
        for k in rec:
            rec[k].append(np.asarray(per[k]))
        print(f"{n + 1}/{len(pairs)} pair {i}x{j}: mean return {np.mean(np.sum(per['reward'], 1)):.1f}", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **{k: np.asarray(v) for k, v in rec.items()}, pairs=np.asarray(pairs),
                        pair_type=np.asarray(["SP" if i == j else "XP" for i, j in pairs]), phase_names=np.asarray(names),
                        stochastic=np.asarray(stochastic))
    print("wrote", out)


if __name__ == "__main__":
    main()
