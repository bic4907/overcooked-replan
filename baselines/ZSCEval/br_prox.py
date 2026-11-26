"""ZSC-Eval's BR-Prox games (11-20; memory zsc-eval-original-rules): each method's 10 seeds (ego) against the set's
selected partners (baselines/ZSCEval/select_partners.py: 10 candidates, each its final and mid biased checkpoint =
20 partners), both seats, the plan's 24 fixed episodes, actions sampled; and, as --method br, each mid partner's own
best response (zbr runs) against it, the mid partners' denominator (a final partner's is its w1 partner, already in
pair_eval). Writes results/family_sets_1103/zsceval/br_prox/<plan>/<method>/<set>.json:
  returns["<seed>/<k>_<final|mid>/<ego seat>"] = the 24 episode returns (br: seed "br").
    PYTHONPATH=. python baselines/ZSCEval/br_prox.py --method rnn --set split_2_family
Methods as results/family_sets_1103/scripts/partner_eval.py METHODS (rnn, fcppaper, e3t, upd, pbt, mep) or br.
"""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import jax
import numpy as np
import wandb
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "results" / "family_sets_1103" / "scripts"))
from partner_eval import METHODS, runs_of  # noqa: E402

from baselines.Eval.eval_wandb_crossplay_overcooked_v3 import (  # noqa: E402
    _policy_config,
    prepare_crossplay_runtime,
    resolve_vmap_checkpoint,
    select_final_artifact,
)
from baselines.ZSCEval.pair_eval import ENTITY, PROJECT, candidate_dir, make_rollout, selected_partners  # noqa: E402
from jaxmarl._env import load_project_env  # noqa: E402
from jaxmarl.wrappers.baselines import load_params  # noqa: E402

ROOT = Path("results/family_sets_1103/zsceval")
ARTIFACTS = Path("evaluation/overcooked_v3/wandb_artifacts")


def run_params(run, vmap_index):
    art = select_final_artifact(run, "final")
    root = ARTIFACTS / run.id / art.name.replace(":", "-")
    return load_params(resolve_vmap_checkpoint(art.download(root=str(root)), vmap_index))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=[*METHODS, "br"])
    ap.add_argument("--set", required=True)
    ap.add_argument("--plan", default="train_test")
    ap.add_argument("--cond", default="alert-20")
    # 11-24: "prep" = the extended population (selection_prep/), results in br_prox_prep/
    ap.add_argument("--population", default="orig", choices=["orig", "prep"])
    a = ap.parse_args()
    load_project_env()
    out = ROOT / ("br_prox_prep" if a.population == "prep" else "br_prox") / a.plan / a.method / f"{a.set}.json"
    if out.exists():
        print(f"{out}: done"); return
    api = wandb.Api(timeout=180)
    partners, config, selected = selected_partners(api, a.set, a.plan, a.population)
    run_config = dict(config)
    run_config["ENV_KWARGS"] = {**config["ENV_KWARGS"], "pool_episode_plan": a.plan}
    rt = prepare_crossplay_runtime((run_config, run_config), SimpleNamespace(
        layout="palette_pool_all", max_steps=config["ENV_KWARGS"]["max_steps"], stochastic=True))
    policy_config = _policy_config(config)
    rollout = make_rollout(rt.env, policy_config)

    if a.method == "br":  # each mid partner with its own best response
        # the FCP trainer names them fcp-<RUN_NAME>
        runs = {r.name.removeprefix("fcp-"): r for r in api.runs(
            f"{ENTITY}/{PROJECT}", filters={"display_name": {"$regex": f"zsc_br_(prep_)?rnn_{a.set}_cand"}})
            if r.state == "finished"}
        egos = {}
        for k in selected:
            stem = str(k)  # orig: the candidate number; prep: cand<k> (zbr runs) / prep<k> (zbq runs)
            name = (f"zsc_br_prep_rnn_{a.set}_cand{stem[4:]}" if stem.startswith("prep")
                    else f"zsc_br_rnn_{a.set}_cand{stem[4:] if stem.startswith('cand') else stem}")
            r = runs.get(name)
            if r is None:
                raise SystemExit(f"no finished best response {name} yet")
            egos[("br", f"{stem}_mid")] = run_params(r, 0)
        games = [(seed, partner, params) for (seed, partner), params in egos.items()]
    else:
        runs = runs_of(api, a.cond, a.method, a.set)
        vmap = METHODS[a.method][3][0]
        games = []
        for seed, r in runs.items():
            if _policy_config(dict(r.config)) != policy_config:
                raise SystemExit(f"{a.method} seed {seed}: network {_policy_config(dict(r.config))} != partners' {policy_config}")
            params = run_params(r, vmap)
            games += [(seed, partner, params) for partner in partners]
    returns = {}
    key = jax.random.PRNGKey(0)
    for seed, partner, ego in games:
        for seat in (0, 1):
            key, sub = jax.random.split(key)
            pair = (ego, partners[partner]) if seat == 0 else (partners[partner], ego)
            team, _ = jax.device_get(rollout(*pair, sub))
            returns[f"{seed}/{partner}/{seat}"] = [float(x) for x in team]
        print(f"{a.method} {a.set} {seed} x {partner}: "
              f"{np.mean(returns[f'{seed}/{partner}/0']):.1f} / {np.mean(returns[f'{seed}/{partner}/1']):.1f}", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps({"method": a.method, "set": a.set, "plan": a.plan, "cond": a.cond,
                               "partners": list(partners), "episodes": 24, "stochastic": True,
                               "returns": returns}, indent=1))
    tmp.replace(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
