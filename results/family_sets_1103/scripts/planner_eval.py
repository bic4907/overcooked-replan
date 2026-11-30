"""Scripted partners (11-16): the GREEDY planner (BR) and H0 -- the same planner taking the stay action with
probability 0.5 each step (OBP, arXiv 2211.01602) -- in one seat of the evaluation's fixed episodes (palette_pool_all,
the plan's 24 episodes, alert 20), both seat orders, with
  a trained method in the other seat (every seed; sampled actions, greedy with --greedy as before 11-27), or
  another planner (--method h0 / br: H0 x H0, H0 x BR).
The planner plays with its per-set options of greedy_plans.json (outputs/oracle/palette_logs/fp_base_greedy.json) and
sees the real env each step (PoolSim.from_jax). Writes data/partner_eval/<partner>/<method>/<cond>/<plan>/<set>.json in
partner_eval.py's layout: per policy and seat (the scripted partner's seat is the other one) the episode returns.
    JAX_PLATFORMS=cpu PYTHONPATH=. python results/family_sets_1103/scripts/planner_eval.py \\
        --partner h0 --method rnn --cond alert-20 --set split_2_family --plan train_test
11-26 (user: H0 beside SK / SP / XP of the single-kitchen figure, plan "all"): --method rnn-full is the IPPO trained on
every kitchen (partner_eval.METHODS); the plan "all" plays with the planner options of train_test (make_controller).
For a parallel run, --seeds / --seats pick one part, written with --part <name> to <plan>/parts/<set>.<name>.json; a
part's H0 draws start from default_rng(0) for each policy and seat (every policy meets the same draws; the whole-set run
keeps one stream); --merge joins the parts into <set>.json. --no-wandb: the JSON only (upload later with
partner_wandb.py). The single-kitchen specialists with H0: single_kitchen_h0.py (this loop, the ego seat switching).
    JAX_PLATFORMS=cpu PYTHONPATH=. python results/family_sets_1103/scripts/planner_eval.py --partner h0 --method rnn-full \\
        --set split_2_family --plan all --seeds 0 --seats 0 --part s0-0 --no-wandb   (then --merge)"""
import argparse, json, sys
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import wandb

sys.path.insert(0, "baselines/IPPO")
sys.path.insert(0, "baselines/Eval")  # the shared evaluation scripts (moved out of IPPO 11-18)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_wandb_crossplay_overcooked_v3 import prepare_crossplay_runtime, resolve_vmap_checkpoint, select_final_artifact  # noqa: E402
from ippo_overcooked_v3 import ScannedRNN  # noqa: E402
from jaxmarl._env import load_project_env  # noqa: E402
from jaxmarl.wrappers.baselines import load_params  # noqa: E402
from partner_eval import HERE, METHODS, plan_folder, runs_of  # noqa: E402
from baselines.Planner.v2.pool import PoolController, PoolSim, opts_factory  # noqa: E402
from baselines.Planner.v2.settings import PALETTE_MAPS  # noqa: E402

STAY = 4
OPTIONS = "outputs/oracle/improve_1116/cells_greedy_r2.json"  # 11-16 round 2 (mean 175.4; round 1 cells_greedy_final.json)
SET_OF = {"split_2_family": "palette_partition_1", "split_3_family": "palette_partition_2",
          "outage_2_family": "palette_blackout_1", "outage_3_family": "palette_blackout_2",
          "distance_2_family": "palette_inversion_1", "distance_3_family": "palette_inversion_2"}
SPECIAL = ("pre", "a_opts", "a_where", "pre_pair", "split_assign", "pre_opts", "pre_steps", "know_ahead")
# 11-26: OPTIONS has no cells for the plan "all" (A, then five of B-G visited evenly); its kitchens are those of
# train_test (A + B-G of the same set), so it plays with the options of plan_train_test of the same set
OPTION_PLAN = {"all": "train_test"}


def make_controller(sim, layout, plan):
    """The GREEDY controller as pool.play_episode builds it for --mode greedy --cell-options."""
    setting = f"plan_{OPTION_PLAN.get(plan, plan)}"
    params = dict(json.load(open(OPTIONS))[f"{setting}:{layout}"])
    of = opts_factory(None, layout, setting)
    pre = params.pop("pre", of("A").get("pre", "none"))
    a_opts = params.pop("a_opts", of("A").get("a_opts"))
    a_where = params.pop("a_where", of("A").get("a_where", "A"))
    pre_pair = params.pop("pre_pair", of("A").get("pre_pair", "none"))
    split_assign = params.pop("split_assign", of("A").get("split_assign", 0))
    pre_opts = params.pop("pre_opts", of("A").get("pre_opts"))
    pre_steps = params.pop("pre_steps", of("A").get("pre_steps", 20))
    sim.ahead = int(params.pop("know_ahead", of("A").get("know_ahead", 0)))

    def opts_for(letter):
        return {k: v for k, v in {**of(letter), **params}.items() if k not in SPECIAL}

    return PoolController(sim, "greedy", opts_for, pre, a_opts, a_where, pre_pair, split_assign, pre_opts, pre_steps)


def main():
    load_project_env()
    ap = argparse.ArgumentParser()
    ap.add_argument("--partner", choices=["h0", "br"], default="h0")
    ap.add_argument("--method", required=True, help="a partner_eval method, or h0 / br")
    ap.add_argument("--cond", default="alert-20"); ap.add_argument("--set", required=True); ap.add_argument("--plan", default="train_test")
    ap.add_argument("--stay", type=float, default=0.5); ap.add_argument("--episodes", type=int, default=24)
    ap.add_argument("--max-steps", type=int, default=450)
    # 11-26: one part of a parallel run, the merge of the parts, and no W&B record (see the top)
    ap.add_argument("--seeds", type=int, nargs="+", default=None); ap.add_argument("--seats", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--part", default=None); ap.add_argument("--merge", action="store_true")
    ap.add_argument("--no-wandb", action="store_true")
    # 11-27 (user: every evaluation samples): the trained policy samples its actions unless --greedy (the mode before
    # 11-27); --stochastic is accepted and changes nothing. Sampled results go to <plan>_sampled/ (greedy: <plan>/).
    # (The planner pairs, --method h0 / br, have no trained policy: their results stay under <plan>/.)
    ap.add_argument("--greedy", action="store_true"); ap.add_argument("--stochastic", action="store_true")
    a = ap.parse_args()
    stochastic = not a.greedy and a.method not in ("h0", "br")
    # 11-16: methods dropped by the user (outputs/monitor_scripts/partner_eval_skip.txt, e.g. pp) are skipped
    skip = Path("outputs/monitor_scripts/partner_eval_skip.txt")
    # (also a partner: "h0" there holds every H0 evaluation until the planner is improved, user 11-16)
    if skip.exists() and (a.method in skip.read_text().split() or a.partner in skip.read_text().split()):
        print(f"{a.method}: skipped (partner_eval_skip.txt)"); return
    out = Path(HERE, "data", "partner_eval", a.partner, a.method, a.cond, plan_folder(a.plan, stochastic), f"{a.set}.json")
    if a.merge:
        return merge_parts(out)
    # 11-19 (user: use the workers' CPUs too): a job handed to another machine leaves <set>.claimed here, so the local
    # queue passes it by; its JSON is copied back when done.
    if out.with_suffix(".claimed").exists():
        print(f"{out}: claimed by {out.with_suffix('.claimed').read_text().strip()}, skipped"); return
    scripted = a.method in ("h0", "br")
    # any finished RNN run of the set gives the env config (the planner pair needs no policy)
    runs = runs_of(wandb.Api(timeout=120), a.cond, "rnn" if scripted else a.method, a.set)
    if a.seeds is not None and not scripted:
        runs = {k: r for k, r in runs.items() if k in a.seeds}
    cfg = dict(next(iter(runs.values())).config)
    cfg["ENV_KWARGS"] = {**(cfg.get("ENV_KWARGS") or {}), "pool_original_first_only": True, "pool_episode_plan": a.plan}
    rt = prepare_crossplay_runtime((cfg, cfg), SimpleNamespace(layout="palette_pool_all", max_steps=a.max_steps, stochastic=stochastic))
    env = rt.env
    sim = PoolSim(env)
    layout = SET_OF[a.set]
    stay_p = {"h0": a.stay, "br": 0.0}
    policies = [("planner", None)] if scripted else [
        (seed if len(METHODS[a.method][3]) == 1 else f"{seed}m{k}", (r, k))
        for seed, r in runs.items() for k in METHODS[a.method][3]]
    res = {}
    rng = np.random.default_rng(0)
    for name, src in policies:
        params = None
        if src is not None:
            r, k = src
            art = select_final_artifact(r, "final")
            root = Path("evaluation/overcooked_v3/wandb_artifacts", r.id, art.name.replace(":", "-"))
            params = load_params(resolve_vmap_checkpoint(art.download(root=str(root)), k))
        for seat in a.seats:  # the scripted partner sits in seat 1 - seat
            key = jax.random.PRNGKey(0); rets = []
            if a.part:
                rng = np.random.default_rng(0)
            for e in range(a.episodes):
                key, rk = jax.random.split(key)
                obs, state = env.reset(rk, episode=e)
                ctrl = make_controller(sim, layout, a.plan)
                ctrl.reset(sim.observe(sim.from_jax(state)))
                hidden = rt.initial_hidden()  # 11-27: an E3T predicting seat's history too
                done = jnp.zeros((env.num_agents,), bool); ret = 0.0
                for t in range(a.max_steps):
                    key, ak, sk = jax.random.split(key, 3)
                    plan_acts = [int(x) for x in ctrl.act(sim.observe(sim.from_jax(state)))]
                    if scripted:
                        # seat 1 - seat is the partner kind, seat `seat` the method (h0 / br)
                        kinds = {1 - seat: a.partner, seat: a.method}
                        act = [STAY if rng.random() < stay_p[kinds[i]] else plan_acts[i] for i in range(2)]
                        act = jnp.asarray(act)
                    else:
                        obs_b = jnp.stack([obs[ag] for ag in env.agents])[jnp.newaxis]
                        hidden, act = rt.policy((params, params), hidden, obs_b, done[jnp.newaxis], ak)
                        act = act.squeeze(0)
                        p = 1 - seat
                        act = act.at[p].set(STAY if rng.random() < stay_p[a.partner] else plan_acts[p])
                        hidden = rt.observe(hidden, act)  # the E3T predictor sees the planner's real action
                    obs, state, rew, d, _ = rt.env_step(sk, state, {ag: act[i] for i, ag in enumerate(env.agents)})
                    ret += float(rew[env.agents[0]]); done = jnp.asarray([d[ag] for ag in env.agents])
                    if bool(d["__all__"]):
                        break
                rets.append(ret)
            res[f"{name}/{seat}"] = rets
            print(f"policy {name} seat {seat}: mean {np.mean(rets):.1f}", flush=True)
    if a.part:
        out = out.parent / "parts" / f"{a.set}.{a.part}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"partner": a.partner, "method": a.method, "cond": a.cond, "plan": a.plan, "set": a.set,
               "stay": a.stay, "stochastic": stochastic, "returns": res}, open(out, "w"), indent=1)
    print("wrote", out)
    if a.part or a.no_wandb:
        return
    try:  # 11-16 (user): every partner evaluation is also recorded in W&B
        from partner_wandb import upload
        print("W&B run", upload(out, {"max_steps": a.max_steps, "planner_options": OPTIONS}), flush=True)
    except Exception as exc:  # the JSON is kept; upload it later with partner_wandb.py
        print("W&B upload failed:", exc, flush=True)


def merge_parts(out):
    """11-26: the parts <plan>/parts/<set>.*.json of a parallel run into <set>.json (policies by seed, then seat)."""
    parts = sorted(out.parent.joinpath("parts").glob(f"{out.stem}.*.json"))
    if not parts:
        raise FileNotFoundError(f"no parts of {out}")
    ds = [json.load(open(f)) for f in parts]
    res = {k: v for d in ds for k, v in d["returns"].items()}
    order = lambda k: tuple(int(x) if x.isdigit() else x for x in k.replace("m", "/").split("/"))
    head = {k: v for k, v in ds[0].items() if k != "returns"}
    json.dump({**head, "parts": [f.name for f in parts], "returns": dict(sorted(res.items(), key=lambda kv: order(kv[0])))},
              open(out, "w"), indent=1)
    print("wrote", out, f"({len(parts)} parts, {len(res)} policy seats)")


if __name__ == "__main__":
    main()
