"""Single-kitchen specialists with H0 (11-26, user: H0 beside SK / SP / XP in the single-kitchen figure, plan "all").

The IPPO specialists of single_kitchen_eval.py (--budget 30m-rooms by default: ...-single30m-train, a missing run from
...-single-train unless its kitchen's spawn changed; seeds 0-4) in one seat of the plan's 24 fixed episodes and H0 in
the other, both seat orders. As single_kitchen_eval.py plays SK / XP: in every 75-step stretch the ego seat is the
specialist of THAT stretch's kitchen (one seed's specialists; the network switches at each change and its recurrent
state is reset -- done=True on the first step in the new kitchen), alert channels at 0 (transition_observer none, what
the specialists saw in training). H0 is planner_eval.py's: the GREEDY planner taking the stay action with probability
0.5, with its options of make_controller (the plan "all" plays with those of train_test, same kitchens); it sees the
real env each step (PoolSim.from_jax reads only the period and the warning length of the env, so it plays as with the
all-kitchen runs). The loop is planner_eval.py's (keys, greedy actions; the H0 draws start from default_rng(0) for each
seed and seat, as a part there).
Writes data/partner_eval/h0/single_<method>/<cond>/<plan>/<set>.json in partner_eval.py's layout ("<seed>/<seat>": the
episode returns, the H0 seat being the other one); --part <name> writes one part to <plan>/parts/<set>.<name>.json and
--merge joins the parts (planner_eval.merge_parts). --fetch only downloads the specialists of the given seeds (before
parallel parts start, so they do not download the same artifact together).
    JAX_PLATFORMS=cpu PYTHONPATH=. python results/family_sets_1103/scripts/single_kitchen_h0.py --method ippo \\
        --set split_2_family --plan all [--seeds 0 --seats 0 --part s0-0 | --merge | --fetch]"""
import argparse
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import single_kitchen_eval as sk  # noqa: E402
from planner_eval import HERE, SET_OF, STAY, make_controller, merge_parts  # noqa: E402
import jaxmarl  # noqa: E402
from baselines.IPPO.ippo_overcooked_v3 import ActorCriticRNN  # noqa: E402
from baselines.Planner.v2.pool import PoolSim  # noqa: E402
from eval_wandb_crossplay_overcooked_v3 import _policy_config  # noqa: E402  (baselines/Eval, put on the path by sk)
from jaxmarl._env import load_project_env  # noqa: E402


def specialist_runs(budget):
    """The finished runs single_kitchen_eval.evaluate takes the checkpoints from, by name."""
    import wandb

    api = wandb.Api(timeout=120)
    runs = {r.name: r for r in api.runs(sk.PROJECT, per_page=500) if r.state == "finished"}
    if sk.FALLBACK_PROJECT:
        for r in api.runs(sk.FALLBACK_PROJECT, per_page=500):
            if (r.state == "finished" and r.name not in runs
                    and not any(f"_{s}_{k}_seed" in r.name for s, k in sk.ROOM_CHANGED)):
                runs[r.name] = r
    return runs


def main():
    load_project_env()
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=sk.METHODS, default="ippo"); ap.add_argument("--set", choices=sk.SETS, required=True)
    ap.add_argument("--plan", choices=sk.PLANS, default="all"); ap.add_argument("--cond", default="alert-20")
    ap.add_argument("--budget", choices=sk.BUDGETS, default="30m-rooms")
    ap.add_argument("--source", choices=("wandb", "local"), default="wandb"); ap.add_argument("--saves", default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4]); ap.add_argument("--seats", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--stay", type=float, default=0.5); ap.add_argument("--episodes", type=int, default=24)
    ap.add_argument("--part", default=None); ap.add_argument("--merge", action="store_true"); ap.add_argument("--fetch", action="store_true")
    a = ap.parse_args()
    out = Path(HERE, "data", "partner_eval", "h0", f"single_{a.method}", a.cond, a.plan, f"{a.set}.json")
    if a.merge:
        return merge_parts(out)
    sk.OUT, sk.PROJECT, saves = sk.BUDGETS[a.budget]
    sk.FALLBACK_PROJECT = sk.FALLBACK.get(a.budget)
    runs = specialist_runs(a.budget) if a.source == "wandb" else {}
    table, config = {}, None
    for seed in a.seeds:
        for kitchen in sk.KITCHENS:
            table[kitchen, seed], config = sk.checkpoint(a.method, a.set, kitchen, seed, a.source, a.saves or saves, runs)
    if a.fetch:
        print(f"fetched {len(table)} specialists of {a.method} {a.set} (seeds {a.seeds})"); return
    env_kwargs = dict(config.get("ENV_KWARGS") or {})
    # the env of single_kitchen_eval.evaluate
    env = jaxmarl.make(
        "overcooked_v3", layout="palette_pool_all", pool_maps=a.set, pool_episode_plan=a.plan, pool_original_first_only=True,
        layout_mode="periodic_schedule", schedule_period=sk.PERIOD, max_steps=sk.MAX_STEPS, random_agent_positions=False,
        transition_observer="none", transition_alert_scope="every",
        transition_warning_steps=int(env_kwargs.get("transition_warning_steps", 20)),
        transition_countdown_scale=int(env_kwargs.get("transition_countdown_scale", 20)),
        include_transition_countdown=True, include_layout_change_mask=True,
    )
    letters = np.asarray([sk.KITCHENS.index(p.name.split(":")[1]) for p in env.dynamic_layout.phases])
    policy_config = _policy_config(config)
    network = ActorCriticRNN(env.action_space(env.agents[0]).n, config=policy_config)
    hidden_size = policy_config["GRU_HIDDEN_DIM"]

    @jax.jit
    def ego(stacked, hidden, obs, switched, letter):
        """The specialist of kitchen `letter` (stacked over the kitchens), recurrent state reset when switched."""
        params = jax.tree.map(lambda p: p[letter], stacked)
        h, pi, _ = network.apply(params, hidden, (obs[None, None], switched[None, None]))
        return h, pi.mode()[0, 0]

    env_step = jax.jit(env.step_env)
    sim = PoolSim(env)
    layout = SET_OF[a.set]
    res = {}
    for seed in a.seeds:
        stacked = jax.tree.map(lambda *v: jnp.stack(v), *[table[k, seed] for k in sk.KITCHENS])
        for seat in a.seats:  # H0 sits in seat 1 - seat
            key = jax.random.PRNGKey(0); rets = []
            rng = np.random.default_rng(0)
            for e in range(a.episodes):
                key, rk = jax.random.split(key)
                obs, state = env.reset(rk, episode=e)
                ctrl = make_controller(sim, layout, a.plan)
                ctrl.reset(sim.observe(sim.from_jax(state)))
                hidden = jnp.zeros((1, hidden_size)); previous = int(state.layout_index); ret = 0.0
                for t in range(sk.MAX_STEPS):
                    key, ak, sk_key = jax.random.split(key, 3)
                    plan_acts = [int(x) for x in ctrl.act(sim.observe(sim.from_jax(state)))]
                    index = int(state.layout_index)
                    hidden, action = ego(stacked, hidden, obs[env.agents[seat]], jnp.asarray(index != previous),
                                         jnp.asarray(letters[index]))
                    previous = index
                    act = [0, 0]
                    act[seat] = int(action)
                    act[1 - seat] = STAY if rng.random() < a.stay else plan_acts[1 - seat]
                    act = jnp.asarray(act)
                    obs, state, rew, d, _ = env_step(sk_key, state, {ag: act[i] for i, ag in enumerate(env.agents)})
                    ret += float(rew[env.agents[0]])
                    if bool(d["__all__"]):
                        break
                rets.append(ret)
            res[f"{seed}/{seat}"] = rets
            print(f"specialists {a.method} seed {seed} seat {seat}: mean {np.mean(rets):.1f}", flush=True)
    if a.part:
        out = out.parent / "parts" / f"{a.set}.{a.part}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"partner": "h0", "method": f"single_{a.method}", "cond": a.cond, "plan": a.plan, "set": a.set,
               "stay": a.stay, "budget": a.budget, "hidden_reset_at_change": True, "alert_channels": "zero",
               "returns": res}, open(out, "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
