"""Evaluation of the hierarchical agent's low-level policies (11-20, user) on the palette plans (layout_pools
palette_plan: train = seen kitchens A B C D E B, train_test = A x F y G z, test = A F G F G F; 24 fixed episodes,
reset(key, episode=k), palette_pool_all, 450 steps, alert 20, actions sampled unless --greedy). F, G are unseen in
training (user 11-20: report seen = the train plan, unseen = test and train_test, apart).

  prep    WHOLE-EPISODE team score (user: episode totals, not per-stretch means) of
            (i)  the frozen IPPO ego with the preparation policy in the alert windows, and
            (ii) the frozen IPPO ego throughout,
          with the same keys (identical until the first window), every ego seed x every OTHER partner seed (partner =
          IPPO), both seats; or --partner h0 (the GREEDY planner taking stay with p 0.5, as
          results/family_sets_1103/scripts/planner_eval.py; a Python loop, slow -- use --episodes / --egos).
          Paired t-test of (i) - (ii) over the (ego, partner, seat) cells.
  selector  (11-24, user; ledger item 8) WHOLE-EPISODE team score of the high-level selector (selector.py: its own
          option / preparation policies, the predictor from its checkpoint) against every IPPO partner seed 7-9 (or
          H0) in both seats, beside the baseline IPPO ego (seed = the selector's INIT_SEED, the network its option
          policy started from) on the same plan episodes; paired t-test over the (partner, seat) cells. Several
          --policy (e.g. hl_selector_<set>_seed<k> and ..._nopred) are evaluated on the same cells, and the first two
          are paired against each other (the partner-prediction ablation). Also the decision statistics (choices,
          PREPARE's share in the windows, mask checks) as selector_train.py logs them.
  option  the option policy's per-type success rate (success / (success + wrong + timeout); aborted and never-
          feasible goals left out) and mean steps to success, against every IPPO seed in both seats, per type x
          kitchen (A, seen B-E, unseen F, unseen G; the kitchen an option ended in), and the partner-accessible
          share of its puts. 11-20 (user: "the options must do their action on the unseen kitchens") this table is
          the headline, per plan and pooled over the plans, twice: goals drawn as in training, and a probe that
          forces each type in turn at the start of every stretch where it is feasible (only those options counted;
          --no-probe skips it).

    PYTHONPATH=. python baselines/HighLevel/evaluate.py prep --set split_2_family --policy hl_prep_split_2_family_seed0
    PYTHONPATH=. python baselines/HighLevel/evaluate.py option --set split_2_family --policy saves/.../x_vmap0.safetensors
    PYTHONPATH=. python baselines/HighLevel/evaluate.py selector --set split_2_family \
        --policy hl_selector_split_2_family_seed0 hl_selector_split_2_family_seed0_nopred [--partner h0]
--policy is a checkpoint path or a run name in --project (its final artifact). Writes
results/highlevel_1120/eval/<kind>/<partner>/<plan>/<policy name>.json (skips those there unless --force).
"""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import jaxmarl
import numpy as np
from scipy import stats as st

from baselines.HighLevel import common as C
from baselines.HighLevel.policies import initial_hidden, load_policy, option_network, prep_network
from jaxmarl._env import load_project_env
from jaxmarl.environments.overcooked_v3.dynamic_layouts import dynamic_layouts
from jaxmarl.environments.overcooked_v3.layout_pools import PALETTE_PLAN_EPISODES, PALETTE_TEST

ENTITY = "cilab-overcooked"
PROJECT = "overcooked-v3-palette-1103-alert-20-hl-train"
OUT = Path("results/highlevel_1120/eval")
ARTIFACTS = Path("evaluation/overcooked_v3/wandb_artifacts")


def resolve_policy(spec, project):
    """(params, config, name) of a checkpoint path or of a W&B run name's final artifact."""
    path = Path(spec)
    if path.exists():
        params, config = load_policy(path)
        return params, config, path.stem.replace("_vmap0", "")
    import wandb

    from baselines.Eval.eval_wandb_crossplay_overcooked_v3 import select_final_artifact

    runs = [r for r in wandb.Api(timeout=180).runs(f"{ENTITY}/{project}", filters={"display_name": spec})
            if r.state == "finished"]
    if len(runs) != 1:
        raise SystemExit(f"{spec}: {len(runs)} finished runs in {project}")
    art = select_final_artifact(runs[0], "final")
    root = ARTIFACTS / runs[0].id / art.name.replace(":", "-")
    art.download(root=str(root))
    params, config = load_policy(next(root.glob("*_vmap0.safetensors")))
    return params, config, spec


def plan_env(frozen_config, plan):
    return jaxmarl.make("overcooked_v3", **C.env_kwargs(frozen_config, layout="palette_pool_all",
                                                         pool_episode_plan=plan, pool_original_first_only=True))


def make_prep_rollout(env, config, greedy):
    """jit (ego IPPO, partner IPPO, prep params, seat, use_prep, key) -> whole-episode team score [24]."""
    episodes = PALETTE_PLAN_EPISODES
    num_actions = env.action_space(env.agents[0]).n
    net = prep_network(config, num_actions)
    window = jnp.asarray(C.window_mask(env))
    agents = env.agents

    def pick(pi, key):
        return pi.mode() if greedy else pi.sample(seed=key)

    def run(ego_p, part_p, prep_p, seat, use_prep, key):
        keys = jax.random.split(key, episodes + 1)
        obs, state = jax.vmap(lambda k, e: env.reset(k, episode=e))(keys[1:], jnp.arange(episodes))
        seats = jnp.full((episodes,), seat)
        h = initial_hidden(episodes, config)

        def step(c, t):
            obs, state, eh, ph, xh, done, key = c
            key, ke, kp, kx, ks = jax.random.split(key, 5)
            eo, po = C.seat_obs(obs, seats)
            eh, pie, _ = net.apply(ego_p, eh, (eo[None], done[None]))
            ph, pip, _ = net.apply(part_p, ph, (po[None], done[None]))
            xh, pix, _ = net.apply(prep_p, xh, (eo[None], done[None]))
            ego = jnp.where(use_prep & window[t], pick(pix, kx)[0], pick(pie, ke)[0])
            acts = C.seat_actions(ego, pick(pip, kp)[0], seats)
            obs, state, reward, dones, _ = jax.vmap(env.step_env)(jax.random.split(ks, episodes), state, acts)
            return (obs, state, eh, ph, xh, dones["__all__"], key), reward[agents[0]]

        _, rewards = jax.lax.scan(step, (obs, state, h, h, h, jnp.ones((episodes,), bool), keys[0]),
                                  jnp.arange(env.max_steps))
        return rewards.sum(0)

    return jax.jit(run)


KITCHENS = ("A", "B-E", "F", "G")  # the option evaluation's kitchen buckets (11-20, user: seen B-E vs unseen F, G)


def kitchen_buckets(layout="palette_pool_all"):
    """[phases] int: the phase's bucket in KITCHENS (A, a training change B-E, the test changes F / G)."""
    letters = [p.name.split(":")[-1] for p in dynamic_layouts[layout].phases]
    return jnp.asarray([0 if x == "A" else 2 + PALETTE_TEST.index(x) if x in PALETTE_TEST else 1 for x in letters])


def make_option_rollout(env, config, greedy, timeout, trace=False):
    """jit (option params, partner IPPO, seat, force, key) -> per kitchen bucket the per-type outcome sums.

    force -1: goals drawn as in training, every option counted (by the kitchen it ended in). force k (11-20, user:
    "forcing each feasible goal in turn from the start of a stretch"): at the first step of every stretch (0, 75,
    150, ...) the goal is set to type k when k is feasible for the ego there (the running option is dropped), and
    only these forced options are counted; "offers" counts the stretches where k was feasible.

    trace (11-24, user: steps taken against the optimal number): also return, per step [T, envs], what
    option_efficiency.py needs to find each attempt and its shortest completion -- the goal acted under and its age
    (0 = the step it was given), the outcome flags, the ego's faced cell after the step, the ego's position / facing,
    the static grid and pot timers, the layout index and the goal targets (common.goal_targets) of the state acted in.
    The sums are unchanged (same keys, same computation)."""
    episodes = PALETTE_PLAN_EPISODES
    num_actions = env.action_space(env.agents[0]).n
    net, ippo = option_network(config, num_actions), prep_network(config, num_actions)
    bucket_of = kitchen_buckets()
    period = int(env.schedule_period)
    agents = env.agents
    last = env.max_steps - 1

    def pick(pi, key):
        return pi.mode() if greedy else pi.sample(seed=key)

    def run(params, part_p, seat, force, key):
        keys = jax.random.split(key, episodes + 2)
        obs, state = jax.vmap(lambda k, e: env.reset(k, episode=e))(keys[2:], jnp.arange(episodes))
        seats = jnp.full((episodes,), seat)
        feasible, touch = C.batch_context(state, seats)
        goal = C.draw_goal(keys[1], feasible)
        h = initial_hidden(episodes, config)
        idx = jnp.arange(episodes)

        def step(c, t):
            obs, state, eh, ph, done, goal, age, touch, feasible, forced, key = c
            key, ke, kp, ks, kg = jax.random.split(key, 5)
            offer = (force >= 0) & (t % period == 0) & feasible[idx, jnp.maximum(force, 0)]
            goal = jnp.where(offer, force, goal)
            age = jnp.where(offer, 0, age)
            forced = forced | offer
            eo, po = C.seat_obs(obs, seats)
            eh, pie, _ = net.apply(params, eh, (eo[None], done[None], goal[None]))
            ph, pip, _ = ippo.apply(part_p, ph, (po[None], done[None]))
            acts = C.seat_actions(pick(pie, ke)[0], pick(pip, kp)[0], seats)
            nobs, nstate, _, dones, info = jax.vmap(env.step_env)(jax.random.split(ks, episodes), state, acts)
            kind, faced = C.interactions(C.base_state(state), C.base_state(nstate),
                                         jnp.stack([acts[a] for a in agents], 1),
                                         jnp.stack([info["individual_reward"][a] for a in agents], 1))
            feasible, ntouch = C.batch_context(nstate, seats)
            flags = C.option_transition(goal, age, touch, kind[idx, seats], faced[idx, seats], feasible,
                                        jnp.full((episodes,), t == last), kg, timeout)
            counted = jnp.where(force >= 0, forced, True)
            bucket, start_bucket = bucket_of[nstate.layout_index], bucket_of[state.layout_index]
            out = {}
            for b, name in enumerate(KITCHENS):
                where = counted & (bucket == b)
                masked = {k: (v & where if v.dtype == jnp.bool_ else v) for k, v in flags.items()}
                out[name] = C.option_stats(jnp.where(where, goal, C.NONE_GOAL), masked)
                out[name]["offers"] = (offer & (start_bucket == b)).sum()
            if trace:
                base = C.base_state(state)
                targets = jax.vmap(lambda s_, q: C.goal_targets(s_, q)[0])(base, seats)
                out = (out, {"goal": goal, "age": age, "counted": counted, "success": flags["success"],
                             "terminate": flags["terminate"], "steps": flags["steps"], "faced": faced[idx, seats],
                             "x": base.agents.pos.x[idx, seats], "y": base.agents.pos.y[idx, seats],
                             "dir": base.agents.dir[idx, seats], "static": base.grid[..., 0],
                             "extra": base.grid[..., 2], "layout": base.layout_index, "targets": targets})
            forced = forced & ~flags["terminate"]
            return (nobs, nstate, eh, ph, dones["__all__"], flags["goal"], flags["age"], ntouch, feasible, forced,
                    key), out

        init = (obs, state, h, h, jnp.ones((episodes,), bool), goal, jnp.zeros((episodes,), jnp.int32), touch,
                feasible, jnp.zeros((episodes,), bool), keys[0])
        _, out = jax.lax.scan(step, init, jnp.arange(env.max_steps))
        if trace:
            return jax.tree.map(lambda x: x.sum(0), out[0]), out[1]
        return jax.tree.map(lambda x: x.sum(0), out)

    return jax.jit(run)


def eval_options(a, params, config, frozen, frozen_config, plan):
    """{"draw": sums, "forced": sums}, each {kitchen: {stat: array}} over every partner seed and seat."""
    env = plan_env(frozen_config, plan)
    timeout = a.timeout or int((config or {}).get("OPTION_TIMEOUT", 40))
    rollout = make_option_rollout(env, frozen_config, a.greedy, timeout)
    add = lambda x, y: y if x is None else jax.tree.map(np.add, x, y)  # noqa: E731
    draw = forced = None
    for q in a.partner_seeds:
        part = C.take_params(frozen, q)
        for seat in (0, 1):
            key = jax.random.PRNGKey(10 * q + seat)
            draw = add(draw, jax.device_get(rollout(params, part, seat, -1, key)))
            if a.no_probe:
                continue
            for k in range(C.NUM_TYPES):
                res = jax.device_get(rollout(params, part, seat, k, key))
                row = np.eye(C.NUM_TYPES)[k]
                # type k's row of each per-type sum; the put counts from the put_counter probe only
                res = {b: {**{s_: np.asarray(v) * row for s_, v in d.items() if np.ndim(v)},
                           "puts": float(d["puts"]) * (k == C.PUT_COUNTER),
                           "accessible_puts": float(d["accessible_puts"]) * (k == C.PUT_COUNTER),
                           "no_goal_steps": 0.0, "offers": row * float(d["offers"])} for b, d in res.items()}
                forced = add(forced, res)
        print(f"  {plan} partner seed {q} done", flush=True)
    return {"draw": draw, **({"forced": forced} if forced is not None else {})}


def option_table(sums, title):
    """The headline table: per type x kitchen bucket, success rate (attempts) and mean steps to success."""
    lines = [f"  {title}", "    " + f"{'type':14s}" + "".join(f"{b:>22s}" for b in KITCHENS)]
    summ = {b: C.summarize_options(sums[b]) for b in KITCHENS}
    for i, t in enumerate([*C.TYPES, "all"]):
        cells = []
        for b in KITCHENS:
            v = summ[b]
            n = (np.sum([sums[b][o] for o in ("success", "wrong", "timeout")], axis=0))
            n = n.sum() if t == "all" else n[i]
            rate, steps = v[f"{t}/success_rate"], v[f"{t}/mean_steps"]
            cells.append(f"{rate:5.2f} (n={int(n):5d}) {steps:4.1f}st" if n else f"{'-':>22s}")
        lines.append("    " + f"{t:14s}" + "".join(f"{c:>22s}" for c in cells))
    lines.append("    partner-accessible puts: " + ", ".join(
        f"{b} {summ[b]['put/accessible_share']:.2f}" for b in KITCHENS))
    return "\n".join(lines)


def paired_summary(with_prep, without):
    """Means of the whole-episode team score and the paired t-test over cells (each the mean of its episodes)."""
    a = np.asarray([np.mean(v) for v in with_prep.values()])
    b = np.asarray([np.mean(without[k]) for k in with_prep])
    d = a - b
    test = st.ttest_rel(a, b) if len(a) > 1 else None
    half = st.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
    return {"with_prep": float(a.mean()), "ippo_only": float(b.mean()), "gain": float(d.mean()),
            "gain_ci95": [float(d.mean() - half), float(d.mean() + half)], "cells": int(len(d)),
            "t": float(test.statistic) if test else float("nan"), "p": float(test.pvalue) if test else float("nan")}


def eval_prep_ippo(a, frozen, frozen_config, prep, seeds, plan):
    env = plan_env(frozen_config, plan)
    rollout = make_prep_rollout(env, frozen_config, a.greedy)
    with_prep, without = {}, {}
    for e in a.egos:
        for q in [s for s in a.partner_seeds if s != e][: a.partners_per_ego]:
            for seat in (0, 1):
                key = jax.random.PRNGKey(1000 * e + 10 * q + seat)
                ego, part = C.take_params(frozen, seeds.index(e)), C.take_params(frozen, seeds.index(q))
                cell = f"{e}/{q}/{seat}"
                with_prep[cell] = [float(x) for x in jax.device_get(rollout(ego, part, prep, seat, True, key))]
                without[cell] = [float(x) for x in jax.device_get(rollout(ego, part, prep, seat, False, key))]
        print(f"  {plan} ego {e}: with prep {np.mean([np.mean(v) for k, v in with_prep.items() if k.startswith(f'{e}/')]):.1f}"
              f" / IPPO only {np.mean([np.mean(v) for k, v in without.items() if k.startswith(f'{e}/')]):.1f}",
              flush=True)
    return with_prep, without


def eval_prep_h0(a, frozen, frozen_config, prep, seeds, plan):
    """The H0 partner (planner_eval.py's GREEDY controller, stay with p 0.5) -- per step in Python."""
    import sys

    sys.path.insert(0, "results/family_sets_1103/scripts")
    from planner_eval import SET_OF, STAY, make_controller

    from baselines.Planner.v2.pool import PoolSim
    from baselines.HighLevel.policies import make_prep_act

    env = plan_env(frozen_config, plan)
    sim = PoolSim(env)
    act = make_prep_act(frozen_config, env.action_space(env.agents[0]).n, greedy=a.greedy)
    window = C.window_mask(env)
    step_env = jax.jit(env.step_env)
    with_prep, without = {}, {}
    for e in a.egos:
        ego = C.take_params(frozen, seeds.index(e))
        for seat in (0, 1):
            for use, out in ((True, with_prep), (False, without)):
                rng, key, rets = np.random.default_rng(0), jax.random.PRNGKey(e * 10 + seat), []
                for k in range(a.episodes):
                    key, rk = jax.random.split(key)
                    obs, state = env.reset(rk, episode=k)
                    ctrl = make_controller(sim, SET_OF[a.set], plan)
                    ctrl.reset(sim.observe(sim.from_jax(state)))
                    eh = xh = initial_hidden(1, frozen_config)
                    done, ret = jnp.ones((1,), bool), 0.0
                    for t in range(env.max_steps):
                        key, ke, kx, ks = jax.random.split(key, 4)
                        plan_acts = [int(x) for x in ctrl.act(sim.observe(sim.from_jax(state)))]
                        eo = obs[env.agents[seat]][None]
                        ia, eh = act(ego, eo, eh, ke, done)
                        pa, xh = act(prep, eo, xh, kx, done)
                        mine = int(pa[0]) if (use and window[t]) else int(ia[0])
                        theirs = STAY if rng.random() < 0.5 else plan_acts[1 - seat]
                        acts = [0, 0]
                        acts[seat], acts[1 - seat] = mine, theirs
                        obs, state, rew, d, _ = step_env(ks, state, {ag: jnp.int32(acts[i]) for i, ag in enumerate(env.agents)})
                        ret += float(rew[env.agents[0]])
                        done = jnp.asarray([bool(d["__all__"])])
                        if bool(d["__all__"]):
                            break
                    rets.append(ret)
                out[f"{e}/h0/{seat}"] = rets
            print(f"  {plan} ego {e} seat {seat} x H0: with prep {np.mean(with_prep[f'{e}/h0/{seat}']):.1f} / "
                  f"IPPO only {np.mean(without[f'{e}/h0/{seat}']):.1f}", flush=True)
    return with_prep, without


def load_selector(spec, project):
    """(bundle, config, name) of a selector checkpoint (selector_train.py: {selector, predictor} parameters) with its
    frozen low level (the option / preparation runs named in its config)."""
    from baselines.HighLevel import selector as S

    params, config, name = resolve_policy(spec, project)
    opt_p, prep_p, _ = S.load_bundle({**config, "PARTNER_PRED": False})
    return (params["selector"], opt_p, prep_p, params.get("predictor")), config, name


def make_selector_rollout(env, config, greedy):
    """jit (bundle, partner IPPO, seat, key) -> (whole-episode team score [24], summed decision statistics)."""
    from baselines.HighLevel import selector as S

    episodes = PALETTE_PLAN_EPISODES
    num_actions = env.action_space(env.agents[0]).n
    init_agent, act, after = S.make_agent(env, config, num_actions, greedy)
    ippo = prep_network(config, num_actions)
    agents = env.agents

    def run(bundle, part_p, seat, key):
        keys = jax.random.split(key, episodes + 1)
        obs, state = jax.vmap(lambda k, e: env.reset(k, episode=e))(keys[1:], jnp.arange(episodes))
        seats = jnp.full((episodes,), seat)

        def step(c, t):
            obs, state, agent, ph, done, key = c
            key, ka, kp, ks, ko = jax.random.split(key, 5)
            eo, po = C.seat_obs(obs, seats)
            agent, ego, rec = act(bundle, agent, eo, t, ka)
            ph, pip, _ = ippo.apply(part_p, ph, (po[None], done[None]))
            part = (pip.mode() if greedy else pip.sample(seed=kp))[0]
            acts = C.seat_actions(ego, part, seats)
            nobs, nstate, reward, dones, info = jax.vmap(env.step_env)(jax.random.split(ks, episodes), state, acts)
            agent, stats = after(agent, state, nstate, jnp.stack([acts[a] for a in agents], 1),
                                 jnp.stack([info["individual_reward"][a] for a in agents], 1), seats,
                                 dones["__all__"], t, ko)
            stats = {**S.decision_stats(rec), **stats, "reward": reward[agents[0]].sum()}
            return (nobs, nstate, agent, ph, dones["__all__"], key), (reward[agents[0]], stats)

        init = (obs, state, init_agent(episodes, state, seats), initial_hidden(episodes, config),
                jnp.ones((episodes,), bool), keys[0])
        _, (rewards, stats) = jax.lax.scan(step, init, jnp.arange(env.max_steps))
        return rewards.sum(0), jax.tree.map(lambda x: x.sum(0), stats)

    return jax.jit(run)


def eval_selector_ippo(a, selectors, frozen, frozen_config, plan):
    """{policy name: {cell: [24 scores]}}, {"ippo<seed>": ...} and the summed decision statistics per policy."""
    env = plan_env(frozen_config, plan)
    ippo_rollout = make_prep_rollout(env, frozen_config, a.greedy)
    scores, stats = {}, {}
    for bundle, config, name in selectors:
        rollout = make_selector_rollout(env, config, a.greedy)
        cells = scores.setdefault(name, {})
        for q in a.partner_seeds:
            for seat in (0, 1):
                ret, st_ = jax.device_get(rollout(bundle, C.take_params(frozen, q), seat, jax.random.PRNGKey(10 * q + seat)))
                cells[f"{q}/{seat}"] = [float(x) for x in ret]
                stats[name] = st_ if name not in stats else jax.tree.map(np.add, stats[name], st_)
        print(f"  {plan} {name}: {np.mean([np.mean(v) for v in cells.values()]):.1f}", flush=True)
    for e in sorted({int(c["INIT_SEED"]) for _, c, _ in selectors}):
        cells = scores.setdefault(f"ippo{e}", {})
        ego = C.take_params(frozen, e)
        for q in a.partner_seeds:
            for seat in (0, 1):
                rollout_ret = ippo_rollout(ego, C.take_params(frozen, q), ego, seat, False,
                                                 jax.random.PRNGKey(10 * q + seat))
                cells[f"{q}/{seat}"] = [float(x) for x in jax.device_get(rollout_ret)]
        print(f"  {plan} IPPO seed {e}: {np.mean([np.mean(v) for v in cells.values()]):.1f}", flush=True)
    return scores, stats


def eval_selector_h0(a, selectors, frozen, frozen_config, plan):
    """As eval_selector_ippo with the H0 partner (planner_eval.py's GREEDY controller, stay with p 0.5), per step in
    Python (slow: --episodes)."""
    import sys

    sys.path.insert(0, "results/family_sets_1103/scripts")
    from planner_eval import SET_OF, STAY, make_controller

    from baselines.HighLevel import selector as S
    from baselines.HighLevel.policies import make_prep_act
    from baselines.Planner.v2.pool import PoolSim

    env = plan_env(frozen_config, plan)
    sim = PoolSim(env)
    step_env = jax.jit(env.step_env)
    num_actions = env.action_space(env.agents[0]).n
    ippo_act = make_prep_act(frozen_config, num_actions, greedy=a.greedy)
    egos = [("selector", s) for s in selectors] + [
        ("ippo", (C.take_params(frozen, e), None, f"ippo{e}")) for e in sorted({int(c["INIT_SEED"]) for _, c, _ in selectors})]
    scores, stats = {}, {}
    for kind, (bundle, config, name) in egos:
        if kind == "selector":
            init_agent, act, after = S.make_agent(env, config, num_actions, a.greedy)
            act, after = jax.jit(act), jax.jit(after)
        for seat in (0, 1):
            rng, key, rets = np.random.default_rng(0), jax.random.PRNGKey(seat), []
            for k in range(a.episodes):
                key, rk = jax.random.split(key)
                obs, state = env.reset(rk, episode=k)
                ctrl = make_controller(sim, SET_OF[a.set], plan)
                ctrl.reset(sim.observe(sim.from_jax(state)))
                batch = lambda x: jax.tree.map(lambda v: jnp.asarray(v)[None], x)  # noqa: E731
                seats = jnp.asarray([seat])
                agent = init_agent(1, batch(state), seats) if kind == "selector" else None
                h, done, ret = initial_hidden(1, frozen_config), jnp.ones((1,), bool), 0.0
                for t in range(env.max_steps):
                    key, ke, ks, ko = jax.random.split(key, 4)
                    plan_acts = [int(x) for x in ctrl.act(sim.observe(sim.from_jax(state)))]
                    eo = obs[env.agents[seat]][None]
                    if kind == "selector":
                        agent, ea, rec = act(bundle, agent, eo, t, ke)
                    else:
                        ea, h = ippo_act(bundle, eo, h, ke, done)
                    theirs = STAY if rng.random() < 0.5 else plan_acts[1 - seat]
                    acts = [0, 0]
                    acts[seat], acts[1 - seat] = int(ea[0]), theirs
                    nobs, nstate, rew, d, info = step_env(ks, state, {ag: jnp.int32(acts[i]) for i, ag in enumerate(env.agents)})
                    if kind == "selector":
                        agent, st_ = after(agent, batch(state), batch(nstate), jnp.asarray([acts]),
                                           jnp.asarray([[info["individual_reward"][ag] for ag in env.agents]]), seats,
                                           jnp.asarray([bool(d["__all__"])]), t, ko)
                        st_ = jax.device_get({**S.decision_stats(rec), **st_, "reward": rew[env.agents[0]]})
                        stats[name] = st_ if name not in stats else jax.tree.map(np.add, stats[name], st_)
                    obs, state = nobs, nstate
                    ret += float(rew[env.agents[0]])
                    done = jnp.asarray([bool(d["__all__"])])
                    if bool(d["__all__"]):
                        break
                rets.append(ret)
            scores.setdefault(name, {})[f"h0/{seat}"] = rets
            print(f"  {plan} {name} seat {seat} x H0: {np.mean(rets):.1f}", flush=True)
    return scores, stats


def paired(x, y):
    """Paired comparison of two {cell: [scores]} on their common cells (each cell the mean of its episodes)."""
    cells = [c for c in x if c in y]
    a, b = np.asarray([np.mean(x[c]) for c in cells]), np.asarray([np.mean(y[c]) for c in cells])
    d = a - b
    test = st.ttest_rel(a, b) if len(a) > 1 else None
    half = st.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
    return {"a": float(a.mean()), "b": float(b.mean()), "diff": float(d.mean()),
            "diff_ci95": [float(d.mean() - half), float(d.mean() + half)], "cells": len(cells),
            "t": float(test.statistic) if test else float("nan"), "p": float(test.pvalue) if test else float("nan")}


def main_selector(a):
    from baselines.HighLevel.selector_train import summarize

    selectors = [load_selector(p, a.project) for p in a.policy]
    frozen, frozen_config, _ = C.frozen_ippo(a.set, a.cond, tuple(range(10)))
    for _, config, name in selectors:
        if config["SET"] != a.set:
            raise SystemExit(f"{name} was trained on {config['SET']}, not {a.set}")
    names = [n for _, _, n in selectors]
    tag = "_".join([f"p{'-'.join(map(str, a.partner_seeds))}", f"n{a.episodes}"] + (["greedy"] if a.greedy else []))
    lines = []
    for plan in a.plans:
        out = Path(a.out) / "selector" / a.partner / plan / f"{'+'.join(names)}__{tag}.json"
        if out.exists() and not a.force:
            print(f"{out}: done")
            result = json.loads(out.read_text())
        else:
            fn = eval_selector_h0 if a.partner == "h0" else eval_selector_ippo
            scores, stats = fn(a, selectors, frozen, frozen_config, plan)
            episodes = {n: sum(len(v) for v in scores[n].values()) for n in names}
            summary = {n: {"vs_ippo": paired(scores[n], scores[f"ippo{int(c['INIT_SEED'])}"]),
                           "decisions": summarize(jax.tree.map(np.asarray, stats[n]), episodes[n])}
                       for _, c, n in selectors}
            if len(names) > 1:
                summary["first_vs_second"] = paired(scores[names[0]], scores[names[1]])
            result = {"scores": scores, "summary": summary, "set": a.set, "plan": plan, "policies": names,
                      "partner": a.partner, "greedy": a.greedy}
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(".tmp")
            tmp.write_text(json.dumps(result, indent=1))
            tmp.replace(out)
            print(f"wrote {out}", flush=True)
        for n in names:
            s, d = result["summary"][n]["vs_ippo"], result["summary"][n]["decisions"]
            lines.append(f"  {plan:10s} {n}: {s['a']:.1f} vs IPPO {s['b']:.1f}, diff {s['diff']:+.1f} (95% CI "
                         f"{s['diff_ci95'][0]:+.1f}..{s['diff_ci95'][1]:+.1f}; paired t {s['t']:.2f}, p = {s['p']:.3g}, "
                         f"n = {s['cells']} cells); decisions/ep {d['sel/decisions_per_episode']:.1f}, PREPARE in "
                         f"windows {d['sel/window_choice/prepare']:.2f}, invalid {int(d['sel/invalid_choices'])}")
        if "first_vs_second" in result["summary"]:
            s = result["summary"]["first_vs_second"]
            lines.append(f"  {plan:10s} {names[0]} - {names[1]}: {s['diff']:+.1f} (95% CI {s['diff_ci95'][0]:+.1f}.."
                         f"{s['diff_ci95'][1]:+.1f}; paired t {s['t']:.2f}, p = {s['p']:.3g}, n = {s['cells']} cells)")
    print(f"\nselector on {a.set}, partner {a.partner} (seen = train plan; unseen = test, train_test), "
          f"whole-episode team score:")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["prep", "option", "selector"])
    ap.add_argument("--set", required=True)
    ap.add_argument("--policy", required=True, nargs="+",
                    help="checkpoint path or run name in --project (selector: several, evaluated on the same cells)")
    ap.add_argument("--project", default=PROJECT)
    ap.add_argument("--plans", nargs="+", default=["train", "train_test", "test"])
    ap.add_argument("--partner", default="ippo", choices=["ippo", "h0"])
    ap.add_argument("--cond", default="alert-20")
    # 11-20 (user): IPPO seeds 0-6 train the policies, 7-9 are the unseen evaluation partners; the prep ego outside the
    # windows defaults to the run's own INIT_SEED (the network its window policy started from)
    ap.add_argument("--egos", type=int, nargs="+", default=None, help="ego IPPO seeds (prep; default: the run's INIT_SEED)")
    ap.add_argument("--partner-seeds", type=int, nargs="+", default=[7, 8, 9], help="partner IPPO seeds")
    ap.add_argument("--partners-per-ego", type=int, default=9, help="other seeds per ego (prep, ippo partner)")
    ap.add_argument("--episodes", type=int, default=PALETTE_PLAN_EPISODES, help="episodes per plan (h0 only)")
    ap.add_argument("--timeout", type=int, default=None, help="option timeout (default: the run's)")
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--no-probe", action="store_true", help="option: skip the forced-goal probe (7 more rollouts)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    load_project_env()
    if a.kind == "selector":
        return main_selector(a)
    if len(a.policy) != 1:
        raise SystemExit(f"{a.kind}: one --policy")
    a.policy = a.policy[0]
    params, config, name = resolve_policy(a.policy, a.project)
    if a.egos is None:
        a.egos = [int(config["INIT_SEED"])] if config.get("INIT_SEED") is not None else [0]
    seeds = tuple(range(10))
    frozen, frozen_config, _ = C.frozen_ippo(a.set, a.cond, seeds)
    report, option_sums = {}, {}
    for plan in a.plans:
        # 11-23 (review): the file name carries the options that change the result, so a short trial is not reused
        tag = "_".join([f"e{'-'.join(map(str, a.egos))}", f"p{'-'.join(map(str, a.partner_seeds))}",
                        f"k{a.partners_per_ego}", f"n{a.episodes}"] + (["greedy"] if a.greedy else [])
                       + ([f"t{a.timeout}"] if a.timeout else []) + (["noprobe"] if a.no_probe else []))
        out = Path(a.out) / a.kind / a.partner / plan / f"{name}__{tag}.json"
        if out.exists() and not a.force:
            print(f"{out}: done")
            done = json.loads(out.read_text())
            report[plan] = done.get("summary")
            if a.kind == "option":
                option_sums[plan] = {m: {b: {k: np.asarray(v) for k, v in d.items()} for b, d in kb.items()}
                                     for m, kb in done["sums"].items()}
            continue
        if a.kind == "prep":
            fn = eval_prep_h0 if a.partner == "h0" else eval_prep_ippo
            with_prep, without = fn(a, frozen, frozen_config, params, seeds, plan)
            summary = paired_summary(with_prep, without)
            result = {"with_prep": with_prep, "ippo_only": without}
        else:
            sums = eval_options(a, params, config, frozen, frozen_config, plan)
            summary = {mode: {b: C.summarize_options(v[b]) for b in KITCHENS} for mode, v in sums.items()}
            result = {"sums": jax.tree.map(lambda x: np.asarray(x).tolist(), sums), "kitchens": KITCHENS}
            option_sums[plan] = sums
        result.update(summary=summary, set=a.set, plan=plan, policy=name, partner=a.partner, greedy=a.greedy)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=1))
        tmp.replace(out)
        report[plan] = summary
        print(f"wrote {out}", flush=True)
    print(f"\n{a.kind} {name} on {a.set}, partner {a.partner} (seen = train plan; unseen = test, train_test):")
    for plan, s in report.items():
        if a.kind == "prep" and s:
            print(f"  {plan:10s} whole-episode team score: with prep {s['with_prep']:.1f}, IPPO only {s['ippo_only']:.1f},"
                  f" gain {s['gain']:+.2f} (95% CI {s['gain_ci95'][0]:+.2f}..{s['gain_ci95'][1]:+.2f}; paired t "
                  f"{s['t']:.2f}, p = {s['p']:.3g}, n = {s['cells']} cells)")
    if a.kind == "option" and option_sums:
        # 11-20 (user): the headline -- does each option do its action on the unseen kitchens F, G as on B-E?
        pooled = None
        for plan, sums in option_sums.items():
            for mode, v in sums.items():
                print(option_table(v, f"{plan}, goals {'drawn as in training' if mode == 'draw' else 'forced at each stretch start'}"))
            pooled = sums if pooled is None else jax.tree.map(np.add, pooled, sums)
        for mode, v in pooled.items():
            print(option_table(v, f"ALL PLANS POOLED ({', '.join(option_sums)}), goals "
                                  f"{'drawn as in training' if mode == 'draw' else 'forced at each stretch start'}"))

if __name__ == "__main__":
    main()
