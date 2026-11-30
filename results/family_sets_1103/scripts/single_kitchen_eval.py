"""Single-kitchen specialists as an upper bound (11-24, user): multi-SP and multi-XP on the palette evaluation plans.

The specialists (palette_1103_args.sh skp / skfb / ske: IPPO, FCP, E3T) each trained on ONE kitchen of a set for the
whole episode (pool_single_kitchen, seeds 0-4). Here they play the plans' 24 fixed episodes (palette_pool_all,
pool_episode_plan train / train_test / test, reset(key, episode=k), ABBBBB, 450 steps, sampled actions -- greedy with
--greedy, the mode before 11-27), and in every
75-step stretch both seats are played by the specialists of THAT stretch's kitchen: the networks switch at each change.
  multi-SP  both seats from the same seed (seed i with seed i)
  multi-XP  the two seats from different seeds, every ordered pair (i, j), i != j -- (j, i) is the other seat order
Choices (11-24, no reply in time -> stated here): the recurrent state of both seats is reset at every change (the
specialist of the new kitchen starts from a fresh state, as it did in training; done=True on the first step in the new
kitchen); the alert channels are kept at 0 (transition_observer none), which is what the specialists saw in training
(no change, so no alert). Rewards are the team's sparse return (20 a dish).
Writes results/family_sets_1103/single_kitchen/<method>/<plan>/<set>.json: per pair "i-j", per episode, the six
stretches' scores and the kitchen letters; --summarize writes single_kitchen/summary.json and summary.md (per method,
plan and SP / XP: the mean over the six sets, 95 % t interval over seeds (SP) or ordered seed pairs (XP)).
    JAX_PLATFORMS=cpu PYTHONPATH=. python results/family_sets_1103/scripts/single_kitchen_eval.py \\
        --method ippo --set split_2_family --plan train_test [--budget 15m|30m-rooms] [--source local --saves <folder>]
    python results/family_sets_1103/scripts/single_kitchen_eval.py --summarize [--budget 15m|30m-rooms]
Checkpoints: --source wandb (default) takes each run's final-checkpoint artifact from
overcooked-v3-palette-1103-alert-20-single-train (run names single_<m>_rnn_<set>_<K>_seed<k>, FCP with fcp- in front);
--source local reads <saves>/<m>/<K>/palette_pool_all_rnn_<set>[_fcp]_seed<k>/ (the training machine's own copies).
--record (11-26, user: the specialist in the behaviour analysis, as SP / XP are): the same episodes and pairs, and per
step what behavior_rollouts.py keeps (pos, dir, inv, phase, static, items, reward, action; pairs, pair_type,
phase_names; no warn -- the specialists get no alert), into data/behavior/alert-20/single_<method>/<plan>/<set>.npz
(alert-20: the condition the pooled runs it is set beside were trained with), beside the score JSON.
    PYTHONPATH=. python results/family_sets_1103/scripts/single_kitchen_eval.py --budget 30m-rooms --method ippo \\
        --set split_2_family --plan train_test --record"""
import argparse
import json
import sys
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import yaml

sys.path.insert(0, "baselines/Eval")
from eval_wandb_crossplay_overcooked_v3 import (  # noqa: E402
    _policy_config,
    assert_architecture_matches,
    resolve_vmap_checkpoint,
    select_final_artifact,
)
import jaxmarl  # noqa: E402
from baselines.IPPO.ippo_overcooked_v3 import ActorCriticRNN, ScannedRNN  # noqa: E402
from baselines.common import e3t_partner_prediction as e3p  # noqa: E402
from jaxmarl._env import load_project_env  # noqa: E402
from jaxmarl.wrappers.baselines import load_params  # noqa: E402

OUT = Path("results/family_sets_1103/single_kitchen")
PROJECT = "cilab-overcooked/overcooked-v3-palette-1103-alert-20-single-train"
# --budget 15m (11-25, user: half the steps, one cook per room at the start): the runs of ...-single15m-train (kinds
# skp15 / skfb15 / ske15), results under single_kitchen_15m/, local checkpoints under saves/palette_1103_single15m.
BUDGETS = {"30m": (OUT, PROJECT, "saves/palette_1103_single/alert-20"),
           "15m": (Path("results/family_sets_1103/single_kitchen_15m"),
                   "cilab-overcooked/overcooked-v3-palette-1103-alert-20-single15m-train",
                   "saves/palette_1103_single15m/alert-20"),
           # 11-25 (user: back to 3e7 steps, every method the same, with the room starts): ...-single30m-train (kinds
           # skp30 / skfb30 / ske30), results under single_kitchen_30m/
           "30m-rooms": (Path("results/family_sets_1103/single_kitchen_30m"),
                         "cilab-overcooked/overcooked-v3-palette-1103-alert-20-single30m-train",
                         "saves/palette_1103_single30m/alert-20")}
# With 30m-rooms, a run missing there is taken from the first 30M round (...-single-train, same steps and settings, no
# room starts) unless its kitchen is one whose spawn the room starts change: IPPO seed 0 of every other kitchen ran there.
FALLBACK = {"30m-rooms": "cilab-overcooked/overcooked-v3-palette-1103-alert-20-single-train"}
ROOM_CHANGED = (("split_2_family", "B"), ("split_2_family", "G"))
SETS = ("split_2_family", "split_3_family", "outage_2_family", "outage_3_family", "distance_2_family", "distance_3_family")
PLANS = ("train", "train_test", "test", "all", "single")  # 11-26: "all" visits B-G evenly (layout_pools.palette_plan)
# 11-27 "single" (user: "sk의 각각이 학습한 맵 단일에서의 평가는 잘 되는지"): each kitchen's specialists on their own
# kitchen alone, as trained (evaluate_single)
KITCHENS = "ABCDEFG"
# method -> (run name prefix, checkpoint folder suffix)
METHODS = {"ippo": ("single_ippo_rnn", ""), "fcp": ("fcp-single_fcp_rnn", "_fcp"), "e3t": ("single_e3t_rnn", "_fcp")}
PERIOD, MAX_STEPS = 75, 450
BEHAVIOR = Path("results/family_sets_1103/data/behavior")  # --record (behavior_rollouts.py's folder)
FALLBACK_PROJECT = None
STOCHASTIC = True  # 11-27 (user: every evaluation samples): sampled actions unless --greedy


def checkpoint(method, set_, kitchen, seed, source, saves, runs):
    """(params, run config) of one specialist."""
    if source == "local":
        folder = Path(saves, method, kitchen, f"palette_pool_all_rnn_{set_}{METHODS[method][1]}_seed{seed}")
        path = resolve_vmap_checkpoint(folder, 0)
        config = yaml.safe_load(next(folder.glob("*_config.yaml")).read_text())
    else:
        name = f"{METHODS[method][0]}_{set_}_{kitchen}_seed{seed}"
        if name not in runs:
            raise FileNotFoundError(f"no finished run {name} in {PROJECT} (or {FALLBACK_PROJECT})")
        run = runs[name]
        art = select_final_artifact(run, "final")
        root = Path("evaluation/overcooked_v3/wandb_artifacts", run.id, art.name.replace(":", "-"))
        path = resolve_vmap_checkpoint(art.download(root=str(root)), 0)
        config = dict(run.config)
    params = load_params(path)
    assert_architecture_matches(_policy_config(config), params, str(path))
    if e3p.enabled(config) or e3p.CHECKPOINT_KEY in params:  # 11-27: no specialist trains the E3T predictor
        raise NotImplementedError(f"{path}: specialists with E3T partner prediction are not supported here")
    return params, config


def snap(state):
    """11-26 (--record): one step of what behavior_rollouts.py keeps (agent x, y; facing; inventory; phase; grid
    channels 0 and 1)."""
    return {"pos": jnp.stack([state.agents.pos.x.reshape(-1), state.agents.pos.y.reshape(-1)], -1),
            "dir": state.agents.dir.reshape(-1), "inv": state.agents.inventory.reshape(-1), "phase": state.layout_index,
            "static": state.grid[:, :, 0].astype(jnp.uint8), "items": state.grid[:, :, 1].astype(jnp.int16)}


def finished_runs(source):
    """name -> finished run of PROJECT (and of FALLBACK_PROJECT where PROJECT lacks it, not the room-changed kitchens)."""
    runs = {}
    if source == "wandb":
        import wandb

        api = wandb.Api(timeout=120)
        runs = {r.name: r for r in api.runs(PROJECT, per_page=500) if r.state == "finished"}
        if FALLBACK_PROJECT:
            for r in api.runs(FALLBACK_PROJECT, per_page=500):
                if (r.state == "finished" and r.name not in runs
                        and not any(f"_{s}_{k}_seed" in r.name for s, k in ROOM_CHANGED)):
                    runs[r.name] = r
    return runs


def evaluate_single(method, set_, seeds, source, saves, episodes):
    """11-27: {kitchen: {pair "i-j": episode scores}} -- each kitchen's specialists on that kitchen alone for the whole
    episode, in the env they were trained in (the run's own ENV_KWARGS: pool_single_kitchen, room starts, 450 steps),
    greedy actions, reset keys split from PRNGKey(0); both seats from seed i and j (SP i = j, XP every ordered pair)."""
    runs = finished_runs(source)

    def specialists(kitchen):
        params, configs = {}, {}
        for seed in seeds:
            params[seed], configs[seed] = checkpoint(method, set_, kitchen, seed, source, saves, runs)
        return params, configs[seeds[0]], dict(configs[seeds[0]]["ENV_KWARGS"])

    return play_single(specialists, f"{method} {set_}", seeds, episodes, STOCHASTIC)


def evaluate_pooled(method, set_, seeds, episodes):
    """11-27 (user: "각각 단일 평가 결과 ippo랑 sk"): the same method trained on every kitchen (A + B-G; partner_eval.py
    METHODS rnn-full / e3t-full) on each kitchen alone, in the specialists' env of that kitchen (its own ENV_KWARGS with
    pool_single_kitchen = the kitchen and the room starts), greedy; SP every seed, XP every ordered pair of seeds."""
    import wandb
    from partner_eval import runs_of

    api = wandb.Api(timeout=120)
    runs = {k: r for k, r in runs_of(api, "alert-20", method, set_).items() if k in seeds}
    params, config = {}, None
    for seed, run in runs.items():
        art = select_final_artifact(run, "final")
        root = Path("evaluation/overcooked_v3/wandb_artifacts", run.id, art.name.replace(":", "-"))
        path = resolve_vmap_checkpoint(art.download(root=str(root)), 0)
        params[seed] = load_params(path); config = dict(run.config)
        assert_architecture_matches(_policy_config(config), params[seed], str(path))
    kwargs = dict(config["ENV_KWARGS"])

    def pooled(kitchen):
        return params, config, {**kwargs, "pool_single_kitchen": kitchen, "pool_single_room_starts": True}

    return play_single(pooled, f"{method} {set_}", sorted(runs), episodes, STOCHASTIC)


def play_single(provider, label, seeds, episodes=2, stochastic=False):
    """{kitchen: {"i-j": episode scores}}: provider(kitchen) -> ({seed: params}, run config, env kwargs). 11-27
    stochastic: actions sampled from the policy (the E3T paper's evaluation) instead of greedy, keys from the step key."""
    out = {}
    for kitchen in KITCHENS:
        params, config, env_kwargs = provider(kitchen)
        env = jaxmarl.make("overcooked_v3", **env_kwargs)
        policy_config = _policy_config(config)
        network = ActorCriticRNN(env.action_space(env.agents[0]).n, config=policy_config)
        hidden_size = policy_config["GRU_HIDDEN_DIM"]
        stacked = jax.tree.map(lambda *v: jnp.stack(v), *[params[s] for s in seeds])
        # 11-27: E3T with partner prediction (the pooled e3tp runs): each seat predicts the other from its own history
        # of (own observation, partner action) pairs, fresh at the reset (first observation repeated, stay)
        predicting = e3p.enabled(config)
        for s in seeds:
            e3p.check_checkpoint(config, params[s], f"seed {s}")
        predictor = e3p.PartnerPredictor()

        def episode(seat_seeds, key):
            obs, state = env.reset(key)
            hidden = jnp.zeros((2, 1, hidden_size))
            history = e3p.fresh_history(jnp.stack([obs[a] for a in env.agents]).astype(jnp.float32))

            def step(carry, t):
                obs, state, hidden, history = carry
                actions, new_hidden = [], []
                own = jnp.stack([obs[a] for a in env.agents]).astype(jnp.float32)
                for seat in range(2):
                    p = jax.tree.map(lambda x: x[seat_seeds[seat]], stacked)
                    x = (obs[env.agents[seat]][None, None], jnp.zeros((1, 1), bool))
                    if predicting:
                        p, predictor_params = e3p.split_checkpoint(p)
                        partner = e3p.predict(predictor, predictor_params, history[0][seat:seat + 1],
                                              history[1][seat:seat + 1], own[seat:seat + 1])
                        x = (*x, partner[None])
                    h, pi, _ = network.apply(p, hidden[seat], x)
                    act = pi.sample(seed=jax.random.fold_in(jax.random.fold_in(key, t), seat + 1))[0, 0] if stochastic else pi.mode()[0, 0]
                    actions.append(act); new_hidden.append(h)
                if predicting:
                    history = e3p.push_history(*history, own, jnp.stack(actions)[::-1])
                obs, state, reward, _, _ = env.step_env(jax.random.fold_in(key, t), state,
                                                        {a: actions[i] for i, a in enumerate(env.agents)})
                return (obs, state, jnp.stack(new_hidden), history), reward[env.agents[0]]

            _, rewards = jax.lax.scan(step, (obs, state, hidden, history), jnp.arange(MAX_STEPS))
            return rewards.sum()

        run = jax.jit(jax.vmap(episode, in_axes=(None, 0)))
        keys = jax.random.split(jax.random.PRNGKey(0), episodes)
        out[kitchen] = {}
        for i in range(len(seeds)):
            for j in range(len(seeds)):
                out[kitchen][f"{seeds[i]}-{seeds[j]}"] = np.asarray(run(jnp.asarray([i, j]), keys)).round(3).tolist()
        sp = np.mean([np.mean(v) for p, v in out[kitchen].items() if p.split("-")[0] == p.split("-")[1]])
        xp = np.mean([np.mean(v) for p, v in out[kitchen].items() if p.split("-")[0] != p.split("-")[1]])
        print(f"{label} single kitchen {kitchen}: SP {sp:.1f} XP {xp:.1f}", flush=True)
    return out


def evaluate(method, set_, plan, seeds, source, saves, episodes, record=False, stochastic=False):
    """{pair "i-j": stretch scores and kitchens}, and with record the per-step records of every pair (else None)."""
    runs = finished_runs(source)
    table = {}  # (kitchen, seed) -> params
    config = None
    for kitchen in KITCHENS:
        for seed in seeds:
            table[kitchen, seed], config = checkpoint(method, set_, kitchen, seed, source, saves, runs)
    env_kwargs = dict(config.get("ENV_KWARGS") or {})
    env = jaxmarl.make(
        "overcooked_v3", layout="palette_pool_all", pool_maps=set_, pool_episode_plan=plan, pool_original_first_only=True,
        layout_mode="periodic_schedule", schedule_period=PERIOD, max_steps=MAX_STEPS, random_agent_positions=False,
        transition_observer="none", transition_alert_scope="every",
        transition_warning_steps=int(env_kwargs.get("transition_warning_steps", 20)),
        transition_countdown_scale=int(env_kwargs.get("transition_countdown_scale", 20)),
        include_transition_countdown=True, include_layout_change_mask=True,
    )
    # the kitchen letter of each flat phase of the pool
    letters = jnp.asarray([KITCHENS.index(p.name.split(":")[1]) for p in env.dynamic_layout.phases], dtype=jnp.int32)
    policy_config = _policy_config(config)
    network = ActorCriticRNN(env.action_space(env.agents[0]).n, config=policy_config)
    hidden_size = policy_config["GRU_HIDDEN_DIM"]
    # params stacked [kitchen, seed index]
    stacked = jax.tree.map(lambda *v: jnp.stack(v).reshape((len(KITCHENS), len(seeds)) + v[0].shape),
                           *[table[k, s] for k in KITCHENS for s in seeds])

    def episode(seat_seeds, k, record=False):
        obs, state = env.reset(jax.random.PRNGKey(0), episode=k)
        hidden = jnp.zeros((2, 1, hidden_size))

        def step(carry, t):
            obs, state, hidden, previous = carry
            letter = letters[state.layout_index]
            switched = state.layout_index != previous  # first step in a new kitchen: fresh recurrent state
            actions, new_hidden = [], []
            for seat in range(2):
                params = jax.tree.map(lambda p: p[letter, seat_seeds[seat]], stacked)
                h, pi, _ = network.apply(params, hidden[seat], (obs[env.agents[seat]][None, None], switched[None, None]))
                # 11-27: sampled unless --greedy; keys from the episode, step and seat
                act_key = jax.random.fold_in(jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(2), k), t), seat)
                actions.append(pi.sample(seed=act_key)[0, 0] if stochastic else pi.mode()[0, 0]); new_hidden.append(h)
            obs, next_state, reward, _, _ = env.step_env(jax.random.fold_in(jax.random.PRNGKey(1), t), state,
                                                         {a: actions[i] for i, a in enumerate(env.agents)})
            ys = (reward[env.agents[0]], letter)
            if record:  # 11-26: the state after the step and the actions taken
                ys += (snap(next_state), jnp.stack(actions))
            return (obs, next_state, jnp.stack(new_hidden), state.layout_index), ys

        _, ys = jax.lax.scan(step, (obs, state, hidden, state.layout_index), jnp.arange(MAX_STEPS))
        rewards, kitchen = ys[:2]
        if not record:
            return rewards.reshape(-1, PERIOD).sum(1), kitchen[::PERIOD]
        first = snap(state)
        trace = {key: jnp.concatenate([first[key][None], v]) for key, v in ys[2].items()}  # T + 1 states
        trace.update(reward=rewards, action=ys[3])
        return rewards.reshape(-1, PERIOD).sum(1), kitchen[::PERIOD], trace

    run_pair = jax.jit(jax.vmap(partial(episode, record=record), in_axes=(None, 0)))
    out, rec = {}, None
    if record:
        rec = {k: [] for k in ("pos", "dir", "inv", "phase", "static", "items", "reward", "action")}
        rec.update(pairs=[], pair_type=[], phase_names=[p.name for p in env.dynamic_layout.phases])
    for i in range(len(seeds)):
        for j in range(len(seeds)):
            scores, kitchens, *trace = run_pair(jnp.asarray([i, j]), jnp.arange(episodes))
            out[f"{seeds[i]}-{seeds[j]}"] = {"stretch_scores": np.asarray(scores).round(3).tolist(),
                                             "kitchens": ["".join(KITCHENS[int(x)] for x in row) for row in np.asarray(kitchens)]}
            print(f"{method} {set_} {plan} seats {seeds[i]}-{seeds[j]}: mean {float(np.asarray(scores).sum(1).mean()):.1f}", flush=True)
            if record:
                for key, v in trace[0].items():
                    rec[key].append(np.asarray(v))
                rec["pairs"].append((seeds[i], seeds[j])); rec["pair_type"].append("SP" if i == j else "XP")
    return out, rec


def interval(values):
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return float(values.mean()), float("nan")
    from scipy import stats

    return float(values.mean()), float(stats.t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values)))


def summarize():
    rows, lines = [], ["| method | plan | mode | mean team score (6 sets) | 95 % CI | n | sets |", "|---|---|---|---|---|---|---|"]
    for method in METHODS:
        for plan in PLANS + tuple(f"{p}_sampled" for p in PLANS):  # 11-27: the sampled evaluations beside
            if plan in ("single", "single_sampled"):  # 11-27: per kitchen, not per plan episode (evaluate_single)
                continue
            files = {s: OUT / method / plan / f"{s}.json" for s in SETS}
            have = {s: json.loads(f.read_text())["pairs"] for s, f in files.items() if f.exists()}
            if not have:
                continue
            for mode in ("SP", "XP"):
                # per seed (SP) or ordered seed pair (XP): the episode mean, averaged over the sets that have it
                per = {}
                for pairs in have.values():
                    for pair, d in pairs.items():
                        i, j = pair.split("-")
                        if (i == j) == (mode == "SP"):
                            per.setdefault(pair, []).append(np.sum(d["stretch_scores"], axis=1).mean())
                if not per:
                    continue
                mean, half = interval([np.mean(v) for v in per.values()])
                stretch = np.mean([np.mean(d["stretch_scores"], axis=0) for pairs in have.values()
                                   for pair, d in pairs.items() if (pair.split("-")[0] == pair.split("-")[1]) == (mode == "SP")], axis=0)
                rows.append({"method": method, "plan": plan, "mode": mode, "mean": mean, "ci95": half, "n": len(per),
                             "sets": sorted(have), "per_stretch_mean": stretch.round(2).tolist()})
                lines.append(f"| {method} | {plan} | {mode} | {mean:.1f} | ±{half:.1f} | {len(per)} | {len(have)} |")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(rows, indent=1))
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=METHODS); ap.add_argument("--set", choices=SETS); ap.add_argument("--plan", choices=PLANS)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4]); ap.add_argument("--episodes", type=int, default=24)
    ap.add_argument("--source", choices=("wandb", "local"), default="wandb")
    ap.add_argument("--saves", default=None)
    ap.add_argument("--budget", choices=BUDGETS, default="30m")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--out", default=None, help="11-25: another result folder (e.g. a first look with fewer seeds)")
    ap.add_argument("--record", action="store_true", help="11-26: per-step records for the behaviour analysis")
    # 11-27 (user: every evaluation samples): sampled actions are the default; --greedy plays the most likely action
    # (the mode before 11-27); --stochastic is accepted and changes nothing. Sampled results go to <plan>_sampled/
    # (--plan single: single_sampled/, as before), greedy ones to <plan>/.
    ap.add_argument("--stochastic", action="store_true", help="kept for old commands: sampling is the default")
    ap.add_argument("--greedy", action="store_true", help="the most likely action instead of sampling")
    ap.add_argument("--pooled", default=None,
                    choices=("rnn-full", "e3t-full", "e3tp00-full", "e3tp01-full", "e3tp03-full", "e3tp05-full"),
                    help="11-27, with --plan single: the method trained on every kitchen instead of the specialists")
    a = ap.parse_args()
    a.stochastic = not a.greedy
    global OUT, PROJECT, FALLBACK_PROJECT, STOCHASTIC
    OUT, PROJECT, saves = BUDGETS[a.budget]
    OUT = Path(a.out) if a.out else OUT
    FALLBACK_PROJECT = FALLBACK.get(a.budget)
    a.saves = a.saves or saves
    if a.summarize:
        return summarize()
    load_project_env()
    if a.plan == "single":  # 11-27: each kitchen's specialists (or --pooled: the all-kitchen runs) on that kitchen alone
        STOCHASTIC = a.stochastic
        out = OUT / (f"pooled_{a.pooled}" if a.pooled else a.method) / ("single_sampled" if a.stochastic else "single") / f"{a.set}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        kitchens = (evaluate_pooled(a.pooled, a.set, a.seeds, a.episodes) if a.pooled
                    else evaluate_single(a.method, a.set, a.seeds, a.source, a.saves, a.episodes))
        out.write_text(json.dumps({"method": a.method, "set": a.set, "plan": "single", "stochastic": a.stochastic, "seeds": a.seeds,
                                   "episodes": a.episodes, "kitchens": kitchens}, indent=1))
        print("wrote", out)
        return
    pairs, rec = evaluate(a.method, a.set, a.plan, a.seeds, a.source, a.saves, a.episodes, record=a.record,
                          stochastic=a.stochastic)
    folder = f"{a.plan}_sampled" if a.stochastic else a.plan
    if a.record:  # 11-26: the records of the same pairs and episodes, beside the scores
        out = BEHAVIOR / "alert-20" / f"single_{a.method}" / folder / f"{a.set}.npz"
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, **{k: np.asarray(v) for k, v in rec.items()}, stochastic=np.asarray(a.stochastic))
        print("wrote", out)
    out = OUT / a.method / folder / f"{a.set}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"method": a.method, "set": a.set, "plan": a.plan, "stochastic": a.stochastic,
                               "seeds": a.seeds, "episodes": a.episodes,
                               "period": PERIOD, "hidden_reset_at_change": True, "alert_channels": "zero",
                               "pairs": pairs}, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
