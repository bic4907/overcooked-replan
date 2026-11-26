"""The single-kitchen IPPO specialists, one episode per set, as a GIF (11-26, user: 각 맵 sk 학습한거 gif 하나씩).
Plays as single_kitchen_eval.py does (--budget 30m-rooms, the same checkpoints and fallback): palette_pool_all, plan
train_test, the original kitchen only first, a change every 75 steps, 450 steps, no alert (transition_observer none, so
none is drawn either), greedy actions; in every stretch both seats are the specialists of THAT stretch's kitchen, with a
fresh recurrent state at each change. Seeds 0-0 (SP), episode 0 (reset(PRNGKey(0), episode=0), step keys
fold_in(PRNGKey(1), t)), so the score is the one of single_kitchen_30m/ippo/train_test/<set>.json, pair "0-0", episode 0
-- checked here and printed. Frames by OvercookedV3Visualizer.save_video (MP4), then ffmpeg -nostdin to a GIF (fps 10).
No W&B run is made (the API is only read and the final-checkpoint artifacts downloaded).
    JAX_PLATFORMS=cpu PYTHONPATH=. python results/family_sets_1103/scripts/single_kitchen_gif.py [--sets split_2_family ...]
Writes results/family_sets_1103/single_kitchen_figures/gif/<set>_sk_seed0_ep0.gif."""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import single_kitchen_eval as ske  # noqa: E402
from single_kitchen_eval import KITCHENS, MAX_STEPS, PERIOD, SETS, checkpoint, _policy_config  # noqa: E402
import jaxmarl  # noqa: E402
from baselines.IPPO.ippo_overcooked_v3 import ActorCriticRNN  # noqa: E402
from jaxmarl._env import load_project_env  # noqa: E402
from jaxmarl.viz.overcooked_v3_visualizer import OvercookedV3Visualizer  # noqa: E402

BUDGET = "30m-rooms"
OUT = Path("results/family_sets_1103/single_kitchen_figures/gif")


def runs_of():
    """The finished runs by name: the 30m-rooms project, then the first 30M round for what is missing there (not the
    kitchens whose spawn the room starts change) -- as single_kitchen_eval.evaluate."""
    import wandb

    api = wandb.Api(timeout=120)
    runs = {r.name: r for r in api.runs(ske.PROJECT, per_page=500) if r.state == "finished"}
    for r in api.runs(ske.FALLBACK_PROJECT, per_page=500):
        if r.state == "finished" and r.name not in runs and not any(f"_{s}_{k}_seed" in r.name for s, k in ske.ROOM_CHANGED):
            runs[r.name] = r
    return runs


def rollout(set_, seed, k, runs, plan="train_test"):
    """(env, the T + 1 states, the T team rewards, the kitchen letter index of each state) of one episode."""
    table, config = {}, None
    for kitchen in KITCHENS:
        table[kitchen], config = checkpoint("ippo", set_, kitchen, seed, "wandb", None, runs)
        print(f"  {kitchen}: {ske.METHODS['ippo'][0]}_{set_}_{kitchen}_seed{seed}", flush=True)
    env_kwargs = dict(config.get("ENV_KWARGS") or {})
    env = jaxmarl.make(
        "overcooked_v3", layout="palette_pool_all", pool_maps=set_, pool_episode_plan=plan, pool_original_first_only=True,
        layout_mode="periodic_schedule", schedule_period=PERIOD, max_steps=MAX_STEPS, random_agent_positions=False,
        transition_observer="none", transition_alert_scope="every",
        transition_warning_steps=int(env_kwargs.get("transition_warning_steps", 20)),
        transition_countdown_scale=int(env_kwargs.get("transition_countdown_scale", 20)),
        include_transition_countdown=True, include_layout_change_mask=True,
    )
    letters = jnp.asarray([KITCHENS.index(p.name.split(":")[1]) for p in env.dynamic_layout.phases], dtype=jnp.int32)
    policy_config = _policy_config(config)
    network = ActorCriticRNN(env.action_space(env.agents[0]).n, config=policy_config)
    hidden_size = policy_config["GRU_HIDDEN_DIM"]
    stacked = jax.tree.map(lambda *v: jnp.stack(v), *[table[kk] for kk in KITCHENS])  # [kitchen]

    @jax.jit
    def episode():
        obs, state = env.reset(jax.random.PRNGKey(0), episode=k)
        hidden = jnp.zeros((2, 1, hidden_size))

        def step(carry, t):  # single_kitchen_eval.evaluate's step, both seats the same seed, keeping the states
            obs, state, hidden, previous = carry
            letter = letters[state.layout_index]
            switched = state.layout_index != previous
            params = jax.tree.map(lambda p: p[letter], stacked)
            actions, new_hidden = [], []
            for seat in range(2):
                h, pi, _ = network.apply(params, hidden[seat], (obs[env.agents[seat]][None, None], switched[None, None]))
                actions.append(pi.mode()[0, 0]); new_hidden.append(h)
            obs, next_state, reward, _, _ = env.step_env(jax.random.fold_in(jax.random.PRNGKey(1), t), state,
                                                         {a: actions[i] for i, a in enumerate(env.agents)})
            return (obs, next_state, jnp.stack(new_hidden), state.layout_index), (next_state, reward[env.agents[0]])

        _, (states, rewards) = jax.lax.scan(step, (obs, state, hidden, state.layout_index), jnp.arange(MAX_STEPS))
        return state, states, rewards

    first, states, rewards = episode()
    states = [first] + [jax.tree.map(lambda v: v[t], states) for t in range(MAX_STEPS)]
    return env, states, np.asarray(rewards), np.asarray(letters)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=list(SETS), choices=SETS)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--tile", type=int, default=32); ap.add_argument("--fps", type=int, default=10)
    a = ap.parse_args()
    load_project_env()
    ske.OUT, ske.PROJECT, _ = ske.BUDGETS[BUDGET]
    ske.FALLBACK_PROJECT = ske.FALLBACK[BUDGET]
    runs = runs_of()
    OUT.mkdir(parents=True, exist_ok=True)
    for set_ in a.sets:
        print(set_, flush=True)
        env, states, rewards, letters = rollout(set_, a.seed, a.episode, runs)
        stretch = rewards.reshape(-1, PERIOD).sum(1)
        kitchens = "".join(KITCHENS[letters[int(s.layout_index)]] for s in states[:-1:PERIOD])
        ref = json.loads((ske.OUT / "ippo" / "train_test" / f"{set_}.json").read_text())["pairs"][f"{a.seed}-{a.seed}"]
        match = (np.allclose(stretch, ref["stretch_scores"][a.episode]) and kitchens == ref["kitchens"][a.episode])
        # the alert the policies were shown: none (as eval_wandb_crossplay_overcooked_v3 does for transition_observer none)
        drawn = [s.replace(steps_until_layout_change=jnp.zeros_like(s.steps_until_layout_change),
                           layout_change_mask=jnp.zeros_like(s.layout_change_mask)) for s in states]
        total = np.concatenate([[0.0], np.cumsum(rewards)])
        captions = []
        for t, s in enumerate(states):
            i = min(t, MAX_STEPS - 1) // PERIOD
            captions.append(f"SK IPPO seed {a.seed} x seed {a.seed} | {set_.replace('_family', '')} train_test ep {a.episode}\n"
                            f"stretch {i + 1}/6 kitchen {KITCHENS[letters[int(s.layout_index)]]} | t={t} | "
                            f"score {total[t]:.0f} (stretch {total[t] - total[i * PERIOD]:.0f})")
        vis = OvercookedV3Visualizer(tile_size=a.tile, seconds_per_step=1.0 / a.fps, countdown_numbers=False)
        gif = OUT / f"{set_}_sk_seed{a.seed}_ep{a.episode}.gif"
        with tempfile.TemporaryDirectory() as tmp:
            mp4 = Path(tmp, "episode.mp4")
            vis.save_video(drawn, filename=str(mp4), agent_view_size=env.agent_view_size, captions=captions, fps=a.fps, quality=8)
            subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-i", str(mp4), "-vf",
                            f"fps={a.fps},split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=none",
                            str(gif)], check=True)
        print(f"{set_}: kitchens {kitchens}, stretch scores {stretch.tolist()}, total {stretch.sum():.0f}; "
              f"single_kitchen_30m JSON pair {a.seed}-{a.seed} ep {a.episode}: {ref['stretch_scores'][a.episode]} "
              f"{ref['kitchens'][a.episode]} -> {'MATCH' if match else 'MISMATCH'}; {gif} ({gif.stat().st_size / 1e6:.1f} MB)",
              flush=True)


if __name__ == "__main__":
    main()
