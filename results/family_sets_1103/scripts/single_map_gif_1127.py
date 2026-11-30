"""Each kitchen alone, as a GIF (11-27, user: single-map GIFs, every map): the single-kitchen specialists (IPPO and E3T,
--budget 30m-rooms, seed 0 with itself) on the kitchen they were trained on, 450 steps, greedy -- the episode
single_kitchen_eval.py --plan single plays (the run's own ENV_KWARGS, reset key split(PRNGKey(0), 2)[0], step keys
fold_in(key, t)), so its score is checked against single_kitchen_30m/<m>/single/<set>.json, pair 0-0, episode 0.
Frames by OvercookedV3Visualizer.save_video, then ffmpeg -nostdin to a GIF. No W&B run is made.
    JAX_PLATFORMS=cpu PYTHONPATH=. python results/family_sets_1103/scripts/single_map_gif_1127.py --method e3t --set split_2_family
Writes results/family_sets_1103/single_kitchen_figures/gif_single/<set>/<method>/<kitchen>.gif (greedy runs: <method>_greedy)."""
import argparse, json, os, subprocess, sys, tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import single_kitchen_eval as ske  # noqa: E402
from single_kitchen_eval import KITCHENS, MAX_STEPS, SETS, checkpoint, _policy_config  # noqa: E402
import jaxmarl  # noqa: E402
from baselines.IPPO.ippo_overcooked_v3 import ActorCriticRNN  # noqa: E402
from jaxmarl._env import load_project_env  # noqa: E402
from jaxmarl.viz.overcooked_v3_visualizer import OvercookedV3Visualizer  # noqa: E402

OUT = Path("results/family_sets_1103/single_kitchen_figures/gif_single")
NAME = {"ippo": "IPPO", "e3t": "E3T"}


def rollout(method, set_, kitchen, runs, seed=0, stochastic=False, eval_episodes=2):
    """11-27: stochastic -- actions sampled as single_kitchen_eval.py --stochastic does (keys from the step key); the
    reset key is the evaluation's first, split(PRNGKey(0), its episode count)[0] (2 greedy, 4 sampled)."""
    params, config = checkpoint(method, set_, kitchen, seed, "wandb", None, runs)
    env = jaxmarl.make("overcooked_v3", **dict(config["ENV_KWARGS"]))
    pc = _policy_config(config)
    net = ActorCriticRNN(env.action_space(env.agents[0]).n, config=pc)
    key = jax.random.split(jax.random.PRNGKey(0), eval_episodes)[0]

    @jax.jit
    def episode():
        obs, state = env.reset(key)
        hidden = jnp.zeros((2, 1, pc["GRU_HIDDEN_DIM"]))

        def step(carry, t):
            obs, state, hidden = carry
            acts, nh = [], []
            for seat in range(2):
                h, pi, _ = net.apply(params, hidden[seat], (obs[env.agents[seat]][None, None], jnp.zeros((1, 1), bool)))
                act = pi.sample(seed=jax.random.fold_in(jax.random.fold_in(key, t), seat + 1))[0, 0] if stochastic else pi.mode()[0, 0]
                acts.append(act); nh.append(h)
            obs, nxt, r, _, _ = env.step_env(jax.random.fold_in(key, t), state, {a: acts[i] for i, a in enumerate(env.agents)})
            return (obs, nxt, jnp.stack(nh)), (nxt, r[env.agents[0]])

        _, (states, rewards) = jax.lax.scan(step, (obs, state, hidden), jnp.arange(MAX_STEPS))
        return state, states, rewards

    first, states, rewards = episode()
    states = [first] + [jax.tree.map(lambda v: v[t], states) for t in range(MAX_STEPS)]
    return env, states, np.asarray(rewards)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=NAME, required=True); ap.add_argument("--set", choices=SETS, required=True)
    ap.add_argument("--tile", type=int, default=32); ap.add_argument("--fps", type=int, default=10)
    # 11-27 (user: every evaluation samples): sampled actions (the sampled evaluation's episode 0) unless --greedy;
    # --stochastic is accepted and changes nothing
    ap.add_argument("--stochastic", action="store_true", help="kept for old commands: sampling is the default")
    ap.add_argument("--greedy", action="store_true", help="the most likely action (the greedy evaluation's episode 0)")
    a = ap.parse_args()
    a.stochastic = not a.greedy
    load_project_env()
    ske.OUT, ske.PROJECT, _ = ske.BUDGETS["30m-rooms"]; ske.FALLBACK_PROJECT = ske.FALLBACK["30m-rooms"]
    runs = ske.finished_runs("wandb")
    mode = "sampled" if a.stochastic else "greedy"
    ref_file = ske.OUT / a.method / ("single_sampled" if a.stochastic else "single") / f"{a.set}.json"
    ref_all = json.loads(ref_file.read_text())["kitchens"] if ref_file.exists() else None
    OUT.mkdir(parents=True, exist_ok=True)
    for kitchen in KITCHENS:
        env, states, rewards = rollout(a.method, a.set, kitchen, runs, stochastic=a.stochastic,
                                       eval_episodes=4 if a.stochastic else 2)
        total = np.concatenate([[0.0], np.cumsum(rewards)])
        ref = ref_all[kitchen]["0-0"][0] if ref_all else float("nan")
        match = abs(total[-1] - ref) < 1e-6
        drawn = [s.replace(steps_until_layout_change=jnp.zeros_like(s.steps_until_layout_change),
                           layout_change_mask=jnp.zeros_like(s.layout_change_mask)) for s in states]
        captions = [f"SK {NAME[a.method]} seed 0 x seed 0 | {a.set.replace('_family', '')} kitchen {kitchen} alone, {mode}\n"
                    f"t={t} | score {total[t]:.0f}" for t in range(len(states))]
        vis = OvercookedV3Visualizer(tile_size=a.tile, seconds_per_step=1.0 / a.fps, countdown_numbers=False)
        # 11-27 (user: one copy each, set -> method -> kitchen): <set>/<method>/<K>.gif
        tag = "" if a.stochastic else "_greedy"
        gif = OUT / a.set / f"{a.method}{tag}" / f"{kitchen}.gif"
        gif.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            mp4 = Path(tmp, "episode.mp4")
            vis.save_video(drawn, filename=str(mp4), agent_view_size=env.agent_view_size, captions=captions, fps=a.fps, quality=8)
            subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-i", str(mp4), "-vf",
                            f"fps={a.fps},split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=none",
                            str(gif)], check=True)
        print(f"{a.method} {mode} {a.set} {kitchen}: score {total[-1]:.0f}, single-map evaluation {ref:.0f} -> "
              f"{'MATCH' if match else ('no evaluation yet' if ref != ref else 'MISMATCH')}; {gif.name}", flush=True)


if __name__ == "__main__":
    main()
