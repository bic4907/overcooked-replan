"""One GIF per (setting, map) of the oracle, played on the JAX env.

    JAX_PLATFORMS=cpu PYTHONPATH=. python -m baselines.Planner.v2.gif --config final2 --name final2 --workers 4

For each cell the episode (test key PRNGKey(1000 + i)) whose return is closest
to that cell's mean in ``outputs/oracle/results.jsonl`` (run ``--name``) is
replayed on the JAX env (p100: episode 0, all episodes are the same). Frames
are drawn with the repo's OvercookedV3Visualizer exactly as
``baselines/Eval/eval_wandb_crossplay_overcooked_v3.py`` draws its videos
(alert lamp for the window scope, the lamp lit from the alert the cooks are
shown), saved as an MP4, turned into a GIF with
``ffmpeg -nostdin ... fps=10, palettegen max_colors=64 / paletteuse``, and
the MP4 removed. Output: ``outputs/gifs/oracle/<map>/<label>.gif``.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from baselines.Planner.v2.settings import MAPS, SETTINGS

LABELS = {"p01": "p01_1pct", "p02": "p02_2pct", "p04": "p04_4pct", "p10": "p10_10pct", "p100": "p100_100pct"}
OUT = Path("outputs/gifs/oracle")


def pick_episode(name, setting, layout, path="outputs/oracle/results.jsonl"):
    scores = None
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        if r.get("name") == name and r["setting"] == setting and r["map"] == layout and r.get("base", 1000) == 1000:
            scores = r["scores"]
    if scores is None:
        raise SystemExit(f"no results for {name} {setting} {layout}")
    mean = float(np.mean(scores))
    if setting == "p100":
        return 0, scores[0], mean
    i = int(np.argmin([abs(s - mean) for s in scores]))
    return i, scores[i], mean


def make_gif(job):
    layout, setting, config, name = job
    import jax
    import jax.numpy as jnp

    from baselines.Planner.v2.configs import options
    from baselines.Planner.v2.controllers import build
    from baselines.Planner.v2.settings import make_env
    from baselines.Planner.v2.sim import Sim
    from jaxmarl.environments.overcooked_v3.common import OvercookedActionsEnum
    from jaxmarl.viz.overcooked_v3_visualizer import OvercookedV3Visualizer

    episode, expected, mean = pick_episode(name, setting, layout)
    env = make_env(layout, setting)
    sim = Sim(env)
    step = jax.jit(env.step_env)
    _, state = env.reset(jax.random.PRNGKey(1000 + episode))
    ctrl = build("oracle", sim, **options(config, layout, setting))
    obs = sim.observe(sim.from_jax(state))
    ctrl.reset(obs)
    states = [state]
    captions = ["step=0 score=0 actions=-/-"]
    total = 0.0
    for t in range(env.max_steps):
        acts = ctrl.act(obs)
        _, state, reward, done, _ = step(jax.random.PRNGKey(t), state,
                                         {"agent_0": int(acts[0]), "agent_1": int(acts[1])})
        total += float(reward["agent_0"])
        states.append(state)
        names = [OvercookedActionsEnum(int(a)).name for a in acts]
        captions.append(f"step={t + 1} score={total:g} actions={names[0]}/{names[1]}")
        obs = sim.observe(sim.from_jax(state))
        if bool(done["__all__"]):
            break

    scope = getattr(env, "transition_alert_scope", "every")
    visualizer = OvercookedV3Visualizer(
        tile_size=24,
        seconds_per_step=1.0 / 10,
        transition_warning_steps=env.transition_warning_steps,
        countdown_numbers=scope == "every",
        alert_lamp=scope in ("once", "window"),
    )
    if scope in ("once", "window"):
        states = [
            s.replace(
                steps_until_layout_change=jnp.where(
                    env.scope_alert_active(s.step, s.schedule_ends), env.transition_warning_steps, 0
                ).astype(s.steps_until_layout_change.dtype),
                layout_change_mask=s.layout_change_mask & env.scope_alert_active(s.step, s.schedule_ends),
            )
            for s in states
        ]
    out = OUT / layout / f"{LABELS[setting]}.gif"
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        mp4 = os.path.join(tmp, "episode.mp4")
        visualizer.save_video(states, filename=mp4, agent_view_size=env.agent_view_size, captions=captions,
                              fps=10, quality=5)
        subprocess.run(
            ["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-i", mp4, "-vf",
             "fps=10,split[s0][s1];[s0]palettegen=max_colors=64[p];[s1][p]paletteuse", str(out)],
            check=True,
        )
    return layout, setting, episode, total, expected, mean, str(out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="final2")
    p.add_argument("--name", default="final2")
    p.add_argument("--maps", nargs="+", default=MAPS)
    p.add_argument("--settings", nargs="+", default=list(SETTINGS))
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args(argv)
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    jobs = [(m, s, args.config, args.name) for s in args.settings for m in args.maps]
    rows = []
    with mp.get_context("spawn").Pool(min(4, args.workers)) as pool:
        for layout, setting, ep, total, expected, mean, out in pool.imap_unordered(make_gif, jobs):
            flag = "" if abs(total - expected) < 1e-6 else f"  (sim said {expected:g})"
            print(f"{setting:5s} {layout:11s} episode {ep:2d} return {total:5.0f} mean {mean:6.1f}  {out}{flag}",
                  flush=True)
            rows.append(dict(setting=setting, map=layout, episode=ep, ret=total, mean=mean, gif=out))
    Path("outputs/oracle/gif_picks.json").write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
