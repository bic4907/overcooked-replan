"""A policy with H0 / BR, one episode, as a GIF (11-17, user: Blackout 2 is asymmetric -- look at the policy in each
seat). Same harness as planner_eval.py (the fixed episodes of the plan, the GREEDY options of the set, H0 staying with
p 0.5); one GIF per seat: the policy in seat `seat`, the scripted partner in the other. No W&B run is made.
    PYTHONPATH=. JAX_PLATFORMS=cpu python results/family_sets_1103/scripts/planner_video.py --method rnn \
        --set outage_3_family --seed 0 --episode 0 --out results/family_sets_1103/videos"""
import argparse, os, sys
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import wandb
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(__file__))
from planner_eval import (STAY, SET_OF, ScannedRNN, load_params, load_project_env, make_controller,  # noqa: E402
                          prepare_crossplay_runtime, resolve_vmap_checkpoint, runs_of, select_final_artifact, PoolSim)
from jaxmarl.viz.overcooked_v3_visualizer import OvercookedV3Visualizer  # noqa: E402


def main():
    load_project_env()
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="rnn"); ap.add_argument("--partner", default="h0", choices=["h0", "br"])
    ap.add_argument("--cond", default="alert-20"); ap.add_argument("--set", default="outage_3_family")
    ap.add_argument("--plan", default="train_test"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episode", type=int, default=0); ap.add_argument("--max-steps", type=int, default=450)
    ap.add_argument("--out", default="results/family_sets_1103/videos")
    # 11-27 (user: every evaluation samples): the policy samples its actions unless --greedy (the mode before 11-27);
    # --stochastic is accepted and changes nothing; a greedy GIF's name ends in _greedy
    ap.add_argument("--greedy", action="store_true"); ap.add_argument("--stochastic", action="store_true")
    a = ap.parse_args()
    runs = runs_of(wandb.Api(timeout=120), a.cond, a.method, a.set)
    r = runs[a.seed]
    cfg = dict(r.config)
    cfg["ENV_KWARGS"] = {**(cfg.get("ENV_KWARGS") or {}), "pool_original_first_only": True, "pool_episode_plan": a.plan}
    rt = prepare_crossplay_runtime((cfg, cfg), SimpleNamespace(layout="palette_pool_all", max_steps=a.max_steps, stochastic=not a.greedy))
    env = rt.env; sim = PoolSim(env); layout = SET_OF[a.set]
    art = select_final_artifact(r, "final")
    root = Path("evaluation/overcooked_v3/wandb_artifacts", r.id, art.name.replace(":", "-"))
    params = load_params(resolve_vmap_checkpoint(art.download(root=str(root)), 0))
    vis = OvercookedV3Visualizer(tile_size=48, countdown_numbers=False)
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", 14)
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(0)
    for seat in (0, 1):
        key = jax.random.PRNGKey(0)
        for _ in range(a.episode + 1):  # the same reset key as planner_eval for this episode index
            key, rk = jax.random.split(key)
        obs, state = env.reset(rk, episode=a.episode)
        ctrl = make_controller(sim, layout, a.plan); ctrl.reset(sim.observe(sim.from_jax(state)))
        hidden = rt.initial_hidden()  # 11-27: an E3T predicting seat's history too
        done = jnp.zeros((env.num_agents,), bool); ret = 0.0; frames = []
        for t in range(a.max_steps):
            img = Image.fromarray(np.asarray(vis._render_frame(state)).astype(np.uint8))
            canvas = Image.new("RGB", (img.width, img.height + 22), (255, 255, 255)); canvas.paste(img, (0, 22))
            ImageDraw.Draw(canvas).text((4, 3), f"{a.method} seed {a.seed} in seat {seat} ({'left' if seat == 0 else 'right'}), "
                                        f"{a.partner} in seat {1 - seat}  t={t}  return={ret:.0f}", fill=(0, 0, 0), font=font)
            frames.append(canvas)
            key, ak, sk = jax.random.split(key, 3)
            plan_acts = [int(x) for x in ctrl.act(sim.observe(sim.from_jax(state)))]
            obs_b = jnp.stack([obs[ag] for ag in env.agents])[jnp.newaxis]
            hidden, act = rt.policy((params, params), hidden, obs_b, done[jnp.newaxis], ak)
            act = act.squeeze(0); p = 1 - seat
            act = act.at[p].set(STAY if (a.partner == "h0" and rng.random() < 0.5) else plan_acts[p])
            hidden = rt.observe(hidden, act)  # the E3T predictor sees the planner's real action
            obs, state, rew, d, _ = rt.env_step(sk, state, {ag: act[i] for i, ag in enumerate(env.agents)})
            ret += float(rew[env.agents[0]]); done = jnp.asarray([d[ag] for ag in env.agents])
            if bool(d["__all__"]):
                break
        f = os.path.join(a.out, f"{a.method}_s{a.seed}_{a.partner}_{a.set.replace('_family', '')}_ep{a.episode}_seat{seat}{'_greedy' if a.greedy else ''}.gif")
        frames[0].save(f, save_all=True, append_images=frames[1:], duration=120, loop=0)
        print(f"seat {seat}: return {ret:.0f}, {len(frames)} frames -> {f}", flush=True)


if __name__ == "__main__":
    main()
