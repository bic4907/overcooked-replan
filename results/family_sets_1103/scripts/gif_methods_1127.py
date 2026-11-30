"""One episode per set as a GIF (11-27, user: "평가 하는동안 gif 각 맵마다 뽑아줘"): the baselines trained on A + B-E, seed 0
with itself (SP), episode 0 of the plan train (A, then B-E), as the cross-play evaluation plays it -- E3T and IPPO with
sampled actions (11-27, user: every evaluation samples; --greedy: both greedy, scores_greedy.json). Each episode is played by eval_wandb_crossplay_overcooked_v3.py
(--episodes 1, --video, W&B off: no run is made), then ffmpeg -nostdin turns the MP4 into a GIF (fps 10). The greedy
score is checked against the cached evaluation (data/eval_cache/v1117/<m>/train/<set>, pair 0-0, episode 0).
    JAX_PLATFORMS=cpu PYTHONPATH=. python results/family_sets_1103/scripts/gif_methods_1127.py [--sets ...] [--jobs 2]
Writes results/family_sets_1103/behavior/gif_1127/<set>_<method>_<mode>.gif and scores.json."""
import argparse, gzip, json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))
from partner_eval import runs_of  # noqa: E402
from jaxmarl._env import load_project_env  # noqa: E402

SETS = ("split_2_family", "split_3_family", "outage_2_family", "outage_3_family", "distance_2_family", "distance_3_family")
OUT = Path("results/family_sets_1103/behavior/gif_1127")
CACHE = Path("results/family_sets_1103/data/eval_cache/v1117")
# 11-27 (user: every evaluation samples): both methods sampled by default; --greedy plays the greedy cases instead
CASES = {"sampled": (("e3t", "sampled"), ("rnn", "sampled")), "greedy": (("e3t", "greedy"), ("rnn", "greedy"))}
PROJECT = {"rnn": "overcooked-v3-palette-1103-alert-20-train", "e3t": "overcooked-v3-palette-1103-alert-20-e3t-train"}


def cached_score(m, s):
    """The greedy evaluation's team score of pair 0-0, episode 0 (None if not cached)."""
    f = CACHE / m / "train" / s / "agent_reward_episodes.json.gz"
    if not f.exists():
        return None
    for p in json.load(gzip.open(f)):
        if p["agent_0_seed"] == 0 and p["agent_1_seed"] == 0:
            return float(sum(p["agent_reward_episodes"][0]["individual_returns"].values()))  # the team's dishes x 20
    return None


def play(run_id, m, mode, s):
    stem = OUT / f"{s}_{'ippo' if m == 'rnn' else m}_{mode}"
    cmd = [sys.executable, "baselines/Eval/eval_wandb_crossplay_overcooked_v3.py", "--run-ids", run_id, run_id,
           "--source-project", PROJECT[m], "--entity", "cilab-overcooked", "--layout", "palette_pool_all",
           "--episodes", "1", "--max-steps", "450", "--wandb-mode", "disabled",
           "--env-override", "pool_original_first_only=true,pool_episode_plan=train",
           "--video", str(stem) + ".mp4", "--metrics-json", str(stem) + ".json"]
    if mode == "greedy":  # the evaluation script samples unless told otherwise (11-27)
        cmd.append("--greedy")
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        return stem.name, None, r.stderr[-400:]
    subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-i", str(stem) + ".mp4", "-vf",
                    "fps=10,scale=480:-1:flags=lanczos", str(stem) + ".gif"], check=True)
    metrics = json.load(open(str(stem) + ".json"))
    return stem.name, metrics, None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--sets", nargs="+", default=list(SETS)); ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--greedy", action="store_true", help="the greedy cases (11-27: sampled by default)")
    ap.add_argument("--stochastic", action="store_true", help="kept for old commands: sampling is the default")
    a = ap.parse_args()
    load_project_env()
    import wandb

    api = wandb.Api(timeout=120)
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = []
    for s in a.sets:
        for m, mode in CASES["greedy" if a.greedy else "sampled"]:
            runs = runs_of(api, "alert-20", m, s)
            tasks.append((runs[0].id, m, mode, s))
    with ThreadPoolExecutor(a.jobs) as pool:
        results = list(pool.map(lambda t: play(*t), tasks))
    report = {}
    for (rid, m, mode, s), (name, metrics, err) in zip(tasks, results):
        if err:
            print(f"{name}: FAILED {err}"); report[name] = {"error": err}; continue
        report[name] = {"run": rid, "score": metrics["eval/mean_return"],
                        "cached_greedy_ep0": cached_score(m, s) if mode == "greedy" else None}
        print(f"{name}: score {report[name]['score']}  cached greedy ep0 {report[name]['cached_greedy_ep0']}", flush=True)
    json.dump(report, open(OUT / ("scores_greedy.json" if a.greedy else "scores.json"), "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
