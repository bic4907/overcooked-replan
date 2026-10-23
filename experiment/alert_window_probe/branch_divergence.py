"""Analysis 1: what the window alert changes, step by step after its onset.

For every (setting, kitchen, seed) the seed plays itself with the alert as
trained. At each alert onset of each episode the play branches: A keeps the
alert, B masks it for both seats from the onset on (same state, same hidden
states, same action and env keys). Recorded per step since the onset: both
branches' actions, the Jensen-Shannon divergence between the alert-visible
and the alert-masked policy on A's own states, rewards; per onset: action
divergence and JS over the window, return and deliveries in the window and
after the change. See probe_core.py and README.md.

    python experiment/alert_window_probe/branch_divergence.py --setting p04 --layout split_0

Writes <out>/<setting>_<layout>.jsonl, one row per onset.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_core as core  # noqa: E402


def run_cell(args, setting, layout):
    clock = core.timer()
    honeymoon, prob = core.SETTINGS[setting]
    out_path = Path(args.out) / f"{setting}_{layout}.jsonl"
    if args.skip_existing and out_path.exists():
        print(f"{setting} {layout}: {out_path} exists, skipped", flush=True)
        return
    policies = core.fetch_policies(setting, layout, args.seeds, args.entity, args.artifact_dir)
    if not policies:
        print(f"{setting} {layout}: no policies", flush=True)
        return
    _, _, config0, params0 = policies[0]
    env_vis, env_mask = core.make_envs(config0)
    network, pconf = core.make_network(env_vis, config0, params0)
    runner = core.Runner(env_vis, env_mask, network, pconf["GRU_HIDDEN_DIM"],
                         stochastic=not args.greedy, horizon=args.cap + args.post)
    episode_ids = list(range(args.episodes))
    keys = core.episode_keys(args.key_seed, episode_ids)
    rows = []
    for seed, run_id, config, params in policies:
        ep = runner.episodes(params, keys, False)
        returns = np.asarray(ep["rew"]).sum(1)
        meta = dict(
            analysis="divergence", setting=setting, honeymoon=honeymoon, change_prob=prob,
            layout=layout, seed=int(seed), run_id=run_id, stochastic=not args.greedy,
            cap=args.cap, post=args.post, key_seed=args.key_seed,
        )
        recs = core.run_onsets(runner, params, ep, honeymoon, meta, episode_ids,
                               args.max_onsets, args.cap, args.post, args.trace_episodes, args.key_seed)
        for r in recs:
            r["episode_return"] = float(returns[r["episode"]])
        rows += recs
        diff = [r["act_diff_window"] for r in recs if r["act_diff_window"] is not None]
        js = [r["js_shadow_window"] for r in recs if r["js_shadow_window"] is not None]
        print(
            f"  [{clock()}] {setting} {layout} seed {seed}: self-play return {returns.mean():.1f}, "
            f"{len(recs)} onsets, act-diff {np.mean(diff) if diff else float('nan'):.3f}, "
            f"JS {np.mean(js) if js else float('nan'):.4f}",
            flush=True,
        )
    core.write_jsonl(out_path, rows)
    print(f"{setting} {layout}: {len(rows)} rows -> {out_path} [{clock()}]", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    core.add_common_args(parser, core.ROOT / "outputs/alert_window_probe/divergence")
    args = parser.parse_args(argv)
    for setting in args.setting:
        for layout in args.layout:
            run_cell(args, setting, layout)


if __name__ == "__main__":
    main()
