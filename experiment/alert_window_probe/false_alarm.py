"""Analysis 2: the cost of a false alarm (evaluation only, no training).

The same self-play policies on an env built with cancel_layout_changes=True:
the bernoulli schedule and its window alerts run exactly as drawn, but the
kitchen never leaves its first phase, so every alert is a false alarm. Two
kinds of rows per (setting, kitchen, seed):

  kind="episode"  a whole episode played twice from the same reset with the
                  same keys, (A) alert visible, (B) alert masked for both
                  seats (transition_observer="none") throughout: return over
                  the episode and inside / outside the alert windows, and the
                  fraction of steps on which the joint action differs.
  kind="onset"    the branch probe of branch_divergence.py at every (fake)
                  alert onset of the A episode: per-step action divergence
                  and policy JS since the onset, return in the window and in
                  the steps after the alert switches off.

    python experiment/alert_window_probe/false_alarm.py --setting p04 --layout split_0

Writes <out>/<setting>_<layout>.jsonl.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_core as core  # noqa: E402


def episode_rows(meta, ep_a, ep_b, honeymoon, max_steps, episode_ids):
    rows = []
    rew_a, rew_b = np.asarray(ep_a["rew"]), np.asarray(ep_b["rew"])
    alert = np.asarray(ep_a["alert"]).astype(bool)
    diff = (np.asarray(ep_a["act"]) != np.asarray(ep_b["act"])).any(-1)
    for e, eid in enumerate(episode_ids):
        ends = np.asarray(ep_a["state"].schedule_ends[e, 0])
        windows = core.onsets_of(ends, honeymoon, max_steps)
        on = alert[e]
        # the same schedule drives both runs; check that B's alert was hidden only
        assert np.array_equal(on, np.asarray(ep_b["alert"][e]).astype(bool))
        rows.append(dict(
            **meta, kind="episode", episode=int(eid),
            return_a=float(rew_a[e].sum()), return_b=float(rew_b[e].sum()),
            deliveries_a=core.deliveries(rew_a[e]), deliveries_b=core.deliveries(rew_b[e]),
            alert_steps=int(on.sum()), n_windows=len(windows),
            return_alert_a=float(rew_a[e][on].sum()), return_alert_b=float(rew_b[e][on].sum()),
            return_quiet_a=float(rew_a[e][~on].sum()), return_quiet_b=float(rew_b[e][~on].sum()),
            act_diff_all=float(diff[e].mean()),
            act_diff_alert=float(diff[e][on].mean()) if on.any() else None,
            act_diff_quiet=float(diff[e][~on].mean()) if (~on).any() else None,
            windows=[
                dict(onset=int(o), length=int(wl),
                     return_a=float(rew_a[e][o:o + wl].sum()), return_b=float(rew_b[e][o:o + wl].sum()))
                for o, wl, _ in windows
            ],
        ))
    return rows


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
    env_vis, env_mask = core.make_envs(config0, cancel_layout_changes=True)
    network, pconf = core.make_network(env_vis, config0, params0)
    runner = core.Runner(env_vis, env_mask, network, pconf["GRU_HIDDEN_DIM"],
                         stochastic=not args.greedy, horizon=args.cap + args.post)
    episode_ids = list(range(args.episodes))
    keys = core.episode_keys(args.key_seed, episode_ids)
    rows = []
    for seed, run_id, config, params in policies:
        ep_a = runner.episodes(params, keys, False)
        ep_b = runner.episodes(params, keys, True)
        if np.asarray(ep_a["state"].layout_index).any():
            raise RuntimeError("cancel_layout_changes did not hold the kitchen in its first phase")
        meta = dict(
            analysis="false_alarm", setting=setting, honeymoon=honeymoon, change_prob=prob,
            layout=layout, seed=int(seed), run_id=run_id, stochastic=not args.greedy,
            cap=args.cap, post=args.post, key_seed=args.key_seed,
        )
        eps = episode_rows(meta, ep_a, ep_b, honeymoon, runner.max_steps, episode_ids)
        onsets = core.run_onsets(runner, params, ep_a, honeymoon, dict(meta, kind="onset"), episode_ids,
                                 args.max_onsets, args.cap, args.post, args.trace_episodes, args.key_seed)
        rows += eps + onsets
        ra = np.mean([r["return_a"] for r in eps])
        rb = np.mean([r["return_b"] for r in eps])
        js = [r["js_shadow_window"] for r in onsets if r["js_shadow_window"] is not None]
        print(
            f"  [{clock()}] {setting} {layout} seed {seed}: return visible {ra:.1f} / masked {rb:.1f}, "
            f"alert steps {np.mean([r['alert_steps'] for r in eps]):.0f}, {len(onsets)} onsets, "
            f"JS {np.mean(js) if js else float('nan'):.4f}",
            flush=True,
        )
    core.write_jsonl(out_path, rows)
    print(f"{setting} {layout}: {len(rows)} rows -> {out_path} [{clock()}]", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    core.add_common_args(parser, core.ROOT / "outputs/alert_window_probe/false_alarm")
    args = parser.parse_args(argv)
    for setting in args.setting:
        for layout in args.layout:
            run_cell(args, setting, layout)


if __name__ == "__main__":
    main()
