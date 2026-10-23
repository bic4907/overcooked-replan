"""Does a bigger behavioural change go with a smaller Drop *inside* one kitchen?

The figure's arrows compare kitchens, which leaves the question open: within
a single kitchen, do the episodes where the uninformed partner's task
distribution moved more also lose less at the boundary? This reads that off
the episode-level rows rather than the six kitchen means.

Two readings per kitchen:

    levels      every eligible window, both arms pooled: JSD against Drop
    paired      the same window under notice minus under control: the change
                in JSD against the change in Drop

and the same for episode return, where an episode's JSD is the mean over its
eligible windows. Each correlation gets a permutation p-value computed
within that kitchen, and the kitchens are then counted up.

    python experiment/notice/within_map_correlation.py --arm rnn
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from common import BENCHMARK_LAYOUTS, ROOT  # noqa: E402


def permutation_p(x, y, draws=20000, seed=0):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size < 4 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    observed = abs(np.corrcoef(x, y)[0, 1])
    rng = np.random.default_rng(seed)
    hits = sum(
        abs(np.corrcoef(x, rng.permutation(y))[0, 1]) >= observed - 1e-12 for _ in range(draws)
    )
    return (hits + 1) / (draws + 1)


def correlate(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size < 4 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan"), float("nan"), int(x.size)
    return float(np.corrcoef(x, y)[0, 1]), permutation_p(x, y), int(x.size)


def load(in_dir, layout, arm):
    path = Path(in_dir) / f"behavior_{layout}_{arm}.jsonl"
    if not path.exists():
        return None, None
    rows = [json.loads(line) for line in path.open()]
    episodes = [
        json.loads(line)
        for line in path.with_name(f"behavior_{layout}_{arm}.episodes.jsonl").open()
    ]
    return rows, episodes


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--arm", default="rnn")
    parser.add_argument("--in-dir", default=str(ROOT / "outputs/notice"))
    parser.add_argument("--out", default=None, help="Also write the table as JSON here.")
    args = parser.parse_args(argv)

    summary = {}
    print(f"{'kitchen':<11}{'reading':<9}{'outcome':<8}{'r':>8}{'p':>8}{'n':>7}")
    for layout in BENCHMARK_LAYOUTS:
        rows, episodes = load(args.in_dir, layout, args.arm)
        if rows is None:
            continue
        entry = {}

        # levels, window by window, both arms pooled
        jsd, drop = [], []
        for row in rows:
            for arm in ("control", "notice"):
                if row[f"jsd_{arm}"] is None or row[f"drop_{arm}"] is None:
                    continue
                jsd.append(row[f"jsd_{arm}"])
                drop.append(row[f"drop_{arm}"])
        entry["levels_drop"] = correlate(jsd, drop)

        # paired: the same window, notice minus control
        d_jsd, d_drop = [], []
        for row in rows:
            if None in (row["jsd_control"], row["jsd_notice"], row["drop_control"], row["drop_notice"]):
                continue
            d_jsd.append(row["jsd_notice"] - row["jsd_control"])
            d_drop.append(row["drop_notice"] - row["drop_control"])
        entry["paired_drop"] = correlate(d_jsd, d_drop)

        # episode return against that episode's mean JSD
        by_episode = defaultdict(lambda: defaultdict(list))
        for row in rows:
            key = (row["informed_seed"], row["partner_seed"], row["informed_seat"], row["episode"])
            for arm in ("control", "notice"):
                if row[f"jsd_{arm}"] is not None:
                    by_episode[key][arm].append(row[f"jsd_{arm}"])
        jsd_e, ret_e, d_jsd_e, d_ret_e = [], [], [], []
        for item in episodes:
            key = (item["informed_seed"], item["partner_seed"], item["informed_seat"], item["episode"])
            windows = by_episode.get(key, {})
            for arm in ("control", "notice"):
                if windows.get(arm):
                    jsd_e.append(float(np.mean(windows[arm])))
                    ret_e.append(item[f"return_{arm}"])
            if windows.get("control") and windows.get("notice"):
                d_jsd_e.append(float(np.mean(windows["notice"])) - float(np.mean(windows["control"])))
                d_ret_e.append(item["return_notice"] - item["return_control"])
        entry["levels_return"] = correlate(jsd_e, ret_e)
        entry["paired_return"] = correlate(d_jsd_e, d_ret_e)

        for key, (r, p, n) in entry.items():
            reading, outcome = key.split("_")
            print(f"{layout:<11}{reading:<9}{outcome:<8}{r:>8.3f}{p:>8.3f}{n:>7}")
        summary[layout] = {k: dict(r=v[0], p=v[1], n=v[2]) for k, v in entry.items()}

    print()
    for key, expectation in (
        ("levels_drop", "negative = more divergence, less Drop"),
        ("paired_drop", "negative = the notice arm's extra divergence came with less Drop"),
        ("levels_return", "positive = more divergence, more return"),
        ("paired_return", "positive = the notice arm's extra divergence came with more return"),
    ):
        values = [summary[l][key]["r"] for l in summary if np.isfinite(summary[l][key]["r"])]
        signs = sum(v < 0 for v in values)
        print(
            f"{key:<14} mean r = {np.mean(values):+.3f}   negative in {signs}/{len(values)} kitchens"
            f"   ({expectation})"
        )
    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=1))
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
