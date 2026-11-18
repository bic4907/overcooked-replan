"""Print a results table (setting x map) from ``outputs/oracle/results.jsonl``.

    PYTHONPATH=. python -m baselines.Planner.v2.report --name final [--vs greedy_baseline]

Each cell is mean +- std over episodes (n), with the IPPO RNN self-play mean
in brackets. The last run of a (name, setting, map) wins.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from baselines.Planner.v2.settings import MAPS, SETTINGS, SP_TARGETS


def load(name, path):
    cells = {}
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        if r.get("name") == name and r.get("base", 1000) == 1000:
            cells[(r["setting"], r["map"])] = r["scores"]
    return cells


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="final")
    parser.add_argument("--vs", default=None, help="another run name to show the difference to")
    parser.add_argument("--path", default="outputs/oracle/results.jsonl")
    parser.add_argument("--markdown", action="store_true")
    args = parser.parse_args(argv)
    cells = load(args.name, args.path)
    other = load(args.vs, args.path) if args.vs else {}
    sep = " | " if args.markdown else "  "
    head = ["setting"] + MAPS + ["mean"]
    print(sep.join(f"{h:>22s}" if i else f"{h:8s}" for i, h in enumerate(head)))
    if args.markdown:
        print("|".join(["---"] * len(head)))
    for s in SETTINGS:
        row = [f"{s:8s}"]
        means = []
        for m in MAPS:
            sc = cells.get((s, m))
            if sc is None:
                row.append(f"{'-':>22s}")
                continue
            mu, sd = float(np.mean(sc)), float(np.std(sc))
            means.append(mu)
            sp = SP_TARGETS.get(s, {}).get(m)
            txt = f"{mu:.0f}±{sd:.0f} (n{len(sc)})"
            if sp is not None:
                txt += f" [{sp:.0f}]"
            if (s, m) in other:
                txt += f" {mu - float(np.mean(other[(s, m)])):+.0f}"
            row.append(f"{txt:>22s}")
        row.append(f"{np.mean(means):>22.1f}" if means else "")
        print(sep.join(row))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
