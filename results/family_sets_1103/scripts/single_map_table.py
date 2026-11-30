"""Each kitchen alone (11-27, user: "sk의 각각이 학습한 맵 단일에서의 평가", "5시드 각각 … single kitchen 환경에서 sp랑 xp"):
the specialists (SK, single_kitchen_eval.py --plan single) and the IPPO trained on every kitchen (pall, --pooled
rnn-full) in the specialists' env of each kitchen -- 450 steps of that kitchen, greedy, fixed starts.
Per set and kitchen: SP (mean over the seeds with themselves) and XP (mean over the ordered pairs of different seeds);
per seed the mean over the 42 kitchens (SP: the seed with itself; XP: the seed in either seat with the others), and
Welch tests over seeds. Writes data/single_map_compare.json.
    python results/family_sets_1103/scripts/single_map_table.py"""
import json, os

import numpy as np
from scipy import stats

HERE = "results/family_sets_1103"; R = os.path.join(HERE, "single_kitchen_30m")
SETS = [("split_2_family", "Partition 1"), ("split_3_family", "Partition 2"), ("outage_2_family", "Blackout 1"),
        ("outage_3_family", "Blackout 2"), ("distance_2_family", "Inversion 1"), ("distance_3_family", "Inversion 2")]
SOURCES = {"SK IPPO": "ippo", "IPPO (A+B-G)": "pooled_rnn-full", "SK E3T": "e3t"}


SUB = "single"  # 11-27: --sub single_sampled reads the sampled-action evaluation (single_kitchen_eval.py --stochastic)


def load(folder):
    out = {}
    for s, _ in SETS:
        f = os.path.join(R, folder, SUB, f"{s}.json")
        if os.path.exists(f):
            out[s] = json.load(open(f))["kitchens"]
    return out


def per_seed(data, sp):
    """{seed: mean over every set and kitchen} -- SP the seed with itself, XP the seed in either seat with another."""
    acc = {}
    for kitchens in data.values():
        for pairs in kitchens.values():
            for p, v in pairs.items():
                i, j = p.split("-")
                if (i == j) != sp:
                    continue
                for k in {i, j}:
                    acc.setdefault(k, []).append(np.mean(v))
    return {k: float(np.mean(v)) for k, v in sorted(acc.items())}


def cell(pairs, sp):
    return float(np.mean([np.mean(v) for p, v in pairs.items() if (p.split("-")[0] == p.split("-")[1]) == sp]))


def main():
    global SUB
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--sub", default="single", choices=("single", "single_sampled"))
    ap.add_argument("--only", nargs="*", default=None, help="sources to show, e.g. 'SK E3T'")
    SUB = ap.parse_args().sub; only = ap.parse_args().only
    data = {name: load(folder) for name, folder in SOURCES.items() if not only or name in only}
    data = {n: d for n, d in data.items() if len(d) == len(SETS)}
    names = list(data)
    print("set          kitchen | " + " | ".join(f"{n} SP/XP" for n in names))
    table = {}
    for s, sname in SETS:
        for k in "ABCDEFG":
            row = {n: (cell(data[n][s][k], True), cell(data[n][s][k], False)) for n in names}
            table[f"{s}/{k}"] = row
            print(f"{sname:12s} {k}       | " + " | ".join(f"{row[n][0]:6.1f}/{row[n][1]:6.1f}" for n in names))
    report = {"cells": table}
    for mode, sp in (("SP", True), ("XP", False)):
        seeds = {n: per_seed(data[n], sp) for n in names}
        report[mode] = {n: {"mean": float(np.mean(list(v.values()))), "per_seed": v} for n, v in seeds.items()}
        line = "  ".join(f"{n} {report[mode][n]['mean']:.1f} (n {len(seeds[n])})" for n in names)
        tests = []
        for a, b in (("SK IPPO", "IPPO (A+B-G)"), ("SK E3T", "SK IPPO")):
            if a in seeds and b in seeds:
                p = float(stats.ttest_ind(list(seeds[a].values()), list(seeds[b].values()), equal_var=False).pvalue)
                report[mode][f"p {a} vs {b}"] = p; tests.append(f"{a} vs {b} p {p:.2g}")
        print(f"== {mode} (42 kitchens): {line}   Welch over seeds: " + ", ".join(tests))
    json.dump(report, open(os.path.join(HERE, "data", f"{SUB.replace('single', 'single_map')}_compare.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
