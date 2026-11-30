"""SP / XP of the palette 1103 evaluations (11-04): per alert condition, evaluation (train / train_test / test /
testonly_test) and family set, read from the finished runs of overcooked-v3-palette-1103-<condition>-eval, with the
ORACLE of the same plan (oracle_plans.json) beside it. Writes data/palette_eval_summary.json.
    python results/family_sets_1103/scripts/summarize_palette_eval.py
"""
import json
import os

import wandb

HERE = "results/family_sets_1103"
CONDS = ["alert-00", "alert-05", "alert-10", "alert-15", "alert-20", "alert-rd"]
SETS = ["split_2_family", "split_3_family", "outage_2_family", "outage_3_family", "distance_2_family", "distance_3_family"]
SHORT = {"split_2_family": "P1", "split_3_family": "P2", "outage_2_family": "B1", "outage_3_family": "B2",
         "distance_2_family": "I1", "distance_3_family": "I2"}
LABELS = ["train", "train_test", "test", "testonly_test"]

api = wandb.Api(timeout=120)
oracle = json.load(open(os.path.join(HERE, "oracle_plans.json")))
out = {}
for cond in CONDS:
    try:
        runs = [r for r in api.runs(f"cilab-overcooked/overcooked-v3-palette-1103-{cond}-eval") if r.state == "finished"]
    except Exception:
        continue
    for r in runs:
        set_ = (r.config.get("source_config") or {}).get("ENV_KWARGS.pool_maps")
        out.setdefault(cond, {}).setdefault(r.config.get("run_label"), {})[set_] = {
            "SP": r.summary.get("SP"), "XP": r.summary.get("XP")}
json.dump(out, open(os.path.join(HERE, "data", "palette_eval_summary.json"), "w"), indent=1)

print("XP (SP) per set; ORACLE of the plan below each evaluation")
for cond in CONDS:
    for label in LABELS:
        cells = out.get(cond, {}).get(label)
        if not cells:
            continue
        row = [f"{SHORT[s]} {cells[s]['XP']:.1f} ({cells[s]['SP']:.1f})" if s in cells else f"{SHORT[s]} -" for s in SETS]
        print(f"{cond:9s} {label:14s} " + "  ".join(row))
for plan in ("train", "train_test", "test"):
    print(f"{'ORACLE':9s} {plan:14s} " + "  ".join(f"{SHORT[s]} {oracle[plan][s]['total']:.1f}" for s in SETS))
