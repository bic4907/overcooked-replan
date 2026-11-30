"""W&B record of a partner evaluation (11-16, user: one evaluation project per method, the kind in the middle of the
name): one run per (method, partner, set, plan) in cilab-overcooked/overcooked-v3-palette-1103-eval-<project>, named
<method>_partner_<partner>_<set>_<plan> (e.g. fcp_partner_random_split_2_family_test; a condition other than alert-20
goes into the method, fcp-alert-00), with the evaluation's settings as config, the per-policy and overall mean returns
as summary, and the result JSON as a 'partner-eval' artifact. The planner pairs (H0 x H0, BR x H0) go to ...-eval-planner.
Used by partner_eval.py (random partner) and planner_eval.py (H0 / BR);
python results/family_sets_1103/scripts/partner_wandb.py <json>... uploads results written before.
"""
import json, sys
from pathlib import Path

import numpy as np


# method key of partner_eval.py / planner_eval.py -> method in the run name (fcp = the paper FCP; fcp-split = the
# dropped split-population FCP)
TOKEN = {"fcppaper": "fcp", "fcp": "fcp-split"}
PLANNERS = {"h0", "br"}


def method_token(d):
    t = TOKEN.get(d["method"], d["method"])
    return t if d.get("cond", "alert-20") == "alert-20" else f"{t}-{d['cond']}"


def project_of(d):
    t = TOKEN.get(d["method"], d["method"])
    return f"overcooked-v3-palette-1103-eval-{'planner' if t in PLANNERS else t.split('-')[0]}"


def run_name(d):
    # 11-27: a sampled evaluation (the default since 11-27) is named apart from the greedy one of the same cell
    sampled = "_sampled" if d.get("stochastic") else ""
    return f"{method_token(d)}_partner_{d['partner']}_{d['set']}_{d['plan']}{sampled}"


def upload(path, extra=None):
    import wandb

    path = Path(path)
    d = json.load(open(path))
    rets = d["returns"]  # "<policy>/<seat>" -> episode returns
    per_policy = {}
    for key, values in rets.items():
        per_policy.setdefault(key.split("/")[0], []).extend(values)
    means = {p: float(np.mean(v)) for p, v in per_policy.items()}
    allv = [x for v in rets.values() for x in v]
    name = run_name(d)
    config = {k: v for k, v in d.items() if k != "returns"}
    config.update({"episodes_per_seat": len(next(iter(rets.values()))), "policies": sorted(per_policy),
                   "result_file": str(path), **(extra or {})})
    run = wandb.init(entity="cilab-overcooked", project=project_of(d),
                     name=name, group=f"partner_{d['partner']}", job_type="partner-eval", config=config, reinit=True)
    run.summary.update({"mean_return": float(np.mean(allv)), "std_return": float(np.std(allv)),
                        "mean_over_policies": float(np.mean(list(means.values()))),
                        "n_policies": len(means), "n_episodes": len(allv),
                        **{f"policy/{p}": m for p, m in means.items()},
                        **{f"seat{s}/mean": float(np.mean([x for k, v in rets.items() if k.endswith(f"/{s}") for x in v]))
                           for s in (0, 1)}})
    art = wandb.Artifact(f"partner-eval-{name}", type="partner-eval")
    art.add_file(str(path))
    run.log_artifact(art)
    run.finish()
    return name


if __name__ == "__main__":
    from jaxmarl._env import load_project_env

    load_project_env()
    for p in sys.argv[1:]:
        print("uploaded", upload(p), flush=True)
