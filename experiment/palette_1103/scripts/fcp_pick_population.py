"""Copy each FCP population run's three paper partners into one folder that can be shared (11-03).

The population runs (experiment/family_fcp_1102/population.yaml) keep ~100 checkpoints each on the machine that
trained them. A best response needs its set's whole population on its own machine, so per run only the three
partners of Strouse et al. (2021) are kept and moved: update 0, the final one and the intermediate one closest
to half the final return -- the training code's own pick (_half_reward_snapshots). With only those three (and
their return sidecars) in population_selected, FCP.selection=half_reward picks the same three again.

--selection mep_official (11-27, user: MEP as its official code): per MEP member the official stage-2 partners
instead -- after iteration 1, the middle iteration and the best one (baselines/Population/mep_official.py,
official_partners: the .json roles of a mep_population_paper.yaml run, or for an older run the earliest checkpoint
after update 0, the one closest to half the updates and the one with the highest recorded return). update 0 is
not among them, so the best response reads that folder with FCP.selection=evenly_spaced (all three per policy).
--only <run folder> (11-30: MEP with one population per best-response seed): pick that run folder of the source
alone, so a run never re-picks (and mixes into its target) the folders of other runs that share the machine.
Run in the repository (CPU is enough):
    python experiment/palette_1103/scripts/fcp_pick_population.py [population dir] [selected dir] [--selection ...]
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from baselines.BR.fcp_overcooked_v3 import (  # noqa: E402
    _FCP_CHECKPOINT_PATTERN,
    _half_reward_snapshots,
    _snapshot_sort_key,
)
from baselines.Population.mep_official import (  # noqa: E402
    checkpoint_info,
    official_partners,
)

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("source", nargs="?", default="saves/family_fcp_1102/population")
parser.add_argument("target", nargs="?", default="saves/family_fcp_1102/population_selected")
parser.add_argument("--selection", choices=("half_reward", "mep_official"), default="half_reward")
parser.add_argument("--only", help="the one run folder (its name) of the source to pick")
args = parser.parse_args()
source, target = Path(args.source), Path(args.target)


# 11-16: a folder may hold several policies (the PP / MEP population trainer saves its members as vmap0..N-1),
# so the three partners are picked per policy (the checkpoint name's identity), not per folder
def policies(folder):
    groups = {}
    for p in folder.glob("*.safetensors"):
        m = _FCP_CHECKPOINT_PATTERN.match(p.name)
        if m:
            groups.setdefault(m.group("identity"), []).append(p)
    return [sorted(v, key=_snapshot_sort_key) for _, v in sorted(groups.items())]


folders = sorted(p for p in source.iterdir() if p.is_dir() and args.only in (None, p.name))
if args.only and not folders:
    sys.exit(f"{args.only}: no such run folder in {source}")
picked = 0
for folder in folders:
    for snapshots in policies(folder) or [[]]:
        if not snapshots or _snapshot_sort_key(snapshots[-1]) != float("inf"):
            print(f"{folder.name}: no final checkpoint yet, skipped", flush=True)
            continue
        if args.selection == "mep_official":
            picks = official_partners(snapshots, _snapshot_sort_key)
        else:
            picks = _half_reward_snapshots(snapshots)
        out = target / folder.name
        out.mkdir(parents=True, exist_ok=True)
        for path in picks:
            for file in (path, path.with_suffix(".json")):
                shutil.copy2(file, out / file.name)
        for config in folder.glob("*_config.yaml"):
            shutil.copy2(config, out / config.name)
        returns = [json.loads(p.with_suffix(".json").read_text())["sparse_episode_return"] for p in picks]
        roles = "" if args.selection != "mep_official" else " roles " + str(
            [checkpoint_info(p).get("roles") for p in picks])
        print(f"{folder.name}: {[_snapshot_sort_key(p) for p in picks]} returns "
              f"{[None if r is None else round(r, 1) for r in returns]}{roles}", flush=True)
        picked += 1
if args.only and not picked:  # the run's own folder must give its partners (the best responses wait for them)
    sys.exit(f"{args.only}: no partners picked")
