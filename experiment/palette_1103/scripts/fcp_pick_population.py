"""Copy each FCP population run's three paper partners into one folder that can be shared (11-03).

The population runs (experiment/family_fcp_1102/population.yaml) keep ~100 checkpoints each on the machine that
trained them. A best response needs its set's whole population on its own machine, so per run only the three
partners of Strouse et al. (2021) are kept and moved: update 0, the final one and the intermediate one closest
to half the final return -- the training code's own pick (_half_reward_snapshots). With only those three (and
their return sidecars) in population_selected, FCP.selection=half_reward picks the same three again.
Run in the repository (CPU is enough):
    python experiment/palette_1103/scripts/fcp_pick_population.py [population dir] [selected dir]
"""

import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from baselines.BR.fcp_overcooked_v3 import (  # noqa: E402
    _FCP_CHECKPOINT_PATTERN,
    _half_reward_snapshots,
    _snapshot_sort_key,
)

source = Path(sys.argv[1] if len(sys.argv) > 1 else "saves/family_fcp_1102/population")
target = Path(sys.argv[2] if len(sys.argv) > 2 else "saves/family_fcp_1102/population_selected")
# 11-16: a folder may hold several policies (the PP / MEP population trainer saves its members as vmap0..N-1),
# so the three partners are picked per policy (the checkpoint name's identity), not per folder
def policies(folder):
    groups = {}
    for p in folder.glob("*.safetensors"):
        m = _FCP_CHECKPOINT_PATTERN.match(p.name)
        if m:
            groups.setdefault(m.group("identity"), []).append(p)
    return [sorted(v, key=_snapshot_sort_key) for _, v in sorted(groups.items())]


for folder in sorted(p for p in source.iterdir() if p.is_dir()):
    for snapshots in policies(folder) or [[]]:
        if not snapshots or _snapshot_sort_key(snapshots[-1]) != float("inf"):
            print(f"{folder.name}: no final checkpoint yet, skipped", flush=True)
            continue
        picks = _half_reward_snapshots(snapshots)
        out = target / folder.name
        out.mkdir(parents=True, exist_ok=True)
        for path in picks:
            for file in (path, path.with_suffix(".json")):
                shutil.copy2(file, out / file.name)
        for config in folder.glob("*_config.yaml"):
            shutil.copy2(config, out / config.name)
        returns = [json.loads(p.with_suffix(".json").read_text())["sparse_episode_return"] for p in picks]
        print(f"{folder.name}: {[_snapshot_sort_key(p) for p in picks]} returns {[None if r is None else round(r, 1) for r in returns]}", flush=True)
