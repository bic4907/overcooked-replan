"""Print the sweeps (entity/project/id) given that still have runs to hand out: not
FINISHED/CANCELED and fewer runs than the grid holds. A sweep that cannot be read is kept."""
import math
import sys

import wandb

api = wandb.Api(timeout=60)
for ref in sys.argv[1:]:
    try:
        sweep = api.sweep(ref)
        if sweep.state in ("FINISHED", "CANCELED", "PAUSED"):
            continue
        params = sweep.config.get("parameters", {})
        size = math.prod(len(p["values"]) for p in params.values() if isinstance(p, dict) and "values" in p)
        if len(sweep.runs) >= size:
            continue
    except Exception:
        pass
    print(ref)
