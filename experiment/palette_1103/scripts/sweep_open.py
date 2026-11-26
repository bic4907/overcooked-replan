"""Print the sweeps (entity/project/id) given that still have runs to hand out: not
FINISHED/CANCELED/PAUSED and fewer runs than the grid holds. A sweep that cannot be read for a passing
reason (network, timeout) is kept; one that does not exist any more (deleted) is not.

11-26 (user: "런 끝나는 즉시 다음런이 돌아야 한다", "버그 전수조사해서 이런일 없도록 해라"):
  --first        stop at the first open sweep (a runner takes one run of it)
  --closed FILE  skip the sweeps listed in FILE and add those found closed for good (every grid combination handed out
                 -- W&B never hands one out again, even if runs are deleted -- or CANCELED), so a runner's next pick
                 asks W&B about one or two sweeps, not about every finished sweep above them on the list. A sweep
                 FINISHED early (wandb sweep --stop) is not cached: it can be resumed.
Before, a deleted sweep stayed "open" (it could not be read) and, at the top of the list, kept every runner on it.
The grid size is the larger of W&B's runCountExpected and the product of the parameters' value lists, so a sweep is
never taken for closed while W&B still has combinations for it.
"""
import math
import sys

import wandb

args = sys.argv[1:]
first = "--first" in args
closed_path = None
if "--closed" in args:
    i = args.index("--closed")
    closed_path = args[i + 1] if i + 1 < len(args) else None
    del args[i:i + 2]
refs = [a for a in args if a != "--first"]
closed = set()
if closed_path:
    try:
        with open(closed_path) as f:
            closed = set(f.read().split())
    except OSError:
        pass


def close(ref):
    if closed_path:
        try:
            with open(closed_path, "a") as f:
                f.write(ref + "\n")
        except OSError:
            pass


api = wandb.Api(timeout=60)
for ref in refs:
    if ref in closed:
        continue
    try:
        sweep = api.sweep(ref)
        if sweep.state == "CANCELED":
            close(ref)
            continue
        if sweep.state == "PAUSED":
            continue
        params = sweep.config.get("parameters", {})
        size = math.prod(len(p["values"]) for p in params.values() if isinstance(p, dict) and "values" in p)
        size = max(size, sweep.expected_run_count or 0)
        if len(sweep.runs) >= size:
            close(ref)
            continue
        if sweep.state == "FINISHED":
            continue
    except Exception as exc:  # W&B wraps it in a CommError
        if "Could not find sweep" in str(exc):  # deleted (or its project): not open (asked again next time)
            continue
    print(ref, flush=True)
    if first:
        break
