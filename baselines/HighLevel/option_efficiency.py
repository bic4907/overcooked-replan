"""Option policy steps against the optimal number (11-24, user: "not only success rate and steps to success but how
far from the optimal number of steps").

Replays evaluate.py's option evaluation exactly (same plans, partners, seats, keys, forced-goal probe; its rollout with
trace=True) and, for every successful attempt, counts the fewest low-level steps from the ego's state when the goal
was given to completing it:
  * a breadth-first search over (cell, facing) on the static floor of the kitchen at the goal's start: a move action
    turns the cook that way and steps there if the cell is floor, else only turns; the partner is taken as not
    blocking (it moves), so this is a lower bound; the cook must end on a floor cell facing a target, + 1 interact;
  * targets: the cells common.goal_targets gives the goal's type in the state the goal was given (take_counter only
    counters holding something then, put_counter only empty counters the partner's region touches, into_pot only open
    pots, ...), plus the cell the ego actually completed it on (the partner can lay an item on a nearer counter after
    the goal starts; without it the bound would not hold -- how often it was needed is counted, "new_target");
  * travel = the fewest steps to face the nearest target, without the interact and without waiting;
  * soup_from_pot waits for the soup: optimal = min over the pots of max(steps to face the pot, its cook timer) + 1
    (the timer ticks after the interactions of a step, so a pot with r left is ready r steps later). It is kept apart
    from the other six types in the pooled numbers (user: report separately or exclude); cook_left = the least timer
    over its pots at the goal's start (0 = a soup is done; 11-24, user: "why is soup_from_pot so long");
  * an attempt that runs over a kitchen change (75, 150, ...) is left out ("spanning"): the next kitchen can open a
    shorter way than the start kitchen's search sees. That includes one completed on the last step of a stretch (its
    transition lands in the next kitchen, the cook may be relocated and the faced cell is read there: 2 such
    successes of 919k came out below the bound before 11-24's fix).
Extra steps = actual - optimal (0 = optimal; user 11-24: the headline), and optimal / actual as a secondary number.

    PYTHONPATH=. python baselines/HighLevel/option_efficiency.py --set split_2_family --policy hl_option_split_2_family_seed0
Writes results/highlevel_1120/eval/option_eff/ippo/<plan>/<policy name>.json (per successful attempt, column-wise;
skips those there unless --force). results/report_1124/option_efficiency.py makes the figure and the summary.
"""

import argparse
import json
import time
from collections import deque
from pathlib import Path

import jax
import numpy as np

from baselines.HighLevel import common as C
from baselines.HighLevel.evaluate import PROJECT, kitchen_buckets, make_option_rollout, plan_env, resolve_policy
from jaxmarl._env import load_project_env

OUT = Path("results/highlevel_1120/eval/option_eff")
VEC = np.asarray([(0, -1), (0, 1), (1, 0), (-1, 0)])  # common DIR_TO_VEC: facing index -> (dx, dy)
SOUP = C.TYPES.index("soup_from_pot")
_CACHE = {}


def bfs(floor, x, y, d):
    """[H, W, 4] fewest steps from (x, y) facing d to each (cell, facing), inf where unreachable."""
    key = (floor.tobytes(), floor.shape, x, y, d)
    if key in _CACHE:
        return _CACHE[key]
    h, w = floor.shape
    dist = np.full((h, w, 4), np.inf)
    dist[y, x, d] = 0
    queue = deque([(x, y, d)])
    while queue:
        cx, cy, cd = queue.popleft()
        nd_ = dist[cy, cx, cd] + 1
        for nd, (dx, dy) in enumerate(VEC):
            nx, ny = min(max(cx + dx, 0), w - 1), min(max(cy + dy, 0), h - 1)
            if not floor[ny, nx]:
                nx, ny = cx, cy
            if dist[ny, nx, nd] == np.inf:
                dist[ny, nx, nd] = nd_
                queue.append((nx, ny, nd))
    if len(_CACHE) > 200_000:
        _CACHE.clear()
    _CACHE[key] = dist
    return dist


def face_cost(dist, floor, cell):
    """Fewest steps to stand on floor facing cell (x, y), inf if none."""
    h, w = floor.shape
    best = np.inf
    for d, (dx, dy) in enumerate(VEC):
        sx, sy = cell[0] - dx, cell[1] - dy
        if 0 <= sx < w and 0 <= sy < h and floor[sy, sx]:
            best = min(best, dist[sy, sx, d])
    return best


def optimal_steps(tr, s, e, goal, n):
    """(optimal steps, steps to face the nearest target without waiting, whether the used cell was a new target, the
    least cook time left over the goal's pots at its start -- 0 if one is done, -1 for the other types) of env n's
    attempt given at step s and completed at step e."""
    static = tr["static"][s, n]
    floor = static == 0
    dist = bfs(floor, int(tr["x"][s, n]), int(tr["y"][s, n]), int(tr["dir"][s, n]))
    targets = tr["targets"][s, n, goal].copy()
    start = targets.copy()
    fx, fy = (int(v) for v in tr["faced"][e, n])
    new = not targets[fy, fx]
    targets[fy, fx] = True
    cells = list(zip(*np.nonzero(targets)[::-1]))  # (x, y)
    costs = np.asarray([face_cost(dist, floor, c) for c in cells])
    travel = float(costs.min())
    # 11-24 (user: why soup_from_pot is long): the goal is drawn while its pot still cooks -- the least timer over the
    # pots the ego can reach that were cooking or done at the start (0 = done)
    reach = [float(tr["extra"][s, n][c[1], c[0]]) for c, k in zip(cells, costs) if start[c[1], c[0]] and k < np.inf]
    cook_left = min(reach) if goal == SOUP and reach else -1.0
    if goal == SOUP:
        timers = np.asarray([float(tr["extra"][s, n][c[1], c[0]]) for c in cells])
        return float(np.min(np.maximum(costs, timers)) + 1), travel, new, cook_left
    return travel + 1, travel, new, cook_left


def attempts(tr, period, bucket_of, timeout):
    """Per successful counted attempt of one rollout trace ([T, N] arrays): a dict of columns."""
    rows = {k: [] for k in ("env", "goal", "start", "bucket", "actual", "optimal", "travel", "spanning", "new_target",
                                "cook_left")}
    checks = {"successes": 0, "steps_mismatch": 0}
    T, N = tr["goal"].shape
    for n in range(N):
        term = np.nonzero(tr["terminate"][:, n])[0]
        starts = np.nonzero((tr["goal"][:, n] < C.NONE_GOAL) & (tr["age"][:, n] == 0) & tr["counted"][:, n])[0]
        for s in starts:
            i = np.searchsorted(term, s)
            if i == len(term):
                continue
            e = int(term[i])
            if not tr["success"][e, n]:
                continue
            checks["successes"] += 1
            goal = int(tr["goal"][s, n])
            actual = int(tr["steps"][e, n])
            checks["steps_mismatch"] += int(actual != e - s + 1 or tr["goal"][e, n] != goal)
            opt, travel, new, cook_left = optimal_steps(tr, s, e, goal, n)
            for k, v in (("env", n), ("goal", goal), ("start", int(s)), ("bucket", int(bucket_of[tr["layout"][s, n]])),
                         ("actual", actual), ("optimal", opt), ("travel", travel),
                         ("spanning", bool(s // period != (e + 1) // period)), ("new_target", bool(new)),
                         ("cook_left", cook_left)):
                rows[k].append(v)
    return rows, checks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--policy", required=True, help="checkpoint path or run name in --project")
    ap.add_argument("--project", default=PROJECT)
    ap.add_argument("--plans", nargs="+", default=["train", "train_test", "test"])
    ap.add_argument("--cond", default="alert-20")
    ap.add_argument("--partner-seeds", type=int, nargs="+", default=[7, 8, 9])
    ap.add_argument("--timeout", type=int, default=None)
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--no-probe", action="store_true", help="skip the forced-goal probe (7 more rollouts each)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    load_project_env()
    params, config, name = resolve_policy(a.policy, a.project)
    frozen, frozen_config, _ = C.frozen_ippo(a.set, a.cond, tuple(range(10)))
    timeout = a.timeout or int((config or {}).get("OPTION_TIMEOUT", 40))
    bucket_of = np.asarray(kitchen_buckets())
    for plan in a.plans:
        tag = f"p{'-'.join(map(str, a.partner_seeds))}" + ("_greedy" if a.greedy else "") + (
            "_noprobe" if a.no_probe else "") + (f"_t{a.timeout}" if a.timeout else "")
        out = Path(a.out) / "ippo" / plan / f"{name}__{tag}.json"
        if out.exists() and not a.force:
            print(f"{out}: done")
            continue
        t0 = time.time()
        env = plan_env(frozen_config, plan)
        period = int(env.schedule_period)
        rollout = make_option_rollout(env, frozen_config, a.greedy, timeout, trace=True)
        cols, checks, sums_success = {}, {"successes": 0, "steps_mismatch": 0}, {}
        for q in a.partner_seeds:
            part = C.take_params(frozen, q)
            for seat in (0, 1):
                key = jax.random.PRNGKey(10 * q + seat)  # evaluate.eval_options's keys
                for force in [-1] + ([] if a.no_probe else list(range(C.NUM_TYPES))):
                    sums, tr = jax.device_get(rollout(params, part, seat, force, key))
                    tr = {k: np.asarray(v) for k, v in tr.items()}
                    rows, chk = attempts(tr, period, bucket_of, timeout)
                    rows.update(mode=[force] * len(rows["env"]), partner=[q] * len(rows["env"]),
                                seat=[seat] * len(rows["env"]))
                    for k, v in rows.items():
                        cols.setdefault(k, []).extend(v)
                    for k, v in chk.items():
                        checks[k] += v
                    mode = "draw" if force < 0 else "forced"
                    # the rollout's own success count (the evaluate.py table) for the trace's to match
                    total = sum(float(np.asarray(d["success"]).sum()) if force < 0 else
                                float(np.asarray(d["success"])[force]) for d in sums.values())
                    sums_success[mode] = sums_success.get(mode, 0.0) + total
            print(f"  {plan} partner seed {q} done ({time.time() - t0:.0f}s)", flush=True)
        traced = {m: int(np.sum((np.asarray(cols["mode"]) < 0) == (m == "draw"))) for m in sums_success}
        result = {"set": a.set, "plan": plan, "policy": name, "partner": "ippo", "greedy": a.greedy,
                  "timeout": timeout, "kitchens": ["A", "B-E", "F", "G"], "types": list(C.TYPES), "columns": cols,
                  "checks": {**checks, "rollout_successes": sums_success, "traced_successes": traced},
                  "seconds": time.time() - t0}
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(result))
        tmp.replace(out)
        c = {k: np.asarray(v) for k, v in cols.items()}
        ok = (c["mode"] < 0) & ~c["spanning"]
        extra = c["actual"] - c["optimal"]
        print(f"wrote {out}: draw successes {traced.get('draw')} (rollout {sums_success.get('draw')}), "
              f"mean extra steps {extra[ok].mean():.2f}, violations {int((extra[ok] < 0).sum())}, "
              f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
