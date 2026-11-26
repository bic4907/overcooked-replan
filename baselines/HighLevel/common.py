"""What the hierarchical agent's trainers and evaluation share (11-20, user).

Setting (user 11-20): the six palette sets at 450 steps exactly as the alert-20 IPPO-RNN baseline -- palette_pool
(A + training kitchens B-E; F, G never seen in training), a change every 75 steps, alert 20 steps ahead, both cooks
see it, ABBBBB (pool_original_first_only). The environment is built from the frozen baseline run's own ENV_KWARGS
(frozen_ippo), so observation and network are the baseline's by construction.

Frozen partners: the ten seeds of the set's baseline (results/family_sets_1103/scripts/partner_eval.py METHODS["rnn"],
project overcooked-v3-palette-1103-alert-20-train), final checkpoints, stacked on a leading seed axis. All envs of a
trainer start together and every episode is 450 steps, so episodes stay in step; the envs are cut into groups and
each group plays one seed per episode (grouped_policy): one network call per group instead of a parameter gather per
env, and every episode spreads its envs evenly over the drawn seeds.

Interactions (11-20, user: type only, no target cell): the seven types of baselines/PartnerPred/labels.py, read off
each transition by baselines/ZSCEval/events.py step_events (OLD_EVENTS -> labels.EVENT_TYPE). User 11-20, two rules:
  * a goal is drawn only among the types FEASIBLE for the ego from where it stands (option_context): its hand allows
    it and a target of the type touches the floor region it can walk to in the current kitchen; a type with no such
    target is never drawn and never counted. Per type:
      onion_pile    empty hand, an onion pile by its region
      plate_pile    empty hand, a plate pile by its region
      into_pot      an onion in hand, a pot by its region that is neither cooking nor done and not full
      soup_from_pot a plate in hand, a pot by its region that is cooking or done
      serve         a soup in hand, a serving tile by its region
      put_counter   something in hand, an empty counter by its region that the PARTNER's region also touches
      take_counter  empty hand, a counter by its region holding something
  * put_counter succeeds only on a counter the partner can reach (a floor cell of the partner's region next to it,
    in the current kitchen); the share of the ego's puts that were so is logged.
Regions are walked on the static floor (the other cook does not block: it moves).

Options (option_transition; 11-20 decisions): +1 when the ego completes the goal's type, then a new goal. Completing
ANOTHER type ends the option with a penalty (WRONG_PENALTY, default 0.5): every type changes what the ego holds, so
another interaction nearly always makes the goal infeasible or changes it (into_pot -> the onion went on a counter),
and without a price the policy could re-draw hard goals by doing any quick interaction. A goal that becomes
infeasible without the ego's doing (the partner took the counter's onion, filled the pot, the kitchen changed) ends
unpenalised and uncounted ("aborted"), as does one cut by the episode's end; OPTION_TIMEOUT steps without success end
it as a failure (TIMEOUT_PENALTY, default 0). With no feasible type the ego has no goal (index 7), its steps are left
out of the loss and the draw is retried every step.
"""

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax.traverse_util import flatten_dict, unflatten_dict

from baselines.PartnerPred.labels import EVENT_TYPE, TYPES as _LABEL_TYPES
from baselines.ZSCEval.events import OLD_EVENTS, base_state, step_events
from jaxmarl.environments.overcooked_v3.common import DIR_TO_VEC, DynamicObject, StaticObject

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "results" / "family_sets_1103" / "scripts"))

SETS = ("split_2_family", "split_3_family", "outage_2_family", "outage_3_family", "distance_2_family",
        "distance_3_family")
TYPES = _LABEL_TYPES[:7]  # onion_pile, plate_pile, into_pot, soup_from_pot, serve, put_counter, take_counter
NUM_TYPES = len(TYPES)
NONE_GOAL = NUM_TYPES
PUT_COUNTER = TYPES.index("put_counter")
OUTCOMES = ("success", "wrong", "timeout", "aborted")
# OLD_EVENTS column -> type (one-hot rows; the other events map to nothing)
_EVENT_TO_TYPE = np.zeros((len(OLD_EVENTS), NUM_TYPES), dtype=np.float32)
for _name, _kind in EVENT_TYPE.items():
    _EVENT_TO_TYPE[OLD_EVENTS.index(_name), _kind] = 1.0
FROZEN_PROJECT = "overcooked-v3-palette-1103-{cond}-train"


# ---------------------------------------------------------------- frozen baseline IPPO-RNN

def frozen_ippo(set_, cond="alert-20", seeds=tuple(range(10))):
    """(params stacked over seeds, the run config of the first seed, {seed: run id}) of the set's baseline IPPO-RNN
    (finished runs on palette_pool, final checkpoint, vmap0), from W&B (cached under evaluation/overcooked_v3/)."""
    import wandb

    from baselines.Eval.eval_wandb_crossplay_overcooked_v3 import _policy_config
    from baselines.ZSCEval.br_prox import run_params
    from partner_eval import runs_of

    runs = runs_of(wandb.Api(timeout=180), cond, "rnn", set_)
    missing = [s for s in seeds if s not in runs]
    if missing:
        raise SystemExit(f"{set_} {cond}: no finished IPPO-RNN run for seeds {missing}")
    config = dict(runs[seeds[0]].config)
    for s in seeds:
        if _policy_config(dict(runs[s].config)) != _policy_config(config):
            raise SystemExit(f"{set_} seed {s}: network differs from seed {seeds[0]}'s")
    params = [run_params(runs[s], 0) for s in seeds]
    stacked = jax.tree.map(lambda *x: jnp.stack([jnp.asarray(v) for v in x]), *params)
    return stacked, config, {s: runs[s].id for s in seeds}


def env_kwargs(frozen_config, **overrides):
    """The frozen run's ENV_KWARGS (the training setting) with overrides (evaluation: layout / plan)."""
    kwargs = dict(frozen_config["ENV_KWARGS"])
    kwargs.update(overrides)
    return kwargs


def take_params(stacked, index):
    return jax.tree.map(lambda p: p[index], stacked)


def grouped_policy(network, stacked, seed_index, hidden, obs, done, key):
    """Frozen IPPO actions, env group g playing seed seed_index[g]: obs [N, ...] with N = G * m envs in group order,
    hidden [N, D], done [N] (episode start). -> (hidden, action [N])."""
    groups = seed_index.shape[0]
    n = obs.shape[0]
    params = jax.tree.map(lambda p: p[seed_index], stacked)

    def one(p, h, o, d):
        h, pi, _ = network.apply(p, h, (o[None], d[None]))
        return h, pi.logits[0]

    hidden, logits = jax.vmap(one)(params, hidden.reshape(groups, n // groups, -1),
                                   obs.reshape(groups, n // groups, *obs.shape[1:]), done.reshape(groups, -1))
    action = jax.random.categorical(key, logits.reshape(n, -1))
    return hidden.reshape(n, -1), action


def seat_obs(obs, seat, agents=("agent_0", "agent_1")):
    """(ego obs, partner obs) [N, ...] with the ego in seat[n]."""
    o0, o1 = obs[agents[0]], obs[agents[1]]
    s = (seat == 0).reshape(-1, *([1] * (o0.ndim - 1)))
    return jnp.where(s, o0, o1), jnp.where(s, o1, o0)


def seat_actions(ego, partner, seat, agents=("agent_0", "agent_1")):
    return {agents[0]: jnp.where(seat == 0, ego, partner), agents[1]: jnp.where(seat == 0, partner, ego)}


# ---------------------------------------------------------------- alert windows

def window_layout(env):
    """(change steps, alert length, period) of a periodic schedule: the alert windows are the decisions taken at
    state.step in [change - alert, change), 55-74, 130-149, ... at 75 / 20 / 450."""
    if env.layout_mode != "periodic_schedule":
        raise ValueError("the preparation windows need layout_mode periodic_schedule")
    period, alert = int(env.schedule_period), int(env.transition_warning_steps)
    changes = tuple(range(period, int(env.max_steps), period))
    return changes, alert, period


def window_mask(env):
    """[max_steps] bool, the decision steps inside an alert window."""
    changes, alert, _ = window_layout(env)
    mask = np.zeros(int(env.max_steps), dtype=bool)
    for c in changes:
        mask[c - alert:c] = True
    return mask


# ---------------------------------------------------------------- feasibility and interactions

def _dilate(m):
    up = jnp.pad(m[1:], ((0, 1), (0, 0)))
    down = jnp.pad(m[:-1], ((1, 0), (0, 0)))
    left = jnp.pad(m[:, 1:], ((0, 0), (0, 1)))
    right = jnp.pad(m[:, :-1], ((0, 0), (1, 0)))
    return m | up | down | left | right


def region(floor, x, y):
    """[H, W] floor cells reachable from (x, y) (4-neighbour flood fill over the static floor)."""
    start = jnp.zeros_like(floor).at[y, x].set(True)
    return jax.lax.fori_loop(0, floor.size, lambda _, r: _dilate(r) & floor, start)


def _ingredients(obj):
    shifts = 2 + 2 * jnp.arange(8)
    return jnp.sum((obj[..., None] >> shifts) & 0x3, axis=-1)


def goal_targets(state, seat):
    """(targets [7, H, W], hand_ok [7], ego_touch [H, W], partner_touch [H, W]) of one env's base state for the ego in
    seat: per type the cells a goal of that type may be completed on, by the rules of the module docstring (put_counter:
    empty counters the partner's region touches), whether the ego's hand allows the type, and the non-floor cells next to
    each cook's floor region. 11-24: split out of option_context so the option evaluation's optimal-steps count
    (option_efficiency.py) uses the same targets as the goal draw."""
    grid = state.grid
    static, dyn, extra = grid[..., 0], grid[..., 1], grid[..., 2]
    floor = static == StaticObject.EMPTY
    xs, ys = state.agents.pos.x.reshape(-1), state.agents.pos.y.reshape(-1)
    touch_e = _dilate(region(floor, xs[seat], ys[seat])) & ~floor
    touch_p = _dilate(region(floor, xs[1 - seat], ys[1 - seat])) & ~floor
    inv = state.agents.inventory.reshape(-1)[seat]
    empty = inv == 0
    onion = DynamicObject.is_ingredient(inv)
    plate = inv == DynamicObject.PLATE
    soup = (inv & DynamicObject.COOKED) != 0
    pot = static == StaticObject.POT
    done = pot & ((dyn & DynamicObject.COOKED) != 0)
    cooking = pot & (extra > 0)
    open_pot = pot & ~done & ~cooking & (_ingredients(dyn) < _ingredients(state.recipe))
    counter = static == StaticObject.WALL
    targets = jnp.stack([
        StaticObject.is_ingredient_pile(static),
        static == StaticObject.PLATE_PILE,
        open_pot,
        done | cooking,
        static == StaticObject.GOAL,
        counter & (dyn == 0) & touch_p,
        counter & (dyn != 0),
    ])
    hand_ok = jnp.stack([empty, empty, onion, plate, soup, ~empty, empty])
    return targets, hand_ok, touch_e, touch_p


def option_context(state, seat):
    """(feasible [7] bool, partner_touch [H, W] bool) of one env's base state for the ego in seat."""
    targets, hand_ok, touch_e, touch_p = goal_targets(state, seat)
    feasible = hand_ok & jnp.any(touch_e[None] & targets, axis=(1, 2))
    return feasible, touch_p


def batch_context(state, seat):
    return jax.vmap(option_context)(base_state(state), seat)


def interactions(prev, nxt, actions, sparse):
    """Per env and seat the type completed this step (-1 none) and the faced cell (x, y): prev / nxt batched base
    states, actions [N, 2], sparse [N, 2] (the env's individual_reward)."""
    events = jax.vmap(step_events)(prev, nxt, actions, sparse)  # [N, 2, len(OLD_EVENTS)]
    types = events @ jnp.asarray(_EVENT_TO_TYPE)  # [N, 2, 7], at most one 1
    kind = jnp.where(types.max(-1) > 0, types.argmax(-1), -1)
    step = DIR_TO_VEC[nxt.agents.dir]  # [N, 2, 2]
    h, w = nxt.grid.shape[1:3]
    fx = jnp.clip(nxt.agents.pos.x + step[..., 0], 0, w - 1)
    fy = jnp.clip(nxt.agents.pos.y + step[..., 1], 0, h - 1)
    return kind, jnp.stack([fx, fy], axis=-1)


def draw_goal(key, feasible):
    """[N] a type drawn uniformly among each env's feasible ones (NONE_GOAL when none is)."""
    logits = jnp.where(feasible, 0.0, -jnp.inf)
    goal = jax.random.categorical(key, jnp.where(feasible.any(-1, keepdims=True), logits, 0.0))
    return jnp.where(feasible.any(-1), goal, NONE_GOAL).astype(jnp.int32)


def option_transition(goal, age, prev_touch, ego_kind, ego_faced, next_feasible, ended, key, timeout):
    """One step of the option bookkeeping, batched over envs (see the module docstring).

    goal, age [N]: the goal the ego acted under and its steps so far; prev_touch [N, H, W]: the partner's counters in
    the state acted in; ego_kind [N], ego_faced [N, 2]: what the ego completed; next_feasible [N, 7]: of the next
    state (after the reset when ended). -> dict of [N] flags, the next goal and age."""
    n = goal.shape[0]
    has_goal = goal < NONE_GOAL
    is_put = ego_kind == PUT_COUNTER
    accessible = prev_touch[jnp.arange(n), ego_faced[:, 1], ego_faced[:, 0]]
    success = has_goal & (ego_kind == goal) & (~is_put | accessible)
    wrong = has_goal & (ego_kind >= 0) & ~success
    steps = age + 1
    still = has_goal & ~success & ~wrong
    timed_out = still & (steps >= timeout)
    goal_feasible = jnp.take_along_axis(next_feasible, jnp.minimum(goal, NONE_GOAL - 1)[:, None], axis=1)[:, 0]
    aborted = still & ~timed_out & (ended | ~goal_feasible)
    terminate = ~has_goal | success | wrong | timed_out | aborted
    new_goal = jnp.where(terminate, draw_goal(key, next_feasible), goal)
    return {"success": success, "wrong": wrong, "timeout": timed_out, "aborted": aborted, "steps": steps,
            "put": is_put, "accessible_put": is_put & accessible, "terminate": terminate,
            "goal": new_goal, "age": jnp.where(terminate, 0, steps).astype(jnp.int32)}


def option_stats(goal, flags):
    """Per-type sums of one step's outcomes (summed over envs): {outcome: [7]}, steps of the successes, puts."""
    onehot = jax.nn.one_hot(goal, NUM_TYPES)  # no goal -> zeros
    out = {k: (onehot * flags[k][:, None]).sum(0) for k in OUTCOMES}
    out["success_steps"] = (onehot * (flags["success"] * flags["steps"])[:, None]).sum(0)
    out["puts"] = flags["put"].sum()
    out["accessible_puts"] = flags["accessible_put"].sum()
    out["no_goal_steps"] = (goal >= NONE_GOAL).sum()
    return out


def summarize_options(stats):
    """Per-type success rate (among success / wrong / timeout; aborted left out), mean steps to success, counts."""
    stats = {k: np.asarray(v, dtype=np.float64) for k, v in stats.items()}
    attempts = stats["success"] + stats["wrong"] + stats["timeout"]
    out = {}
    for i, t in enumerate(TYPES):
        out[f"{t}/success_rate"] = stats["success"][i] / attempts[i] if attempts[i] else float("nan")
        out[f"{t}/mean_steps"] = stats["success_steps"][i] / stats["success"][i] if stats["success"][i] else float("nan")
        for k in OUTCOMES:
            out[f"{t}/{k}"] = stats[k][i]
    total = attempts.sum()
    out["all/success_rate"] = stats["success"].sum() / total if total else float("nan")
    out["all/mean_steps"] = (stats["success_steps"].sum() / stats["success"].sum()
                             if stats["success"].sum() else float("nan"))
    out["put/accessible_share"] = (float(stats["accessible_puts"]) / float(stats["puts"])
                                   if float(stats["puts"]) else float("nan"))
    return out


# ---------------------------------------------------------------- warm start

def graft_params(init, source, fresh=("Dense_2", "Dense_3")):
    """init's tree with source's values where the names match: a leaf of the same shape is copied, a larger one gets
    source in its leading block and zeros elsewhere (the goal channels / goal inputs). Top-level modules in fresh
    (the critic heads: the baseline's value is a team return, not an option's) keep init."""
    flat_init = flatten_dict(dict(init))
    flat_src = flatten_dict(dict(source))
    out = {}
    for path, value in flat_init.items():
        src = flat_src.get(path)
        if src is None or (len(path) > 1 and path[1] in fresh):
            out[path] = value
            continue
        src = jnp.asarray(src)
        if src.shape == value.shape:
            out[path] = src
        elif src.ndim == value.ndim and all(a <= b for a, b in zip(src.shape, value.shape)):
            out[path] = jnp.zeros_like(value).at[tuple(slice(0, a) for a in src.shape)].set(src)
        else:
            raise ValueError(f"cannot graft {path}: {src.shape} onto {value.shape}")
    missing = set(flat_init) - set(flat_src)
    if any(len(p) > 1 and p[1] not in fresh for p in missing):
        raise ValueError(f"source lacks {sorted(missing)}")
    return unflatten_dict(out)
