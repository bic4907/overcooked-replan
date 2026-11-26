"""Offline supervised prediction of the partner's high level (11-19 user; WORK_QUEUE 6) from collect.py rollouts.

Every episode is read from both seats: the observer's own observation at step t and the partner's last H actions
(one-hot, zero before the episode start) go through a small conv encoder and a GRU over the episode; heads predict
the partner's labels.py labels at t: next_type (8), next_cell (50), handover (on its next put), and before the change
prep_room and prep_hold. H = 0 leaves only what the observer sees (the GRU keeps its own memory of it).
    PYTHONPATH=. python baselines/PartnerPred/train.py --train specialist:1,3,4,5,6 --val specialist:7 \
        --test specialist:8,9 generalist:0-9 --history 10 --name spec_h10
Writes results/partner_pred/runs/<name>.json: per test set and head, accuracy before / after the change and overall,
beside the majority class of the training labels; for next_type / next_cell also by the steps left until the partner
completes that interaction (GAP_BINS, 11-20 user), and the best parameters as <name>.msgpack.
11-23 (user: the predictor must drive a high-level selector on all six palette sets): a data spec may name the set and
the target (collect.py --set / --target) and pool several of them; the old 'kind:seeds' (file <kind>_seed<k>.npz, e.g.
specialist_F:8,9) reads as before.
    rnn@split_3_family/B,C,D,E:0-5            rnn on split_3_family, targets B-E, seeds 0-5
    rnn@*/F:7-9                               '*' or 'all' = the six sets (labels.SETS); the target defaults to B
    fcppaper,e3t@outage_2_family/G:0-9        several kinds
    rnn@*/F:7-9+e3t@*/F:0-9                   '+' pools specs into one set
    rnn_F_all=rnn@*/F:7-9                     'name=' names a --test set in the result (otherwise the spec itself)
--episodes-per-file N keeps the first N episodes of every file (default all, 128): the six-set runs read ~170 files for
training and must fit three at a time in memory and in a day of CPU (outputs/monitor_scripts/partner_pred_sets_1123.sh).
"""

import argparse
import json
from pathlib import Path

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax

from flax import serialization

from baselines.PartnerPred.labels import NONE_CELL, SETS, TYPES, data_name, feasible, make_labels

DATA = Path("results/partner_pred/data")
OUT = Path("results/partner_pred/runs")
NUM_ACTIONS = 6
HEADS = {"next_type": len(TYPES), "next_cell": NONE_CELL + 1, "handover": 2, "prep_room": 4, "prep_hold": 4}
# steps left until the partner completes its next interaction: [lo, hi] inclusive
GAP_BINS = ((0, 0), (1, 2), (3, 5), (6, 10), (11, 20), (21, 40), (41, 10_000))


def _seeds(text):
    out = []
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        out += list(range(int(lo), int(hi or lo) + 1))
    return out


def parse_sets(text):
    """A data spec -> its rollout file names. 'specialist:1,3,5-7' -> specialist_seed1.npz, ... (11-19); 11-23:
    'kind[,kind]@set[,set]|*[/target[,target]]:seeds' (collect.py's names, labels.data_name), pooled with '+';
    a leading 'name=' is dropped here (spec_name); '*' or 'all' for the six sets."""
    text = text.partition("=")[2] if "=" in text else text
    out = []
    for term in text.split("+"):
        head, seeds = term.split(":")
        if "@" not in head:  # the old spec: the file prefix
            out += [f"{head}_seed{s}.npz" for s in _seeds(seeds)]
            continue
        kinds, where = head.split("@")
        sets, _, targets = where.partition("/")
        sets = SETS if sets in ("*", "all") else sets.split(",")
        unknown = [x for x in sets if x not in SETS]
        if unknown:
            raise SystemExit(f"{text}: unknown sets {unknown} (labels.SETS)")
        out += [data_name(k, st, tg, s) for k in kinds.split(",") for st in sets
                for tg in (targets or "B").split(",") for s in _seeds(seeds)]
    return out


def spec_name(text):
    """The name of a --test set in the result: 'name=spec' -> name, otherwise the spec."""
    return text.partition("=")[0] if "=" in text else text


def load(sets, history, episodes=None):
    """Arrays [sequence, step, ...] over every episode of every set, both seats as observer. 11-23: the observations
    (the bulk of it, ~0.3 MB a sequence) go straight into one array instead of a list joined at the end; episodes
    keeps the first that many of every file. 11-24 (user: test on the scripted partners BR / H0): a file with
    partner_seat (collect_planner.py) is read one way only, the RNN observing and the planner as the partner."""
    hist, labels, change, gap, feas = [], {k: [] for k in HEADS}, [], [], []
    masks = {k: [] for k in HEADS}
    files = [DATA / name for name in sets]
    missing = [str(f) for f in files if not f.exists()]
    if missing:
        raise SystemExit(f"missing rollouts ({len(missing)}): {missing[:5]}")
    sizes, rows = [], 0
    for f in files:
        with np.load(f) as z:
            sizes.append(min(len(z["valid"]), episodes or len(z["valid"])))
            rows += sizes[-1] if "partner_seat" in z.files else 2 * sizes[-1]
    obs, row = None, 0
    for f, size in zip(files, sizes):
        d = dict(np.load(f))
        if episodes:
            d = {k: v[:size] if k not in ("static", "phase_names", "event_names", "run_id") and np.ndim(v) else v
                 for k, v in d.items()}
        lab = make_labels(d)
        can = feasible(d)
        valid_all = d["valid"]
        steps = valid_all.shape[1]
        if obs is None:
            obs = np.empty((rows, *d["obs"].shape[1:2], *d["obs"].shape[3:]), dtype=d["obs"].dtype)
        for observer in (0, 1):
            partner = 1 - observer
            # the episodes read with this observer: all of them, or (scripted partner) those with the planner in
            # the other seat
            sel = d["partner_seat"] == partner if "partner_seat" in d else np.ones(size, dtype=bool)
            n = int(sel.sum())
            if n == 0:
                continue
            valid = valid_all[sel]
            obs[row:row + n] = d["obs"][sel, :, observer]
            row += n
            acts = d["actions"][sel, :, partner].astype(int)
            onehot = np.eye(NUM_ACTIONS + 1, dtype=np.float16)[np.where(valid, acts, NUM_ACTIONS)][..., :NUM_ACTIONS]
            past = np.zeros((*acts.shape, history, NUM_ACTIONS), dtype=np.float16)
            for lag in range(1, history + 1):  # past[:, t, lag-1] = partner action at t - lag
                past[:, lag:, lag - 1] = onehot[:, :-lag]
            hist.append(past.reshape(*acts.shape, history * NUM_ACTIONS))
            before = np.arange(steps)[None, :] < lab["change"][sel, None]
            for k in HEADS:
                y = lab[k][sel, :, partner].astype(int)
                m = valid.copy()
                if k == "handover":
                    m &= lab["next_type"][sel, :, partner] == TYPES.index("put_counter")
                if k.startswith("prep"):
                    m &= before & (y >= 0)
                labels[k].append(np.where(m, y, 0))
                masks[k].append(m)
            change.append(lab["change"][sel])
            gap.append(lab["steps_to_next"][sel, :, partner])
            feas.append(can[sel, :, partner])
    cat = lambda xs: np.concatenate(xs, axis=0)
    return (obs, cat(hist), {k: cat(v) for k, v in labels.items()}, {k: cat(v) for k, v in masks.items()},
            cat(change), cat(gap), cat(feas))


class Predictor(nn.Module):
    hidden: int = 128

    @nn.compact
    def __call__(self, obs, hist):
        # obs [B, T, 7, 7, C], hist [B, T, H * 6]
        b, t = obs.shape[:2]
        x = obs.reshape(b * t, *obs.shape[2:]).astype(jnp.float32)
        x = nn.relu(nn.Conv(32, (3, 3))(x))
        x = nn.relu(nn.Conv(32, (3, 3))(x))
        x = nn.relu(nn.Dense(self.hidden)(x.reshape(b * t, -1))).reshape(b, t, -1)
        if hist.shape[-1]:
            x = jnp.concatenate([x, nn.relu(nn.Dense(64)(hist.astype(jnp.float32)))], axis=-1)
        x = nn.RNN(nn.GRUCell(self.hidden))(x)
        return {k: nn.Dense(n, name=k)(x) for k, n in HEADS.items()}


def loss_fn(params, model, obs, hist, labels, masks):
    out = model.apply(params, obs, hist)
    total = 0.0
    for k in HEADS:
        ce = optax.softmax_cross_entropy_with_integer_labels(out[k], labels[k])
        m = masks[k].astype(jnp.float32)
        total += (ce * m).sum() / jnp.maximum(m.sum(), 1.0)
    return total


def predict(params, model, obs, hist, batch=64):
    preds = {k: [] for k in HEADS}
    apply = jax.jit(model.apply)
    for i in range(0, len(obs), batch):
        out = apply(params, obs[i:i + batch], hist[i:i + batch])
        for k in HEADS:
            preds[k].append(np.asarray(out[k].argmax(-1)))
    return {k: np.concatenate(v) for k, v in preds.items()}


def scores(preds, labels, masks, change, majority, gap=None, feas=None):
    steps = labels["next_type"].shape[1]
    before = np.arange(steps)[None, :] < change[:, None]
    near = np.abs(np.arange(steps)[None, :] - change[:, None]) < 10  # 10 steps either side of the change
    out = {}
    for k in HEADS:
        m = masks[k]
        hit = preds[k] == labels[k]
        row = {"n": int(m.sum()), "acc": float(hit[m].mean()) if m.any() else None,
               "majority": float((labels[k][m] == majority[k]).mean()) if m.any() else None}
        for name, part in (("before", before), ("after", ~before), ("near_change", near)):
            mm = m & part
            row[f"acc_{name}"] = float(hit[mm].mean()) if mm.any() else None
            row[f"n_{name}"] = int(mm.sum())
            if k in ("next_type", "next_cell"):  # 11-20: without the steps with no interaction left
                mm = mm & (labels["next_type"] != TYPES.index("none"))
                row[f"acc_{name}_no_none"] = float(hit[mm].mean()) if mm.any() else None
        if k in ("next_type", "next_cell"):
            mm = m & (labels["next_type"] != TYPES.index("none"))
            row["acc_no_none"] = float(hit[mm].mean()) if mm.any() else None
            row["majority_no_none"] = float((labels[k][mm] == np.bincount(labels[k][mm]).argmax()).mean())
            if gap is not None:  # by the steps left until the interaction is completed
                row["by_gap"] = {f"{lo}-{hi}": {"n": int((mm & (gap >= lo) & (gap <= hi)).sum()),
                                                "acc": float(hit[mm & (gap >= lo) & (gap <= hi)].mean())
                                                if (mm & (gap >= lo) & (gap <= hi)).any() else None}
                                 for lo, hi in GAP_BINS}
                # 11-24 (user: "train과 test 분리"): the same after the change only -- a test episode plays its first
                # 25 steps in a training kitchen, so only these steps are in the target (unseen) kitchen
                ma = mm & ~before
                row["by_gap_after"] = {f"{lo}-{hi}": {"n": int((ma & (gap >= lo) & (gap <= hi)).sum()),
                                                      "acc": float(hit[ma & (gap >= lo) & (gap <= hi)].mean())
                                                      if (ma & (gap >= lo) & (gap <= hi)).any() else None}
                                       for lo, hi in GAP_BINS}
        if k == "next_type" and feas is not None:
            # 11-20 (user): predictions of an interaction the partner could not do (labels.feasible), among all
            # predictions and among the wrong ones; and, as a check of the rule, true labels it calls impossible
            mm = m & (labels["next_type"] != TYPES.index("none"))
            p = np.minimum(preds[k], len(TYPES) - 2)
            pred_ok = np.take_along_axis(feas, p[..., None], -1)[..., 0] | (preds[k] == TYPES.index("none"))
            lab_ok = np.take_along_axis(feas, np.minimum(labels[k], len(TYPES) - 2)[..., None], -1)[..., 0]
            wrong = mm & ~hit
            row["pred_infeasible"] = float((~pred_ok[mm]).mean()) if mm.any() else None
            ma = mm & ~before
            row["pred_infeasible_after"] = float((~pred_ok[ma]).mean()) if ma.any() else None
            row["wrong_infeasible"] = float((~pred_ok[wrong]).mean()) if wrong.any() else None
            row["n_wrong"] = int(wrong.sum())
            row["label_infeasible"] = float((~lab_ok[mm]).mean()) if mm.any() else None
            near = mm & (gap <= 2) if gap is not None else mm
            row["label_infeasible_gap_le2"] = float((~lab_ok[near]).mean()) if near.any() else None
        out[k] = row
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--val", nargs="+", required=True)
    ap.add_argument("--test", nargs="+", default=[])
    ap.add_argument("--history", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", required=True)
    ap.add_argument("--episodes-per-file", type=int, default=None, help="the first N episodes of every file (11-23)")
    a = ap.parse_args()
    sets = lambda xs: [s for x in xs for s in parse_sets(x)]
    missing = [n for n in dict.fromkeys(sets([*a.train, *a.val, *a.test])) if not (DATA / n).exists()]
    if missing:  # 11-23: before training, not after it at the first test set short of rollouts
        raise SystemExit(f"missing rollouts ({len(missing)}): {missing[:5]}")
    tr = load(sets(a.train), a.history, a.episodes_per_file)
    va = load(sets(a.val), a.history, a.episodes_per_file)
    majority = {k: int(np.bincount(tr[2][k][tr[3][k]], minlength=n).argmax()) for k, n in HEADS.items()}

    model = Predictor()
    key = jax.random.PRNGKey(a.seed)
    params = model.init(key, tr[0][:1], tr[1][:1])
    opt = optax.adam(a.lr)
    opt_state = opt.init(params)

    @jax.jit
    def update(params, opt_state, obs, hist, labels, masks):
        loss, grads = jax.value_and_grad(loss_fn)(params, model, obs, hist, labels, masks)
        updates, opt_state = opt.update(grads, opt_state, params)
        return optax.apply_updates(params, updates), opt_state, loss

    rng = np.random.default_rng(a.seed)
    best, best_params, log = -1.0, params, []
    for epoch in range(a.epochs):
        order = rng.permutation(len(tr[0]))
        losses = []
        for i in range(0, len(order) - a.batch + 1, a.batch):
            idx = order[i:i + a.batch]
            params, opt_state, loss = update(params, opt_state, tr[0][idx], tr[1][idx],
                                             {k: v[idx] for k, v in tr[2].items()},
                                             {k: v[idx] for k, v in tr[3].items()})
            losses.append(float(loss))
        val = scores(predict(params, model, va[0], va[1]), va[2], va[3], va[4], majority)
        log.append({"epoch": epoch, "loss": float(np.mean(losses)), "val_next_type": val["next_type"]["acc"]})
        print(f"epoch {epoch} loss {np.mean(losses):.3f} val next_type {val['next_type']['acc']:.3f} "
              f"cell {val['next_cell']['acc']:.3f} prep_room {val['prep_room']['acc']}", flush=True)
        if val["next_type"]["acc"] > best:
            best, best_params = val["next_type"]["acc"], params

    del tr  # 11-23: the training arrays are not needed for the tests (memory: the six-set runs keep three in parallel)
    result = {"args": vars(a), "majority": majority, "types": list(TYPES), "log": log, "sets": {}}
    for name, s in [("val", a.val), *((spec_name(t), [t]) for t in a.test)]:
        data = va if name == "val" else load(sets(s), a.history, a.episodes_per_file)
        result["sets"][name] = scores(predict(best_params, model, data[0], data[1]), data[2], data[3], data[4], majority,
                                      data[5], data[6])
        print(name, {k: round(v["acc"], 3) for k, v in result["sets"][name].items() if v["acc"] is not None}, flush=True)
        data = None  # one test set in memory at a time
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{a.name}.json").write_text(json.dumps(result, indent=1))
    (OUT / f"{a.name}.msgpack").write_bytes(serialization.to_bytes(best_params))
    print("wrote", OUT / f"{a.name}.json")


if __name__ == "__main__":
    main()
