"""Score a trained predictor again without training (11-24): loads results/partner_pred/runs/<name>.msgpack and the test
specs of <name>.json, recomputes every test set with train.scores (now also by_gap_after / pred_infeasible_after: the
steps after the change, i.e. in the target kitchen only) and rewrites the json's "sets" (args and log kept).
    PYTHONPATH=. python baselines/PartnerPred/rescore.py --name sets_h0_s0
11-24 (user: test the six-set predictor on the scripted partners it never saw, BR and H0, collect_planner.py): with
--extra-test, only those test specs (train.py's syntax, name=spec) are scored, into <name>_<suffix>.json ("planners" by
default; <name>.json is left as it is), with the model's majority classes; every episode of a file is read (a planner
file is read one way only, so its 96 episodes give as many sequences as the 48 a file, both ways, of the model's tests),
unless --extra-episodes-per-file says otherwise.
    PYTHONPATH=. python baselines/PartnerPred/rescore.py --name sets_h0_s0 \
        --extra-test br_B/all=br@all/B:7-9 br_B/split_2_family=br@split_2_family/B:7-9 ..."""
import argparse
import json

import jax
from flax import serialization

from baselines.PartnerPred.train import DATA, OUT, Predictor, load, parse_sets, predict, scores, spec_name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--extra-test", nargs="+", default=None, help="score only these specs (11-24)")
    ap.add_argument("--suffix", default="planners", help="--extra-test results: <name>_<suffix>.json")
    ap.add_argument("--extra-episodes-per-file", type=int, default=None, help="--extra-test: first N (default all)")
    a = ap.parse_args()
    res = json.loads((OUT / f"{a.name}.json").read_text())
    args = res["args"]
    sets = lambda xs: [s for x in xs for s in parse_sets(x)]
    epf = args.get("episodes_per_file")
    model = Predictor()
    if a.extra_test:
        extra(a, res, sets, a.extra_episodes_per_file, model)
        return
    va = load(sets(args["val"]), args["history"], epf)
    params = serialization.from_bytes(model.init(jax.random.PRNGKey(0), va[0][:1], va[1][:1]),
                                      (OUT / f"{a.name}.msgpack").read_bytes())
    majority = res["majority"]
    for name, s in [("val", args["val"]), *((spec_name(t), [t]) for t in args["test"])]:
        data = va if name == "val" else load(sets(s), args["history"], epf)
        res["sets"][name] = scores(predict(params, model, data[0], data[1]), data[2], data[3], data[4], majority,
                                   data[5], data[6])
        print(name, round(res["sets"][name]["next_type"]["acc"], 3), flush=True)
        data = None
    (OUT / f"{a.name}.json").write_text(json.dumps(res, indent=1))
    print("rewrote", OUT / f"{a.name}.json")


def extra(a, res, sets, epf, model):
    """--extra-test: the given specs only, written to <name>_<suffix>.json."""
    missing = [n for n in dict.fromkeys(sets(a.extra_test)) if not (DATA / n).exists()]
    if missing:
        raise SystemExit(f"missing rollouts ({len(missing)}): {missing[:5]}")
    args = res["args"]
    params = None
    out = {"model": a.name, "model_args": args, "majority": res["majority"], "types": res["types"],
           "tests": a.extra_test, "episodes_per_file": epf, "sets": {}}
    for t in a.extra_test:
        data = load(sets([t]), args["history"], epf)
        if params is None:
            params = serialization.from_bytes(model.init(jax.random.PRNGKey(0), data[0][:1], data[1][:1]),
                                              (OUT / f"{a.name}.msgpack").read_bytes())
        out["sets"][spec_name(t)] = scores(predict(params, model, data[0], data[1]), data[2], data[3], data[4],
                                           res["majority"], data[5], data[6])
        nt = out["sets"][spec_name(t)]["next_type"]
        print(spec_name(t), "acc", round(nt["acc"], 3), "after_no_none", nt["acc_after_no_none"] and
              round(nt["acc_after_no_none"], 3), flush=True)
        data = None
    path = OUT / f"{a.name}_{a.suffix}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=1))
    tmp.replace(path)
    print("wrote", path)


if __name__ == "__main__":
    main()
