"""The partner-zoo baselines at alert 20 (11-15): CNN self-play, FCP on the zoo population (the whole SP population +
a random partner, each type equally likely) and E3T (no partner model, eps 0.5, EMA 0.1), against IPPO-RNN.
Per method, plan (train, train_test, test) and set: SP (a seed with itself) and XP (two different seeds) per seed;
for FCP-zoo and E3T also x RNN (the method's seed with each of the 10 RNN models, both seats). Per-seed values are
averaged over the sets per seed index (n = 10), compared with the RNN by Welch's t-test, Holm over each plan's
comparisons. Fetches the matrices of ...-alert-20-{cnn,fcpzoo,e3t}-eval and ...-{fcpzoo,e3t}-rnn-eval into
data/eval_cache/zoo/<m>/<plan>/<set>/; the RNN's own matrices are data/eval_cache/alert-20/<plan>/<set>/.
Writes data/zoo_summary.json.
    python results/family_sets_1103/scripts/summarize_zoo.py"""
import gzip, json, os
from collections import defaultdict
import numpy as np
from scipy import stats
import wandb

HERE = "results/family_sets_1103"; CACHE = os.path.join(HERE, "data", "eval_cache")
P = "cilab-overcooked/overcooked-v3-palette-1103-alert-20"
SIX = ["split_2_family", "split_3_family", "outage_2_family", "outage_3_family", "distance_2_family", "distance_3_family"]
FIVE = [s for s in SIX if s != "outage_3_family"]
PLANS = ["train", "train_test", "test"]
# method -> (eval project suffix, sets, label of its seat in a x RNN matrix)
METHODS = {"cnn": ("cnn-eval", SIX, None), "fcpzoo": ("fcpzoo-eval", FIVE, "FCP"), "e3t": ("e3t-eval", SIX, "E3T")}


def fetch(project, sub):
    for r in wandb.Api(timeout=120).runs(project):
        plan = r.config.get("run_label"); s = (r.config.get("source_config") or {}).get("ENV_KWARGS.pool_maps")
        if r.state != "finished" or plan not in PLANS or not s:
            continue
        f = os.path.join(CACHE, sub, plan, s, "agent_reward_episodes.json.gz")
        if not os.path.exists(f):
            next(a for a in r.logged_artifacts() if a.name.startswith("crossplay-matrix")).download(root=os.path.dirname(f))


def pairs(sub, plan, s):
    f = os.path.join(CACHE, sub, plan, s, "agent_reward_episodes.json.gz")
    return json.load(gzip.open(f)) if os.path.exists(f) else None


def per_seed(ps, keep, seat_of=None):
    d = defaultdict(list)
    for p in ps:
        if keep(p):
            ret = [e["team_return"] for e in p["agent_reward_episodes"]]
            for seed in (seat_of(p) if seat_of else {p["agent_0_seed"], p["agent_1_seed"]}):
                d[seed].extend(ret)
    return {k: float(np.mean(v)) for k, v in d.items()}


def scores(sub, plan, s, cross_label=None):
    ps = pairs(sub, plan, s)
    if ps is None:
        return None
    if cross_label:  # the method's seat: its model id names the method's training project, not ...-alert-20-train
        mine = lambda p: {p["agent_0_seed"] if "-alert-20-train/" not in p["agent_0_model_id"] else p["agent_1_seed"]}
        return {"xRNN": per_seed(ps, lambda p: True, mine)}
    return {"SP": per_seed(ps, lambda p: p["agent_0_seed"] == p["agent_1_seed"]),
            "XP": per_seed(ps, lambda p: p["agent_0_seed"] != p["agent_1_seed"])}


def over_sets(per_set):
    """{set: {seed: v}} -> per-seed mean over the sets present for every seed."""
    seeds = sorted(set.intersection(*[set(d) for d in per_set.values()]))
    return np.array([np.mean([per_set[s][k] for s in per_set]) for k in seeds])


def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (len(ps) - i) * ps[j])); adj[j] = run
    return adj


def main():
    for m, (suf, _, lab) in METHODS.items():
        fetch(f"{P}-{suf}", f"zoo/{m}")
        if lab:
            fetch(f"{P}-{m}-rnn-eval", f"zoo/{m}-rnn")
    out = {}
    for plan in PLANS:
        rows = {}
        for m, (_, sets, lab) in METHODS.items():
            own = {s: scores(f"zoo/{m}", plan, s) for s in sets}
            own = {s: v for s, v in own.items() if v}
            rnn = {s: scores("alert-20", plan, s) for s in sets}
            rnn = {s: v for s, v in rnn.items() if v}
            common = sorted(set(own) & set(rnn))
            rows[m] = {"sets": common,
                       "SP": over_sets({s: own[s]["SP"] for s in common}),
                       "XP": over_sets({s: own[s]["XP"] for s in common}),
                       "RNN_SP": over_sets({s: rnn[s]["SP"] for s in common}),
                       "RNN_XP": over_sets({s: rnn[s]["XP"] for s in common})}
            if lab and plan != "train":
                x = {s: scores(f"zoo/{m}-rnn", plan, s, lab) for s in common}
                x = {s: v["xRNN"] for s, v in x.items() if v}
                if x:
                    rows[m]["xRNN"] = over_sets(x); rows[m]["xRNN_sets"] = sorted(x)
        # comparisons with the RNN's XP (same sets), Holm within the plan
        tests = []
        for m, r in rows.items():
            for k in ("XP", "xRNN"):
                if k in r:
                    t = stats.ttest_ind(r[k], r["RNN_XP"], equal_var=False)
                    tests.append((m, k, float(t.statistic), float(t.pvalue)))
        adj = holm(np.array([t[3] for t in tests])) if tests else []
        out[plan] = {m: {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items()} for m, r in rows.items()}
        out[plan]["tests_vs_RNN_XP"] = [dict(method=m, metric=k, t=t, p=p, p_holm=float(a))
                                       for (m, k, t, p), a in zip(tests, adj)]
        print(f"== {plan}")
        for m, r in rows.items():
            line = f"  {m:7s} sets={len(r['sets'])} SP {r['SP'].mean():6.1f} XP {r['XP'].mean():6.1f} | RNN SP {r['RNN_SP'].mean():6.1f} XP {r['RNN_XP'].mean():6.1f}"
            if "xRNN" in r:
                line += f" | xRNN {r['xRNN'].mean():6.1f} (sets {len(r['xRNN_sets'])})"
            print(line)
        for d in out[plan]["tests_vs_RNN_XP"]:
            print(f"    {d['method']} {d['metric']} vs RNN XP: t={d['t']:.2f} p={d['p']:.4f} holm={d['p_holm']:.4f}")
    json.dump(out, open(os.path.join(HERE, "data", "zoo_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
