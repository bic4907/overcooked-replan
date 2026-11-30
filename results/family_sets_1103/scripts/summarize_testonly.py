"""Test-only models (trained on A + F, G; palette_pool_unseen) on the test plan (A F G F G F / A G F G F G) beside the models
trained on A + B-E on the same plan, per alert condition and set: per-seed SP / XP means, Welch t-test of the two models.
Caches the eval artifacts under data/eval_cache/<cond>/testonly_test/<set>/ and writes data/testonly_vs_train_test.json.
    python results/family_sets_1103/scripts/summarize_testonly.py"""
import gzip, json, os
from collections import defaultdict
import numpy as np, wandb
from scipy import stats

HERE = "results/family_sets_1103"; CACHE = os.path.join(HERE, "data", "eval_cache")
CONDS = ["alert-00", "alert-05", "alert-10", "alert-15", "alert-20", "alert-rd"]
SETS = ["split_2_family", "split_3_family", "outage_2_family", "outage_3_family", "distance_2_family", "distance_3_family"]


def seed_scores(path):
    per = {"XP": defaultdict(list), "SP": defaultdict(list)}
    stretch = {"XP": [], "SP": []}
    for pair in json.load(gzip.open(path)):
        for ep in pair["agent_reward_episodes"]:
            for seed in {pair["agent_0_seed"], pair["agent_1_seed"]}:
                per[pair["pair_type"]][seed].append(ep["team_return"])
            stretch[pair["pair_type"]].append(np.asarray(ep["team_rewards"][:450], float).reshape(6, 75).sum(1))
    return ({k: np.array([np.mean(v) for _, v in sorted(d.items())]) for k, d in per.items()},
            {k: np.mean(v, 0).round(2).tolist() for k, v in stretch.items()})


api = wandb.Api(timeout=200)
for cond in CONDS:
    for run in api.runs(f"cilab-overcooked/overcooked-v3-palette-1103-{cond}-eval", per_page=100):
        set_ = (run.config.get("source_config") or {}).get("ENV_KWARGS.pool_maps")
        if run.state != "finished" or run.config.get("run_label") != "testonly_test" or set_ not in SETS:
            continue
        root = os.path.join(CACHE, cond, "testonly_test", set_)
        if not os.path.exists(os.path.join(root, "agent_reward_episodes.json.gz")):
            next(a for a in run.logged_artifacts() if a.name.startswith("crossplay-matrix")).download(root=root)

out = {}
for cond in CONDS:
    for s in SETS:
        to, to_st = seed_scores(os.path.join(CACHE, cond, "testonly_test", s, "agent_reward_episodes.json.gz"))
        tr, tr_st = seed_scores(os.path.join(CACHE, cond, "test", s, "agent_reward_episodes.json.gz"))
        cell = {}
        for m in ("SP", "XP"):
            p = stats.ttest_ind(to[m], tr[m], equal_var=False).pvalue if to[m].std() + tr[m].std() > 0 else 1.0
            cell[m] = {"testonly": round(float(to[m].mean()), 1), "train_model": round(float(tr[m].mean()), 1),
                       "testonly_ci": round(float(1.96 * to[m].std(ddof=1) / np.sqrt(len(to[m]))), 1),
                       "p_welch": float(p), "testonly_stretch": to_st[m], "train_model_stretch": tr_st[m]}
        out.setdefault(cond, {})[s] = cell
json.dump(out, open(os.path.join(HERE, "data", "testonly_vs_train_test.json"), "w"), indent=1)
for cond in CONDS:
    print(cond, "  ".join(f"{s.split('_family')[0]}: SP {out[cond][s]['SP']['testonly']:.0f}/{out[cond][s]['SP']['train_model']:.0f}"
                          f" XP {out[cond][s]['XP']['testonly']:.0f}/{out[cond][s]['XP']['train_model']:.0f}" for s in SETS))
    print("   mean SP", round(np.mean([out[cond][s]["SP"]["testonly"] for s in SETS]), 1), "/",
          round(np.mean([out[cond][s]["SP"]["train_model"] for s in SETS]), 1), " XP",
          round(np.mean([out[cond][s]["XP"]["testonly"] for s in SETS]), 1), "/",
          round(np.mean([out[cond][s]["XP"]["train_model"] for s in SETS]), 1))
