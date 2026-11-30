"""Split-population FCP pilot (11-10, alert 20): per set and plan, the mean return of the cross-half pairs (best responses
0-4 trained on population half A, 5-9 on half B: zero-shot), the same-half pairs and self-play, beside the shared-population
FCP (data/fcp_eval_summary.json) and the RNN (data/palette_eval_summary.json). Caches the matrices under
data/eval_cache/fcp_split/, writes data/fcp_split_summary.json.
    python results/family_sets_1103/scripts/summarize_fcp_split.py"""
import gzip, json, os
import numpy as np
import wandb

HERE = "results/family_sets_1103"; D = os.path.join(HERE, "data")
api = wandb.Api(timeout=120)
fcp = json.load(open(os.path.join(D, "fcp_eval_summary.json"))); rnn = json.load(open(os.path.join(D, "palette_eval_summary.json")))
out = {}
for r in api.runs("cilab-overcooked/overcooked-v3-palette-1103-alert-20-fcp-split-eval"):
    if r.state != "finished":
        continue
    plan = r.config.get("run_label"); s = (r.config.get("source_config") or {}).get("ENV_KWARGS.pool_maps")
    root = os.path.join(D, "eval_cache", "fcp_split", "alert-20", plan, s); f = os.path.join(root, "agent_reward_episodes.json.gz")
    if not os.path.exists(f):
        next(a for a in r.logged_artifacts() if a.name.startswith("crossplay-matrix")).download(root=root)
    v = {"SP": [], "same": [], "cross": []}
    for p in json.load(gzip.open(f)):
        a, b = p["agent_0_seed"], p["agent_1_seed"]; m = np.mean([e["team_return"] for e in p["agent_reward_episodes"]])
        v["SP" if a == b else "same" if (a < 5) == (b < 5) else "cross"].append(m)
    out.setdefault(s, {})[plan] = {k: float(np.mean(x)) for k, x in v.items()} | {
        "shared_XP": fcp.get("alert-20", {}).get(plan, {}).get(s, {}).get("XP"),
        "rnn_SP": rnn.get("alert-20", {}).get(plan, {}).get(s, {}).get("SP"),
        "rnn_XP": rnn.get("alert-20", {}).get(plan, {}).get(s, {}).get("XP")}
json.dump(out, open(os.path.join(D, "fcp_split_summary.json"), "w"), indent=1)
for s, d in out.items():
    for plan in ("train", "train_test", "test"):
        if plan in d:
            x = d[plan]
            print(f"{s:18s} {plan:10s} cross {x['cross']:6.1f}  same {x['same']:6.1f}  SP {x['SP']:6.1f} | shared-pop XP "
                  f"{x['shared_XP'] or float('nan'):6.1f} | RNN SP {x['rnn_SP']:6.1f} XP {x['rnn_XP']:6.1f}")
