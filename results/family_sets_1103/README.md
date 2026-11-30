# Palette 1103 results (moved from outputs/family_sets_1103 on 11-05; that path is now a link here) (train B-E / test F, G; ABBBBB; alert 00 05 10 15 20 rd)

- `maps/` — the six family sets as redrawn 11-03 (A | training changes B-E | test changes F, G).
- `alert_sweep/` — models trained on A + B-E, all six alert conditions, three evaluations (train / train_test / test):
  - `paper_alert_main_spxp` (mean of the six sets, column width) and `paper_alert_sets_spxp` (per set): SP hatched behind, XP solid.
  - `paper_alert_stretch[_sets]` (XP) and `paper_alert_stretch[_sets]_sp` (SP): points per 75-step stretch, oracle dashed.
- `alert20/` — alert fixed at 20 (the 11-02 setting), drawn as the 11-02 family figures: `paper_a20_main_<plan>` (SP/XP per set),
  `paper_a20_stretch_<plan>` (RNN XP vs oracle per stretch).
- `maptest/` — Blackout 2 against its two map tests (11-06, alert-20 RNN, 10 seeds; train_test and test plans): `maptest_main`
  (SP/XP episode return), `maptest_stretch` (points per 75-step stretch), `maptest_kitchens` (points per kitchen A-G);
  the maps with their kitchen points in `maps/blackout2_maptest.png` (scripts `plot_maptest.py`, `render_maptest.py`).
- `blackout/` — the two Blackout sets by method (11-10, `plot_blackout.py`): IPPO-RNN (A + B-E), FCP (4-map pool) and the
  full-pool RNN, whatever evaluations have finished: `blackout1_alert_methods` (Blackout 1 per alert condition and plan),
  `blackout_a20_methods` (alert 20: Blackout 1, Blackout 2 and its map tests), `blackout1_stretch_a20` (points per 75-step
  stretch). FCP and full-pool artifacts are cached under `data/eval_cache/{fcp,full}/`.
- `behavior/<method>/<plan>/` — what the agents do around the kitchen changes (11-10), every alert length, 10 SP + 20 XP pairs
  x 24 episodes per set, one map per row, SP and XP in separate files (`*_sp`, `*_xp`); one folder per behaviour:
  `points/` and `stay/` (`episode_*` over the whole episode, `change_*` lined up at each change, `bars_*` per change),
  `split/` (Partition: agents in different rooms -- `episode_*` against the kitchen 20 steps on, `change_*`, `bars_*`),
  `stock/` (Blackout: lost-kind items within reach of the rooms that lose a kind, 75 steps before to 75 after),
  `handoff/`, `path_eff/`, `dead_face/` (`bars_*`). Step records by `behavior_rollouts.py`
  (data/behavior/<cond>/<method>/<plan>/<set>.npz, greedy actions, the evaluation's episodes exactly), metrics by
  `behavior_metrics.py` (data/behavior/metrics.json), figures by `plot_behavior.py` (METHOD, PLAN).
- `data/` — `eval_cache/` (eval artifacts per condition/plan/set), `palette_eval_summary.json` (W&B run summaries),
  `alert_sweep_means_{XP,SP}.json` (means and 95 % CIs behind the main figure).
- `oracle_plans.json`, `oracle_plans_base.json`, `greedy_plans.json` — planner scores per plan and set (kept here while the oracle
  work writes to them; to move under `oracle/` when it ends).
- `gifs/` — one folder per method, files named `<n>_<set>_<plan>...` (`1_partition_1` ... `6_inversion_2`):
  - `rnn/sp/`, `rnn/xp/` — alert-20 IPPO-RNN models (11-06; alert-10 before), one self-play and one cross-play episode per set and plan (train,
    train_test), the pair nearest the mean: `<n>_<set>_<plan>_<seeds>.gif`.
  - `oracle/` — the base ORACLE, first episode of each set and plan (train, train_test, test): `<n>_<set>_<plan>_ep<k>.gif`.
- `scripts/` — the scripts that make all of the above (run from the repository root).
