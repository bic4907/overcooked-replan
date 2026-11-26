# ORACLE / GREEDY planners on the palette 1103 maps (train B-E / test F, G; ABBBBB; three fixed evaluation plans)

ORACLE = one plan for both cooks (joint planner, knows the change times and coming kitchens); GREEDY = each cook plans
alone. Code: `baselines/oracle/` (pool.py, planner.py, controllers.py, greedy.py, settings.py, replay_jax.py, waste.py).
Every number is replayed in the experiments' JAX env and checked equal (episode k: reset(PRNGKey(1000+k), episode=k),
step keys PRNGKey(t)).

- Scores per plan (train / train_test / test) and set, total and per 75-step stretch: `oracle_plans.json` (current best),
  `oracle_plans_base.json` (before the 11-03 options), `greedy_plans.json` — kept in `results/family_sets_1103/` while
  the oracle work of 11-05 still writes there; to be moved here when it ends.
- GIFs of the base ORACLE (first episode of each set and plan) are kept beside the RNN ones, by method: `results/family_sets_1103/gifs/oracle/`.
- `LOG_family_plans.md` — the work log from 11-03 on (what was built, what lost, where the time goes).
Working files (recorded actions, screens, logs) stay in `outputs/oracle/`.
