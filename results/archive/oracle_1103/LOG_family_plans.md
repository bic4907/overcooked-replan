## Family sets, fixed evaluation plans (2026-11-03 17:00-20:30)

Env (user 17:00): the six redrawn sets (outage sets again at 17:08) x three fixed plans, 24 episodes each
(settings.FAMILY_PLAN_SETTINGS plan_train / plan_train_test / plan_test = palette_pool_all, pool_maps=set, A first only,
periodic 75, 450 steps, pool_episode_plan). Episode k: reset(PRNGKey(1000+k), episode=k), steps PRNGKey(t). The reset key
changes nothing in a plan episode and the planners are deterministic, so equal kitchen orders are equal episodes
(plan_test: two); pool.main plays one per order and copies it (--no-dedupe to play all). Screens: --episode-ids 0 1 10 15.
Code: settings.episode_of; pool reset(episode=), option know_ahead; replay_jax / waste / fs_gif / fp_trace plan-aware,
replay also checks the per-stretch means. New controller options, all off by default (identity: base options on the new
code, 72/72 episodes with identical actions): supplier / supply_idle, supply_need / supply_stage / supply_solo,
room_stock. Scripts outputs/oracle/fp_*.sh, fp_cells.py; logs palette_logs/fp*.log.

Results (all replay-verified, 18/18 + 27/27 cells EQUAL): outputs/family_sets_1103/oracle_plans.json (final),
oracle_plans_base.json, greedy_plans.json. ORACLE base -> final, per plan mean of six sets: train 186.1 -> 187.4,
train_test 187.9 -> 188.8, test 185.0 -> 191.7 (GREEDY 161.3 / 164.7 / 166.7). Changed sets: outage_3 old supplier +
supply_idle (+7.5/+8.4/+10), split_3 supply_need 4 + stage 3 (+0.9/-4.2/+10), distance_2 supply_need + idle + room_stock
(-0.9/+0.9/+20). Screens that lost (10 ep): know_ahead 75 (-14 avg; -25..-37 on partition), room_stock alone (-60 avg),
supply_solo, no hedging on outage_2 (-35), more outage_2 stock. Waste (base): idle cook-steps per stretch of 150 --
partition 54-71, outage_3 60, distance_2 58-63, outage_2 / distance_3 33-39; pot idle with a free hand 22-45 of 75.
