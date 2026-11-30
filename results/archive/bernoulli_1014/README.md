# Bernoulli change-time study (10-14 to 10-21)

The kitchen changes at random times: after a still stretch, each step changes it with probability p (p = 1, 2, 4, 10,
100 %), so a change comes about every 100 steps; the alert is on from the end of the still stretch until the change.
Seven kitchens (Partition-0/1, Blackout-0/1, Inversion-0/1/2), 600-step episodes, 6 seeds; SP hatched, XP solid,
95 % intervals over pairs.

- `bernoulli_window_bars_ippo_fcp.png` — main result: recurrent IPPO (top) and FCP (bottom), the ORACLE (joint plan, not
  told when the kitchen changes) as black diamonds; Inversion-2 left out (user 11-03).
- `bernoulli_window_bars_all.png` — IPPO with the alert window, IPPO given only the time step, and FCP; ORACLE and GREEDY.
- `bernoulli_window_bars_time_only.png` — IPPO alert window vs time step only.
- `bernoulli_window_bars.png` — IPPO alert window alone.
- `data/` — pair tables cached from the evaluation sweeps, planner scores (`planners.jsonl`).
- `scripts/` — the figures above (run from anywhere; `--refresh` pulls the pair tables from W&B again).
