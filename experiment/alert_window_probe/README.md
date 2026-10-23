# Alert-window probes (evaluation only)

Two analyses of the recurrent IPPO agents (IPPO-RNN) of the 10-15 alert-window
sweep. No training and no W&B writes: checkpoints are downloaded read-only with
`wandb.Api` (cached under `artifacts/<run id>/`), and results go to local JSONL.

Policies: `cilab-overcooked/overcooked-v3-bernoulli-hm50each-{p}-ippo-alert-window-rnn-1015_train`,
seeds 0-5 per kitchen, artifact alias `final`; the newest finished run per seed.
The env is rebuilt from the run's own `ENV_KWARGS` (bernoulli_schedule,
max_steps 600, transition_alert_scope=window, schedule_still_after_change), and
the loader refuses a run whose (H, p) does not match the setting.

| setting | H (still stretch) | p (change prob.) | window |
|---|---|---|---|
| p01  | 0  | 0.01 | always on (each "onset" after the first is a change) |
| p02  | 50 | 0.02 | from step change+50 until the next change |
| p04  | 75 | 0.04 | " |
| p10  | 90 | 0.10 | " |
| p100 | 99 | 1.00 | exactly 1 step (change every 100 steps) |

Kitchens: split_0, split_1, outage_0, outage_1, distance_0, distance_1, distance_2.

## What is measured

Self-play (the same seed in both seats). A normal episode is played with the
alert visible; at each alert onset (up to `--max-onsets` per episode) the
state and both agents' GRU states are taken and two branches are played from
there with the same action-sampling and env keys:

* **A** alert visible (as trained, `transition_observer=both`);
* **B** alert masked for both seats from the onset to the end of the branch
  (the same state read through an env with `transition_observer=none`; the
  observation keeps its width, only the countdown and change-mask channels
  are zero).

A branch runs `--cap + --post` steps (default 100 + 50, cut at the episode end).
Per step since onset: both branches' actions, rewards, the alert flag and
layout change of A, and the Jensen-Shannon divergence (base 2, in [0, 1])
between the alert-visible policy and the alert-masked policy **on A's own
states**: `js_shadow` (masked policy carries its own GRU state fed only masked
observations since the onset) and `js_instant` (A's GRU state, only this
step's observation masked). Per onset: action divergence and JS over the window
(onset until the change, at most `--cap` steps), return and deliveries in the
window and in the `--post` steps after the change, first step the actions
differ. Records of episode < `--trace-episodes` also store both branches'
routes and the onset kitchen for the trace panels.

**Analysis 1** (`branch_divergence.py`): the env as trained.

**Analysis 2** (`false_alarm.py`): the env with `cancel_layout_changes=True` --
the schedule and every window alert run as drawn but the kitchen never leaves
its first phase, so each alert is false. Besides the onset branches above
(`kind="onset"`, the "change" is the drawn change that does not come), whole
episodes are played twice from the same reset with the same keys, alert
visible vs masked throughout (`kind="episode"`): return over the episode,
inside and outside the alert windows, and per window, plus the fraction of
steps on which the joint action differs.

## Run (one GPU, after the other experiments are done)

Each command covers all 5 settings x 7 kitchens x seeds 0-5 (8 reset keys,
up to 4 onsets each). `--skip-existing` makes a rerun resume.

```bash
cd /home/cilab/Projects/Py/overcooked-replan
export PYTHONPATH=$PWD XLA_PYTHON_CLIENT_PREALLOCATE=false CUDA_VISIBLE_DEVICES=0
PY=/home/cilab/anaconda3/envs/overcooked-replan/bin/python
mkdir -p outputs/alert_window_probe

$PY experiment/alert_window_probe/branch_divergence.py --skip-existing \
    2>&1 | tee outputs/alert_window_probe/divergence.log
$PY experiment/alert_window_probe/false_alarm.py --skip-existing \
    2>&1 | tee outputs/alert_window_probe/false_alarm.log

$PY experiment/alert_window_probe/plot_divergence.py     # -> outputs/alert_window_probe/figures/
$PY experiment/alert_window_probe/plot_false_alarm.py
```

Subsets: `--setting p04 p10 --layout split_0 distance_2 --seeds 0 1 2 --episodes 4 --max-onsets 2`.
Other options: `--greedy` (mode instead of sampling), `--cap`, `--post`,
`--key-seed`, `--trace-episodes`, `--out <dir>`. The two analyses can share the
GPU (small batches; not measured on GPU yet).

Outputs:

* `outputs/alert_window_probe/divergence/<setting>_<layout>.jsonl` (one row per onset)
* `outputs/alert_window_probe/false_alarm/<setting>_<layout>.jsonl` (`kind` episode / onset)
* `outputs/alert_window_probe/figures/`: `divergence_curves`, `traces_<setting>` (one
  representative onset per kitchen: the traced onset whose window action
  divergence is nearest the kitchen median, window >= `--min-window` steps),
  `false_alarm_curves`, `false_alarm_cost` (PDF + PNG, 7.03 in wide, Linux
  Libertine O 6.9/7.2/7.5 pt), and `divergence_summary.csv`, `false_alarm_summary.csv`.

Cost: on CPU a cell (setting x kitchen) takes ~35 s, almost all of it the
compile and checkpoint download; each further seed ~2 s. Whole sweep, per
analysis: 35 cells, estimated 20-40 min on one GPU (compile-bound; not yet measured), ~80 MB of
JSONL.

## Smoke test (CPU)

```bash
export PYTHONPATH=$PWD JAX_PLATFORMS=cpu
S=outputs/alert_window_probe/smoke
$PY experiment/alert_window_probe/branch_divergence.py --setting p04 --layout split_0 --seeds 0 --episodes 1 --max-onsets 3 --out $S/divergence
$PY experiment/alert_window_probe/false_alarm.py      --setting p04 --layout split_0 --seeds 0 --episodes 1 --max-onsets 3 --out $S/false_alarm
$PY experiment/alert_window_probe/plot_divergence.py  --in $S/divergence  --out $S/figures --min-n 1 --max-k 25
$PY experiment/alert_window_probe/plot_false_alarm.py --in $S/false_alarm --out $S/figures --min-n 1 --max-k 25
```
