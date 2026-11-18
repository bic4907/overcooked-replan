# Advance-notice experiments (paper §6.2, §6.3)

Both experiments pair rollouts that differ only in whether one seat sees the
20-step transition warning (`transition_observer` of the environment). The
observation keeps its 31 channels in both arms; only the countdown and
change-mask channels of the informed seat are gated to zero, and the
partner's observation is identical across arms.

Policies: the ten-seed 0921 training projects, `overcooked-v3-ippo-rnn-0921_train`
(`rnn`) and `overcooked-v3-fcp-0921_train` (`fcp`), both trained with the
warning on the two seats. Seeds 0-9; a cell needs at least `--min-seeds` (6)
to run. The loader also knows `rnn_a`
(`...-observer-a-0921_train`, warning on agent_0 alone) and `cnn`, neither of
which is part of the reported set. Every checkpoint is
shape-checked against the current kitchen and scored in self-play and beside
H0 before use.

Run with the conda env that has GPU JAX and wandb:

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=/home/cilab/anaconda3/envs/overcooked-replan/bin/python
bash experiment/notice/run_all.sh probe rnn fcp   # §6.2 seat 0, ~2.5 min per cell
bash experiment/notice/run_probe_rest.sh             # §6.2 Inversion, informed seat 1
bash experiment/notice/run_all.sh behavior rnn fcp   # §6.3, ~4 min per cell
# (the same cells are on W&B sweeps; see Sweeps below. Add --wandb-mode
#  disabled to either script to keep a local run off W&B.)
$PY experiment/notice/summarize_probe.py             # -> outputs/notice/alert_preparation_data.json
$PY experiment/notice/plot_alert_preparation.py --endpoint initiation   # Figure 7
$PY experiment/notice/summarize_behavior.py --arm rnn                               # layout means, cluster CSV
$PY experiment/notice/partial_r_signflip.py outputs/notice/partial_r_cluster_scores_rnn.csv
$PY experiment/notice/plot_behavior_notice.py --arm rnn                             # Figure 8
```

## Sweeps

The policies are the ten-seed 0921 training projects `rnn`
(`overcooked-v3-ippo-rnn-0921_train`) and `fcp`
(`overcooked-v3-fcp-0921_train`), both trained with the warning on the two
seats. Every cell -- one kitchen,
one baseline, one informed seat -- is its own W&B run carrying the endpoint
rates, the per-seed rates and its jsonl as an artifact. Ids are in
`SWEEPS.txt`; from the repository root:

```bash
conda activate overcooked-replan        # GPU JAX + wandb
GPUS="0" bash experiment/run_agents_sequential.sh \
  cilab-overcooked/overcooked-v3-notice-probe-10seed-0923/id439r3a \
  cilab-overcooked/overcooked-v3-notice-probe-10seed-0923/w7jlakjd \
  cilab-overcooked/overcooked-v3-notice-behavior-10seed-0923/zxcz5mx5
```

The runner starts one agent per GPU listed in `GPUS` and waits for a sweep
to finish before beginning the next; it also sets `CUDA_VISIBLE_DEVICES`,
the JAX allocator variables and `PYTHONPATH`, and refuses GPU ids this
machine does not expose. Pass a single sweep ref to run only that one.

A probe cell takes about 2.5 minutes and a behaviour cell about 4: the
cross-play grid is ordered pairs of distinct seeds, so ten seeds give 90
pairs where six gave 30, and each pair is played in both seats over four
episode keys as three rollouts (notice, control, chance reference). The runs also write the same
jsonl files into `outputs/notice/`, which is what the summarisers read.

The informed seat is the agent the intervention acts on: its countdown and
change-mask channels are filled in one arm and zeroed in the other, while
the partner's observation is identical in both. Seat 0 is agent_0, which is
also the only seat the `rnn_a` policies ever saw a warning in, so that arm
is refused with `--informed-seat 1`.

## Paper figures

`results/paper/` holds only the figures the paper uses, rendered with
`--out-dir results/paper`; everything else stays in `results/` as working
output. What is in there now:

| file | what it is |
|---|---|
| `behavior_as_notice_rnn_drop.{pdf,png}` | §6.3, IPPO-RNN: the partner's behavioural divergence against evaluation Drop |
| `behavior_as_notice_rnn_return.{pdf,png}` | §6.3, IPPO-RNN: the same against episode return |

```bash
$PY experiment/notice/plot_behavior_notice.py --arm rnn --out-dir results/paper
```

Each panel is its own figure, with no caption line inside it -- the paper's
subfigure caption carries that -- and `--scale` multiplies every font size
if a column needs larger type.

## §6.2 `probe_preparation.py`

100 probe states per kitchen = 5 partner positions × 5 task-progress
conditions × 4 informed-agent inventories, placed at step 55 (20 steps before
the first A→B boundary). Each is played from every training seed under 3
partner streams, twice: warning visible to the informed seat or masked. The
informed policy's recurrent state comes from a shared 55-step warm-up from
reset.

The partner is the heuristic cook H0 (`prob_wait=0.5`), **fixed and
alert-blind** (`--partner-knowledge static`): it plans on a frozen copy of
the kitchen it started in, so it neither counts down nor knows another
kitchen is coming, and it behaves identically in both arms. The probe
therefore reads what the informed agent does beside a partner that is not
preparing. `schedule` (phases known, countdown hidden) and `full`
(everything) are kept as contrasts.

Endpoints (Table 1):

| family | initiation | completion |
|---|---|---|
| Partition | crosses into the other phase-B room and is in a different room from the partner at the boundary | same |
| Blackout | picks up a plate before the dispensers vanish, from a dispenser or off a counter | picks a fresh one from a dispenser and leaves it on a counter that still holds a plate at the boundary |
| Inversion | when the boundary lands, is standing where the ingredient supply the change switches on will be as close as it could be from any cell reachable beforehand — waiting at the mouth of an opening that has not opened yet | …and draws from that supply inside the 20 post-steps |

Both Inversion kitchens switch an ingredient supply **on** for the informed cook at the boundary. The republished distance_0 (11x7 `dual-handoff-recipe-priority`, main 8b73f2f) keeps
its two rooms apart and moves the shared piles' one opening from one room to the other;
distance_1 swaps the pile and the serving window between the ends of the room. `activating_source()` finds that supply per kitchen and returns the shortest walk the cook
could be waiting with when the change lands — the opening itself is usually a wall until
then, so its mouth is the bar. The informed cell is (9, 2) in distance_0 (supply unreachable
-> 5 steps, 2 at best) and (4, 3) in distance_1 (6 -> 3 steps, 1 at best); both seats stand on
it, so the seat only chooses which policy head plays it. `receding_station()` scores the
mirror cook, whose supply goes away, and is kept for diagnostics only: notice makes that cook
disengage and the disengagement loses points.

Statistics: per-seed rate over 300 pairs, six-seed mean, 95% seed-bootstrap
CI, Δ = notice − masked, exact two-sided sign-flip p over the six seed
differences (minimum 2/64 = 0.03125).

## §6.3 `behavior_as_notice.py`

Cross-play pairs (i ≠ j) of one arm, informed seat 0 and 1, 4 episode keys,
three sampled rollouts each: control (nobody warned, stream k), notice (only
the informed seat warned, stream k), reference (nobody warned, stream k').
The uninformed partner's completed subtasks in the 20 steps before each
kitchen change — ingredient acquisition, pot insertion, plate acquisition,
soup acquisition — form a distribution compared with the reference window by
base-2 JSD; a window is eligible when both sides have at least one event.
Drop and recovery use `baselines/common/adaptation_metrics.py` with the 75-step
schedule (window 30, horizon 75, Drop over 60), directions macro-averaged.
Seed-level paired tests use the informed policy's training seed; the
across-layout correlation of ΔJSD with Drop reduction gets an exact
permutation p (6! orderings); `partial_r_cluster_scores_<arm>.csv` feeds the
paper's cluster sign-flip script. H0 is not involved.

## Notes

- FCP's Blackout best responses never fetch a plate from a dispenser (supplier-only role: zero
  in self-play and in the repository's own 09-21 evaluation, 40–120 beside
  H0), so FCP's Blackout completion is 0% by construction and its §6.3
  Blackout cells have no Drop; its 3% initiation is the occasional plate
  lifted off a counter.
- Earlier runs are archived beside the data: `outputs/notice/h0_full/`
  (H0 shown the countdown) and `outputs/notice/h0_oldplanner/` (H0 before the
  planner rework). No contrast moves by more than 4.4 pp across the three, so
  the effect depends on neither what H0 knows nor which planner it runs.
- Figure 7 follows the paper: one contrast per scenario and baseline, the
  scenario's two kitchens averaged within each training seed. The per-kitchen
  contrasts stay in `alert_preparation_data.json` (`scope: "kitchen"`) and in
  RESULTS.md. Figure 8 carries a 95% seed-bootstrap interval on both axes.
- Results table: `outputs/notice/RESULTS.md`.
