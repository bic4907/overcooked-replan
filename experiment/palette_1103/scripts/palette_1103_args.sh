# 11-03 17:xx (user): the palette train/test runs. Sourced by offline_rnn_job.sh / online_job.sh.
#   pal_args <exp> <set> <seed>   exp = pal_<cond> (train on A + B-E) or pto_<cond> (test only: train on A + F, G)
#   cond = a0 (no alert: observer none, channel kept at 0) | a5 a10 a15 a20 (alert that many steps ahead)
#        | ar (each change's alert drawn from 5-20). Countdown always reads steps left / 20.
# ABBBBB (pool_original_first_only), 450 steps, 10 seeds per set, as the family sets of 11-02.
# Sets PAL_ARGS (the training script's arguments) and PROJECT. Each method's hyperparameters are conf/baseline/<method>.yaml
# (+baseline=...; 11-18, user: keep them in the repo); the experiment's names, paths and step budgets stay here.
pal_args() {
  local kind=${1%%_*} cond=${1#*_} set_=$2 seed=$3 obs=both warn=20 range="" name layout=palette_pool tag=""
  case $cond in
    a0) obs=none; name=alert-00 ;;
    a5|a10|a15|a20) warn=${cond#a}; name=alert-$(printf %02d $warn) ;;
    ar) range="'++ENV_KWARGS.transition_warning_range=[5,20]'"; name=alert-rd ;;
    *) return 1 ;;
  esac
  # 11-06 (user): pall = the full pool, trained on A + all six changes B-G (palette_pool_all), in the condition's projects
  # with _full appended (user), group full-<c>.
  case $kind in pal|fpop|fbr|fbs|fzr|pcn|ppp|pe3|mpp|mbr|pud|pbt|zbc) ;; pto) layout=palette_pool_unseen; tag=testonly- ;; pall) layout=palette_pool_all; tag=full- ;; *) return 1 ;; esac
  # 11-03 (user): one train / eval project per alert condition; the test-only models share it (group testonly-<c>).
  PROJECT=overcooked-v3-palette-1103-$name-train
  # 11-06 (user): the Blackout 2 map tests (sets outage_3_maptest[_swap]) go to their own *_maptest projects.
  local rev=palette-1103-traintest
  # (only the RNN / test-only runs of a map test; 11-10 (user): FCP and full pool on Blackout 2 = outage_3_family
  # in the regular projects)
  case $kind:$set_ in pal:*_maptest*|pto:*_maptest*) PROJECT=${PROJECT}_maptest; tag=maptest-$tag; rev=palette-1103-maptest ;; esac
  [ $kind = pall ] && PROJECT=${PROJECT}_full
  PAL_ARGS="++TRANSITION_OBSERVER=$obs ++ENV_KWARGS.transition_observer=$obs ++ENV_KWARGS.schedule_period=75 \
++ENV_KWARGS.transition_alert_scope=every ++ENV_KWARGS.transition_warning_steps=$warn \
++ENV_KWARGS.transition_countdown_scale=20 $range ++ENV_KWARGS.pool_original_first_only=true \
scenario=palette_pool ENV_KWARGS.layout=$layout ENV_KWARGS.pool_maps=$set_ SEED=$seed ARCHITECTURE=rnn \
TOTAL_TIMESTEPS=30000000 REW_SHAPING_HORIZON=15000000 ENV_KWARGS.layout_mode=periodic_schedule \
ENV_KWARGS.max_steps=450 RECORD_MAX_STEPS=450 recording=disabled ENTITY=cilab-overcooked \
LAYOUT_REVISION=$rev WANDB_GROUP=palette_1103_$tag$name SAVES_DIR=saves/palette_1103/$tag$name/rnn \
PROJECT=$PROJECT"
  PAL_PROG=baselines/IPPO/ippo_overcooked_v3.py
  # 11-06 (user): the paper FCP of this setting, per alert condition, its own project ...-<c>-fcp-train (user):
  #   fpop = the population, SP seeds 10-19 per set, init + every 1 % + final checkpoints with returns, kept on the GPU
  #          that trained them (no artifact); fbr = the best response, seeds 0-9, against the set's three partners per
  #          population run (population_selected, FCP.selection half_reward), on the GPU of population seed 10+k.
  local F=saves/palette_1103_fcp/$name
  case $kind in
    fpop) PROJECT=overcooked-v3-palette-1103-$name-fcp-train
      PAL_ARGS="${PAL_ARGS/WANDB_GROUP=palette_1103_$name /WANDB_GROUP=palette_1103_fcp-population-$name }"
      PAL_ARGS="${PAL_ARGS/SAVES_DIR=saves\/palette_1103\/$name\/rnn/SAVES_DIR=$F/population}"
      PAL_ARGS="${PAL_ARGS/PROJECT=overcooked-v3-palette-1103-$name-train/PROJECT=$PROJECT} +baseline=fcp_population" ;;
    fbr) PROJECT=overcooked-v3-palette-1103-$name-fcp-train; PAL_PROG=baselines/BR/fcp_overcooked_v3.py
      PAL_ARGS="${PAL_ARGS/WANDB_GROUP=palette_1103_$name /WANDB_GROUP=palette_1103_fcp-$name }"
      PAL_ARGS="${PAL_ARGS/SAVES_DIR=saves\/palette_1103\/$name\/rnn/SAVES_DIR=$F/fcp}"
      PAL_ARGS="${PAL_ARGS/PROJECT=overcooked-v3-palette-1103-$name-train/PROJECT=$PROJECT} +baseline=fcp \
FCP.population_dir=$F/population_selected" ;;
    # 11-10 (user): FCP with split populations, so best responses of the two halves never share a partner and their
    # cross-play is zero-shot: seeds 0-4 train against population seeds 10-14 (population_split/A), 5-9 against 15-19
    # (B); own project ...-<c>-fcp-split-train.
    fbs) PROJECT=overcooked-v3-palette-1103-$name-fcp-split-train; PAL_PROG=baselines/BR/fcp_overcooked_v3.py
      local grp=A; [ $seed -ge 5 ] && grp=B
      PAL_ARGS="${PAL_ARGS/WANDB_GROUP=palette_1103_$name /WANDB_GROUP=palette_1103_fcp-split-$name }"
      PAL_ARGS="${PAL_ARGS/SAVES_DIR=saves\/palette_1103\/$name\/rnn/SAVES_DIR=$F/fcp_split}"
      PAL_ARGS="${PAL_ARGS/PROJECT=overcooked-v3-palette-1103-$name-train/PROJECT=$PROJECT} +baseline=fcp \
FCP.population_dir=$F/population_split/$grp" ;;
    # 11-12 (user): the partner zoo as one FCP population -- the whole SP population (seeds 10-19, three partners each)
    # plus a random partner as likely as the whole population (each partner type equally likely, user 11-12);
    # BR seeds 0-9, own project ...-<c>-fcp-zoo-train.
    fzr) PROJECT=overcooked-v3-palette-1103-$name-fcp-zoo-train; PAL_PROG=baselines/BR/fcp_overcooked_v3.py
      PAL_ARGS="${PAL_ARGS/WANDB_GROUP=palette_1103_$name /WANDB_GROUP=palette_1103_fcp-zoo-$name }"
      PAL_ARGS="${PAL_ARGS/SAVES_DIR=saves\/palette_1103\/$name\/rnn/SAVES_DIR=$F/fcp_zoo}"
      PAL_ARGS="${PAL_ARGS/PROJECT=overcooked-v3-palette-1103-$name-train/PROJECT=$PROJECT} +baseline=fcp \
FCP.population_dir=$F/population_selected ++FCP.scripted_partners={random:population}" ;;
    # 11-12 (user): CNN self-play beside the RNN (partner zoo / SP baseline), seeds 0-9, own project ...-<c>-cnn-train
    # (the RNN evaluations filter the train project by ALGORITHM only).
    pcn) PROJECT=overcooked-v3-palette-1103-$name-cnn-train
      PAL_ARGS="${PAL_ARGS/WANDB_GROUP=palette_1103_$name /WANDB_GROUP=palette_1103_cnn-$name }"
      PAL_ARGS="${PAL_ARGS/SAVES_DIR=saves\/palette_1103\/$name\/rnn/SAVES_DIR=saves/palette_1103/$name/cnn}"
      PAL_ARGS="${PAL_ARGS/ARCHITECTURE=rnn/ARCHITECTURE=cnn}"
      PAL_ARGS="${PAL_ARGS/PROJECT=overcooked-v3-palette-1103-$name-train/PROJECT=$PROJECT}" ;;
    # 11-12 (no reply in 5 min -> default): Population Play for the partner zoo, 4 members trained together (random
    # pairing per episode), 3e7 steps for the whole population (the FCP paper leaves per-member steps open; user:
    # then the population total), seeds 20-21, own project ...-<c>-pp-train; members saved as vmap0-3.
    ppp) PROJECT=overcooked-v3-palette-1103-$name-pp-train; PAL_PROG=baselines/Population/pp_overcooked_v3.py
      PAL_ARGS="${PAL_ARGS/WANDB_GROUP=palette_1103_$name /WANDB_GROUP=palette_1103_pp-$name }"
      PAL_ARGS="${PAL_ARGS/SAVES_DIR=saves\/palette_1103\/$name\/rnn/SAVES_DIR=saves/palette_1103/$name/pp}"
      PAL_ARGS="${PAL_ARGS/PROJECT=overcooked-v3-palette-1103-$name-train/PROJECT=$PROJECT} +baseline=pp" ;;
    # 11-12 (user: use it if the E3T paper backs it): E3T without its partner-prediction module, as ZSC-Eval (app. C.2)
    # runs it -- partner = soft copy of the learner (alpha 0.1), random action with probability 0.5 each step; the RNN
    # self-play hyperparameters (LR, ENT, GAE as ippo_overcooked_v3), seeds 0-9, own project ...-<c>-e3t-train.
    pe3) PROJECT=overcooked-v3-palette-1103-$name-e3t-train; PAL_PROG=baselines/BR/fcp_overcooked_v3.py
      PAL_ARGS="${PAL_ARGS/WANDB_GROUP=palette_1103_$name /WANDB_GROUP=palette_1103_e3t-$name }"
      PAL_ARGS="${PAL_ARGS/SAVES_DIR=saves\/palette_1103\/$name\/rnn/SAVES_DIR=saves/palette_1103/$name/e3t}"
      PAL_ARGS="${PAL_ARGS/PROJECT=overcooked-v3-palette-1103-$name-train/PROJECT=$PROJECT} +baseline=e3t" ;;
    # 11-16 (user: consider the E3T paper's PBT / MEP): MEP (Zhao et al., AAAI 2023). mpp = stage 1, the population:
    # 5 members in one run, each in self-play, reward + 0.01 * -log pi_bar (arXiv 2112.11701 alg. 1, app. D), 3e7
    # steps per member like an FCP population member (1.5e8 for the run; shaping annealed by each member's 1.5e7),
    # init + every 1 % + final checkpoints with returns, seed 30. mbr = stage 2, best responses seeds 0-9 against the
    # set's 15 partners (each member's update 0 / half / final, mep_selected) drawn by rank(1/R)^3 (sec. 3.4, app. D);
    # FCP best-response hyperparameters as fbr. Both in ...-<c>-mep-train.
    mpp) PROJECT=overcooked-v3-palette-1103-$name-mep-train; PAL_PROG=baselines/Population/pp_overcooked_v3.py
      PAL_ARGS="${PAL_ARGS/WANDB_GROUP=palette_1103_$name /WANDB_GROUP=palette_1103_mep-population-$name }"
      PAL_ARGS="${PAL_ARGS/SAVES_DIR=saves\/palette_1103\/$name\/rnn/SAVES_DIR=$F/mep_population}"
      PAL_ARGS="${PAL_ARGS/TOTAL_TIMESTEPS=30000000 REW_SHAPING_HORIZON=15000000/TOTAL_TIMESTEPS=150000000 REW_SHAPING_HORIZON=75000000}"
      PAL_ARGS="${PAL_ARGS/PROJECT=overcooked-v3-palette-1103-$name-train/PROJECT=$PROJECT} +baseline=mep_population" ;;
    mbr) PROJECT=overcooked-v3-palette-1103-$name-mep-train; PAL_PROG=baselines/BR/fcp_overcooked_v3.py
      PAL_ARGS="${PAL_ARGS/WANDB_GROUP=palette_1103_$name /WANDB_GROUP=palette_1103_mep-br-$name }"
      PAL_ARGS="${PAL_ARGS/SAVES_DIR=saves\/palette_1103\/$name\/rnn/SAVES_DIR=$F/mep_br}"
      PAL_ARGS="${PAL_ARGS/PROJECT=overcooked-v3-palette-1103-$name-train/PROJECT=$PROJECT} +baseline=mep_br \
FCP.population_dir=$F/mep_selected" ;;
    # 11-16 (user: implement UPD): UPD (arXiv 2508.06336, alg. 2) on the E3T path -- partner = the learner's current
    # policy mixed with a random one, eps ~ U(0,1) and a Dirichlet(1)-biased random policy with probability 0.5, per env
    # and episode; without UPD's partner model and variance buffer (the paper's 'w/o l'), learner seat only, as our E3T;
    # RNN self-play hyperparameters, seeds 0-9, own project ...-<c>-upd-train.
    pud) PROJECT=overcooked-v3-palette-1103-$name-upd-train; PAL_PROG=baselines/BR/fcp_overcooked_v3.py
      PAL_ARGS="${PAL_ARGS/WANDB_GROUP=palette_1103_$name /WANDB_GROUP=palette_1103_upd-$name }"
      PAL_ARGS="${PAL_ARGS/SAVES_DIR=saves\/palette_1103\/$name\/rnn/SAVES_DIR=saves/palette_1103/$name/upd}"
      PAL_ARGS="${PAL_ARGS/PROJECT=overcooked-v3-palette-1103-$name-train/PROJECT=$PROJECT} +baseline=upd" ;;
    # 11-16 (user: PBT as in E3T): PBT after Carroll et al. 2019 (human_aware_rl pbt.py) -- 3 members trained together
    # (random pairing per episode), per-member LR scale / entropy / VF / clip / lambda; every 20 updates the worst member
    # takes the best one's weights and hyperparameters, each mutated x0.75 / x1.25 with p 1/3; 3e7 steps per member
    # (9e7 for the run, shaping annealed by 4.5e7), seeds 0-4; member 0 is evaluated. ...-<c>-pbt-train.
    pbt) PROJECT=overcooked-v3-palette-1103-$name-pbt-train; PAL_PROG=baselines/Population/pp_overcooked_v3.py
      PAL_ARGS="${PAL_ARGS/WANDB_GROUP=palette_1103_$name /WANDB_GROUP=palette_1103_pbt-$name }"
      PAL_ARGS="${PAL_ARGS/SAVES_DIR=saves\/palette_1103\/$name\/rnn/SAVES_DIR=saves/palette_1103/$name/pbt}"
      PAL_ARGS="${PAL_ARGS/TOTAL_TIMESTEPS=30000000 REW_SHAPING_HORIZON=15000000/TOTAL_TIMESTEPS=90000000 REW_SHAPING_HORIZON=45000000}"
      PAL_ARGS="${PAL_ARGS/PROJECT=overcooked-v3-palette-1103-$name-train/PROJECT=$PROJECT} +baseline=pbt" ;;
    # 11-18 (user): ZSC-Eval as a further evaluation (memory zsc-eval-original-rules). zbc = one biased candidate and its
    # partner (HSP stage 1), candidate <seed> of the set's template (baselines/ZSCEval/events.py SET_W0), on the full pool
    # (A + all changes B-G: the evaluation partners know every kitchen, user 11-18), own project ...-<c>-zsceval-train.
    zbc) PROJECT=overcooked-v3-palette-1103-$name-zsceval-train; PAL_PROG=baselines/Population/pp_overcooked_v3.py
      local w0
      w0=$(${PYTHON:-python} -c "import sys; sys.path.insert(0, '.'); from baselines.ZSCEval.events import SET_W0, weight_candidates
c = weight_candidates(SET_W0['$set_']); print(','.join(repr(float(v)) for v in c[$seed % len(c)]))" 2>/dev/null | tail -1) || return 1
      case $w0 in *,*) ;; *) echo "pal_args: no ZSC-Eval candidate $seed for $set_" >&2; return 1 ;; esac
      PAL_ARGS="${PAL_ARGS/ENV_KWARGS.layout=palette_pool /ENV_KWARGS.layout=palette_pool_all }"
      PAL_ARGS="${PAL_ARGS/WANDB_GROUP=palette_1103_$name /WANDB_GROUP=palette_1103_zsc-candidates-$name }"
      PAL_ARGS="${PAL_ARGS/SAVES_DIR=saves\/palette_1103\/$name\/rnn/SAVES_DIR=saves/palette_1103_zsc/$name/candidates}"
      PAL_ARGS="${PAL_ARGS/PROJECT=overcooked-v3-palette-1103-$name-train/PROJECT=$PROJECT} +baseline=zsc_candidate '++ZSC_W0=\"$w0\"'" ;;
  esac
}
