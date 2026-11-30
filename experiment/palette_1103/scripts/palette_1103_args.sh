# 11-03 17:xx (user): the palette train/test runs. Sourced by offline_rnn_job.sh / online_job.sh.
#   pal_args <exp> <set> <seed>   exp = pal_<cond> (train on A + B-E) or pto_<cond> (test only: train on A + F, G)
#   cond = a0 (no alert: observer none, channel kept at 0) | a5 a10 a15 a20 (alert that many steps ahead)
#        | ar (each change's alert drawn from 5-20). Countdown always reads steps left / 20.
# ABBBBB (pool_original_first_only), 450 steps, 10 seeds per set, as the family sets of 11-02.
# Sets PAL_ARGS (the training script's arguments) and PROJECT. Each method's hyperparameters are conf/baseline/<method>.yaml
# (+baseline=...; 11-18, user: keep them in the repo); the experiment's names, paths and step budgets stay here.
pal_args() {
  local kind=${1%%_*} cond=${1#*_} set_=$2 seed=$3 obs=both warn=20 range="" name layout=palette_pool tag="" full="" kitchen=""
  # 11-24 (user: every baseline also trained on all kitchens of a set, train + test): <kind>all = that kind on the full
  # pool (palette_pool_all, A + B-G) -- fpopall / fbrall (FCP), pe3all (E3T), pudall (UPD), pbtall (PBT), mppall / mbrall
  # (MEP); pall (IPPO, 11-06) stays as it is. Each in its kind's project with _full appended (as pall), group
  # palette_1103_full-..., checkpoints under saves/palette_1103/full-<c>/ or saves/palette_1103_fcp_full/<c>/.
  # 11-30 (user): MEP and PBT as their papers on all kitchens, mpoall / mboall (MEP stage 1 / 2, one population per
  # best-response seed) and pboall (PBT), seeds 0-9 (below, mpo / mbo / pbo).
  case $kind in fpopall|fbrall|pe3all|pudall|pbtall|mppall|mbrall|mpoall|mboall|pboall) full=1; kind=${kind%all} ;; esac
  # 11-27 (user): E3T with partner prediction, all kitchens (pe3pall<k>, below)
  case $kind in pe3pall[0135]) full=1; kind=pe3p${kind#pe3pall} ;; esac
  # 11-24 (user: single-kitchen specialists as an upper bound): sk<m> trains on ONE kitchen of a set for the whole
  # episode (ENV_KWARGS.pool_single_kitchen: no change, so no alert; the alert channels stay, at 0), set given as
  # <set>-<K> (K = A..G): skp (IPPO), skfp (FCP population, seeds 10-14), skfb (FCP best response to that kitchen's
  # five population runs, seeds 0-4), ske (E3T); 450 steps, 3e7 steps a kitchen, project ...-<c>-single-train.
  # 11-25 (user: half the steps -- one kitchen already gets 7x the time of the pooled runs -- and in a kitchen split into
  # rooms the two cooks start one in each room): <sk kind>15 = the same at 1.5e7 steps (shaping to 7.5e6), with
  # ENV_KWARGS.pool_single_room_starts, project ...-<c>-single15m-train, checkpoints under saves/palette_1103_single15m.
  # 11-25 (user, after the shaping check -- the pooled runs still learn after 1.5e7: "학습 길이는 기존으로"): <sk kind>30 =
  # 3e7 steps (shaping to 1.5e7) with the room starts, project ...-<c>-single30m-train, saves/palette_1103_single30m.
  local half="" rooms=""
  case $kind in skp15|skfp15|skfb15|ske15) half=1; rooms=15m; kind=${kind%15} ;; skp30|skfp30|skfb30|ske30) rooms=30m; kind=${kind%30} ;; esac
  case $kind in skp|skfp|skfb|ske)
    kitchen=${set_##*-}; set_=${set_%-*}
    case $kitchen in [A-G]) ;; *) return 1 ;; esac
    [ "$set_" != "$2" ] || return 1 ;;
  esac
  case $cond in
    a0) obs=none; name=alert-00 ;;
    a5|a10|a15|a20) warn=${cond#a}; name=alert-$(printf %02d $warn) ;;
    ar) range="'++ENV_KWARGS.transition_warning_range=[5,20]'"; name=alert-rd ;;
    *) return 1 ;;
  esac
  # 11-06 (user): pall = the full pool, trained on A + all six changes B-G (palette_pool_all), in the condition's projects
  # with _full appended (user), group full-<c>.
  case $kind in pal|fpop|fbr|fbs|fzr|pcn|ppp|pe3|pe3p[0135]|mpp|mbr|mpo|mbo|pud|pbt|pbo|zbc|zbp|zbr|zbq|sp[B-G]|skp|skfp|skfb|ske) ;; solo) layout=solo_pool ;; pto) layout=palette_pool_unseen; tag=testonly- ;; pall) layout=palette_pool_all; tag=full- ;; *) return 1 ;; esac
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
    # 11-27 (user): E3T WITH its partner-prediction module (conf/baseline/e3t_pred.yaml; baselines/common/
    # e3t_partner_prediction.py), one kind per noise level eps = 0.0 / 0.1 / 0.3 / 0.5 of the partner copy: pe3p0 /
    # pe3p1 / pe3p3 / pe3p5 on A + B-E, pe3pall0 / 1 / 3 / 5 on all kitchens (A + B-G; the runs to train, user 11-27);
    # both seats trained; the RNN self-play LR, entropy, GAE and 3e7 steps as pe3. Own project per eps,
    # ...-<c>-e3tp-e0<k>-train (+ _full), group palette_1103_[full-]e3tp-e0<k>-<c>, checkpoints under
    # saves/palette_1103/[full-]<c>/e3tp-e0<k>; run names e3tp_e0<k>_rnn_<layout>_<set>_seed<n> (the trainer's).
    pe3p[0135]) local ek=e0${kind#pe3p}
      PROJECT=overcooked-v3-palette-1103-$name-e3tp-$ek-train; PAL_PROG=baselines/BR/fcp_overcooked_v3.py
      PAL_ARGS="${PAL_ARGS/WANDB_GROUP=palette_1103_$name /WANDB_GROUP=palette_1103_e3tp-$ek-$name }"
      PAL_ARGS="${PAL_ARGS/SAVES_DIR=saves\/palette_1103\/$name\/rnn/SAVES_DIR=saves/palette_1103/$name/e3tp-$ek}"
      PAL_ARGS="${PAL_ARGS/PROJECT=overcooked-v3-palette-1103-$name-train/PROJECT=$PROJECT} +baseline=e3t_pred \
++E3T_EPSILON=0.${kind#pe3p}" ;;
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
    # 11-30 (user: MEP and PBT as their papers -- JaxMARL has neither -- the paper's values, else the official code /
    # config, UPDATE_EPOCHS 6 for both; our RNN, env and 3e7 steps a member kept; to train: mpoall / mboall / pboall,
    # every kitchen, seeds 0-9). mpo = MEP stage 1 (conf/baseline/mep_population_paper.yaml) with ONE POPULATION PER
    # BEST-RESPONSE SEED (official: stage 1 repeated per seed; mpp's one population a set is shared by all its best
    # responses): seed k trains the 5 members of best response k, 1.5e8 steps (3e7 a member, shaping to 7.5e7 = a
    # member's 1.5e7); sweep_job.sh then picks their first / middle / best checkpoints (fcp_pick_population.py
    # --selection mep_official --only <run folder>) into $F/mep_paper_selected/seed<k> and uploads them as
    # mep-paper-partners[-full]-<set>-seed<k>. mbo = stage 2 (conf/baseline/mep_br_paper.yaml, FCP.priority=official),
    # seed k against population k (sweep_job.sh fetches it first), 1.2e8 steps (official TOTAL_STEPS_PER_AGENT x
    # sqrt(15 partners + the learner) = 4 x 3e7, pbt_model_pool.py:173), shaping to 1.5e7 (official stage 2 keeps stage
    # 1's REW_SHAPING_HORIZON). pbo = PBT (conf/baseline/pbt_paper.yaml, Carroll's pairs schedule), 3 members x 3e7 =
    # 9e7 (shaping to 4.5e7), member 0 evaluated. Own projects ...-<c>-mep-paper-train / ...-<c>-pbt-paper-train (+ _full);
    # run names pp_rnn_<layout>_<set>_seed<k> (populations, PBT) and fcp-mep_rnn_<layout>_<set>_seed<k> (stage 2).
    mpo) PROJECT=overcooked-v3-palette-1103-$name-mep-paper-train; PAL_PROG=baselines/Population/pp_overcooked_v3.py
      PAL_ARGS="${PAL_ARGS/WANDB_GROUP=palette_1103_$name /WANDB_GROUP=palette_1103_mep-paper-population-$name }"
      PAL_ARGS="${PAL_ARGS/SAVES_DIR=saves\/palette_1103\/$name\/rnn/SAVES_DIR=$F/mep_population_paper}"
      PAL_ARGS="${PAL_ARGS/TOTAL_TIMESTEPS=30000000 REW_SHAPING_HORIZON=15000000/TOTAL_TIMESTEPS=150000000 REW_SHAPING_HORIZON=75000000}"
      PAL_ARGS="${PAL_ARGS/PROJECT=overcooked-v3-palette-1103-$name-train/PROJECT=$PROJECT} +baseline=mep_population_paper" ;;
    mbo) PROJECT=overcooked-v3-palette-1103-$name-mep-paper-train; PAL_PROG=baselines/BR/fcp_overcooked_v3.py
      PAL_ARGS="${PAL_ARGS/WANDB_GROUP=palette_1103_$name /WANDB_GROUP=palette_1103_mep-paper-br-$name }"
      PAL_ARGS="${PAL_ARGS/SAVES_DIR=saves\/palette_1103\/$name\/rnn/SAVES_DIR=$F/mep_br_paper}"
      PAL_ARGS="${PAL_ARGS/TOTAL_TIMESTEPS=30000000 REW_SHAPING_HORIZON=15000000/TOTAL_TIMESTEPS=120000000 REW_SHAPING_HORIZON=15000000}"
      PAL_ARGS="${PAL_ARGS/PROJECT=overcooked-v3-palette-1103-$name-train/PROJECT=$PROJECT} +baseline=mep_br_paper \
FCP.population_dir=$F/mep_paper_selected/seed$seed" ;;
    pbo) PROJECT=overcooked-v3-palette-1103-$name-pbt-paper-train; PAL_PROG=baselines/Population/pp_overcooked_v3.py
      PAL_ARGS="${PAL_ARGS/WANDB_GROUP=palette_1103_$name /WANDB_GROUP=palette_1103_pbt-paper-$name }"
      PAL_ARGS="${PAL_ARGS/SAVES_DIR=saves\/palette_1103\/$name\/rnn/SAVES_DIR=saves/palette_1103/$name/pbt_paper}"
      PAL_ARGS="${PAL_ARGS/TOTAL_TIMESTEPS=30000000 REW_SHAPING_HORIZON=15000000/TOTAL_TIMESTEPS=90000000 REW_SHAPING_HORIZON=45000000}"
      PAL_ARGS="${PAL_ARGS/PROJECT=overcooked-v3-palette-1103-$name-train/PROJECT=$PROJECT} +baseline=pbt_paper" ;;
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
    # 11-20 (user 11-18, 11-20): the preparation extension -- candidate <seed> of the set's preparation candidates
    # (events.py prep_candidates: the template with PREP_ZONE / PREP_STOCK at {0, +20}, a preparation weight on, C_max 3;
    # 34 a set), as zbc otherwise; run zsc_prep_rnn_<set>_cand<k>, checkpoints under candidates_prep.
    zbp) PROJECT=overcooked-v3-palette-1103-$name-zsceval-train; PAL_PROG=baselines/Population/pp_overcooked_v3.py
      local w0
      w0=$(${PYTHON:-python} -c "import sys; sys.path.insert(0, '.'); from baselines.ZSCEval.events import prep_candidates
c = prep_candidates('$set_'); print(','.join(repr(float(v)) for v in c[$seed]))" 2>/dev/null | tail -1) || return 1
      case $w0 in *,*) ;; *) echo "pal_args: no ZSC-Eval preparation candidate $seed for $set_" >&2; return 1 ;; esac
      PAL_ARGS="${PAL_ARGS/ENV_KWARGS.layout=palette_pool /ENV_KWARGS.layout=palette_pool_all }"
      PAL_ARGS="${PAL_ARGS/WANDB_GROUP=palette_1103_$name /WANDB_GROUP=palette_1103_zsc-prep-candidates-$name }"
      PAL_ARGS="${PAL_ARGS/SAVES_DIR=saves\/palette_1103\/$name\/rnn/SAVES_DIR=saves/palette_1103_zsc/$name/candidates_prep}"
      PAL_ARGS="${PAL_ARGS/PROJECT=overcooked-v3-palette-1103-$name-train/PROJECT=$PROJECT} +baseline=zsc_candidate '++ZSC_W0=\"$w0\"' \
RUN_NAME=zsc_prep_rnn_${set_}_cand$seed" ;;
    # 11-20: ZSC-Eval's best response (zbr) to the mid checkpoint of selected candidate <seed> of the set
    # (baselines/ZSCEval/select.py), on the full pool as the candidates; sweep_job.sh fetches the candidate's picked
    # folder (artifact zsc-candidate-<set>-seed<k>) first. Own group in ...-<c>-zsceval-train.
    zbr) PROJECT=overcooked-v3-palette-1103-$name-zsceval-train; PAL_PROG=baselines/BR/fcp_overcooked_v3.py
      local Z=saves/palette_1103_zsc/$name/candidates/picked/palette_pool_all_rnn_${set_}_seed$seed mid
      mid=$(sed -n 's/.*"mid": "\([^"]*\)".*/\1/p' $Z/zsc_pick.json 2>/dev/null)
      PAL_ARGS="${PAL_ARGS/ENV_KWARGS.layout=palette_pool /ENV_KWARGS.layout=palette_pool_all }"
      PAL_ARGS="${PAL_ARGS/WANDB_GROUP=palette_1103_$name /WANDB_GROUP=palette_1103_zsc-br-$name }"
      PAL_ARGS="${PAL_ARGS/SAVES_DIR=saves\/palette_1103\/$name\/rnn/SAVES_DIR=saves/palette_1103_zsc/$name/br}"
      PAL_ARGS="${PAL_ARGS/PROJECT=overcooked-v3-palette-1103-$name-train/PROJECT=$PROJECT} +baseline=zsc_br \
'++FCP.population_checkpoints=[$Z/${mid:-MID_NOT_FETCHED}.safetensors]' RUN_NAME=zsc_br_rnn_${set_}_cand$seed" ;;
    # 11-20: the same best response to the mid checkpoint of preparation candidate <seed> of the set (zbp), for the
    # extended population (selection_prep/); sweep_job.sh fetches its picked folder (zsc-prep-candidate-<set>-seed<k>).
    zbq) PROJECT=overcooked-v3-palette-1103-$name-zsceval-train; PAL_PROG=baselines/BR/fcp_overcooked_v3.py
      local Z=saves/palette_1103_zsc/$name/candidates_prep/picked/palette_pool_all_rnn_${set_}_seed$seed mid
      mid=$(sed -n 's/.*"mid": "\([^"]*\)".*/\1/p' $Z/zsc_pick.json 2>/dev/null)
      PAL_ARGS="${PAL_ARGS/ENV_KWARGS.layout=palette_pool /ENV_KWARGS.layout=palette_pool_all }"
      PAL_ARGS="${PAL_ARGS/WANDB_GROUP=palette_1103_$name /WANDB_GROUP=palette_1103_zsc-br-prep-$name }"
      PAL_ARGS="${PAL_ARGS/SAVES_DIR=saves\/palette_1103\/$name\/rnn/SAVES_DIR=saves/palette_1103_zsc/$name/br_prep}"
      PAL_ARGS="${PAL_ARGS/PROJECT=overcooked-v3-palette-1103-$name-train/PROJECT=$PROJECT} +baseline=zsc_br \
'++FCP.population_checkpoints=[$Z/${mid:-MID_NOT_FETCHED}.safetensors]' RUN_NAME=zsc_br_prep_rnn_${set_}_cand$seed" ;;
    # 11-19 (user): a specialist of one change (sp<letter>, e.g. spB) for checking whether a partner's high-level play can
    # be read off: RNN self-play, each episode 25 steps in another kitchen of the set (A or another training change,
    # drawn uniformly, never the target; cooks placed at random within its rooms) and then 75 in the target, the alert
    # on for the 20 steps before the change; own project ...-<c>-specialist-train.
    sp[B-G]) PROJECT=overcooked-v3-palette-1103-$name-specialist-train
      PAL_ARGS="${PAL_ARGS/WANDB_GROUP=palette_1103_$name /WANDB_GROUP=palette_1103_specialist-$name }"
      PAL_ARGS="${PAL_ARGS/SAVES_DIR=saves\/palette_1103\/$name\/rnn/SAVES_DIR=saves/palette_1103/$name/specialist}"
      PAL_ARGS="${PAL_ARGS/schedule_period=75/schedule_period=25}"
      PAL_ARGS="${PAL_ARGS/pool_original_first_only=true/pool_original_first_only=false}"
      PAL_ARGS="${PAL_ARGS/ENV_KWARGS.max_steps=450 RECORD_MAX_STEPS=450/ENV_KWARGS.max_steps=100 RECORD_MAX_STEPS=100}"
      PAL_ARGS="${PAL_ARGS/PROJECT=overcooked-v3-palette-1103-$name-train/PROJECT=$PROJECT} \
++ENV_KWARGS.pool_target_change=${kind#sp} ENV_KWARGS.random_agent_positions=true \
RUN_NAME=specialist_rnn_${set_}_${kind#sp}_seed$seed" ;;
    # 11-20 (user 11-17, WORK_QUEUE 5): one cook on the solo sets (solo_layout_data: solo_split / solo_outage /
    # solo_distance), A + B-E trained, F, G held out, as the palette runs otherwise (ABBBBB, 450 steps); own project
    # overcooked-v3-solo-1120-<c>-train. Run name from the script: ippo_rnn_solo_pool_<set>_seed<k>.
    solo) PROJECT=overcooked-v3-solo-1120-$name-train
      PAL_ARGS="${PAL_ARGS/WANDB_GROUP=palette_1103_$name /WANDB_GROUP=solo_1120_$name }"
      PAL_ARGS="${PAL_ARGS/SAVES_DIR=saves\/palette_1103\/$name\/rnn/SAVES_DIR=saves/solo_1120/$name/rnn}"
      PAL_ARGS="${PAL_ARGS/LAYOUT_REVISION=palette-1103-traintest/LAYOUT_REVISION=solo-1120}"
      PAL_ARGS="${PAL_ARGS/PROJECT=overcooked-v3-palette-1103-$name-train/PROJECT=$PROJECT}" ;;
    # 11-24: the single-kitchen specialists (above). One project for the four kinds, a group each; checkpoints per kitchen
    # under saves/palette_1103_single/<c>/<method>/<K> (the folders keep the usual palette_pool_all_rnn_<set>_seed<k>
    # names); run names carry set, kitchen and seed. The FCP best response trains against the three partners (update 0,
    # half return, final) of each of the kitchen's population runs 10-14, which sweep_job.sh fetches first (artifacts
    # single-fcp-partners-<set>-<K>-seed<k>, uploaded by the population runs).
    skp|skfp|skfb|ske) PROJECT=overcooked-v3-palette-1103-$name-single-train
      local S=saves/palette_1103_single/$name m=ippo base=""
      case $kind in
        skfp) m=fcppop; base=" +baseline=fcp_population" ;;
        skfb) m=fcp; PAL_PROG=baselines/BR/fcp_overcooked_v3.py
          base=" +baseline=fcp FCP.population_dir=$S/fcp_selected/$kitchen" ;;
        ske) m=e3t; PAL_PROG=baselines/BR/fcp_overcooked_v3.py; base=" +baseline=e3t" ;;
      esac
      PAL_ARGS="${PAL_ARGS/ENV_KWARGS.layout=palette_pool /ENV_KWARGS.layout=palette_pool_all }"
      PAL_ARGS="${PAL_ARGS/WANDB_GROUP=palette_1103_$name /WANDB_GROUP=palette_1103_single-$m-$name }"
      PAL_ARGS="${PAL_ARGS/SAVES_DIR=saves\/palette_1103\/$name\/rnn/SAVES_DIR=$S/$m/$kitchen}"
      PAL_ARGS="${PAL_ARGS/PROJECT=overcooked-v3-palette-1103-$name-train/PROJECT=$PROJECT}$base \
++ENV_KWARGS.pool_single_kitchen=$kitchen RUN_NAME=single_${m}_rnn_${set_}_${kitchen}_seed$seed"
      if [ -n "$rooms" ]; then
        [ -n "$half" ] && PAL_ARGS="${PAL_ARGS/TOTAL_TIMESTEPS=30000000 REW_SHAPING_HORIZON=15000000/TOTAL_TIMESTEPS=15000000 REW_SHAPING_HORIZON=7500000}"
        PAL_ARGS="${PAL_ARGS//saves\/palette_1103_single\//saves/palette_1103_single$rooms/}"
        PAL_ARGS="${PAL_ARGS/PROJECT=$PROJECT/PROJECT=${PROJECT%-train}$rooms-train} ++ENV_KWARGS.pool_single_room_starts=true"
        PROJECT=${PROJECT%-train}$rooms-train
      fi ;;
  esac
  # 11-24: the full-pool variant of a kind (<kind>all, above)
  if [ -n "$full" ]; then
    PAL_ARGS="${PAL_ARGS/ENV_KWARGS.layout=palette_pool /ENV_KWARGS.layout=palette_pool_all }"
    PAL_ARGS="${PAL_ARGS/WANDB_GROUP=palette_1103_/WANDB_GROUP=palette_1103_full-}"
    PAL_ARGS="${PAL_ARGS//saves\/palette_1103_fcp\//saves/palette_1103_fcp_full/}"
    PAL_ARGS="${PAL_ARGS//saves\/palette_1103\/$name\//saves/palette_1103/full-$name/}"
    PAL_ARGS="${PAL_ARGS/PROJECT=$PROJECT/PROJECT=${PROJECT}_full}"
    PROJECT=${PROJECT}_full
  fi
}
