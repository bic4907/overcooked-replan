#!/usr/bin/env bash
# 11-16 (user: run the training queue as W&B sweeps so a GPU goes straight on to the next run). The program of the
# palette 1103 training sweeps (11-18: kept in experiment/palette_1103/scripts; outputs/monitor_scripts links here): `wandb agent` passes job=<kind>:<set>:<seed> (a queue line, e.g. pud_a20:split_3_family:3),
# and the run is started exactly as the queue would start it (palette_1103_args.sh). PYTHON overrides the interpreter.
# 11-17 (user: MEP on every GPU too): a MEP population run (mpp_*) that ends well then picks its members' three partners
# on this machine (fcp_pick_population.py) and uploads them as the W&B artifact mep-partners-<set>, so mep_chain.sh can
# hand them to every machine wherever the run trained.
cd "$(dirname "$0")"; while [ ! -f run_docker.sh ] && [ "$PWD" != / ]; do cd ..; done  # the repo root, from either copy
# 11-27: the repo root on the path for the helper scripts below (fcp_pick_population.py imports baselines.*): the
# local GPU runs this in the conda env, where nothing set it -- every skfp partner pick there failed (ModuleNotFoundError)
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
job=${1#job=}
IFS=: read -r exp set_ seed <<< "$job"
. experiment/palette_1103/scripts/palette_1103_args.sh
# 11-26 (user: "버그 전수조사해서 이런일 없도록 해라"): a download is tried 3 times, 30 s apart, before the job gives up
# (exit 3) -- one passing W&B error used to cost the grid combination the agent had already handed out; fetch_partners
# keeps a folder another GPU of this machine completed meanwhile instead of deleting it under a run that may be reading
# it; a failed upload says FAILED (fail_watch.sh copies it into failures.log; the BR chains log PARTNERS_MISSING).
retry3() { local t; for t in 1 2 3; do "$@" && return 0; [ $t = 3 ] || sleep 30; done; return 1; }
# 11-20: a ZSC-Eval best response (zbr_*) needs its candidate's picked folder (final and mid checkpoints) here first
# 11-20: a best response to a preparation candidate (zbq_*) the same way, from candidates_prep / zsc-prep-candidate
if [ "${exp%%_*}" = zbr ] || [ "${exp%%_*}" = zbq ]; then
  C=candidates; A=zsc-candidate; [ "${exp%%_*}" = zbq ] && C=candidates_prep && A=zsc-prep-candidate
  Z=saves/palette_1103_zsc/alert-20/$C/picked/palette_pool_all_rnn_${set_}_seed$seed
  [ -f $Z/zsc_pick.json ] || retry3 env -u WANDB_RUN_ID -u WANDB_SWEEP_ID -u WANDB_SWEEP_PARAM_PATH ${PYTHON:-python} -c "import wandb
wandb.Api(timeout=180).artifact('cilab-overcooked/overcooked-v3-palette-1103-alert-20-zsceval-train/$A-${set_}-seed$seed:latest').download(root='$Z')" \
    || { echo "sweep_job: ZSC-Eval candidate $set_ $seed not fetched" >&2; exit 3; }
fi
pal_args "$exp" "$set_" "$seed" || { echo "sweep_job: unknown job $job" >&2; exit 2; }
# 11-24 (user: all-kitchen baselines and single-kitchen specialists; no step between population and best response): the
# population runs of fpopall / mppall / skfp upload their picked partners (below), and a best response on the full pool
# (fbrall: FCP population seeds 10-19, mbrall: the MEP population, seed 30) or of one kitchen (skfb: that kitchen's
# population seeds 10-14) fetches them into its FCP.population_dir first, wherever it runs. A partner missing from
# W&B (its population run not finished) fails the job (exit 3) before any training.
fetch_partners() {  # <artifact> <folder> <checkpoints expected>
  [ "$(ls "$2"/*.safetensors 2>/dev/null | wc -l)" -ge "$3" ] && return 0
  local t=$2.part$$ try
  mkdir -p "$(dirname "$2")"
  for try in 1 2 3; do
    rm -rf "$t"
    env -u WANDB_RUN_ID -u WANDB_SWEEP_ID -u WANDB_SWEEP_PARAM_PATH ${PYTHON:-python} -c "import wandb
wandb.Api(timeout=180).artifact('cilab-overcooked/$PROJECT/$1:latest').download(root='$t')" > /dev/null \
      && [ "$(ls "$t"/*.safetensors 2>/dev/null | wc -l)" -ge "$3" ] && break
    rm -rf "$t"; [ $try = 3 ] && return 1; sleep 30
  done
  # completed meanwhile by a run on another GPU of this machine: keep that one (it may be reading it)
  if [ "$(ls "$2"/*.safetensors 2>/dev/null | wc -l)" -ge "$3" ]; then rm -rf "$t"; return 0; fi
  rm -rf "$2"; mv -T "$t" "$2" 2>/dev/null || rm -rf "$t"
  [ "$(ls "$2"/*.safetensors 2>/dev/null | wc -l)" -ge "$3" ]
}
case ${exp%%_*} in fbrall|mbrall|skfb|skfb15|skfb30)
  POP=$(echo "$PAL_ARGS" | grep -o "FCP.population_dir=[^ ]*" | cut -d= -f2); S=${set_%-*}
  case ${exp%%_*} in
    fbrall) for k in 10 11 12 13 14 15 16 17 18 19; do
        fetch_partners fcp-partners-full-${set_}-seed$k $POP/palette_pool_all_rnn_${set_}_seed$k 3 \
          || { echo "sweep_job: FCP partners of $set_ population seed $k not fetched" >&2; exit 3; }
      done ;;
    mbrall) fetch_partners mep-partners-full-${set_} $POP/palette_pool_all_rnn_${set_}_seed30 15 \
        || { echo "sweep_job: MEP partners of $set_ not fetched" >&2; exit 3; } ;;
    skfb|skfb15|skfb30) for k in 10 11 12 13 14; do
        fetch_partners single-fcp-partners-${set_}-seed$k $POP/palette_pool_all_rnn_${S}_seed$k 3 \
          || { echo "sweep_job: FCP partners of $set_ population seed $k not fetched" >&2; exit 3; }
      done ;;
  esac ;;
esac
# 11-30 (user: MEP as its paper / official code, one population per best-response seed): a stage-2 run (mbo / mboall)
# fetches the partners of ITS population -- the mpo run of the same set and seed, uploaded below -- into its
# FCP.population_dir first: at least 2 per member (first and middle always differ, best may be one of them).
case ${exp%%_*} in mbo|mboall)
  POP=$(echo "$PAL_ARGS" | grep -o "FCP.population_dir=[^ ]*" | cut -d= -f2)
  L=$(echo "$PAL_ARGS" | grep -o "ENV_KWARGS.layout=[^ ]*" | head -1 | cut -d= -f2)
  A=mep-paper-partners-${set_}-seed$seed; [ "${exp%%_*}" = mboall ] && A=mep-paper-partners-full-${set_}-seed$seed
  fetch_partners $A $POP/${L}_rnn_${set_}_seed$seed 10 \
    || { echo "sweep_job: MEP paper partners of $set_ seed $seed not fetched" >&2; exit 3; } ;;
esac
eval "${PYTHON:-python} $PAL_PROG $PAL_ARGS"; rc=$?
# 11-24: a population run on the full pool (fpopall, mppall) or of one kitchen (skfp) that ends well picks its partners
# here (fcp_pick_population.py: update 0, half return, final per policy) and uploads them for the best responses above:
# fcp-partners-full-<set>-seed<k>, mep-partners-full-<set>, single-fcp-partners-<set>-<K>-seed<k>.
case $rc:${exp%%_*} in 0:fpopall|0:mppall|0:skfp|0:skfp15|0:skfp30)
  R=$(echo "$PAL_ARGS" | grep -o "SAVES_DIR=[^ ]*" | cut -d= -f2); S=${set_%-*}
  case ${exp%%_*} in
    fpopall) P=${R%/population}/population_selected; A=fcp-partners-full-${set_}-seed$seed; T=fcp-partners ;;
    mppall) P=${R%/mep_population}/mep_selected; A=mep-partners-full-${set_}; T=mep-partners ;;
    skfp|skfp15|skfp30) K=${R##*/}; P=${R%/fcppop/*}/fcp_selected/$K; A=single-fcp-partners-${set_}-seed$seed; T=fcp-partners ;;
  esac
  ${PYTHON:-python} experiment/palette_1103/scripts/fcp_pick_population.py $R $P \
    && up=1 && for try in 1 2 3; do
         env -u WANDB_RUN_ID -u WANDB_SWEEP_ID -u WANDB_SWEEP_PARAM_PATH ${PYTHON:-python} experiment/palette_1103/scripts/upload_dir_artifact.py \
           $P/palette_pool_all_rnn_${S}_seed${seed} $A $T "$PROJECT" && { up=0; break; }
         [ $try = 3 ] || sleep 60
       done && [ $up = 0 ] \
    || echo "sweep_job: FAILED partner upload $A (the best responses wait for it)" >&2 ;;
esac
if [ $rc = 0 ] && [ "${exp%%_*}" = mpp ]; then
  F=$(echo "$PAL_ARGS" | grep -o "SAVES_DIR=[^ ]*" | cut -d= -f2); F=${F%/mep_population}
  ${PYTHON:-python} experiment/palette_1103/scripts/fcp_pick_population.py $F/mep_population $F/mep_selected \
    && env -u WANDB_RUN_ID -u WANDB_SWEEP_ID -u WANDB_SWEEP_PARAM_PATH ${PYTHON:-python} experiment/palette_1103/scripts/upload_dir_artifact.py \
         $F/mep_selected/palette_pool_rnn_${set_}_seed${seed} mep-partners-${set_} mep-partners "$PROJECT" \
    || echo "sweep_job: FAILED MEP partner upload of $set_" >&2
fi
# 11-30: a paper-setting MEP population (mpo / mpoall) that ends well picks its members' official partners (after
# iteration 1, the middle iteration, the best one: fcp_pick_population.py --selection mep_official, its own run folder
# only, into a fresh $F/mep_paper_selected/seed<k>) and uploads them as mep-paper-partners[-full]-<set>-seed<k> for the
# stage-2 run of the same set and seed (above).
if [ $rc = 0 ] && { [ "${exp%%_*}" = mpo ] || [ "${exp%%_*}" = mpoall ]; }; then
  R=$(echo "$PAL_ARGS" | grep -o "SAVES_DIR=[^ ]*" | cut -d= -f2)
  L=$(echo "$PAL_ARGS" | grep -o "ENV_KWARGS.layout=[^ ]*" | head -1 | cut -d= -f2)
  D=${L}_rnn_${set_}_seed$seed; P=${R%/mep_population_paper}/mep_paper_selected/seed$seed
  A=mep-paper-partners-${set_}-seed$seed; [ "${exp%%_*}" = mpoall ] && A=mep-paper-partners-full-${set_}-seed$seed
  rm -rf "$P/$D"
  ${PYTHON:-python} experiment/palette_1103/scripts/fcp_pick_population.py $R $P --selection mep_official --only $D \
    && up=1 && for try in 1 2 3; do
         env -u WANDB_RUN_ID -u WANDB_SWEEP_ID -u WANDB_SWEEP_PARAM_PATH ${PYTHON:-python} experiment/palette_1103/scripts/upload_dir_artifact.py \
           $P/$D $A mep-partners "$PROJECT" && { up=0; break; }
         [ $try = 3 ] || sleep 60
       done && [ $up = 0 ] \
    || echo "sweep_job: FAILED partner upload $A (the best response of seed $seed waits for it)" >&2
fi
# 11-18: a ZSC-Eval candidate (zbc_*) that ends well uploads its final and mid checkpoints as zsc-candidate-<set>-seed<k>,
# then deletes its other checkpoints (user: drop the ones not needed)
# 11-20: a preparation candidate (zbp_*) the same way, as zsc-prep-candidate-<set>-seed<k>
if [ $rc = 0 ] && { [ "${exp%%_*}" = zbc ] || [ "${exp%%_*}" = zbp ]; }; then
  A=zsc-candidate; [ "${exp%%_*}" = zbp ] && A=zsc-prep-candidate
  F=$(echo "$PAL_ARGS" | grep -o "SAVES_DIR=[^ ]*" | cut -d= -f2)
  R=$(ls -d $F/palette_pool_all_*_${set_}_seed${seed} 2>/dev/null | head -1)
  P=$F/picked/$(basename "$R")
  [ -n "$R" ] && ${PYTHON:-python} experiment/palette_1103/scripts/zsc_pick_mid.py "$R" "$P" \
    && up=1 && for try in 1 2 3; do  # 11-19: retried (two uploads from aica did not go through on 11-18)
         env -u WANDB_RUN_ID -u WANDB_SWEEP_ID -u WANDB_SWEEP_PARAM_PATH ${PYTHON:-python} experiment/palette_1103/scripts/upload_dir_artifact.py \
           "$P" $A-${set_}-seed${seed} $A "$PROJECT" && { up=0; break; }
         [ $try = 3 ] || sleep 60
       done && [ $up = 0 ] \
    && find "$R" -name "*_update*" ! -name "$(basename "$(ls "$P"/*_vmap0_update*.safetensors)" .safetensors).*" -delete \
    || echo "sweep_job: FAILED ZSC-Eval candidate upload $set_ $seed (its checkpoints kept)" >&2
fi
exit $rc
