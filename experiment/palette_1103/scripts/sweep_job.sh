#!/usr/bin/env bash
# 11-16 (user: run the training queue as W&B sweeps so a GPU goes straight on to the next run). The program of the
# palette 1103 training sweeps (11-18: kept in experiment/palette_1103/scripts; outputs/monitor_scripts links here): `wandb agent` passes job=<kind>:<set>:<seed> (a queue line, e.g. pud_a20:split_3_family:3),
# and the run is started exactly as the queue would start it (palette_1103_args.sh). PYTHON overrides the interpreter.
# 11-17 (user: MEP on every GPU too): a MEP population run (mpp_*) that ends well then picks its members' three partners
# on this machine (fcp_pick_population.py) and uploads them as the W&B artifact mep-partners-<set>, so mep_chain.sh can
# hand them to every machine wherever the run trained.
cd "$(dirname "$0")"; while [ ! -f run_docker.sh ] && [ "$PWD" != / ]; do cd ..; done  # the repo root, from either copy
job=${1#job=}
IFS=: read -r exp set_ seed <<< "$job"
. experiment/palette_1103/scripts/palette_1103_args.sh
pal_args "$exp" "$set_" "$seed" || { echo "sweep_job: unknown job $job" >&2; exit 2; }
eval "${PYTHON:-python} $PAL_PROG $PAL_ARGS"; rc=$?
if [ $rc = 0 ] && [ "${exp%%_*}" = mpp ]; then
  F=$(echo "$PAL_ARGS" | grep -o "SAVES_DIR=[^ ]*" | cut -d= -f2); F=${F%/mep_population}
  ${PYTHON:-python} experiment/palette_1103/scripts/fcp_pick_population.py $F/mep_population $F/mep_selected \
    && env -u WANDB_RUN_ID -u WANDB_SWEEP_ID -u WANDB_SWEEP_PARAM_PATH ${PYTHON:-python} experiment/palette_1103/scripts/upload_dir_artifact.py \
         $F/mep_selected/palette_pool_rnn_${set_}_seed${seed} mep-partners-${set_} mep-partners "$PROJECT" \
    || echo "sweep_job: MEP partners of $set_ not uploaded" >&2
fi
# 11-18: a ZSC-Eval candidate (zbc_*) that ends well uploads its final and mid checkpoints as zsc-candidate-<set>-seed<k>,
# then deletes its other checkpoints (user: drop the ones not needed)
if [ $rc = 0 ] && [ "${exp%%_*}" = zbc ]; then
  F=$(echo "$PAL_ARGS" | grep -o "SAVES_DIR=[^ ]*" | cut -d= -f2)
  R=$(ls -d $F/palette_pool_all_*_${set_}_seed${seed} 2>/dev/null | head -1)
  P=$F/picked/$(basename "$R")
  [ -n "$R" ] && ${PYTHON:-python} experiment/palette_1103/scripts/zsc_pick_mid.py "$R" "$P" \
    && up=1 && for try in 1 2 3; do  # 11-19: retried (two uploads from aica did not go through on 11-18)
         env -u WANDB_RUN_ID -u WANDB_SWEEP_ID -u WANDB_SWEEP_PARAM_PATH ${PYTHON:-python} experiment/palette_1103/scripts/upload_dir_artifact.py \
           "$P" zsc-candidate-${set_}-seed${seed} zsc-candidate "$PROJECT" && { up=0; break; }
         [ $try = 3 ] || sleep 60
       done && [ $up = 0 ] \
    && find "$R" -name "*_update*" ! -name "$(basename "$(ls "$P"/*_vmap0_update*.safetensors)" .safetensors).*" -delete \
    || echo "sweep_job: ZSC-Eval candidate $set_ $seed not uploaded (its checkpoints kept)" >&2
fi
exit $rc
