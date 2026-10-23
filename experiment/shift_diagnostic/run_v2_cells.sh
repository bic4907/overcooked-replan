#!/usr/bin/env bash
# The V2 diagnostic, a cell at a time.
#
# A cell is one handcrafted OvercookedV2 kitchen with one edit: both arms
# train, then each is scored under the observer gate it trained with. The four
# sweeps of a cell run as one chain on one machine, so an evaluation never
# starts against half-written checkpoints. That guarantee holds within a
# machine, not across machines, so a cell belongs to one worker at a time.
#
#   GPUS="0 1 2 3" bash experiment/shift_diagnostic/run_v2_cells.sh
#
# Named cells run in the order named, so a third worker can take the tail
# backwards and meet the others in the middle:
#
#   GPUS="0 1" bash experiment/shift_diagnostic/run_v2_cells.sh \
#     demo_cook_simple_block test_time_wide_remove test_time_wide_swap
#
# With no arguments all fifteen run in reading order.
set -euo pipefail

cd "$(dirname "$0")/../.."

declare -A CELL_SWEEPS

CELL_SWEEPS[grounded_coord_ring_block]="cilab-overcooked/overcooked-v2map-ippo-cdon-rnn-0918_train/6tdtwo94 cilab-overcooked/overcooked-v2map-ippo-cdoff-rnn-0918_train/u1vbuhk0 cilab-overcooked/overcooked-v2map-ippo-cdon-rnn-0918_eval/4qfr5jnd cilab-overcooked/overcooked-v2map-ippo-cdoff-rnn-0918_eval/wljku5tb"
CELL_SWEEPS[grounded_coord_ring_swap]="cilab-overcooked/overcooked-v2map-ippo-cdon-rnn-0918_train/7ahyk8ui cilab-overcooked/overcooked-v2map-ippo-cdoff-rnn-0918_train/2llbv66b cilab-overcooked/overcooked-v2map-ippo-cdon-rnn-0918_eval/t0bn0tmd cilab-overcooked/overcooked-v2map-ippo-cdoff-rnn-0918_eval/vn76wlpk"
CELL_SWEEPS[grounded_coord_ring_remove]="cilab-overcooked/overcooked-v2map-ippo-cdon-rnn-0918_train/vi2oq4uc cilab-overcooked/overcooked-v2map-ippo-cdoff-rnn-0918_train/im7kueqb cilab-overcooked/overcooked-v2map-ippo-cdon-rnn-0918_eval/knjm9nmu cilab-overcooked/overcooked-v2map-ippo-cdoff-rnn-0918_eval/8dk7tpzc"
CELL_SWEEPS[test_time_simple_block]="cilab-overcooked/overcooked-v2map-ippo-cdon-rnn-0918_train/7ays9id0 cilab-overcooked/overcooked-v2map-ippo-cdoff-rnn-0918_train/gli5y1ym cilab-overcooked/overcooked-v2map-ippo-cdon-rnn-0918_eval/d26ql7kv cilab-overcooked/overcooked-v2map-ippo-cdoff-rnn-0918_eval/e81y62kb"
CELL_SWEEPS[test_time_simple_swap]="cilab-overcooked/overcooked-v2map-ippo-cdon-rnn-0918_train/tb3vve62 cilab-overcooked/overcooked-v2map-ippo-cdoff-rnn-0918_train/67ntkbxi cilab-overcooked/overcooked-v2map-ippo-cdon-rnn-0918_eval/z4ugf5be cilab-overcooked/overcooked-v2map-ippo-cdoff-rnn-0918_eval/06rx2gbu"
CELL_SWEEPS[test_time_simple_remove]="cilab-overcooked/overcooked-v2map-ippo-cdon-rnn-0918_train/04smfyzg cilab-overcooked/overcooked-v2map-ippo-cdoff-rnn-0918_train/hodm25nw cilab-overcooked/overcooked-v2map-ippo-cdon-rnn-0918_eval/ssk7swqk cilab-overcooked/overcooked-v2map-ippo-cdoff-rnn-0918_eval/iz29579k"
CELL_SWEEPS[test_time_wide_block]="cilab-overcooked/overcooked-v2map-ippo-cdon-rnn-0918_train/se0yhz5k cilab-overcooked/overcooked-v2map-ippo-cdoff-rnn-0918_train/jmjqlkaw cilab-overcooked/overcooked-v2map-ippo-cdon-rnn-0918_eval/d473hu2o cilab-overcooked/overcooked-v2map-ippo-cdoff-rnn-0918_eval/qgfsxxy2"
CELL_SWEEPS[test_time_wide_swap]="cilab-overcooked/overcooked-v2map-ippo-cdon-rnn-0918_train/6k9t8u99 cilab-overcooked/overcooked-v2map-ippo-cdoff-rnn-0918_train/1sn0zzxn cilab-overcooked/overcooked-v2map-ippo-cdon-rnn-0918_eval/a3e3uk0u cilab-overcooked/overcooked-v2map-ippo-cdoff-rnn-0918_eval/i0ztpwzz"
CELL_SWEEPS[test_time_wide_remove]="cilab-overcooked/overcooked-v2map-ippo-cdon-rnn-0918_train/isefg97d cilab-overcooked/overcooked-v2map-ippo-cdoff-rnn-0918_train/auwdpkb3 cilab-overcooked/overcooked-v2map-ippo-cdon-rnn-0918_eval/e0chuz03 cilab-overcooked/overcooked-v2map-ippo-cdoff-rnn-0918_eval/xkui9t4h"
CELL_SWEEPS[demo_cook_simple_block]="cilab-overcooked/overcooked-v2map-ippo-cdon-rnn-0918_train/2qze6jyr cilab-overcooked/overcooked-v2map-ippo-cdoff-rnn-0918_train/fz63p1np cilab-overcooked/overcooked-v2map-ippo-cdon-rnn-0918_eval/6s9vcftc cilab-overcooked/overcooked-v2map-ippo-cdoff-rnn-0918_eval/bhc8nou2"
CELL_SWEEPS[demo_cook_simple_swap]="cilab-overcooked/overcooked-v2map-ippo-cdon-rnn-0918_train/3uuk2gg2 cilab-overcooked/overcooked-v2map-ippo-cdoff-rnn-0918_train/z7m1ubk3 cilab-overcooked/overcooked-v2map-ippo-cdon-rnn-0918_eval/7c9ghsar cilab-overcooked/overcooked-v2map-ippo-cdoff-rnn-0918_eval/0xecom7k"
CELL_SWEEPS[demo_cook_simple_remove]="cilab-overcooked/overcooked-v2map-ippo-cdon-rnn-0918_train/h5676u0c cilab-overcooked/overcooked-v2map-ippo-cdoff-rnn-0918_train/zngrvbyd cilab-overcooked/overcooked-v2map-ippo-cdon-rnn-0918_eval/hsss37fb cilab-overcooked/overcooked-v2map-ippo-cdoff-rnn-0918_eval/y1dkeap5"
CELL_SWEEPS[demo_cook_wide_block]="cilab-overcooked/overcooked-v2map-ippo-cdon-rnn-0918_train/nlnwftla cilab-overcooked/overcooked-v2map-ippo-cdoff-rnn-0918_train/7bu8lq8u cilab-overcooked/overcooked-v2map-ippo-cdon-rnn-0918_eval/f1op1yc8 cilab-overcooked/overcooked-v2map-ippo-cdoff-rnn-0918_eval/39bfwvny"
CELL_SWEEPS[demo_cook_wide_swap]="cilab-overcooked/overcooked-v2map-ippo-cdon-rnn-0918_train/ccs47948 cilab-overcooked/overcooked-v2map-ippo-cdoff-rnn-0918_train/0hbag798 cilab-overcooked/overcooked-v2map-ippo-cdon-rnn-0918_eval/pqk5x52a cilab-overcooked/overcooked-v2map-ippo-cdoff-rnn-0918_eval/1t0ej1sg"
CELL_SWEEPS[demo_cook_wide_remove]="cilab-overcooked/overcooked-v2map-ippo-cdon-rnn-0918_train/aaqagf0a cilab-overcooked/overcooked-v2map-ippo-cdoff-rnn-0918_train/k46fi6iz cilab-overcooked/overcooked-v2map-ippo-cdon-rnn-0918_eval/6096t4ci cilab-overcooked/overcooked-v2map-ippo-cdoff-rnn-0918_eval/i9q56ash"

ORDER=(grounded_coord_ring_block grounded_coord_ring_swap grounded_coord_ring_remove test_time_simple_block test_time_simple_swap test_time_simple_remove test_time_wide_block test_time_wide_swap test_time_wide_remove demo_cook_simple_block demo_cook_simple_swap demo_cook_simple_remove demo_cook_wide_block demo_cook_wide_swap demo_cook_wide_remove)

CELLS=("$@")
if (( ${#CELLS[@]} == 0 )); then
    CELLS=("${ORDER[@]}")
fi

for cell in "${CELLS[@]}"; do
    if [[ -z "${CELL_SWEEPS[$cell]:-}" ]]; then
        echo "Unknown cell: $cell" >&2
        echo "Known: ${ORDER[*]}" >&2
        exit 1
    fi
    echo "=== ${cell} ==="
    # shellcheck disable=SC2086
    GPUS="${GPUS:-0 1 2 3}" bash experiment/run_agents_sequential.sh ${CELL_SWEEPS[$cell]}
done
