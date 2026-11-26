# 실험 실행 안내 (palette 1103 계열, 11-26 기준)

다른 세션이나 다른 사람이 이 저장소만 보고 지금의 학습·평가 런을 다시 돌릴 수 있도록 정리한 문서다.

## 1. 환경

- **환경 코드**: `jaxmarl/environments/overcooked_v3/` (`jaxmarl.make("overcooked_v3", ...)`).
- **세트 6개**: `split_2/3_family`, `outage_2/3_family`, `distance_2/3_family`. 그림에서는 각각 Partition 1/2, Blackout 1/2, Inversion 1/2로 부른다.
  - 맵 정의는 루트의 `palette.txt`를 `palette_layout_data.py`가 읽는다.
  - 부엌은 A(원본)와 변환 B–G 6개다. 학습용은 B–E, 시험용은 F·G다.
- **한 판(에피소드)**: 450스텝. 75스텝마다 부엌이 바뀌고(`schedule_period=75`), 바뀌기 20스텝 전에 경보가 온다(`transition_warning_steps=20`).
- **평가 계획** (`layout_pools.palette_plan`, `pool_episode_plan=`): 24판의 부엌 순서가 고정돼 있다.
  - `train`: A 다음 B–E만 나온다.
  - `train_test`: A x F y G z 꼴이다. F·G에 무게를 두는 구조다.
  - `test`: A 다음 F·G만 나온다.
  - `all` (11-26 추가): A 다음 B–G에서 서로 다른 5개가 나오고, 부엌마다 정확히 20번씩 나온다. 모든 부엌(A+B–G)으로 학습한 모델과 단일 부엌 전문가(SK)를 비교할 때는 이 계획만 쓴다.
- **단일 부엌 학습** (`pool_single_kitchen=K`): 판 전체를 부엌 K 하나에서 학습한다.
  - `pool_single_room_starts=true`를 주면, 방이 둘 이상인 부엌에서 두 사람이 방마다 한 명씩 고정 위치에서 시작한다.
  - 이 옵션으로 시작 위치가 실제로 바뀌는 부엌은 Partition 1의 B·G뿐이다.

## 2. 준비

- **Python**: conda 환경 `overcooked-replan`(jax 0.5.3), 또는 도커 이미지 `overcooked-replan:uv-cuda12`(`bash run_docker.sh bash -c "..."`가 없으면 빌드한다). 도커 안에서 `bash -lc`는 쓰지 않는다(venv가 빠진다).
- **`.env`**: 저장소 루트에 `WANDB_API_KEY`, `WANDB_ENTITY=cilab-overcooked`를 둔다. 커밋하지 않는다.
- **실행 위치**: 저장소 루트에서 `PYTHONPATH=.`로 실행한다.

## 3. 학습 한 런 돌리기

모든 학습 런은 `experiment/palette_1103/scripts/palette_1103_args.sh`의 `pal_args <작업> <세트> <시드>`가 만든 인자(`$PAL_PROG $PAL_ARGS`)로 시작한다. W&B 프로젝트·그룹·저장 경로·학습 길이(30M 스텝)도 여기서 정해진다.

```bash
set -a; . ./.env; set +a
. experiment/palette_1103/scripts/palette_1103_args.sh
pal_args skp30_a20 split_2_family-B 0        # 단일 부엌 IPPO, Partition 1 부엌 B, 시드 0
eval "python $PAL_PROG $PAL_ARGS"
```

`<작업>_a20`의 `a20`은 경보 20스텝 조건이다(`a0` 경보 없음, `a5/a10/a15`, `ar` 5–20 무작위).

주요 작업 종류:

| 작업 | 내용 |
|---|---|
| `pal` | IPPO(RNN). A+B–E 풀로 학습한다(경보 조건별 `...-<c>-train`) |
| `pall` | IPPO. 모든 부엌 A+B–G로 학습한다(`..._full`) |
| `pto` | IPPO. A+F·G만으로 학습한다(test-only) |
| `fpop` / `fbr` | FCP 집단(시드 10–19) / 그 집단에 대한 BR(시드 0–9) |
| `pe3`, `pud`, `pbt` | E3T, UPD, PBT |
| `mpp` / `mbr` | MEP 집단(150M) / MEP BR |
| `<위 작업>all` (`fpopall`, `fbrall`, `pe3all`, `pudall`, `pbtall`, `mppall`, `mbrall`) | 같은 방법을 모든 부엌 A+B–G로 학습한다(실험 1) |
| `skp30`, `ske30`, `skfp30`, `skfb30` | 단일 부엌 전문가 30M: IPPO, E3T, FCP 집단(시드 10–14), FCP BR. 세트 인자는 `<세트>-<부엌>` 꼴이다(실험 2, `...-single30m-train`) |
| `zbc`, `zbp`, `zbr`, `zbq` | ZSC-Eval 후보, 준비 후보, 각각의 BR |

FCP·MEP BR(`fbr*`, `mbr*`, `skfb*`)은 집단 런이 올려 둔 상대 아티팩트를 `sweep_job.sh`가 먼저 받아 와야 시작할 수 있다.

## 4. 스윕으로 여러 런 돌리기

W&B 그리드 스윕의 program은 `experiment/palette_1103/scripts/sweep_job.sh`이고, 매개변수는 `job` 하나다(값은 `"<작업>:<세트>:<시드>"`).

```yaml
program: experiment/palette_1103/scripts/sweep_job.sh
command: [bash, ${program}, ${args_no_hyphens}]
method: grid
parameters:
  job:
    values: ["skp30_a20:split_2_family-B:0", "skp30_a20:split_2_family-B:1"]
```

```bash
wandb sweep --project overcooked-v3-palette-1103-alert-20-single30m-train sweep.yaml
GPUS="0 1" bash experiment/run_agents_sequential.sh cilab-overcooked/<project>/<sweep_id>   # GPU마다 agent 하나
```

- **실패한 런**: 그리드 스윕은 crash·fail한 조합을 다시 내주지 않는다. 빠진 조합만 담은 보충 스윕을 같은 프로젝트에 새로 만든다.
- **연구실 서버 운영**: 여러 서버에서 GPU별 러너, 공유 감시, 대기열 동기화를 돌리는 운영 스크립트는 `outputs/monitor_scripts/`에 있다. 서버 접속 정보가 들어 있어 커밋하지 않는다.

## 5. 평가

- **SP·XP 교차 평가(풀 학습 모델)**:
  - `experiment/palette_1103/generated/eval_*.yaml`을 `wandb sweep`으로 만들고 agent로 돌린다(program `baselines/Eval/eval_crossplay_overcooked_v3.py`, 24판, 시드쌍 전체).
  - 한 쌍만 보거나 영상을 만들 때는 `baselines/Eval/eval_wandb_crossplay_overcooked_v3.py --run-ids A B ... --wandb-mode disabled`를 쓴다.
- **단일 부엌 전문가**: `results/family_sets_1103/scripts/single_kitchen_eval.py`
  ```bash
  PYTHONPATH=. python results/family_sets_1103/scripts/single_kitchen_eval.py \
      --budget 30m-rooms --method ippo --set split_2_family --plan all [--seeds 0 1 2 3 4] [--record]
  ```
  - 75스텝 구간마다 그 구간 부엌의 전문가로 두 자리를 모두 바꾼다(은닉 상태 초기화). 같은 시드끼리가 SP, 다른 시드 순서쌍이 XP다.
  - `--record`를 주면 행동 분석용 스텝 기록(npz)도 함께 쓴다.
- **H0 상대 평가**: H0는 GREEDY 플래너가 확률 0.5로 멈추는 휴리스틱 상대다.
  - 풀 학습 모델은 `results/family_sets_1103/scripts/planner_eval.py --partner h0`, 전문가는 `single_kitchen_h0.py`로 돌린다.
  - CPU 작업이라 `--part`로 쪼개 여러 프로세스로 돌리고 `--merge`로 합친다.
- **ZSC-Eval**: `baselines/ZSCEval/` 순서대로 `pair_eval.py` → `select_partners.py` → `br_prox.py` / `br_prox_planner.py` → `br_prox_score.py`.
- **행동 분석**:
  1. `behavior_rollouts.py`(풀 모델 기록) 또는 `single_kitchen_eval.py --record`(전문가 기록)로 기록한다.
  2. `behavior_metrics.py`로 지표를 낸다(방 나눠 서기, 재료 쌓아 두기, 손넘김, 멈춤 등).
- **수치 보고 규칙**: 점수는 구간 평균이 아니라 450스텝 전체 점수로 비교한다. 비교할 때는 검정(p)과 n을 함께 적는다.

## 6. 그 밖의 코드

- `baselines/HighLevel/`: 상위 행동(상호작용 7종 + 협응 대비)의 하위 정책(`option_train.py`, `prep_train.py`), 평가(`evaluate.py`), 선택기(`selector*.py`). 설정은 `conf/hl_*.yaml`.
- `baselines/PartnerPred/`: 상대 상위 행동 예측. `collect.py` → `labels.py` → `train.py`.
- **주의**: 2026-08-25 맵 재인덱싱 이전 체크포인트는 같은 이름의 레이아웃에서 조용히 0점을 낸다. 재사용 전에 평가로 학습 리턴이 재현되는지 확인한다.
