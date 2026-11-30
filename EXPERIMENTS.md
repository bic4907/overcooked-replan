# 실험 실행 안내 (palette 1103 계열)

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
  - `all`: A 다음 B–G에서 서로 다른 5개가 나오고, 부엌마다 정확히 20번씩 나온다.
- **단일 부엌 학습** (`pool_single_kitchen=K`): 판 전체를 부엌 K 하나에서 학습한다.
  - `pool_single_room_starts=true`를 주면, 방이 둘 이상인 부엌에서 두 사람이 방마다 한 명씩 고정 위치에서 시작한다.
  - 이 옵션으로 시작 위치가 실제로 바뀌는 부엌은 Partition 1의 B·G뿐이다.

## 2. 준비

- **Python**: conda 환경 `overcooked-replan`(jax 0.5.3), 또는 도커 이미지 `overcooked-replan:uv-cuda12`(`bash run_docker.sh bash -c "..."`가 없으면 빌드한다). 도커 안에서 `bash -lc`는 쓰지 않는다(venv가 빠진다).
- **`.env`**: 저장소 루트에 `WANDB_API_KEY`, `WANDB_ENTITY=cilab-overcooked`를 둔다. 커밋하지 않는다.
- **실행 위치**: 저장소 루트에서 `PYTHONPATH=.`로 실행한다.

## 3. 학습

### 3.1 한 런 돌리기

모든 학습 런은 `experiment/palette_1103/scripts/palette_1103_args.sh`의 `pal_args <작업> <세트> <시드>`가 만든 인자(`$PAL_PROG $PAL_ARGS`)로 시작한다. W&B 프로젝트·그룹·저장 경로·학습 길이도 여기서 정해진다.

```bash
set -a; . ./.env; set +a
. experiment/palette_1103/scripts/palette_1103_args.sh
pal_args pall_a20 split_2_family 0           # IPPO, 모든 부엌, Partition 1, 시드 0
eval "python $PAL_PROG $PAL_ARGS"
```

- `<작업>_a20`의 `a20`은 경보 20스텝 조건이다(`a0` 경보 없음, `a5/a10/a15`, `ar` 5–20 무작위).
- 작업 이름 끝에 `all`이 붙으면 모든 부엌 A+B–G로 학습하고, 프로젝트 이름 끝에 `_full`이 붙는다. 붙지 않으면 A+B–E로 학습한다.
- FCP BR과 MEP 2단계는 1단계가 W&B에 올린 파트너가 있어야 시작한다. 그래서 이 둘은 3.3의 스윕으로 돌린다.

| 작업 | 방법 | 프로그램 | W&B 프로젝트(`alert-20`, 모든 부엌) |
|---|---|---|---|
| `pall` | IPPO | `baselines/IPPO/ippo_overcooked_v3.py` | `...-alert-20-train_full` |
| `fpopall` → `fbrall` | FCP 집단(시드 10–19) → BR(시드 0–9) | `ippo_overcooked_v3.py` → `baselines/BR/fcp_overcooked_v3.py` | `...-alert-20-fcp-train_full` |
| `pe3pall<k>` (`k` = 0, 1, 3, 5) | E3T, ε = k/10 | `fcp_overcooked_v3.py` | `...-alert-20-e3tp-e0<k>-train_full` |
| `mpoall` → `mboall` | MEP 1단계 집단 → 2단계 BR(같은 시드끼리 짝) | `baselines/Population/pp_overcooked_v3.py` → `fcp_overcooked_v3.py` | `...-alert-20-mep-paper-train_full` |
| `pboall` | PBT | `pp_overcooked_v3.py` | `...-alert-20-pbt-paper-train_full` |
| `pudall` | UPD | `fcp_overcooked_v3.py` | `...-alert-20-upd-train_full` |
| `skp30`, `skfp30` → `skfb30` | 단일 부엌 전문가(30M): IPPO, FCP 집단 → BR. 세트 인자는 `<세트>-<부엌>` 꼴 | | `...-alert-20-single30m-train` |
| `zbc`, `zbp`, `zbr`, `zbq` | ZSC-Eval 후보, 준비 후보, 각각의 BR | | `...-alert-20-zsceval-train` |

### 3.2 베이스라인 구현

JaxMARL에 있는 방법(IPPO)은 JaxMARL 구현을 그대로 쓰고, 나머지는 원 논문과 공식 코드를 따른다. 모든 방법이 같은 신경망(CNN 인코더 + GRU 128, `ARCHITECTURE=rnn`)과 같은 환경·보상 셰이핑을 쓴다. 학습량은 정책 하나당 30M 스텝이고, 셰이핑 보상은 15M 스텝까지 선형으로 줄어 0이 된다.

- **IPPO** (`conf/ippo_overcooked_v3.yaml`)
  - JaxMARL `ippo_rnn_overcooked_v2`와 같은 구현이다. 두 자리를 한 정책(파라미터 공유)이 맡고, 자기 자신과 둔다(self-play).
  - PPO: LR 2.5e-4(warmup 후 cosine), 환경 256 × 256스텝, 에폭 4, 미니배치 64, clip 0.2, 엔트로피 0.01, γ 0.99, λ 0.95, VF 0.5, grad 0.25.
- **FCP** (Strouse 2021; `conf/baseline/fcp_population.yaml`, `conf/baseline/fcp.yaml`)
  - 1단계: IPPO self-play 10런(시드 10–19)이 집단이다. 런마다 초기화 직후, 최종 점수의 절반에 가장 가까운 시점, 최종의 세 체크포인트를 파트너로 고른다(30개).
  - 2단계: BR(시드 0–9)은 판마다 파트너 하나를 고르게 뽑고 자리도 무작위로 정한다. 파트너는 고정이고 학습자 자리만 학습한다. PPO 설정은 IPPO와 같다.
  - 한 세트의 BR 10시드는 같은 집단을 쓴다.
- **E3T** (Yan 2023; `conf/baseline/e3t_pred.yaml`, `baselines/common/e3t_partner_prediction.py`)
  - 상대 예측 모듈: 최근 5스텝의 (자기 관측, 상대가 실제로 한 행동)과 현재 관측으로 상대의 다음 행동 분포를 낸다. 상대의 실제 행동에 대한 교차 엔트로피로 따로 학습한다.
  - 정책은 자기 관측과 예측한 상대 행동 분포를 함께 입력받는다.
  - 파트너는 학습자의 사본이다(업데이트마다 0.1씩 따라감). 사본에는 예측 대신 무작위 분포를 넣고, 행동을 확률 ε로 균등 무작위와 섞는다.
  - 두 자리를 모두 학습한다. 사본 자리의 행동 확률은 섞인 분포 `(1−ε)π + ε/6`으로 계산한다. PPO 설정은 IPPO와 같다.
- **MEP** (Zhao 2023; `conf/baseline/mep_population_paper.yaml`, `conf/baseline/mep_br_paper.yaml`, `baselines/Population/mep_official.py`)
  - 1단계: 5명 집단. 각자 자기 자신과 두며, 집단 평균 정책 π̄에 대한 보너스 −α log π̄(α 0.01)를 받아 서로 다르게 행동하도록 학습한다. 멤버마다 첫 반복 직후·가운데 반복·가장 좋은 반복의 체크포인트를 파트너로 고른다(15개). 집단 학습량은 1.5억 스텝(멤버당 30M)이다.
  - 2단계: BR은 (파트너, 학습자 자리) 슬롯과 학습자 자신 슬롯 중에서 뽑는다. 슬롯마다 평가 6판의 평균 점수 R을 재고, 1/R의 순위^3에 비례해 점수가 낮은 슬롯을 더 자주 뽑는다. R은 주기적으로 다시 잰다. 학습량은 1.2억 스텝(멤버당 학습량 × √16)이다.
  - BR 시드 k는 1단계 시드 k의 집단을 쓴다(시드마다 집단이 따로 있다).
  - PPO(두 단계 공통): LR 8e-4 상수, 엔트로피 0.5, clip 0.05, grad 0.1, VF 0.1, λ 0.98, γ 0.99, 에폭 6, 450스텝(한 판) 단위 롤아웃.
- **PBT** (Carroll 2019; `conf/baseline/pbt_paper.yaml`)
  - 3명 집단. 반복마다 모든 순서쌍 (i, j)(자기 자신 포함)을 한 번씩 돈다. 그동안 i는 고정이고 j만 PPO로 학습한다.
  - 반복이 끝나면 쌍마다 평가 6판을 두어 스텝당 보상(희소 + 셰이핑)으로 적합도를 잰다. 가장 나쁜 멤버를 가장 좋은 멤버의 가중치로 덮어쓴다(Adam 상태는 그대로).
  - 하이퍼파라미터(λ, clip, LR, 에폭, 엔트로피, VF)는 각각 확률 0.33으로 ×0.75 또는 ×1.25 바뀐다.
  - PPO 시작값: LR 2.5e-4 상수, 엔트로피 0.5, clip 0.05, λ 0.98, grad 0.1, VF 0.1, 에폭 6. 학습량은 9천만 스텝(멤버당 30M)이고, 평가에는 멤버 0을 쓴다.
- **UPD** (Ruhdorfer 2025; `conf/baseline/upd.yaml`)
  - 파트너는 학습자 사본과 편향된 무작위 정책의 혼합이다. 판마다 혼합 비율 ε ~ U(0,1)를 뽑고, 무작위 정책은 확률 0.5로 Dirichlet(1)에서 뽑은 행동 편향을 갖는다.
  - 학습자 자리를 학습하며 PPO 설정은 IPPO와 같다.

비교 수치는 같은 seen/unseen 상태끼리 낸다. 모든 부엌으로 학습한 모델은 `all` 계획, A+B–E로 학습한 모델은 `train` 계획을 쓴다.

### 3.3 스윕으로 여러 런 돌리기

W&B 그리드 스윕의 program은 `experiment/palette_1103/scripts/sweep_job.sh`이고, 매개변수는 `job` 하나다(값은 `"<작업>:<세트>:<시드>"`).

```yaml
program: experiment/palette_1103/scripts/sweep_job.sh
command: [bash, ${program}, ${args_no_hyphens}]
method: grid
parameters:
  job:
    values: ["pe3pall0_a20:split_2_family:0", "pe3pall0_a20:split_2_family:1"]
```

```bash
wandb sweep --project overcooked-v3-palette-1103-alert-20-e3tp-e00-train_full sweep.yaml
GPUS="0 1" bash experiment/run_agents_sequential.sh cilab-overcooked/<project>/<sweep_id>   # GPU마다 agent 하나
```

- **두 단계 방법의 연결**: `sweep_job.sh`가 처리한다.
  - FCP: `fpopall` 런이 끝나면 세 파트너를 골라 W&B 아티팩트 `fcp-partners-full-<세트>-seed<k>`로 올린다. `fbrall` 런은 시작 전에 그 세트의 아티팩트를 모두 받아 온다.
  - MEP: `mpoall` 시드 k가 끝나면 파트너를 골라(`fcp_pick_population.py --selection mep_official --only <런 폴더>`) `mep-paper-partners-full-<세트>-seed<k>`로 올리고, `mboall` 시드 k가 그것을 받아 온다.
  - 파트너가 아직 W&B에 없으면 BR 작업은 학습을 시작하지 않고 끝난다(종료 코드 3). 1단계 스윕을 먼저 끝낸 뒤 2단계 스윕을 돌린다.
- **실패한 런**: 그리드 스윕은 crash·fail한 조합을 다시 내주지 않는다. 빠진 조합만 담은 보충 스윕을 같은 프로젝트에 새로 만든다.
- **연구실 서버 운영**: 여러 서버에서 GPU별 러너, 공유 감시, 대기열 동기화를 돌리는 운영 스크립트는 `outputs/monitor_scripts/`에 있다. 서버 접속 정보가 들어 있어 커밋하지 않는다.

## 4. 평가

- **행동 방식**: 모든 평가 스크립트는 정책의 행동을 분포에서 **샘플링**한다(E3T·UPD·MEP·PBT 공식 평가와 같다). `--greedy`를 주면 가장 확률 높은 행동을 둔다. 단일 부엌·H0 평가는 샘플링 결과를 `<계획>_sampled/`에, greedy 결과를 `<계획>/`에 따로 쓴다. 교차 평가 캐시는 쌍마다 행동 방식을 키로 가지므로 두 방식이 섞이지 않는다.
- **SP·XP 교차 평가**: 한 프로젝트·세트의 시드 0–9를 서로 모두 짝지어 24판씩 둔다. 같은 시드끼리가 SP, 다른 시드끼리가 XP다.
  ```bash
  PYTHONPATH=. python baselines/Eval/eval_crossplay_overcooked_v3.py \
      cilab-overcooked/overcooked-v3-palette-1103-alert-20-e3tp-e00-train_full \
      --seeds 0 1 2 3 4 5 6 7 8 9 --algorithms E3T --entity cilab-overcooked \
      --layout palette_pool_all --source-layout palette_pool_all --source-config ENV_KWARGS.pool_maps=split_2_family \
      --transition-observer both --env-override pool_original_first_only=true,pool_episode_plan=all \
      --episodes 24 --max-steps 450 --adaptation-horizon 75 --adaptation-window 30 \
      --drop-baseline-window 60 --drop-horizon 60 --run-label all \
      --workers-per-gpu 4 --gpus 0 --wandb-mode disabled --output-dir <결과 폴더>
  ```
  - `--algorithms`는 런 설정의 `ALGORITHM` 값이다(IPPO, FCP, E3T, MEP, PBT, UPD).
  - A+B–E로 학습한 모델은 `--source-layout palette_pool`, `pool_episode_plan=train`을 쓴다.
  - 한 쌍만 보거나 영상을 만들 때는 `baselines/Eval/eval_wandb_crossplay_overcooked_v3.py --run-ids A B ... --wandb-mode disabled`를 쓴다.
- **H0 상대 평가**: H0는 GREEDY 플래너가 확률 0.5로 멈추는 휴리스틱 상대다. CPU 작업이라 (시드, 자리)마다 `--part`로 나눠 여러 프로세스로 돌리고 `--merge`로 합친다.
  ```bash
  JAX_PLATFORMS=cpu PYTHONPATH=. python results/family_sets_1103/scripts/planner_eval.py --partner h0 \
      --method e3tp00-full --set split_2_family --plan all --seeds 0 --seats 0 --part s0-0 --no-wandb
  JAX_PLATFORMS=cpu PYTHONPATH=. python results/family_sets_1103/scripts/planner_eval.py --partner h0 \
      --method e3tp00-full --set split_2_family --plan all --merge
  ```
  - `--method`는 `results/family_sets_1103/scripts/partner_eval.py`의 `METHODS` 이름이다(`rnn-full`, `e3tp00-full` 등).
  - 단일 부엌 전문가는 `single_kitchen_h0.py`로 돌린다.
- **단일 부엌 전문가**: `results/family_sets_1103/scripts/single_kitchen_eval.py`
  ```bash
  PYTHONPATH=. python results/family_sets_1103/scripts/single_kitchen_eval.py \
      --budget 30m-rooms --method ippo --set split_2_family --plan all [--seeds 0 1 2 3 4] [--record]
  ```
  - 75스텝 구간마다 그 구간 부엌의 전문가로 두 자리를 모두 바꾼다(은닉 상태 초기화). 같은 시드끼리가 SP, 다른 시드 순서쌍이 XP다.
  - `--plan single`은 전문가를 자기가 학습한 부엌 하나에서만 평가한다.
  - `--record`를 주면 행동 분석용 스텝 기록(npz)도 함께 쓴다.
- **ZSC-Eval**: `baselines/ZSCEval/` 순서대로 `pair_eval.py` → `select_partners.py` → `br_prox.py` / `br_prox_planner.py` → `br_prox_score.py`.
- **행동 분석**:
  1. `behavior_rollouts.py`(풀 모델 기록) 또는 `single_kitchen_eval.py --record`(전문가 기록)로 기록한다.
  2. `behavior_metrics.py`로 지표를 낸다(방 나눠 서기, 재료 쌓아 두기, 손넘김, 멈춤 등).

## 5. 그 밖의 코드

- `baselines/HighLevel/`: 상위 행동(상호작용 7종 + 협응 대비)의 하위 정책(`option_train.py`, `prep_train.py`), 평가(`evaluate.py`), 선택기(`selector*.py`). 설정은 `conf/hl_*.yaml`.
- `baselines/PartnerPred/`: 상대 상위 행동 예측. `collect.py` → `labels.py` → `train.py`.
- **테스트**: `python -m pytest tests/`. `.env`에 `WANDB_PROJECT`가 있으면 설정 기본값을 덮어써서, 기본 프로젝트 이름을 검사하는 테스트 두 개(`test_fcp_training`, `test_training_config`)가 실패한다. 그 변수를 비우고 돌린다.
