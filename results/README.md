# results/ (11-24 정리)

현재 실험의 결과·그림·분석 스크립트. 스크립트는 저장소 루트에서 `PYTHONPATH=. python results/...`로 실행한다.

| 폴더 | 내용 | 주요 스크립트 / 그림 |
|---|---|---|
| `family_sets_1103/` | 팔레트 6세트(학습 A+B–E, 시험 F·G) 본 실험: 경보 조건, 베이스라인 6종, ZSC-Eval, 오라클·휴리스틱 | `README.md`가 자세한 목록. `scripts/plot_baselines_1117.py`(SP·XP·H0), `scripts/plot_zsceval_*.py`·`plot_br_prox_*.py`·`plot_normalized_metrics.py`(ZSC-Eval), `zsceval/`(BR-Prox 결과·그림), `baselines/`(베이스라인 그림), `data/eval_cache/`(W&B 평가 아티팩트 캐시, 다시 받을 수 있음) |
| `partner_pred/` | 상대 high-level 예측: 롤아웃(`data/*.npz`), 예측기(`runs/*.json`·`.msgpack`) | `plot_by_gap.py`; 6세트 예측기 `runs/sets_h{0,10}_s{0-2}`(변화 후 채점 포함), BR·H0 상대 `runs/*_planners.json` |
| `highlevel_1120/` | 계층형 에이전트 평가(일반 행동·협응 대비·선택기) | `eval/option/`(성공률·스텝), `eval/option_eff/`(최적 대비 초과 스텝) |
| `solo_1120/` | 혼자 맵 PPO 평가 | `solo_eval.py`, `plot_solo_stretch.py`(전체 점수 `total_solo.png`) |
| `report_1124/` | 11-24 진행 보고 페이지용 그림 | `make_figures.py`, `option_efficiency.py`, `partner_pred_single.py`, `convergence.*` |
| `paper/` | 논문 그림(fig1·2·6·7) | `experiment/notice/plot_behavior_notice.py`가 참조 |
| `archive/` | 끝났거나 버린 실험(참조하는 코드 없음): `bernoulli_1014`, `goal_1116`(버린 미로 토이), `oracle_1103`, `solo_1116`(혼자 맵 초안) | — |
