# Baselines

What each folder holds and where its code comes from. Code written in this
repository that implements a published method says so in its module docstring;
code taken from another repository keeps that repository's notice.

| Folder | Contents | Origin |
| --- | --- | --- |
| `IPPO/` | `ippo_overcooked_v3.py`: the RNN/CNN self-play trainer used by every method here | Written for this repository (in the initial import, 192df16) on JaxMARL's IPPO RNN trainer |
| | the other `ippo_*.py` files and `config/` (MPE, SMAX, Hanabi, MABrax, Switch Riddle, Overcooked V1/V2) | [JaxMARL](https://github.com/FLAIROx/JaxMARL) (Apache-2.0), itself based on [PureJaxRL](https://github.com/luchris429/purejaxrl) |
| `MAPPO/`, `QLearning/` | MAPPO, IQL, VDN, QMIX, PQN-VDN, SHAQ, TransfQMix | JaxMARL (Apache-2.0); SHAQ and TransfQMix follow the authors' repositories named in their docstrings |
| `BR/` | `fcp_overcooked_v3.py`: one best-response trainer against partners. FCP stage 2 (Strouse et al., NeurIPS 2021), E3T without its partner-prediction module as ZSC-Eval runs it (Yan et al., NeurIPS 2023; [ZSC-Eval](https://github.com/sjtu-marl/ZSC-Eval) app. C.2), UPD without its partner model (arXiv 2508.06336, alg. 2), MEP stage 2 (Zhao et al., AAAI 2023) | Written here from the papers |
| `Population/` | `pp_overcooked_v3.py`: members trained together. Population Play, MEP stage 1 (population entropy bonus, alg. 1), PBT as Carroll et al. 2019 run it | Written here; the PBT exploit / explore rules follow [human_aware_rl](https://github.com/HumanCompatibleAI/human_aware_rl) `pbt.py` (MIT), reimplemented in JAX |
| `ZSCEval/` | `events.py`: ZSC-Eval's per-agent event counts read off V3 transitions, its w0 templates and candidate enumeration; the candidates train on `Population/` (`ZSC_W0`) | Written here; the event list, templates (old onion-only layouts), C_max 3 and the selection / BR-Prox rules follow [ZSC-Eval](https://github.com/sjtu-marl/ZSC-Eval) (Wang et al., 2024), reimplemented in JAX |
| `Eval/` | self-play / cross-play matrices from W&B checkpoints, the evaluation worker, reports and plots | Written here |
| `Planner/v1/` | the scripted human of the Optimal Behavior Prior paper (arXiv 2211.01602, app. B.2) on single kitchens: BR, H0-H2 | Written here from the paper |
| `Planner/v2/` | the palette-pool joint oracle and the GREEDY planner each cook runs for itself (the BR and H0 partners since 11-16) | Written here |
| `PolicySwitch/` | one IPPO head per kitchen phase | Written here |
| `BC/` | behaviour cloning of human `split_0` play | Written here |
| `common/` | adaptation and per-agent reward metrics, the minimal baseline runner | Metrics written here; `run_minimal_baseline_set.py` came with the initial JaxMARL import (192df16) |

Per-method hyperparameters of the palette experiments are `conf/baseline/<method>.yaml`
(`+baseline=<method>`); the launch scripts are in `experiment/palette_1103/scripts/`.
