"""MEP and PBT as their papers / official code run them (11-27): baselines/Population/pp_overcooked_v3.py
MEP_OFFICIAL_CHECKPOINTS and PBT_SCHEDULE=pairs, baselines/Population/mep_official.py and the
--selection mep_official pick (experiment/palette_1103/scripts/fcp_pick_population.py). CPU, tiny runs."""
import json
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from omegaconf import OmegaConf

import wandb
from baselines.Population.mep_official import (
    dense_rank,
    official_partners,
    prioritized_probs,
)
from baselines.Population.pp_overcooked_v3 import (
    _mep_official_files,
    carroll_exploit_explore,
    make_train,
    run,
)

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _wandb_off():
    run_ = wandb.init(mode="disabled")
    yield
    run_.finish()


def _config(baseline, **overrides):
    base = OmegaConf.to_container(OmegaConf.load(REPO / "conf/ippo_overcooked_v3.yaml"), resolve=True)
    base.pop("defaults", None)
    paper = OmegaConf.to_container(OmegaConf.load(REPO / f"conf/baseline/{baseline}.yaml"))
    config = {**base, **paper, "ARCHITECTURE": "rnn", "ENV_KWARGS": {**base["ENV_KWARGS"], "max_steps": 8},
              "wandb_mode": "disabled", "WANDB_MODE": "disabled", "SAVES_DIR": None, "LOG_INTERVAL": 1000,
              "upload_final_checkpoint": False}
    config.update(overrides)
    return config


def _sidecar(path):
    return json.loads(Path(path).with_suffix(".json").read_text())


def test_mep_paper_run_saves_first_middle_best(tmp_path):
    """A few updates of the paper config: every member gets its first / middle / final checkpoints with returns
    and exactly one checkpoint holding the role best (all returns 0 here: the earliest boundary, i.e. first)."""
    config = _config("mep_population_paper", PP_SIZE=2, NUM_ENVS=4, NUM_STEPS=8, NUM_MINIBATCHES=2,
                     PPO_RUN_UPDATES=2, TOTAL_TIMESTEPS=4 * 8 * 8, SAVES_DIR=str(tmp_path), EXPERIMENT_FOLDER="mep")
    run(OmegaConf.create(config))
    (folder,) = [p for p in tmp_path.iterdir() if p.is_dir()]
    for k in range(2):
        files = {p.name: _sidecar(p) for p in folder.glob(f"*_vmap{k}*.safetensors")}
        roles = {role: name for name, info in files.items() for role in info["roles"]}
        assert set(roles) == {"first", "middle", "best", "final"}
        assert roles["first"].endswith("_update000002.safetensors")  # iteration 1 = 2 updates
        assert roles["middle"].endswith("_update000004.safetensors")  # 8 updates / 2 = 4 iterations, middle 2
        assert roles["final"].endswith(f"_vmap{k}.safetensors")
        assert roles["best"] == roles["first"]  # ties keep the earliest (strict improvement)
        for info in files.values():
            assert info["num_updates"] == 8 and info["sparse_episode_return"] == 0.0


def test_mep_official_files_picks_the_best_boundary(tmp_path):
    """The host-side writer: a best boundary that is neither first, middle nor final gets its own checkpoint; a
    final return above every boundary makes the final checkpoint the best."""
    config = {"PP_SIZE": 2, "NUM_UPDATES": 12, "PPO_RUN_UPDATES": 2, "MEP_ITERATIONS": 6, "MEP_FIRST_UPDATE": 2,
              "MEP_MIDDLE_UPDATE": 6, "SEED": 0}
    played = np.full((12, 2), np.nan)
    played[2], played[6] = [3.0, 1.0], [4.0, 2.0]
    params = {"w": jnp.stack([jnp.ones(3), 2 * jnp.ones(3)])}
    out = {"metrics": {"mep/played_return": played}, "mep_final_return": np.array([5.0, 9.0]),
           "runner_state": [None] * 10 + [(params, np.array([7.0, 2.0]), np.array([8, 6]))]}
    picks = _mep_official_files(config, out, str(tmp_path), "exp", "pp_rnn")
    assert [p["best"] for p in picks] == [8, 12]
    assert _sidecar(tmp_path / "pp_rnn_exp_seed0_vmap0_update000008.safetensors")["roles"] == ["best"]
    assert _sidecar(tmp_path / "pp_rnn_exp_seed0_vmap0_update000008.safetensors")["sparse_episode_return"] == 7.0
    assert _sidecar(tmp_path / "pp_rnn_exp_seed0_vmap1.safetensors")["roles"] == ["final", "best"]
    assert _sidecar(tmp_path / "pp_rnn_exp_seed0_vmap1_update000006.safetensors")["roles"] == ["middle"]
    assert not (tmp_path / "pp_rnn_exp_seed0_vmap1_update000008.safetensors").exists()


def _write_member(folder, member, updates, returns, roles=None, num_updates=100):
    for update, value in zip(updates, returns):
        tail = "" if update == num_updates else f"_update{update:06d}"
        stem = folder / f"pp_rnn_overcooked_v3_palette_pool_seed30_vmap{member}{tail}"
        stem.with_suffix(".safetensors").write_bytes(b"")
        info = {"update": update, "num_updates": num_updates, "sparse_episode_return": value}
        if roles is not None:
            info["roles"] = roles.get(update, [])
        stem.with_suffix(".json").write_text(json.dumps(info))


def _update_of(path):
    name = Path(path).stem
    return int(name.rsplit("_update", 1)[1]) if "_update" in name else float("inf")


def test_official_partners_on_an_older_run(tmp_path):
    """update 0 / every 1 % / final with training returns: first = the earliest after 0, middle = closest to half,
    best = the highest return after update 0 (earliest on a tie), the final one included."""
    folder = tmp_path / "pop"
    folder.mkdir()
    updates = [0] + list(range(10, 100, 10)) + [100]
    _write_member(folder, 0, updates, [None, 1, 5, 9, 3, 9, 2, 2, 2, 2, 4])
    _write_member(folder, 1, updates, [None, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    _write_member(folder, 2, updates, [None, 1, 1, 1, 1, 1, 1, 1, 1, 1, 30])
    picks = {k: [_update_of(p) for p in official_partners(list(folder.glob(f"*vmap{k}*.safetensors")), _update_of)]
             for k in range(3)}
    assert picks[0] == [10, 50, 30]
    assert picks[1] == [10, 50]  # every return 0: the earliest is the best, which is also first
    assert picks[2] == [10, 50, float("inf")]


def test_pick_script_copies_the_three_official_files(tmp_path):
    """fcp_pick_population.py --selection mep_official copies exactly the role files (and their returns)."""
    source, target = tmp_path / "mep_population", tmp_path / "mep_selected"
    run_folder = source / "palette_pool_rnn_split_2_family_seed30"
    run_folder.mkdir(parents=True)
    updates = [3, 21, 33, 60]
    _write_member(run_folder, 0, updates, [0.0, 4.0, 6.0, 5.0], roles={3: ["first"], 21: ["middle"], 33: ["best"],
                                                                     60: ["final"]}, num_updates=60)
    _write_member(run_folder, 1, updates[:2] + [60], [0.0, 4.0, 8.0],
                  roles={3: ["first"], 21: ["middle"], 60: ["final", "best"]}, num_updates=60)
    (run_folder / "pp_rnn_overcooked_v3_palette_pool_seed30_config.yaml").write_text("SEED: 30\n")
    subprocess.run([sys.executable, str(REPO / "experiment/palette_1103/scripts/fcp_pick_population.py"),
                    str(source), str(target), "--selection", "mep_official"], check=True, cwd=REPO)
    copied = sorted(p.name for p in (target / run_folder.name).iterdir())
    stem = "pp_rnn_overcooked_v3_palette_pool_seed30"
    expected = [f"{stem}_config.yaml"]
    for name in ("vmap0_update000003", "vmap0_update000021", "vmap0_update000033", "vmap1", "vmap1_update000003",
                 "vmap1_update000021"):
        expected += [f"{stem}_{name}.json", f"{stem}_{name}.safetensors"]
    assert copied == sorted(expected)


def test_pbt_pairs_trains_every_ordered_pair_each_iteration():
    """Carroll's schedule: per iteration each (partner, trainee) pair once, self pairs included, then a selection."""
    config = _config("pbt_paper", NUM_ENVS=2, NUM_STEPS=8, NUM_MINIBATCHES=2, PPO_RUN_UPDATES=2,
                     PBT_SELECTION_GAMES=2, TOTAL_TIMESTEPS=9 * (2 * 8 * 2) * 2)
    out = jax.jit(make_train(config))(jax.random.PRNGKey(0))
    assert config["NUM_PBT_ITER"] == 2 and config["NUM_UPDATES"] == 2 * 9 * 2
    trainee, partner = np.asarray(out["metrics"]["pbt/trainee"]), np.asarray(out["metrics"]["pbt/partner"])
    assert trainee.shape == (2, 9, 2)
    for it in range(2):
        assert (trainee[it, :, 0] == trainee[it, :, 1]).all()  # one trainee for a whole PPO run
        assert sorted(zip(partner[it, :, 0].tolist(), trainee[it, :, 0].tolist())) == [
            (i, j) for i in range(3) for j in range(3)]
    np.testing.assert_array_equal(np.asarray(out["metrics"]["update_step"]).reshape(-1), np.arange(1, 37))
    assert np.asarray(out["selection"]["fitness"]).shape == (2, 3)
    assert (np.asarray(out["selection"]["epochs"]) >= 1).all()


def test_carroll_exploit_copies_weights_but_not_adam_state():
    import optax
    from flax.training.train_state import TrainState

    tx = optax.adam(1e-3)
    states = [TrainState.create(apply_fn=None, params={"w": jnp.full(3, float(k))}, tx=tx) for k in range(3)]
    states = [s.replace(opt_state=jax.tree.map(lambda x: x + k + 1.0 if x.dtype == jnp.float32 else x, s.opt_state))
              for k, s in enumerate(states)]
    stacked = jax.tree.map(lambda *xs: jnp.stack(xs), *states)
    hp = {"lr_scale": jnp.ones(3), "ent_coef": jnp.array([0.5, 0.4, 0.3]), "vf_coef": jnp.full(3, 0.5),
          "clip_eps": jnp.full(3, 0.05), "gae_lambda": jnp.full(3, 0.98), "epochs": jnp.array([5, 8, 5], jnp.int32)}
    runs = jnp.array([3, 7, 3], jnp.int32)
    new_state, new_hp, new_runs = carroll_exploit_explore(stacked, hp, runs, 1, 0, jax.random.PRNGKey(4), 1.0, 20)
    np.testing.assert_array_equal(new_state.params["w"][0], stacked.params["w"][1])
    np.testing.assert_array_equal(new_state.params["w"][2], stacked.params["w"][2])
    for before, after in zip(jax.tree.leaves(stacked.opt_state), jax.tree.leaves(new_state.opt_state)):
        np.testing.assert_array_equal(before, after)  # the worst keeps its own Adam moments
    assert int(new_runs[0]) == 7
    # resample probability 1: every hyperparameter of the copy moved from the best's by Carroll's rules
    assert float(new_hp["ent_coef"][0]) in (pytest.approx(0.3), pytest.approx(0.5))
    assert int(new_hp["epochs"][0]) in (6, 10)
    assert float(new_hp["gae_lambda"][0]) in (pytest.approx(0.97), pytest.approx(0.99))
    assert float(new_hp["ent_coef"][1]) == pytest.approx(0.4)  # the best is untouched


def test_dense_rank_priorities_share_ties():
    np.testing.assert_array_equal(dense_rank(jnp.array([0.1, 1e6, 0.2, 1e6])), [1, 3, 2, 3])
    probs = prioritized_probs(jnp.array([10.0, 0.0, 5.0, 0.0]), 3.0)
    np.testing.assert_allclose(probs, np.array([1, 27, 8, 27]) / 63, rtol=1e-6)


def test_slot_evaluator_scores_every_partner_and_seat():
    import jaxmarl
    from baselines.IPPO.ippo_overcooked_v3 import ActorCriticRNN, ScannedRNN
    from baselines.Population.mep_official import make_slot_evaluator
    from jaxmarl.wrappers.baselines import LogWrapper

    config = _config("mep_population_paper")
    env = LogWrapper(jaxmarl.make("overcooked_v3", **config["ENV_KWARGS"]))
    network = ActorCriticRNN(env.action_space(env.agents[0]).n, config=config)
    obs_shape = env.observation_space(env.agents[0]).shape
    def init(key):
        return network.init(key, ScannedRNN.initialize_carry(1, config["GRU_HIDDEN_DIM"]),
                            (jnp.zeros((1, 1, *obs_shape)), jnp.zeros((1, 1))))

    population = jax.vmap(init)(jax.random.split(jax.random.PRNGKey(0), 3))
    evaluate = make_slot_evaluator(env, network, population, 3, games=2, episode_steps=8)
    returns = jax.jit(evaluate)(init(jax.random.PRNGKey(1)), jax.random.PRNGKey(2))
    assert returns.shape == (6,) and bool(jnp.all(returns >= 0))


def test_slot_evaluator_includes_the_learner_itself():
    """11-30: the official stage-2 population holds the learner (agent0): 2 (N + 1) slots."""
    import jaxmarl
    from baselines.IPPO.ippo_overcooked_v3 import ActorCriticRNN, ScannedRNN
    from baselines.Population.mep_official import make_slot_evaluator
    from jaxmarl.wrappers.baselines import LogWrapper

    config = _config("mep_population_paper")
    env = LogWrapper(jaxmarl.make("overcooked_v3", **config["ENV_KWARGS"]))
    network = ActorCriticRNN(env.action_space(env.agents[0]).n, config=config)
    obs_shape = env.observation_space(env.agents[0]).shape

    def init(key):
        return network.init(key, ScannedRNN.initialize_carry(1, config["GRU_HIDDEN_DIM"]),
                            (jnp.zeros((1, 1, *obs_shape)), jnp.zeros((1, 1))))

    population = jax.vmap(init)(jax.random.split(jax.random.PRNGKey(0), 3))
    evaluate = make_slot_evaluator(env, network, population, 3, games=2, episode_steps=8, include_self=True)
    returns = jax.jit(evaluate)(init(jax.random.PRNGKey(1)), jax.random.PRNGKey(2))
    assert returns.shape == (8,) and bool(jnp.all(returns >= 0))


def _br_paper_config(**overrides):
    base = OmegaConf.to_container(OmegaConf.load(REPO / "conf/fcp_overcooked_v3.yaml"), resolve=False)
    base.pop("defaults", None)
    paper = OmegaConf.to_container(OmegaConf.load(REPO / "conf/baseline/mep_br_paper.yaml"))
    fcp = {**base["FCP"], **paper.pop("FCP"), "population_size": 3}
    config = {**base, **paper, "FCP": fcp, "SAVES_DIR": None, "ENV_KWARGS": {**base["ENV_KWARGS"], "max_steps": 8},
              "LOG_INTERVAL": 1000}
    config.update(overrides)
    return config


def test_mep_br_official_draws_partner_and_seat_slots_with_the_learner():
    """MEP stage 2 (FCP.priority=official): R over 2 (N + 1) (partner, seat) slots, partner N the learner itself; the
    draws reach that slot and both seats."""
    import baselines.BR.fcp_overcooked_v3 as br

    config = _br_paper_config(NUM_ENVS=32, NUM_STEPS=8, NUM_MINIBATCHES=2, UPDATE_EPOCHS=1, PPO_RUN_UPDATES=1,
                              TOTAL_TIMESTEPS=32 * 8 * 2)
    config["FCP"]["priority_eval_interval"] = 1
    env = br.LogWrapper(br.jaxmarl.make("overcooked_v3", **config["ENV_KWARGS"]))
    network = br.ActorCriticRNN(env.action_space(env.agents[0]).n, config=config)
    obs_shape = env.observation_space(env.agents[0]).shape

    def init(key):
        return network.init(key, br.ScannedRNN.initialize_carry(1, config["GRU_HIDDEN_DIM"]),
                            (jnp.zeros((1, 1, *obs_shape)), jnp.zeros((1, 1))))

    population = jax.vmap(init)(jax.random.split(jax.random.PRNGKey(0), 3))
    out = jax.jit(br.make_train(config))(jax.random.PRNGKey(1), 0, population)
    state = out["runner_state"]
    assert state[11].shape == (8,)  # 2 seats x (3 partners + the learner)
    partners, seats = np.asarray(state[8]), np.asarray(state[7])
    assert partners.min() >= 0 and partners.max() == 3  # every 8-step episode ended: 32 fresh draws, the self slot among
    assert set(seats.tolist()) == {0, 1}
    assert np.isfinite(np.asarray(out["metrics"]["total_loss"])).all()


def _pal_args(job):
    kind, set_, seed = job.split(":")
    out = subprocess.run(["bash", "-c", f'. experiment/palette_1103/scripts/palette_1103_args.sh; pal_args {kind} {set_} '
                          f'{seed} && printf "%s\\n%s\\n%s\\n" "$PAL_PROG" "$PROJECT" "$PAL_ARGS"'],
                         capture_output=True, text=True, check=True, cwd=REPO).stdout.splitlines()
    return out[0], out[1], out[2]


def test_paper_kinds_compose_the_user_settings():
    """11-30: mpoall / mboall / pboall -- their own projects, one MEP population per best-response seed, the paper /
    user values (UPDATE_EPOCHS 6, PBT LR 2.5e-4 constant, MEP 8e-4, VF 0.1, ENT 0.5), Table 4 batch on 450 steps."""
    import shlex
    from hydra import compose, initialize_config_dir

    resolved = {}
    for kind in ("mpoall", "mboall", "pboall"):
        prog, project, args = _pal_args(f"{kind}_a20:split_2_family:4")
        with initialize_config_dir(version_base=None, config_dir=str(REPO / "conf")):
            resolved[kind] = (prog, project, OmegaConf.to_container(
                compose(config_name=Path(prog).stem, overrides=shlex.split(args)), resolve=False))
    prog, project, c = resolved["mpoall"]
    assert prog.endswith("pp_overcooked_v3.py") and project == "overcooked-v3-palette-1103-alert-20-mep-paper-train_full"
    assert (c["ALGORITHM"], c["PP_SIZE"], c["MEP_ALPHA"], c["LR"], c["ANNEAL_LR"], c["VF_COEF"], c["ENT_COEF"],
            c["UPDATE_EPOCHS"], c["NUM_ENVS"], c["NUM_STEPS"], c["NUM_MINIBATCHES"], c["PPO_RUN_UPDATES"],
            c["TOTAL_TIMESTEPS"], c["SEED"]) == ("MEP-POP", 5, 0.01, 0.0008, False, 0.1, 0.5, 6, 250, 450, 50, 2,
                                                  150000000, 4)
    assert c["ENV_KWARGS"]["layout"] == "palette_pool_all" and c["MEP_OFFICIAL_CHECKPOINTS"] is True
    prog, project, c = resolved["mboall"]
    assert prog.endswith("fcp_overcooked_v3.py") and project == "overcooked-v3-palette-1103-alert-20-mep-paper-train_full"
    assert (c["ALGORITHM"], c["LR"], c["ANNEAL_LR"], c["VF_COEF"], c["ENT_COEF"], c["UPDATE_EPOCHS"], c["NUM_ENVS"],
            c["NUM_MINIBATCHES"], c["TOTAL_TIMESTEPS"], c["REW_SHAPING_HORIZON"]) == (
        "MEP", 0.0008, False, 0.1, 0.5, 6, 50, 10, 120000000, 15000000)
    assert c["FCP"]["priority"] == "official" and c["FCP"]["prioritized_beta"] == 3
    assert c["FCP"]["population_dir"] == "saves/palette_1103_fcp_full/alert-20/mep_paper_selected/seed4"
    prog, project, c = resolved["pboall"]
    assert project == "overcooked-v3-palette-1103-alert-20-pbt-paper-train_full"
    assert (c["ALGORITHM"], c["PBT_SCHEDULE"], c["PP_SIZE"], c["LR"], c["ANNEAL_LR"], c["ENT_COEF"], c["CLIP_EPS"],
            c["GAE_LAMBDA"], c["MAX_GRAD_NORM"], c["VF_COEF"], c["UPDATE_EPOCHS"], c["NUM_ENVS"], c["NUM_STEPS"],
            c["NUM_MINIBATCHES"], c["PPO_RUN_UPDATES"], c["TOTAL_TIMESTEPS"]) == (
        "PBT", "pairs", 3, 0.00025, False, 0.5, 0.05, 0.98, 0.1, 0.1, 6, 50, 450, 10, 2, 90000000)


def test_pick_script_only_picks_the_named_run(tmp_path):
    """--only <run folder>: another run's folder in the same source is left alone; a missing one fails."""
    source, target = tmp_path / "mep_population_paper", tmp_path / "mep_paper_selected" / "seed3"
    roles = {2: ["first"], 6: ["middle"], 8: ["best"], 12: ["final"]}
    for seed in (3, 4):
        folder = source / f"palette_pool_all_rnn_split_2_family_seed{seed}"
        folder.mkdir(parents=True)
        for member in range(2):
            _write_member(folder, member, [2, 6, 8, 12], [0.0, 1.0, 3.0, 2.0], roles=roles, num_updates=12)
    script = str(REPO / "experiment/palette_1103/scripts/fcp_pick_population.py")
    subprocess.run([sys.executable, script, str(source), str(target), "--selection", "mep_official", "--only",
                    "palette_pool_all_rnn_split_2_family_seed3"], check=True, cwd=REPO)
    assert [p.name for p in target.iterdir()] == ["palette_pool_all_rnn_split_2_family_seed3"]
    assert len(list(target.glob("*/*.safetensors"))) == 6  # 2 members x first / middle / best
    missing = subprocess.run([sys.executable, script, str(source), str(target), "--selection", "mep_official", "--only",
                              "palette_pool_all_rnn_split_2_family_seed9"], cwd=REPO)
    assert missing.returncode != 0
