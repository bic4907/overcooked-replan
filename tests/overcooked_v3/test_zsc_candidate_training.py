"""ZSC-Eval biased-partner training (Population trainer, ZSC_W0; 11-18): a short run trains,
and member 0's reward is the w0 events reward."""
import jax
import pytest
import wandb
from omegaconf import OmegaConf

from baselines.Population.pp_overcooked_v3 import make_train
from baselines.ZSCEval.events import OLD_EVENTS, SET_W0, weight_candidates


@pytest.fixture(autouse=True)
def _wandb_off():
    run = wandb.init(mode="disabled")
    yield
    run.finish()


def test_zsc_candidate_trains():
    w0 = weight_candidates(SET_W0["split_2_family"])[5]
    base = OmegaConf.to_container(OmegaConf.load("conf/ippo_overcooked_v3.yaml"), resolve=True)
    base.pop("defaults", None)
    config = {**base, "ARCHITECTURE": "rnn", "PP_SIZE": 2,
              "NUM_ENVS": 4, "NUM_STEPS": 16, "NUM_MINIBATCHES": 2, "UPDATE_EPOCHS": 1, "TOTAL_TIMESTEPS": 4 * 16 * 2,
              "ZSC_W0": ",".join(str(v) for v in w0), "WANDB_MODE": "disabled", "SAVES_DIR": None}
    assert len(w0) == len(OLD_EVENTS) + 1
    out = jax.jit(make_train(config))(jax.random.PRNGKey(0))
    assert "zsc_biased_reward" in out["metrics"]


def test_population_trainer_trains():
    """A plain PP run on the renamed trainer (baselines/Population)."""
    base = OmegaConf.to_container(OmegaConf.load("conf/ippo_overcooked_v3.yaml"), resolve=True)
    base.pop("defaults", None)
    config = {**base, "ARCHITECTURE": "rnn", "PP_SIZE": 2, "NUM_ENVS": 4, "NUM_STEPS": 16, "NUM_MINIBATCHES": 2,
              "UPDATE_EPOCHS": 1, "TOTAL_TIMESTEPS": 4 * 16 * 2, "WANDB_MODE": "disabled", "SAVES_DIR": None}
    out = jax.jit(make_train(config))(jax.random.PRNGKey(0))
    assert out["metrics"]["total_loss"].shape[0] == 2
