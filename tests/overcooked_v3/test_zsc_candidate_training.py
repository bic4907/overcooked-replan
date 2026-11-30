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


def test_prep_candidate_trains():
    """11-20: a preparation-extension w0 (PREP_EVENTS) trains on a palette pool."""
    from baselines.ZSCEval.events import PREP_EVENTS, prep_candidates

    w0 = prep_candidates("split_2_family")[0]
    base = OmegaConf.to_container(OmegaConf.load("conf/ippo_overcooked_v3.yaml"), resolve=True)
    base.pop("defaults", None)
    env_kwargs = {**base["ENV_KWARGS"], "layout": "palette_pool_all", "pool_maps": "split_2_family",
                  "layout_mode": "periodic_schedule", "schedule_period": 75, "max_steps": 450}
    config = {**base, "ARCHITECTURE": "rnn", "PP_SIZE": 2, "ENV_KWARGS": env_kwargs,
              "NUM_ENVS": 4, "NUM_STEPS": 16, "NUM_MINIBATCHES": 2, "UPDATE_EPOCHS": 1, "TOTAL_TIMESTEPS": 4 * 16 * 2,
              "ZSC_W0": ",".join(str(v) for v in w0), "WANDB_MODE": "disabled", "SAVES_DIR": None}
    assert len(w0) == len(PREP_EVENTS) + 1
    out = jax.jit(make_train(config))(jax.random.PRNGKey(0))
    assert "zsc_biased_reward" in out["metrics"]


def test_prep_events_fire_at_changes_only():
    """11-20: PREP_ZONE / PREP_STOCK count only on the step the kitchen changes, and do fire there."""
    import jax.numpy as jnp
    import jaxmarl

    from baselines.ZSCEval.events import base_state, prep_events, prep_tables

    env = jaxmarl.make("overcooked_v3", layout="palette_pool_all", pool_maps="split_2_family", max_steps=450,
                       layout_mode="periodic_schedule", schedule_period=75, random_agent_positions=True)
    tables = prep_tables(env.phase_static_objects)
    n = 64
    _, state = jax.vmap(env.reset)(jax.random.split(jax.random.PRNGKey(1), n))

    def step(state, key):
        ka, ks = jax.random.split(key)
        acts = jax.random.randint(ka, (n, 2), 0, 6)
        _, nstate, _, _, _ = jax.vmap(env.step_env)(jax.random.split(ks, n), state, {"agent_0": acts[:, 0], "agent_1": acts[:, 1]})
        ev = jax.vmap(lambda a, b: prep_events(a, b, tables))(base_state(state), base_state(nstate))
        changed = base_state(state).layout_index != base_state(nstate).layout_index
        return nstate, (ev, changed)

    _, (ev, changed) = jax.lax.scan(step, state, jax.random.split(jax.random.PRNGKey(2), 449))
    assert float(ev[~changed].sum()) == 0
    assert int(changed.sum()) > 0 and float(ev[:, :, :, 0].sum()) > 0
