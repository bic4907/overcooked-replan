"""Shared engine of the alert-window probes (evaluation only, no training).

The recurrent IPPO agents of the 10-15 alert-window sweep were trained with
the alert (countdown channel = 1 and the change-mask channel) on from the end
of each still stretch until the kitchen changes. Both probes play a seed with
itself (self-play) and branch at every alert onset:

    A  the alert as trained (transition_observer="both")
    B  the alert masked for both seats from the onset on
       (the same state read through transition_observer="none")

A and B start from the same state and the same recurrent hidden states and
draw their actions with the same keys (the env's own key too), so any
difference is the alert. Along branch A the masked policy is also evaluated on
A's own states, twice: with a shadow hidden state that has seen only masked
observations since the onset (``js_shadow``), and with A's hidden state but
this step's observation masked (``js_instant``).

The environment dynamics do not depend on the observer, so both branches are
stepped with the visible env and B's observation is read through the masked
env. W&B is read only: the checkpoints are downloaded with ``wandb.Api``.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jaxmarl.environments.overcooked_v3.settings import DELIVERY_REWARD  # noqa: E402

#: setting -> (schedule_honeymoon_steps H, schedule_change_prob p)
SETTINGS = {
    "p01": (0, 0.01),
    "p02": (50, 0.02),
    "p04": (75, 0.04),
    "p10": (90, 0.1),
    "p100": (99, 1.0),
}
LAYOUTS = ("split_0", "split_1", "outage_0", "outage_1", "distance_0", "distance_1", "distance_2")
ENTITY = "cilab-overcooked"
NEVER = int(np.iinfo(np.int32).max)


#: arm -> (project infix, campaign date, transition_alert_scope of its runs)
ARMS = {
    "alert_window": ("alert-window", "1015", "window"),
    "time_only": ("time-only", "1020", "time"),
}


def training_project(setting, arm="alert_window"):
    infix, date, _ = ARMS[arm]
    return f"overcooked-v3-bernoulli-hm50each-{setting}-ippo-{infix}-rnn-{date}_train"


# --------------------------------------------------------------------------
# checkpoints (read-only W&B)
# --------------------------------------------------------------------------


def fetch_policies(setting, layout, seeds, entity=ENTITY, artifact_dir="artifacts", arm="alert_window"):
    """``[(seed, run_id, run_config, params)]`` for the requested seeds.

    The newest finished run per seed wins; its run config must carry the
    setting's (H, p) and the arm's alert scope (``window`` for the
    alert-window arm, ``time`` for the time-only arm), or the run is refused.
    """
    import wandb

    from baselines.Planner.v1.eval_planner_partner import _checkpoint_of
    from jaxmarl.wrappers.baselines import load_params

    honeymoon, prob = SETTINGS[setting]
    project = training_project(setting, arm)
    scope = ARMS[arm][2]
    by_seed = {}
    for run in wandb.Api().runs(f"{entity}/{project}", per_page=500):
        kw = run.config.get("ENV_KWARGS") or {}
        if run.state != "finished" or kw.get("layout") != layout:
            continue
        seed = run.config.get("SEED")
        if seed not in seeds:
            continue
        if run.created_at > by_seed.get(seed, (None, ""))[1]:
            by_seed[seed] = (run, run.created_at)
    loaded = []
    for seed in seeds:
        if seed not in by_seed:
            print(f"  {setting} {layout} seed {seed}: no finished run in {project}", flush=True)
            continue
        run = by_seed[seed][0]
        kw = run.config["ENV_KWARGS"]
        problems = [
            name
            for name, ok in (
                ("layout_mode", kw.get("layout_mode") == "bernoulli_schedule"),
                ("alert scope", kw.get("transition_alert_scope") == scope),
                ("still after change", bool(kw.get("schedule_still_after_change"))),
                ("honeymoon", int(kw.get("schedule_honeymoon_steps", -1)) == honeymoon),
                ("change prob", abs(float(kw.get("schedule_change_prob", -1)) - prob) < 1e-9),
                ("observer", kw.get("transition_observer", "both") == "both"),
            )
            if not ok
        ]
        if problems:
            raise SystemExit(f"{project}/{run.id}: config does not match {setting}: {problems}")
        source, checkpoint = _checkpoint_of(run, "final", artifact_dir, entity)
        params = load_params(str(checkpoint))
        print(f"  {setting} {layout} seed {seed}: {project}/{run.id} ({run.created_at[:16]} UTC)", flush=True)
        loaded.append((seed, run.id, dict(source.config), params))
    return loaded


# --------------------------------------------------------------------------
# env and policy
# --------------------------------------------------------------------------


def make_envs(run_config, cancel_layout_changes=False):
    """(visible env, masked env) built from the run's own ENV_KWARGS."""
    import jaxmarl

    kw = dict(run_config["ENV_KWARGS"])
    kw["cancel_layout_changes"] = bool(cancel_layout_changes)
    visible = jaxmarl.make("overcooked_v3", **{**kw, "transition_observer": "both"})
    masked = jaxmarl.make("overcooked_v3", **{**kw, "transition_observer": "none"})
    return visible, masked


def make_network(env, run_config, params):
    from baselines.Eval.eval_wandb_crossplay_overcooked_v3 import (
        _policy_config,
        assert_architecture_matches,
    )
    from baselines.IPPO.ippo_overcooked_v3 import ActorCriticRNN

    config = _policy_config(run_config)
    leaves = params["params"]
    config["ARCHITECTURE"] = "rnn" if "ScannedRNN_0" in leaves else "cnn"
    assert_architecture_matches(config, params)
    if config["ARCHITECTURE"] != "rnn":
        raise SystemExit("these probes need a recurrent (IPPO-RNN) checkpoint")
    config["GRU_HIDDEN_DIM"] = int(leaves["LayerNorm_0"]["scale"].shape[0])
    config["FC_DIM_SIZE"] = int(leaves["Dense_0"]["kernel"].shape[1])
    return ActorCriticRNN(env.action_space(env.agents[0]).n, config=config), config


def js_divergence(logits_p, logits_q):
    """Base-2 Jensen-Shannon divergence between two categorical policies, in [0, 1]."""
    lp = jax.nn.log_softmax(logits_p, -1)
    lq = jax.nn.log_softmax(logits_q, -1)
    p, q = jnp.exp(lp), jnp.exp(lq)
    m = 0.5 * (p + q)
    lm = jnp.log(jnp.maximum(m, 1e-30))
    kl = lambda a, la: jnp.sum(jnp.where(a > 0, a * (la - lm), 0.0), -1)  # noqa: E731
    return jnp.clip(0.5 * (kl(p, lp) + kl(q, lq)) / jnp.log(2.0), 0.0, 1.0)


class Runner:
    """Jitted full episodes and onset branches for one (setting, kitchen)."""

    def __init__(self, env_vis, env_mask, network, hidden_dim, stochastic, horizon):
        self.env_vis, self.env_mask = env_vis, env_mask
        self.agents = env_vis.agents
        self.hidden_dim = hidden_dim
        self.horizon = int(horizon)
        self.max_steps = int(env_vis.max_steps)
        agents = self.agents

        def obs_of(env, state):
            o = env.get_obs(state)
            return jnp.stack([o[a] for a in agents])

        def apply(params, hidden, obs):
            done = jnp.zeros((1, obs.shape[0]), dtype=bool)
            hidden, pi, _ = network.apply(params, hidden, (obs[None], done))
            return hidden, pi.logits[0]

        def choose(logits, keys):
            if stochastic:
                return jax.vmap(lambda k, l: jax.random.categorical(k, l))(keys, logits)
            return jnp.argmax(logits, -1)

        def env_step(state, actions, key):
            _, state, reward, _, _ = env_vis.step_env(
                key, state, {a: actions[i] for i, a in enumerate(agents)}
            )
            return state, reward[agents[0]]

        def alert_on(state):
            return env_vis.get_transition_warning_active(state.step, state.schedule_ends)

        def episode(params, key, masked):
            """A whole episode from reset; ``masked`` hides the alert throughout."""
            reset_key, play_key = jax.random.split(key)
            _, state = env_vis.reset(reset_key)
            hidden = jnp.zeros((2, hidden_dim))
            env_obs = env_mask if masked else env_vis

            def body(carry, _):
                state, hidden, k = carry
                h0 = hidden
                hidden, logits = apply(params, hidden, obs_of(env_obs, state))
                k, sk, a0, a1 = jax.random.split(k, 4)
                act = choose(logits, jnp.stack([a0, a1]))
                nxt, rew = env_step(state, act, sk)
                out = dict(state=state, hidden=h0, act=act, rew=rew, alert=alert_on(state))
                return (nxt, hidden, k), out

            _, out = jax.lax.scan(body, (state, hidden, play_key), None, length=self.max_steps)
            return out

        def branch(params, state0, hidden0, key):
            """Branches A (visible) and B (masked) from one onset state."""

            def body(carry, _):
                sa, ha, sb, hb, hs, k = carry
                ova, oma, omb = obs_of(env_vis, sa), obs_of(env_mask, sa), obs_of(env_mask, sb)
                hidden = jnp.concatenate([ha, hs, ha, hb])
                obs = jnp.concatenate([ova, oma, oma, omb])
                new_hidden, logits = apply(params, hidden, obs)
                ha2, hs2, _, hb2 = jnp.split(new_hidden, 4)
                la, ls, li, lb = jnp.split(logits, 4)
                k, sk, a0, a1 = jax.random.split(k, 4)
                keys = jnp.stack([a0, a1])
                act_a, act_b = choose(la, keys), choose(lb, keys)
                sa2, ra = env_step(sa, act_a, sk)
                sb2, rb = env_step(sb, act_b, sk)
                out = dict(
                    act_a=act_a, act_b=act_b,
                    js_shadow=js_divergence(la, ls), js_instant=js_divergence(la, li),
                    rew_a=ra, rew_b=rb, alert_a=alert_on(sa),
                    changed_a=sa2.layout_index != sa.layout_index,
                    xy_a=jnp.stack([sa.agents.pos.x, sa.agents.pos.y], -1),
                    xy_b=jnp.stack([sb.agents.pos.x, sb.agents.pos.y], -1),
                    dir_a=sa.agents.dir, dir_b=sb.agents.dir,
                    inv_a=sa.agents.inventory, inv_b=sb.agents.inventory,
                )
                return (sa2, ha2, sb2, hb2, hs2, k), out

            carry = (state0, hidden0, state0, hidden0, hidden0, key)
            _, out = jax.lax.scan(body, carry, None, length=self.horizon)
            return out

        self.episodes = jax.jit(
            jax.vmap(episode, in_axes=(None, 0, None)), static_argnums=(2,)
        )
        self.branches = jax.jit(jax.vmap(branch, in_axes=(None, 0, 0, 0)))


# --------------------------------------------------------------------------
# onsets and records
# --------------------------------------------------------------------------


def onsets_of(ends, honeymoon, max_steps):
    """``[(onset, window_len, change_follows)]`` from one episode's drawn ends.

    The window alert switches on ``honeymoon`` steps after the start and
    after every change, and stays on until the next drawn end (the change;
    under cancel_layout_changes the change that does not come). With H = 0
    the alert never goes off, and each "onset" after the first is the start
    of a new window at a change.
    """
    ends = [int(e) for e in np.asarray(ends) if e < max_steps]
    out = []
    for onset in [honeymoon] + [e + honeymoon for e in ends]:
        if onset >= max_steps:
            continue
        nxt = min([e for e in ends if e > onset], default=max_steps)
        out.append((onset, nxt - onset, nxt < max_steps))
    return out


def tree_index(tree, *index):
    return jax.tree_util.tree_map(lambda a: a[index], tree)


def deliveries(rewards):
    return int(round(float(np.sum(np.maximum(rewards, 0))) / DELIVERY_REWARD))


def _r(values, nd=4):
    return np.round(np.asarray(values, dtype=float), nd).tolist()


def onset_record(meta, onset, window_len, change_follows, branch_out, valid_len, cap, post,
                 alert_before, trace, onset_state=None, change_mask=None):
    """One JSON row for one onset branch pair."""
    b = {k: np.asarray(v)[:valid_len] for k, v in branch_out.items()}
    diff = b["act_a"] != b["act_b"]
    win = min(window_len, valid_len, cap)
    post_lo, post_hi = window_len, min(window_len + post, valid_len)
    has_post = window_len < valid_len
    first = np.flatnonzero(diff.any(-1))
    rec = dict(
        **meta,
        onset_step=int(onset),
        window_len=int(window_len),
        change_follows=bool(change_follows),
        alert_was_on_before=bool(alert_before),
        valid_len=int(valid_len),
        window_measured=int(win),
        window_truncated=bool(window_len > win),
        first_diff_step=int(first[0]) if first.size else None,
        act_diff_window=float(diff[:win].any(-1).mean()) if win else None,
        act_diff_window_agent=_r(diff[:win].mean(0)) if win else None,
        js_shadow_window=float(b["js_shadow"][:win].mean()) if win else None,
        js_instant_window=float(b["js_instant"][:win].mean()) if win else None,
        return_window_a=float(b["rew_a"][:win].sum()),
        return_window_b=float(b["rew_b"][:win].sum()),
        deliveries_window_a=deliveries(b["rew_a"][:win]),
        deliveries_window_b=deliveries(b["rew_b"][:win]),
        has_post=bool(has_post),
        return_post_a=float(b["rew_a"][post_lo:post_hi].sum()) if has_post else None,
        return_post_b=float(b["rew_b"][post_lo:post_hi].sum()) if has_post else None,
        deliveries_post_a=deliveries(b["rew_a"][post_lo:post_hi]) if has_post else None,
        deliveries_post_b=deliveries(b["rew_b"][post_lo:post_hi]) if has_post else None,
        return_branch_a=float(b["rew_a"].sum()),
        return_branch_b=float(b["rew_b"].sum()),
        # per step since onset (length valid_len)
        act_a=np.asarray(b["act_a"]).astype(int).tolist(),
        act_b=np.asarray(b["act_b"]).astype(int).tolist(),
        js_shadow=_r(b["js_shadow"]),
        js_instant=_r(b["js_instant"]),
        rew_a=_r(b["rew_a"], 1),
        rew_b=_r(b["rew_b"], 1),
        alert_a=b["alert_a"].astype(int).tolist(),
        changed_a=b["changed_a"].astype(int).tolist(),
    )
    if trace:
        rec["trace"] = dict(
            xy_a=b["xy_a"].astype(int).tolist(), xy_b=b["xy_b"].astype(int).tolist(),
            dir_a=b["dir_a"].astype(int).tolist(), dir_b=b["dir_b"].astype(int).tolist(),
            inv_a=b["inv_a"].astype(int).tolist(), inv_b=b["inv_b"].astype(int).tolist(),
            grid=np.asarray(onset_state.grid).astype(int).tolist(),
            layout_index=int(onset_state.layout_index),
            change_mask=np.asarray(change_mask).astype(int).tolist(),
        )
    return rec


def run_onsets(runner, params, ep, honeymoon, meta_base, episode_ids, max_onsets, cap, post,
               trace_episodes, key_seed):
    """Branch every onset (at most ``max_onsets`` per episode) of the visible
    episodes ``ep`` (output of ``runner.episodes(..., False)``)."""
    env = runner.env_vis
    n_ep = len(episode_ids)
    slots = []  # (episode index, onset, window_len, change_follows)
    for e in range(n_ep):
        ends = np.asarray(ep["state"].schedule_ends[e, 0])
        for onset, wl, follows in onsets_of(ends, honeymoon, runner.max_steps)[:max_onsets]:
            slots.append((e, onset, wl, follows))
    if not slots:
        return []
    batch = n_ep * max_onsets  # fixed batch: one compile for every seed
    padded = slots + [slots[0]] * (batch - len(slots))
    ei = np.array([s[0] for s in padded])
    oi = np.array([s[1] for s in padded])
    states = jax.tree_util.tree_map(lambda a: a[ei, oi], ep["state"])
    hidden = ep["hidden"][ei, oi]
    base = jax.random.PRNGKey(key_seed + 7919)
    keys = jnp.stack([
        jax.random.fold_in(jax.random.fold_in(base, int(episode_ids[e])), int(o)) for e, o in zip(ei, oi)
    ])
    out = runner.branches(params, states, hidden, keys)
    out = jax.tree_util.tree_map(np.asarray, out)
    alerts = np.asarray(ep["alert"])
    records = []
    per_episode = {}
    for i, (e, onset, wl, follows) in enumerate(slots):
        k = per_episode.get(e, 0)
        per_episode[e] = k + 1
        valid = min(runner.horizon, runner.max_steps - onset)
        if not alerts[e, onset]:
            raise RuntimeError(f"episode {episode_ids[e]}: alert is off at onset {onset}")
        trace = int(episode_ids[e]) < trace_episodes
        state = tree_index(states, i)
        mask = env.get_layout_change_mask(state.step, state.schedule_ends) if trace else None
        meta = dict(meta_base, episode=int(episode_ids[e]), onset_index=k)
        records.append(onset_record(
            meta, onset, wl, follows, tree_index(out, i), valid, cap, post,
            alert_before=bool(onset > 0 and alerts[e, onset - 1]), trace=trace,
            onset_state=state, change_mask=mask,
        ))
    return records


def episode_keys(key_seed, episode_ids):
    base = jax.random.PRNGKey(key_seed)
    return jnp.stack([jax.random.fold_in(base, int(e)) for e in episode_ids])


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    tmp.replace(path)


def add_common_args(parser, default_out):
    parser.add_argument("--setting", nargs="+", default=list(SETTINGS), choices=list(SETTINGS))
    parser.add_argument("--layout", nargs="+", default=list(LAYOUTS), choices=list(LAYOUTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(6)))
    parser.add_argument("--episodes", type=int, default=8, help="Reset keys per seed.")
    parser.add_argument("--max-onsets", type=int, default=4, help="Onsets branched per episode.")
    parser.add_argument("--cap", type=int, default=100, help="Window steps measured after an onset.")
    parser.add_argument("--post", type=int, default=50, help="Steps kept after the change.")
    parser.add_argument("--greedy", action="store_true", help="Take the policy mode instead of sampling.")
    parser.add_argument("--key-seed", type=int, default=0)
    parser.add_argument("--trace-episodes", type=int, default=1,
                        help="Episodes per seed whose routes and onset kitchens are stored.")
    parser.add_argument("--entity", default=ENTITY)
    parser.add_argument("--artifact-dir", default=str(ROOT / "artifacts"))
    parser.add_argument("--out", default=str(default_out), help="Output directory (one JSONL per setting x kitchen).")
    parser.add_argument("--skip-existing", action="store_true")
    return parser


def timer():
    start = time.time()
    return lambda: f"{time.time() - start:6.1f}s"
