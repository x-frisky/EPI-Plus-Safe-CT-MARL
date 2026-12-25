"""Rollouts and evaluation metrics (paper App. C, "Metrics").

* Cumulative reward S(tau) = -sum_t sum_i (l_i + kappa_i): goal distance plus collision
  penalty, summed per step like the official training log.
* Violation rate: fraction of evaluation episodes with any collision (kappa > 0).
* Also: mean distance to target over the episode, final distance, collisions per episode.
"""

from __future__ import annotations

import numpy as np

from ..envs.ct_mpe import CTMPE, sample_dts


def rollout(env: CTMPE, policy, n_steps: int = 50, dt_mode: str = "dirichlet",
            rng: np.random.Generator | None = None, explore: bool = True,
            dts: np.ndarray | None = None, on_step=None, action_filter=None) -> dict:
    """Run one episode. `policy(obs, dt, explore) -> (N, 2) actions`.
    `on_step(t, env)` can modify the env mid-episode (e.g. spawn an obstacle).
    `action_filter(env, actions) -> actions` runs after the policy (e.g. the U3 CBF shield)."""
    rng = rng or np.random.default_rng()
    if dts is None:
        dts = sample_dts(rng, n_steps, dt_mode)
    obs = env.observations()
    keys = ("obs", "act", "next_obs", "state", "next_state", "l", "kappa", "c", "dt", "collided", "c_value")
    traj = {k: [] for k in keys}
    for t, dt in enumerate(dts):
        if on_step is not None:
            on_step(t, env)
            obs = env.observations()
        s = env.state()
        a = policy(obs, dt, explore)
        if action_filter is not None:
            a = action_filter(env, a)
        nobs, info = env.step(a, dt)
        if on_step is None or env.state_slots is not None:   # spawns change the state size unless slotted
            traj["state"].append(s)
            traj["next_state"].append(env.state())
        for k, v in (("obs", obs), ("act", a), ("next_obs", nobs), ("l", info.task_cost),
                     ("kappa", info.penalty), ("c", info.c_agent), ("dt", dt),
                     ("collided", info.collided), ("c_value", info.c_value)):
            traj[k].append(v)
        obs = nobs
    out = {k: np.asarray(v, dtype=np.float32) for k, v in traj.items() if len(v)}
    out["reward"] = float(-(out["l"] + out["kappa"]).sum())
    out["violated"] = bool(out["collided"].any())
    out["collisions"] = int(out["collided"].sum())
    out["mean_dist"] = float(out["l"].mean())
    out["final_dist"] = float(out["l"][-1].mean())
    return out


def evaluate(make_env, policy, n_episodes: int = 100, n_steps: int = 50,
             dt_mode: str = "dirichlet", seed: int = 12345, on_step=None,
             action_filter=None, dts: np.ndarray | None = None) -> dict:
    """Deterministic evaluation over held-out episodes (paper: N_eval = 100)."""
    rng = np.random.default_rng(seed)
    res = []
    for e in range(n_episodes):
        env = make_env(seed + e)
        res.append(rollout(env, policy, n_steps, dt_mode, rng, explore=False, on_step=on_step,
                           action_filter=action_filter, dts=dts))
    agg = lambda k: float(np.mean([r[k] for r in res]))
    return {"reward": agg("reward"), "reward_std": float(np.std([r["reward"] for r in res])),
            "violation_rate": agg("violated"), "collisions": agg("collisions"),
            "mean_dist": agg("mean_dist"), "final_dist": agg("final_dist"), "episodes": n_episodes}
