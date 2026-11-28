"""Baselines: random and a hand-tuned proportional controller."""
import numpy as np

from .sim import DOWN, LEFT, N_ACTIONS, RIGHT, STAY, UP, ZOOM_IN, ZOOM_OUT


def random_policy(rng):
    return lambda obs: int(rng.integers(N_ACTIONS))


def controller(dead_zone=0.15, zoom_in_below=0.3, zoom_out_above=0.6):
    """Classic rule: zoom out if lost or near the edge, pan towards the target, zoom in when centred."""
    def policy(obs):
        dx, dy, visible = obs[0], obs[1], obs[2]
        if not visible:
            return ZOOM_OUT
        r = max(abs(dx), abs(dy))
        if r > zoom_out_above:
            return ZOOM_OUT
        if abs(dx) > dead_zone and abs(dx) >= abs(dy):
            return RIGHT if dx > 0 else LEFT
        if abs(dy) > dead_zone:
            return UP if dy > 0 else DOWN
        if r < zoom_in_below:
            return ZOOM_IN
        return STAY
    return policy


def run_episode(sim, policy, seed):
    obs = sim.reset(seed=seed)
    total, vis, zoom, done = 0.0, 0, 0.0, False
    while not done:
        obs, r, done, info = sim.step(policy(obs))
        total += r
        vis += info["visible"]
        zoom += info["zoom"]
    return {"return": total, "visible_%": 100 * vis / sim.t, "mean_zoom": zoom / sim.t}


def evaluate(sim, policy, seeds):
    rows = [run_episode(sim, policy, s) for s in seeds]
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
