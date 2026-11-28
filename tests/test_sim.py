import numpy as np
import pytest

from src.baselines import controller, evaluate, random_policy
from src.sim import LEFT, ZOOM_IN, ZOOM_OUT, PTZSim


def test_target_stays_in_world():
    sim = PTZSim(seed=0)
    sim.reset(seed=0)
    for _ in range(1000):
        sim.step(0)
        assert np.all((0 <= sim.target) & (sim.target <= 1))


def test_zoom_limits():
    sim = PTZSim()
    sim.reset(seed=0)
    for _ in range(100):
        sim.step(ZOOM_IN)
    assert sim.zoom == pytest.approx(sim.zoom_max)
    for _ in range(100):
        sim.step(ZOOM_OUT)
    assert sim.zoom == pytest.approx(sim.zoom_min)


def test_pan_moves_camera():
    sim = PTZSim()
    sim.reset(seed=0)
    x0 = sim.cam[0]
    sim.step(LEFT)
    assert sim.cam[0] == pytest.approx(max(x0 - sim.pan_step, 0.0))


def test_observation_hides_target_when_lost():
    sim = PTZSim()
    sim.reset(seed=0)
    sim.cam = np.array([0.0, 0.0])
    sim.target = np.array([1.0, 1.0])
    obs = sim.observe()
    assert obs[2] == 0.0 and obs[0] == 0.0 and obs[1] == 0.0


def test_controller_beats_random():
    sim = PTZSim()
    seeds = range(20)
    rnd = evaluate(sim, random_policy(np.random.default_rng(0)), seeds)
    ctl = evaluate(sim, controller(), seeds)
    assert ctl["return"] > rnd["return"]
    assert ctl["visible_%"] > rnd["visible_%"]


def test_env_api():
    pytest.importorskip("gymnasium")
    from src.env import PTZEnv
    env = PTZEnv()
    obs, _ = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    done = False
    while not done:
        obs, r, term, trunc, _ = env.step(env.action_space.sample())
        done = term or trunc
