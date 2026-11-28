"""Gymnasium wrapper around PTZSim."""
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .sim import N_ACTIONS, PTZSim


class PTZEnv(gym.Env):
    def __init__(self, **sim_kwargs):
        super().__init__()
        self.sim = PTZSim(**sim_kwargs)
        self.action_space = spaces.Discrete(N_ACTIONS)
        # obs: target dx, dy in the frame, visible flag, normalised zoom, motion dx, dy
        self.observation_space = spaces.Box(
            low=np.array([-1, -1, 0, 0, -1, -1], dtype=np.float32),
            high=np.array([1, 1, 1, 1, 1, 1], dtype=np.float32))

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        obs = self.sim.reset(seed=int(self.np_random.integers(2**31)))
        return obs, {}

    def step(self, action):
        obs, reward, done, info = self.sim.step(int(action))
        # episode ends by time limit -> truncated, not terminated (bootstrap from V(s'))
        return obs, reward, False, done, info
