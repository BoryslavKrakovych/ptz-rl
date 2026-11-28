"""Compare policies on 100 unseen episodes.

    python evaluate.py
    python evaluate.py --models dqn_ptz_seed0 ppo_ptz_seed0
"""
import argparse

import numpy as np

from src.baselines import controller, evaluate, random_policy
from src.sim import PTZSim

TEST_SEEDS = range(10_000, 10_100)   # never used in training

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=[])
    args = ap.parse_args()

    sim = PTZSim()
    policies = {
        "random": random_policy(np.random.default_rng(0)),
        "controller": controller(),
    }
    for path in args.models:
        from stable_baselines3 import DQN, PPO
        model = (DQN if path.startswith("dqn") else PPO).load(path)
        policies[path] = lambda obs, m=model: int(m.predict(obs, deterministic=True)[0])

    print(f"{'policy':24s} {'return':>8s} {'visible %':>10s} {'mean zoom':>10s}")
    for name, pol in policies.items():
        r = evaluate(sim, pol, TEST_SEEDS)
        print(f"{name:24s} {r['return']:8.1f} {r['visible_%']:10.1f} {r['mean_zoom']:10.2f}")
