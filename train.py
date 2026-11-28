"""Train DQN or PPO.

    python train.py --algo dqn --steps 200000
    python train.py --algo ppo --steps 300000
"""
import argparse

from stable_baselines3 import DQN, PPO
from stable_baselines3.common.env_util import make_vec_env

from src.env import PTZEnv

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["dqn", "ppo"], default="dqn")
    ap.add_argument("--steps", type=int, default=200_000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.algo == "dqn":
        env = PTZEnv()
        model = DQN("MlpPolicy", env, learning_rate=1e-4, buffer_size=100_000,
                    learning_starts=5_000, batch_size=128, gamma=0.98,
                    target_update_interval=1_000, exploration_fraction=0.3,
                    exploration_final_eps=0.02, verbose=1, seed=args.seed)
    else:
        env = make_vec_env(PTZEnv, n_envs=8, seed=args.seed)
        model = PPO("MlpPolicy", env, n_steps=512, batch_size=256, gamma=0.98,
                    learning_rate=3e-4, ent_coef=0.01, verbose=1, seed=args.seed)

    model.learn(total_timesteps=args.steps)
    model.save(f"{args.algo}_ptz_seed{args.seed}")
