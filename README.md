# ptz-rl

An RL agent that controls a PTZ camera (pan / tilt / zoom) to keep a moving target centred in the frame and as close-up as possible. DQN and PPO are compared against a random policy and a hand-tuned controller.

## Problem
- The target moves in a square world with varying speed and sharp turns. The camera sees only a window of width `1 / zoom`.
- **Trade-off:** higher zoom gives more reward, but the target is easier to lose.

## MDP
| | |
|---|---|
| **State** | target offset in the frame (dx, dy), visibility flag, zoom, offset change since the previous frame (motion) |
| **Actions** | 7 discrete: stay, left, right, up, down, zoom in, zoom out |
| **Reward** | `centredness × √(zoom / zoom_max)` if visible; −1 if lost |
| **Episode** | 300 steps, time limit (`truncated`) |

When the target is out of frame the agent doesn't know where it is, so the problem is partially observable (POMDP), like a real camera.

## Structure
| | |
|---|---|
| `src/sim.py` | camera and target simulation (NumPy only) |
| `src/env.py` | Gymnasium wrapper |
| `src/baselines.py` | random policy, proportional controller, evaluation |
| `train.py` | DQN / PPO training (Stable-Baselines3) |
| `evaluate.py` | comparison on 100 unseen episodes |
| `tests/` | simulation and API tests |
| `kaggle_train.ipynb` | self-contained Kaggle notebook: tests, 5 seeds × DQN/PPO, evaluation |
| `make_kaggle_nb.py` | regenerates the notebook from the sources |
| `results/` | evaluation results per seed and summary |
| `pyproject.toml`, `uv.lock` | dependencies (uv) |

## Run
Dependencies are managed with [uv](https://docs.astral.sh/uv/) (`pyproject.toml` + `uv.lock`, CPU-only PyTorch).

```bash
uv sync                                                    # create .venv with locked deps
uv run pytest -q
uv run python evaluate.py                                  # baselines
uv run python train.py --algo dqn --steps 200000 --seed 0
uv run python train.py --algo ppo --steps 300000 --seed 0
uv run python evaluate.py --models dqn_ptz_seed0 ppo_ptz_seed0
```

**Kaggle:** import `kaggle_train.ipynb`, set Internet: On (CPU is enough) and run all. It writes the models, logs and `results_*.csv` to the Output tab. After changing the code, regenerate the notebook with `python make_kaggle_nb.py .`

## Results
100 test episodes (seeds 10000–10099, never seen in training).

| Policy | Return | Visible % | Mean zoom |
|---|---|---|---|
| Random | −156.7 | 38.4 | 2.43 |
| Controller | 197.4 | 96.9 | 6.22 |
| DQN (200k steps) | 213.8 ± 3.2 | 98.2 ± 0.3 | 6.89 ± 0.09 |
| PPO (300k steps) | **224.1 ± 2.1** | **99.4 ± 0.4** | 6.52 ± 0.15 |

- DQN and PPO: mean ± std over 5 training seeds (0–4), trained on Kaggle CPU. Per seed: `results/results_seeds.csv`, summary: `results/results_summary.csv`.
- Even the worst DQN seed (209.1) beats the controller, and the worst PPO seed (221.6) beats the best DQN seed (217.6).
- The strategies differ: DQN keeps a higher zoom and loses the target more often, PPO picks a lower zoom and almost never loses it.
- Caveat: PPO got 300k steps and DQN 200k, so the comparison is not at an equal budget.
- The maximum possible return is ≈ 300 (target always centred at max zoom). The controller ignores motion information, so RL has room to improve: anticipating motion and choosing zoom based on target speed.

## What the project shows
- MDP formulation: state, actions, a reward with a trade-off, partial observability.
- DQN vs PPO on discrete actions, a fair comparison with baselines on held-out seeds.
- Correct handling of `truncated` vs `terminated`.
- A link to real CV: the same problem as active tracking with a PTZ camera.

## Next steps
- Learning curves (return vs steps) across seeds and a comparison at an equal step budget.
- Continuous actions (pan / tilt / zoom speed) and SAC.
- Detector noise and camera latency, an LSTM policy for the POMDP.
- Real frames: a detector (YOLO) on video instead of a simulated target.

## License
MIT, see [LICENSE](LICENSE).
