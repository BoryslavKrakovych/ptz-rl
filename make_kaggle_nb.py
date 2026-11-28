"""Build kaggle_train.ipynb: a self-contained notebook embedding the project sources."""
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
files = ["src/__init__.py", "src/sim.py", "src/env.py", "src/baselines.py",
         "train.py", "evaluate.py", "tests/test_sim.py"]

def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text}

def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": text}

cells = [
    md("# PTZ-RL: training DQN and PPO on Kaggle\n\n"
       "Self-contained: the cells below write the project sources into `/kaggle/working/ptz-rl`.\n"
       "Settings → **Internet: On** (needed for `pip install`). CPU is enough; GPU is not needed for MLP policies.\n\n"
       "Regenerate this notebook from the repo with `make_kaggle_nb.py` after changing the sources."),
    code("!pip install -q \"gymnasium>=1.0\" \"stable-baselines3>=2.3\" pytest\n"
         "import os\n"
         "os.makedirs('/kaggle/working/ptz-rl/src', exist_ok=True)\n"
         "os.makedirs('/kaggle/working/ptz-rl/tests', exist_ok=True)\n"
         "%cd /kaggle/working/ptz-rl"),
]
for f in files:
    src = (root / f).read_text()
    if src.strip():
        cells.append(code(f"%%writefile {f}\n{src}"))
    else:  # %%writefile refuses an empty body
        cells.append(code(f"!touch {f}"))

cells += [
    md("## Tests and env check"),
    code("!python -m pytest -q\n"
         "from gymnasium.utils.env_checker import check_env\n"
         "from src.env import PTZEnv\n"
         "check_env(PTZEnv()); print('check_env OK')"),
    md("## Training: 5 seeds x {DQN 200k, PPO 300k}, one process per CPU core"),
    code("import os, subprocess, time\n"
         "SEEDS = range(5)\n"
         "STEPS = {'dqn': 200_000, 'ppo': 300_000}\n"
         "jobs = [(a, s) for s in SEEDS for a in STEPS]\n"
         "env = {**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}\n"
         "running, codes, t0 = {}, {}, time.time()\n"
         "while jobs or running:\n"
         "    while jobs and len(running) < os.cpu_count():\n"
         "        a, s = jobs.pop(0)\n"
         "        running[(a, s)] = subprocess.Popen(\n"
         "            ['python', 'train.py', '--algo', a, '--steps', str(STEPS[a]), '--seed', str(s)],\n"
         "            stdout=open(f'{a}_seed{s}.log', 'w'), stderr=subprocess.STDOUT, env=env)\n"
         "    for k, p in list(running.items()):\n"
         "        if p.poll() is not None:\n"
         "            codes[k] = p.returncode; del running[k]\n"
         "            print(f'{k} exit={p.returncode} at {time.time() - t0:.0f}s', flush=True)\n"
         "    time.sleep(5)\n"
         "!ls -la *.zip\n"
         "assert all(c == 0 for c in codes.values()), codes"),
    md("## Evaluation on 100 unseen episodes, mean ± std over seeds"),
    code("import numpy as np, pandas as pd\n"
         "from stable_baselines3 import DQN, PPO\n"
         "from src.baselines import controller, evaluate, random_policy\n"
         "from src.sim import PTZSim\n"
         "TEST_SEEDS = range(10_000, 10_100)\n"
         "sim, rows = PTZSim(), []\n"
         "for name, pol in [('random', random_policy(np.random.default_rng(0))), ('controller', controller())]:\n"
         "    rows.append({'policy': name, 'seed': None, **evaluate(sim, pol, TEST_SEEDS)})\n"
         "for a, cls in [('dqn', DQN), ('ppo', PPO)]:\n"
         "    for s in SEEDS:\n"
         "        m = cls.load(f'{a}_ptz_seed{s}')\n"
         "        pol = lambda obs, m=m: int(m.predict(obs, deterministic=True)[0])\n"
         "        rows.append({'policy': a, 'seed': s, **evaluate(sim, pol, TEST_SEEDS)})\n"
         "df = pd.DataFrame(rows)\n"
         "df.to_csv('results_seeds.csv', index=False)\n"
         "print(df.to_string(index=False))\n"
         "summary = df.groupby('policy', sort=False)[['return', 'visible_%', 'mean_zoom']].agg(['mean', 'std'])\n"
         "summary.to_csv('results_summary.csv')\n"
         "print(summary.round(2).to_string())"),
    md("Models (`*_ptz_seed*.zip`), logs and `results_*.csv` are in the **Output** tab."),
]

for i, c in enumerate(cells):
    c["id"] = f"cell-{i}"

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                    "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
out = root / "kaggle_train.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
print("wrote", out)
