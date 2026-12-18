# SC2_AI_PYTHON_LEARNING

Learning reinforcement learning by training StarCraft II agents with [python-sc2](https://github.com/BurnySc2/python-sc2) and [MaskablePPO](https://sb3-contrib.readthedocs.io/en/master/modules/ppo_mask.html), measured on the [AI Arena](https://aiarena.net) ladder.

## Setup (WSL2 + StarCraft II on Windows)

The Python code runs in WSL2 (Linux) and drives the Windows StarCraft II install.

### 1. StarCraft II and maps

- Install StarCraft II on Windows (default path: `C:\Program Files (x86)\StarCraft II`).
- Extract the [AI Arena ladder maps](https://aiarena.net/wiki/maps/) into the **root** of `StarCraft II\Maps` (not a subfolder).

### 2. Python environment (in WSL)

The project needs **Python 3.12** (the AI Arena ladder runs 3.12). Ubuntu ships a different version, so use [uv](https://docs.astral.sh/uv/), which downloads and manages Python versions:

```bash
# once: install uv, then open a new terminal
curl -LsSf https://astral.sh/uv/install.sh | sh

# in the project folder
uv venv --python 3.12          # creates .venv with Python 3.12
source .venv/bin/activate
uv pip install -r requirement.txt
python --version               # should print 3.12.x
```

To rebuild the venv from scratch, delete `.venv` (`rm -rf .venv`) and run the same commands again.

### 3. Environment variables (WSL2)

python-sc2 detects WSL on its own, but under WSL2 the bot (in Linux) and SC2 (in Windows) are on different network interfaces. Without these variables, SC2 stays on a black screen and never connects to the bot.

```bash
# IP of the Windows host, as seen from WSL2: SC2 listens there
export SC2CLIENTHOST=$(ip route show | grep -i default | awk '{ print $3 }')
# Let the game server accept connections from any interface
export SC2SERVERHOST=0.0.0.0
```

To set them in every new terminal, add both lines to `~/.bashrc`.

Other optional variables:

| Variable | Use |
|---|---|
| `SC2PATH` | SC2 install folder, if it isn't found automatically |
| `SC2_WSL_DETECT=0` | Turn off WSL detection (e.g. when running Linux SC2 inside WSL) |

If SC2 still can't connect, allow `SC2_x64.exe` through the Windows firewall.

### 4. Run

```bash
python zealot_vs_stalker.py   # 1 Stalker vs 1 Zealot arena, 50 fights with attack-move
python -m envs.test_bridge     # checks the gym <-> game bridge with a dummy scenario
python -m envs.test_stalker_vs_zealot          # sanity tests of the Stalker vs Zealot env
python evaluate.py --policy attack random kite # win rate over 100 fights, recorded
python evaluate.py --model models/<name>.zip   # same, for a trained MaskablePPO model
python evaluate.py --plot-only                 # redraw results/comparison.png
```

Evaluation results go to `results/`: `evaluations.csv` is the permanent record of every evaluation (with the git commit that produced it), `comparison.png` compares the latest result of each policy, and `runs/` holds the per-fight data and charts of each run.

Each run also writes its full log to `logs/<script>_<date>_<time>.log`.

If a run crashes, close any SC2 windows left open (Task Manager → `SC2_x64.exe`) before starting again.
