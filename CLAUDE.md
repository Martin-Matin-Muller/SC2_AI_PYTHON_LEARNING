# SC2 RL Bot: project brief

## Goal
Personal project: learn reinforcement learning by training StarCraft II agents, and measure progress on the AI Arena bot ladder (https://aiarena.net).
Priority: 1) learning RL in depth and having fun, 2) climbing the ladder.

## Strategy (decided)
- Do NOT attempt end-to-end full-game RL (AlphaStar-scale compute). Build a scripted bot and replace one decision at a time with a learned model.
- First RL task: **1 Stalker vs 1 Zealot** micro, trained with **MaskablePPO** (sb3-contrib). The Stalker should learn to kite.
- Build on **python-sc2 (burnysc2)**, not PySC2, so training code and ladder code share the same observation/action logic.
- Later, the ladder bot uses the **ares-sc2 bot template** (https://github.com/AresSC2/ares-sc2-bot-template).

## Tech constraints
- Python 3.12 (the AI Arena bot image uses 3.12; ares-sc2 needs 3.11 or 3.12).
- Ladder inference is **CPU only**, so keep models small (MLP policies).
- No network access on the ladder: no remote models or APIs.
- AI Arena ladder maps must be extracted into the root of the SC2 `Maps` folder.
- The ladder zip must be built on Linux (ares-sc2 uses Cython). The template's GitHub workflow does this on push to `main`.

## Key technical problem
python-sc2 is async and stable-baselines3 is sync. Run the game in a separate process and exchange observations and actions through multiprocessing queues, wrapped in a `gymnasium.Env`.
Reference: https://maxsimgol.github.io/learn-python-sc2/ (Part 5, `SC2GymEnv`). Expect bugs in its excerpts: for example, `burnysc2.bot_ai` should be `sc2.bot_ai`.

## First environment spec (Stalker vs Zealot)
| Element | Version 1 |
|---|---|
| Observation | both units' HP + shields, weapon cooldown, distance + direction to enemy, distance to map edges (normalized) |
| Actions | Discrete(9): attack, or move in 8 directions |
| Action mask | no attack during weapon cooldown; no move into walls / map edge |
| Reward | damage dealt minus damage taken, plus a win/loss bonus |
| Decision rate | every 4–8 game frames |
| Episode reset | do NOT restart the game: kill and respawn units with debug commands |

- Implement `action_masks()` **inside the env**, because `ActionMasker` doesn't work with `SubprocVecEnv`.
- Use `MaskableEvalCallback` and the maskable `evaluate_policy` from sb3-contrib.

## Baselines (write BEFORE training)
1. Attack-move (should lose or barely win)
2. Scripted kite (shoot when the weapon is ready, step back during cooldown)

Done when the PPO agent clearly beats attack-move and comes close to the scripted kite over 100 fights. Next: 2v2, 4v4, mixed units (curriculum).

## Project layout
```
sc2-rl-bot/
├── envs/        # Gym wrapper + fight scenarios
├── shared/      # observation + action encoding, used in training AND on the ladder (single source of truth)
├── baselines/   # attack-move, scripted kite
├── train.py
├── evaluate.py  # win rate over N fights
└── ladder_bot/  # ares-sc2 template (later)
```

## Roadmap
1. Install SC2 + ladder maps, run the python-sc2 worker-rush example. ← START HERE
2. Gym wrapper (process + queues) and the Stalker vs Zealot env.
3. Baselines + evaluate.py.
4. MaskablePPO training with TensorBoard logging.
5. ares-sc2 ladder bot with a simple Stalker build; upload two versions (scripted micro vs RL micro) and compare their Elo.
6. Later: bandit for build-order choice, battle-outcome classifier, hierarchical RL for macro.

## Useful links
- python-sc2: https://github.com/BurnySc2/python-sc2
- ares-sc2 docs: https://aressc2.github.io/ares-sc2
- MaskablePPO: https://sb3-contrib.readthedocs.io/en/master/modules/ppo_mask.html
- awesome-sc2-ai: https://github.com/aiarena/awesome-sc2-ai
- Paper for small budgets: https://arxiv.org/abs/2209.11553
- Community: SC2AI Discord (#ares-sc2 channel)

## Working style
- The developer already knows neural networks and perceptrons, and has done ML projects. Explain RL-specific choices (reward shaping, PPO hyperparameters, masking) rather than ML basics.
- Prefer small, testable steps. The developer runs SC2 locally and reports the results.
