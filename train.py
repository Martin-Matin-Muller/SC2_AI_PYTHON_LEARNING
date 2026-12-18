"""Train a MaskablePPO agent on the Stalker vs Zealot env.

Run from the project root:
  python train.py --timesteps 5000 --eval-freq 2000      # smoke test (~5 min): does it all run?
  python train.py --timesteps 200000 --name first_run    # first real run (~1.5 h at ~47 steps/s)
  tensorboard --logdir runs/tensorboard                  # curves, in another terminal

Each run writes to models/<name>/:
  hyperparams.json      every choice below + git commit, so a run can be reproduced
  checkpoints/          a model every --checkpoint-freq steps (a crash loses little)
  best_model.zip        the best model seen by the periodic evaluation
  final.zip             the model at the end (or interrupted.zip after Ctrl+C)
  evaluations.npz       the periodic evaluation results
Then compare it with the baselines:  python evaluate.py --model models/<name>/best_model.zip
"""

import argparse
import json
import subprocess
from datetime import datetime
from pathlib import Path

from loguru import logger
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback
from sb3_contrib.common.maskable.utils import get_action_masks, is_masking_supported
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from envs.stalker_vs_zealot import make_env
from utils.log_setup import new_log_path, setup_logging

MODELS_DIR = Path(__file__).parent / "models"
TENSORBOARD_DIR = Path(__file__).parent / "runs" / "tensorboard"

# ---- PPO hyperparameters: the RL decisions ---------------------------------------------
# Numbers from the baselines record: a fight is ~30-60 decisions, ~47 steps/s.
PPO_PARAMS = {
    # Rollout: steps collected before each update. 2048 / ~45 steps per fight = ~45 fights,
    # enough variety (wins, losses, corners) in one batch. ~45 s of play per update.
    "n_steps": 2048,
    # Minibatch size inside an update: 2048 / 128 = 16 gradient steps per epoch.
    "batch_size": 128,
    # Passes over each rollout. Data is slow to collect (a real game), so reuse it well;
    # the clipping keeps 10 passes from moving the policy too far.
    "n_epochs": 10,
    "learning_rate": 3e-4,
    # Discount. The win bonus arrives at the end of a ~60-step fight: with 0.99 it's worth
    # 0.99^60 = 0.55 at the first step, with 0.995 it's 0.74. The effective horizon
    # 1/(1-0.995) = 200 steps covers a whole fight, so early decisions "see" the outcome.
    "gamma": 0.995,
    # GAE: how far advantages look ahead before trusting the value network (bias/variance trade-off).
    "gae_lambda": 0.95,
    # PPO's trust region: each update changes action probabilities by at most ~20%.
    "clip_range": 0.2,
    # Entropy bonus. "Always attack" deals damage, so it's a tempting local optimum that a
    # greedy policy locks into early. A small bonus keeps it trying moves long enough to
    # discover that kiting pays more.
    "ent_coef": 0.01,
    "vf_coef": 0.5,
    "max_grad_norm": 0.5,
}
# 12 inputs -> 9 actions: two small separate networks (policy and value) are plenty,
# and the ladder runs inference on CPU.
POLICY_KWARGS = {"net_arch": {"pi": [64, 64], "vf": [64, 64]}}


def make_vec_env(log_path: Path, monitor_path: Path) -> DummyVecEnv:
    """One SC2 game, wrapped for SB3. Monitor records each episode's return, length and
    win flag (for TensorBoard and monitor.csv). DummyVecEnv runs it in this process: the
    game itself already runs in its own process (SubprocVecEnv can't start it)."""
    return DummyVecEnv([lambda: Monitor(make_env(log_path), str(monitor_path), info_keywords=("is_success",))])


def git_commit() -> str:
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True)
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=True)
        return commit.stdout.strip() + ("+dirty" if dirty.stdout.strip() else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--timesteps", type=int, default=200_000)
    parser.add_argument("--name", default=None, help="run name (default: ppo_<date>)")
    parser.add_argument("--eval-freq", type=int, default=10_000, help="steps between evaluations")
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--checkpoint-freq", type=int, default=25_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    name = args.name or f"ppo_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"
    run_dir = MODELS_DIR / name
    run_dir.mkdir(parents=True, exist_ok=False)  # never overwrite a previous run
    log_path = new_log_path(f"train_{name}")
    setup_logging(log_path)

    (run_dir / "hyperparams.json").write_text(
        json.dumps(
            {
                "ppo": PPO_PARAMS,
                "policy_kwargs": POLICY_KWARGS,
                "args": vars(args),
                "git_commit": git_commit(),
                "date": datetime.now().isoformat(timespec="seconds"),
            },
            indent=2,
        )
    )

    # Two SC2 games: one to learn in, one to evaluate in (4 SC2 windows in total).
    train_env = make_vec_env(log_path, run_dir / "train")
    eval_env = make_vec_env(log_path.with_name(f"{log_path.stem}_eval.log"), run_dir / "eval")
    model = None
    try:
        # MaskablePPO reads the masks through the wrappers: check before a long run.
        assert is_masking_supported(train_env), "action_masks() is not reachable through the wrappers"
        train_env.reset()
        logger.info(f"First action mask: {get_action_masks(train_env)}")

        model = MaskablePPO(
            "MlpPolicy",
            train_env,
            **PPO_PARAMS,
            policy_kwargs=POLICY_KWARGS,
            tensorboard_log=str(TENSORBOARD_DIR),
            seed=args.seed,
            device="cpu",  # a 64x64 MLP is faster on CPU than paying GPU transfer costs
            verbose=1,
        )
        callbacks = [
            CheckpointCallback(save_freq=args.checkpoint_freq, save_path=str(run_dir / "checkpoints"), name_prefix="ppo"),
            # Deterministic play (most likely action), like evaluate.py: measures what the policy
            # has learned, without the exploration noise of training.
            MaskableEvalCallback(
                eval_env,
                eval_freq=args.eval_freq,
                n_eval_episodes=args.eval_episodes,
                deterministic=True,
                best_model_save_path=str(run_dir),
                log_path=str(run_dir),
            ),
        ]
        logger.info(f"Training {name} for {args.timesteps} steps. TensorBoard: tensorboard --logdir {TENSORBOARD_DIR}")
        model.learn(total_timesteps=args.timesteps, callback=callbacks, tb_log_name=name)
        model.save(run_dir / "final")
        logger.info(f"Done. Evaluate with: python evaluate.py --model {run_dir / 'best_model.zip'}")
    except KeyboardInterrupt:
        if model is not None:
            model.save(run_dir / "interrupted")
            logger.info(f"Interrupted: model saved to {run_dir / 'interrupted.zip'}")
    finally:
        train_env.close()
        eval_env.close()


if __name__ == "__main__":
    main()
