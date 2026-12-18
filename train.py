<<<<<<< Updated upstream
=======
"""Train a MaskablePPO agent on the Stalker vs Zealot env.

Run from the project root:
  python train.py --timesteps 5000 --eval-freq 2000      # smoke test (~5 min): does it all run?
  python train.py --timesteps 200000 --name first_run    # first real run (~1.5 h at ~47 steps/s)
  tensorboard --logdir runs/tensorboard                  # curves, in another terminal

Each run writes to models/<name>/:
  hyperparameters.yml   copy of the --config file used (default: config/hyperparameters.yml)
  hyperparams.json      the same values + CLI args + git commit, so a run can be reproduced
  checkpoints/          a model every --checkpoint-freq steps (a crash loses little)
  best_model.zip        the best model seen by the periodic evaluation
  final.zip             the model at the end (or interrupted.zip after Ctrl+C)
  evaluations.npz       the periodic evaluation results
Then compare it with the baselines:  python evaluate.py --model models/<name>/best_model.zip
"""

import argparse
import json
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import yaml
from loguru import logger
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback
from sb3_contrib.common.maskable.utils import get_action_masks, is_masking_supported
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from envs.stalker_vs_zealot import make_env
from utils.log_setup import new_log_path, setup_logging

ROOT = Path(__file__).parent
MODELS_DIR = ROOT / "models"
TENSORBOARD_DIR = ROOT / "runs" / "tensorboard"
DEFAULT_CONFIG = ROOT / "config" / "hyperparameters.yml"


def load_config(path: Path) -> dict:
    """Read the hyperparameters (see config/hyperparameters.yml for what each one does).
    Returns {"ppo": {...}, "policy_kwargs": {...}}. Fails early on mistakes that would
    otherwise only show up minutes later, once the SC2 games are running."""
    config = yaml.safe_load(Path(path).read_text()) or {}
    unknown = set(config) - {"ppo", "policy_kwargs"}
    if unknown or "ppo" not in config:
        raise ValueError(f"{path}: expected sections 'ppo' and 'policy_kwargs', got {sorted(config)}")
    for key, value in config["ppo"].items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{path}: ppo.{key} = {value!r} is not a number (write 3.0e-4, not 3e-4)")
    config.setdefault("policy_kwargs", {})
    return config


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
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="hyperparameters YAML file")
    parser.add_argument("--timesteps", type=int, default=200_000)
    parser.add_argument("--name", default=None, help="run name (default: ppo_<date>)")
    parser.add_argument("--eval-freq", type=int, default=10_000, help="steps between evaluations")
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--checkpoint-freq", type=int, default=25_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    config = load_config(args.config)  # before creating anything: a typo shouldn't leave an empty run dir

    name = args.name or f"ppo_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"
    run_dir = MODELS_DIR / name
    run_dir.mkdir(parents=True, exist_ok=False)  # never overwrite a previous run
    log_path = new_log_path(f"train_{name}")
    setup_logging(log_path)

    # The YAML as written (with its comments) + the resolved values and run context.
    shutil.copy(args.config, run_dir / "hyperparameters.yml")
    (run_dir / "hyperparams.json").write_text(
        json.dumps(
            {
                **config,
                "args": {**vars(args), "config": str(args.config)},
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
            **config["ppo"],
            policy_kwargs=config["policy_kwargs"],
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
>>>>>>> Stashed changes
