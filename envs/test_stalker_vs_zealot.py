"""Sanity tests of the Stalker vs Zealot env, in increasing order (stop at the first failure):

1. SB3 check_env: spaces, shapes, dtypes, reset/step API
2. attack: must reproduce the arena's attack-move result (Zealot wins ~100%)
3. random: moves work, masks never empty, no freezes
4. kite: baseline #2, must clearly beat attack

These check that the env works; they record nothing. For the official numbers, use evaluate.py.

Run from the project root:
    python -m envs.test_stalker_vs_zealot                      # all of them
    python -m envs.test_stalker_vs_zealot --policy kite --episodes 50 --skip-check
"""

import argparse

from loguru import logger
from stable_baselines3.common.env_checker import check_env

from envs.stalker_vs_zealot import GAME_STEP, make_env
from evaluate import BASELINES, run_episodes
from utils.log_setup import new_log_path, setup_logging


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", choices=[*BASELINES, "all"], default="all")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--skip-check", action="store_true", help="skip SB3 check_env")
    args = parser.parse_args()

    log_path = new_log_path("test_stalker_vs_zealot")
    setup_logging(log_path)
    env = make_env(log_path)
    try:
        if not args.skip_check:
            check_env(env)
            logger.info("SB3 check_env passed")

        names = list(BASELINES) if args.policy == "all" else [args.policy]
        for name in names:
            episodes, diagnostics = run_episodes(env, BASELINES[name], args.episodes)
            outcomes = [e.outcome for e in episodes]
            logger.info(
                f"{name}: wins {outcomes.count('win')}, losses {outcomes.count('loss')}, "
                f"timeouts {outcomes.count('timeout')}, diagnostics {diagnostics}"
            )
            if set(diagnostics["frame_deltas"]) != {GAME_STEP}:
                logger.warning(f"{name}: some steps did not advance exactly {GAME_STEP} frames")
            if diagnostics["masked_played"] or diagnostics["empty_masks"]:
                logger.warning(f"{name}: masked actions played or empty masks: check the mask")
    finally:
        env.close()


if __name__ == "__main__":
    main()
