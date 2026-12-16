"""Tests of the Stalker vs Zealot env, in increasing order (stop at the first failure):

1. SB3 check_env: spaces, shapes, dtypes, reset/step API
2. always_attack: must reproduce the arena's attack-move result (Zealot wins ~100%)
3. random_masked: moves work, masks never empty, no freezes
4. kite: baseline #2, must clearly beat always_attack

Run from the project root:
    python -m envs.test_stalker_vs_zealot                      # all of them
    python -m envs.test_stalker_vs_zealot --policy kite --episodes 50 --skip-check
"""

import argparse
import time
from collections import Counter
from collections.abc import Callable

import numpy as np
from loguru import logger
from stable_baselines3.common.env_checker import check_env

from baselines.scripted_kite import kite_policy
from envs.sc2_env import SC2Env
from envs.stalker_vs_zealot import ATTACK, GAME_STEP, make_env
from utils.log_setup import new_log_path, setup_logging

Policy = Callable[[np.ndarray, np.ndarray], int]

OBS_STALKER_HP = 0
OBS_WEAPON_COOLDOWN = 4

_rng = np.random.default_rng()


def always_attack(obs: np.ndarray, mask: np.ndarray) -> int:
    """Attack whenever allowed, otherwise walk toward the Zealot: attack-move through the env."""
    if mask[ATTACK]:
        return ATTACK
    return 1 if mask[1] else int(np.flatnonzero(mask)[0])


def random_masked(obs: np.ndarray, mask: np.ndarray) -> int:
    return int(_rng.choice(np.flatnonzero(mask)))


POLICIES: dict[str, Policy] = {"attack": always_attack, "random": random_masked, "kite": kite_policy}


def run_episodes(env: SC2Env, policy: Policy, n_episodes: int) -> dict:
    outcomes = Counter()
    lengths, returns = [], []
    frame_deltas = Counter()
    masked_played = 0  # policy chose an action the mask forbids: must stay 0
    empty_masks = 0  # must stay 0: MaskablePPO would crash
    attacks, attacks_still_ready = 0, 0  # shot-cancel check: weapon still ready after attacking

    steps = 0
    start = time.perf_counter()
    for episode in range(n_episodes):
        obs, info = env.reset()
        episode_return, episode_length = 0.0, 0
        while True:
            mask = env.action_masks()
            if not mask.any():
                empty_masks += 1
            action = policy(obs, mask)
            if not mask[action]:
                masked_played += 1

            last_loop = info["game_loop"]
            obs, reward, terminated, truncated, info = env.step(action)
            frame_deltas[info["game_loop"] - last_loop] += 1
            if action == ATTACK and not terminated:
                attacks += 1
                attacks_still_ready += obs[OBS_WEAPON_COOLDOWN] == 0

            episode_return += reward
            episode_length += 1
            steps += 1
            if terminated or truncated:
                break

        # At a terminal step, the Stalker's HP feature is 0 if it died.
        if truncated:
            outcome = "timeout"
        elif obs[OBS_STALKER_HP] > 0:
            outcome = "win"
        else:
            outcome = "loss"
        outcomes[outcome] += 1
        lengths.append(episode_length)
        returns.append(episode_return)
        logger.info(f"Episode {episode + 1}/{n_episodes}: {outcome}, {episode_length} steps, return {episode_return:+.2f}")

    elapsed = time.perf_counter() - start
    return {
        "outcomes": dict(outcomes),
        "win_rate": outcomes["win"] / n_episodes,
        "mean_length": float(np.mean(lengths)),
        "mean_return": float(np.mean(returns)),
        "frame_deltas": dict(frame_deltas),
        "masked_played": masked_played,
        "empty_masks": empty_masks,
        "attacks_still_ready": f"{attacks_still_ready}/{attacks}",
        "steps_per_s": steps / elapsed,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", choices=[*POLICIES, "all"], default="all")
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

        names = list(POLICIES) if args.policy == "all" else [args.policy]
        results = {name: run_episodes(env, POLICIES[name], args.episodes) for name in names}

        logger.info(f"===== Results over {args.episodes} episodes =====")
        for name, result in results.items():
            logger.info(f"{name}: {result}")
            if set(result["frame_deltas"]) != {GAME_STEP}:
                logger.warning(f"{name}: some steps did not advance exactly {GAME_STEP} frames")
            if result["masked_played"] or result["empty_masks"]:
                logger.warning(f"{name}: masked actions played or empty masks: check the mask")
    finally:
        env.close()


if __name__ == "__main__":
    main()
