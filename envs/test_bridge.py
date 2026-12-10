"""Step 2.3 check: drive the bridge with a dummy scenario (no units, no RL).

Run from the project root:  python -m envs.test_bridge

Checks: SB3's env checker passes, 1000 random masked steps run, every step advances
exactly game_step frames, and prints the env's speed in steps per second.
"""

import time

import gymnasium as gym
import numpy as np
from loguru import logger
from sc2.bot_ai import BotAI
from stable_baselines3.common.env_checker import check_env

from envs.sc2_env import GymBot, SC2Env
from utils.log_setup import new_log_path, setup_logging

GAME_STEP = 8
EPISODE_LENGTH = 50  # steps
N_STEPS = 1000


class DummyBot(GymBot):
    """Observation = game loop, reward = 0, episode ends after EPISODE_LENGTH steps."""

    async def reset_episode(self) -> bool:
        self.steps = 0
        return True

    def get_observation(self) -> np.ndarray:
        return np.array([self.state.game_loop / 100_000], dtype=np.float32)

    def get_reward(self) -> float:
        return 0.0

    def get_done(self) -> tuple[bool, bool]:
        return False, self.steps >= EPISODE_LENGTH

    def get_action_mask(self) -> np.ndarray:
        mask = np.ones(9, dtype=bool)
        mask[0] = False  # pretend action 0 is never allowed, to test masking
        return mask

    async def apply_action(self, action: int) -> None:
        # check_env samples actions without the mask, so action 0 can show up during the check.
        if action == 0:
            logger.warning("Masked action 0 played")
        self.steps += 1


class IdleBot(BotAI):
    async def on_step(self, iteration: int):
        pass


def main():
    log_path = new_log_path("test_bridge")
    setup_logging(log_path)
    env = SC2Env(
        DummyBot,
        IdleBot,
        "PylonAIE_v4",
        observation_space=gym.spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32),
        action_space=gym.spaces.Discrete(9),
        game_step=GAME_STEP,
        log_path=log_path,
    )
    try:
        check_env(env)
        logger.info("SB3 check_env passed")

        obs, info = env.reset()
        frame_deltas = []
        episodes = 0
        start = time.perf_counter()
        for _ in range(N_STEPS):
            allowed = np.flatnonzero(env.action_masks())
            last_loop = info["game_loop"]
            obs, reward, terminated, truncated, info = env.step(np.random.choice(allowed))
            frame_deltas.append(info["game_loop"] - last_loop)
            if terminated or truncated:
                episodes += 1
                obs, info = env.reset()
        elapsed = time.perf_counter() - start

        deltas, counts = np.unique(frame_deltas, return_counts=True)
        logger.info(f"Frames per step (value: count): {dict(zip(deltas.tolist(), counts.tolist()))}")
        logger.info(f"{N_STEPS} steps, {episodes} episodes in {elapsed:.1f}s: {N_STEPS / elapsed:.0f} steps/s")
    finally:
        env.close()


if __name__ == "__main__":
    main()
