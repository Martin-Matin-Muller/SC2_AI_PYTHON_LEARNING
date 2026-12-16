"""Bridge between a synchronous gymnasium env (what SB3 calls) and an async python-sc2 game.

SB3 calls env.reset() / env.step() and expects an answer. python-sc2 runs its own asyncio
loop and calls bot.on_step() every `game_step` frames. Neither can run inside the other, so
the game runs in its own process and the two sides talk through two queues:

    Env process (SB3)                         Game process (python-sc2 + SC2)
    -----------------                         -------------------------------
    SC2Env.reset()  --("reset", None)----->   GymBot: reset_episode() over several steps
                    <--("obs", ...)--------   ...then sends obs + action mask
    SC2Env.step(a)  --("step", a)--------->   GymBot: apply_action(a); the game runs game_step frames
                    <--("obs", ...)--------   next on_step: sends obs, reward, done flags, mask
    SC2Env.close()  --("close", None)----->   GymBot leaves the game, the process exits

With realtime=False the game waits while on_step waits for a command, so every decision is
applied at a precise frame, however long the policy takes to answer.

Your scenario code subclasses GymBot and implements its 6 scenario methods. This file holds
no RL decision: observation, reward, termination, mask and action meaning
"""

import asyncio
import multiprocessing as mp
import os
import queue
import signal
import time
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from loguru import logger
from sc2 import maps
from sc2.bot_ai import BotAI
from sc2.data import Race, Result
from sc2.ids.unit_typeid import UnitTypeId
from sc2.main import run_game
from sc2.player import Bot

from utils.log_setup import new_log_path, setup_logging

N_FIGHTS = 50
SPAWN_DISTANCE = 8  # distance between the two units at spawn (Stalker range is 6)
FIGHT_TIMEOUT = 22.4 * 60  # game loops (22.4 per game second): 60 s max per fight

class GymBot(BotAI):
    """The agent's bot, running in the game process. Subclass it for each scenario."""

    race = Race.Protoss

    # ---- Scenario methods: implement these in your subclass ----------------------------

    async def reset_episode(self) -> bool:
        """Called on every step while resetting. Kill / spawn units with debug commands
        and return True once the new episode is ready to observe."""
        raise NotImplementedError

    def get_observation(self) -> np.ndarray:
        """The observation of the current state (must match the env's observation_space)."""
        raise NotImplementedError

    def get_reward(self) -> float:
        """Reward earned since the previous decision. Called before get_done()."""
        raise NotImplementedError

    def get_done(self) -> tuple[bool, bool]:
        """(terminated, truncated) for the current state."""
        raise NotImplementedError

    def get_action_mask(self) -> np.ndarray:
        """Boolean array, one entry per action: True = allowed in the current state."""
        raise NotImplementedError

    async def apply_action(self, action: int) -> None:
        """Turn the chosen action into unit commands."""
        raise NotImplementedError

    def get_info(self) -> dict[str, Any]:
        """Optional extra info (diagnostics, never used for learning)."""
        return {}

    # ---- Bridge internals ----------------------------------------------------------------

    def connect(self, to_game: mp.Queue, from_game: mp.Queue, game_step: int) -> None:
        self._to_game = to_game
        self._from_game = from_game
        self._game_step = game_step
        # "wait_command" -> ("resetting" | "acting") -> "wait_command" ... -> "closed"
        self._phase = "wait_command"

    async def on_start(self):
        self.client.game_step = self._game_step

    async def on_step(self, iteration: int):
        if self._phase == "closed":
            return
        if self._phase == "resetting":
            if not await self.reset_episode():
                return  # not ready yet: let the game run until the next step
            self._send_observation(reward=0.0, terminated=False, truncated=False)
        elif self._phase == "acting":
            # The action sent on the previous step has now played for game_step frames.
            reward = self.get_reward()
            terminated, truncated = self.get_done()
            self._send_observation(reward, terminated, truncated)
        await self._handle_next_command()

    async def on_end(self, game_result: Result):
        # Tells a waiting env that the game is over (normally only after "close").
        self._from_game.put(("game_over", str(game_result)))

    def _send_observation(self, reward: float, terminated: bool, truncated: bool) -> None:
        obs = np.asarray(self.get_observation(), dtype=np.float32)
        mask = np.asarray(self.get_action_mask(), dtype=bool)
        info = {"game_loop": self.state.game_loop, **self.get_info()}
        self._from_game.put(("obs", obs, float(reward), bool(terminated), bool(truncated), info, mask))

    async def _handle_next_command(self) -> None:
        command, payload = await self._receive_command()
        if command == "reset":
            self._phase = "resetting"
        elif command == "step":
            await self.apply_action(payload)
            self._phase = "acting"
        elif command == "close":
            self._phase = "closed"
            await self.client.leave()
        else:
            raise ValueError(f"Unknown command from env: {command!r}")

    async def _receive_command(self) -> tuple[str, Any]:
        # queue.get() blocks, so run it in a thread: the asyncio loop (and the opponent bot,
        # which shares it) stays alive while we wait for the policy's answer.
        # Wait as long as needed: the env can legitimately go quiet for minutes (a PPO update,
        # an evaluation in another game, the eval env between two evaluations). The game is
        # paused meanwhile. Only give up if the env process itself is gone.
        loop = asyncio.get_running_loop()
        while True:
            try:
                return await loop.run_in_executor(None, self._to_game.get, True, 1.0)
            except queue.Empty:
                parent = mp.parent_process()
                if parent is not None and not parent.is_alive():
                    logger.error("The env process is gone: leaving the game")
                    return ("close", None)


def _game_process(
    bot_class: type[GymBot],
    opponent_class: type[BotAI],
    map_name: str,
    to_game: mp.Queue,
    from_game: mp.Queue,
    game_step: int,
    log_path: Path | None,
) -> None:
    """Entry point of the game process."""
    if log_path is not None:
        # Own file: two processes appending to one file on /mnt/c (WSL) interleave mid-line.
        setup_logging(log_path.with_name(f"{log_path.stem}_game{log_path.suffix}"))
    bot = bot_class()
    bot.connect(to_game, from_game, game_step)
    opponent = opponent_class()
    try:
        run_game(
            maps.get(map_name),
            [Bot(bot_class.race, bot), Bot(getattr(opponent_class, "race", Race.Protoss), opponent)],
            realtime=False,
        )
    except KeyboardInterrupt:
        # Ctrl+C in the terminal, or SC2Env stopping us: python-sc2 has closed SC2 on the way out.
        logger.info("Game process stopped (Ctrl+C)")
    except Exception as e:
        if bot._phase == "closed":
            # Our bot left on "close": the opponent's connection is cut mid-request and
            # python-sc2 raises. Expected at shutdown, not a crash.
            logger.info(f"Game closed ({e!r})")
            return
        logger.exception("Game process crashed")
        from_game.put(("crash", repr(e)))


MAX_GAME_RESTARTS = 5  # per env: more than that means something is really broken


class GameLost(RuntimeError):
    """The game process died, hung or ended: the env can restart it."""


class SC2Env(gym.Env):
    """gymnasium env whose steps are played in a StarCraft II game in another process.

    The game starts on the first reset() and is reused for every episode afterwards.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        bot_class: type[GymBot],
        opponent_class: type[BotAI],
        map_name: str,
        observation_space: gym.spaces.Space,
        action_space: gym.spaces.Space,
        game_step: int = 8,
        log_path: Path | None = None,
        start_timeout: float = 300.0,
        step_timeout: float = 60.0,
    ):
        super().__init__()
        self.observation_space = observation_space
        self.action_space = action_space
        self._bot_class = bot_class
        self._opponent_class = opponent_class
        self._map_name = map_name
        self._game_step = game_step
        self._log_path = log_path
        self._start_timeout = start_timeout  # launching SC2 takes a while
        self._step_timeout = step_timeout  # one step or one reset, in real seconds
        self._process: mp.Process | None = None
        self._mask: np.ndarray | None = None
        self._last_obs: np.ndarray | None = None
        self._last_info: dict = {}
        self._restarts = 0

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        while True:
            timeout = self._step_timeout
            if self._process is None:
                self._start_game()
                timeout = self._start_timeout
            try:
                self._to_game.put(("reset", None))
                obs, _reward, _terminated, _truncated, info = self._receive_observation(timeout)
                return obs, info
            except GameLost as e:
                self._handle_lost_game(e)  # then retry with a fresh game

    def step(self, action):
        if self._process is None:
            # The game was lost and the caller stepped again instead of calling reset().
            return self._last_obs, 0.0, False, True, {**self._last_info, "is_success": False, "game_restarted": True}
        try:
            self._to_game.put(("step", int(action)))
            return self._receive_observation(self._step_timeout)
        except GameLost as e:
            # A long training run shouldn't die because one SC2 game did. End this episode as
            # truncated (cut short, not a real outcome); the next reset() starts a new game.
            self._handle_lost_game(e)
            self._mask = np.ones_like(self._mask)
            return self._last_obs, 0.0, False, True, {**self._last_info, "is_success": False, "game_restarted": True}

    def action_masks(self) -> np.ndarray:
        """Called by MaskablePPO before each step: the mask of the latest observation."""
        assert self._mask is not None, "action_masks() called before reset()"
        return self._mask

    def close(self):
        if self._process is None:
            return
        if self._process.is_alive():
            self._to_game.put(("close", None))
            self._process.join(timeout=10)
        self._stop_game_process()

    def _handle_lost_game(self, error: Exception) -> None:
        self._restarts += 1
        if self._restarts > MAX_GAME_RESTARTS:
            raise RuntimeError(f"Game lost {self._restarts} times, giving up. Last error: {error}") from error
        logger.error(f"Game lost ({error}): restarting it ({self._restarts}/{MAX_GAME_RESTARTS})")
        self._stop_game_process()

    def _stop_game_process(self) -> None:
        """Stop the game process if it's still running, then release the queues."""
        if self._process.is_alive():
            # Ctrl+C first: python-sc2 then runs its cleanup and closes the SC2 window.
            # terminate() (SIGTERM) skips that cleanup and can leave SC2 open.
            os.kill(self._process.pid, signal.SIGINT)
            self._process.join(timeout=10)
        if self._process.is_alive():
            logger.warning("Game process still running after Ctrl+C: terminating it")
            self._process.terminate()
            self._process.join()
        for q in (self._to_game, self._from_game):
            q.cancel_join_thread()  # don't block our own exit on messages nobody will read
            q.close()
        self._process = None

    def _start_game(self) -> None:
        # "spawn" starts a fresh interpreter: nothing of SB3 / torch state leaks into the game process.
        ctx = mp.get_context("spawn")
        self._to_game = ctx.Queue()
        self._from_game = ctx.Queue()
        self._process = ctx.Process(
            target=_game_process,
            args=(
                self._bot_class,
                self._opponent_class,
                self._map_name,
                self._to_game,
                self._from_game,
                self._game_step,
                self._log_path,
            ),
            name="sc2-game",
        )
        self._process.start()
        logger.info(f"Game process started (pid {self._process.pid}) on {self._map_name}")

    def _receive_observation(self, timeout: float):
        deadline = time.monotonic() + timeout
        while True:
            try:
                message = self._from_game.get(timeout=1.0)
            except queue.Empty:
                # Short waits in a loop so a dead game process is noticed within a second.
                if not self._process.is_alive():
                    raise GameLost(f"game process died (exit code {self._process.exitcode})")
                if time.monotonic() > deadline:
                    raise GameLost(f"no answer from the game after {timeout}s")
                continue
            if message[0] == "obs":
                _, obs, reward, terminated, truncated, info, mask = message
                self._mask = mask
                self._last_obs, self._last_info = obs, info
                return obs, reward, terminated, truncated, info
            raise GameLost(f"game ended unexpectedly: {message}")
