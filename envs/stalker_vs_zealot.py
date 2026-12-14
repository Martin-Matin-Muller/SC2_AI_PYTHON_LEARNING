"""Stalker vs Zealot scenario: the agent controls 1 Stalker against 1 attack-moving Zealot.

This is a GymBot subclass: the bridge (envs/sc2_env.py) stays generic, and everything
specific to this fight lives here. Done: reset, observation, reward, done.
To do: get_action_mask() and apply_action().
"""

import math

import gymnasium as gym
import numpy as np
from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2
from sc2.unit import Unit

from envs.sc2_env import GymBot, SC2Env
from zealot_vs_stalker import ZealotBot

MAP_NAME = "PylonAIE_v4"
GAME_STEP = 8  # frames between two decisions

# ---- Reset ----
SPAWN_DISTANCE_RANGE = (6.0, 9.0)  # random distance between the units at spawn
FIGHT_TIMEOUT = 22.4 * 60  # game loops: 60 game seconds, then the episode is truncated

# ---- Observation normalization ----
# Replace with your step 2.2 measurements.
STALKER_MAX_COOLDOWN = 30.0  # frames between two Stalker shots (~1.34 s * 22.4)
DISTANCE_SCALE = 12.0  # 2x Stalker range: "far" saturates at 1
EDGE_SCALE = 10.0  # only nearby map edges matter for kiting: further away saturates at 1

# ---- Reward ----
WIN_BONUS = 1.0  # +1 for killing the Zealot, -1 for losing the Stalker
TIME_PENALTY = 0.001  # per decision: ~0.17 over a full 60 s fight at GAME_STEP = 8

OBS_SIZE = 12


class StalkerVsZealotBot(GymBot):
    # Class attributes: their values before the first episode.
    _reset_phase = "start"
    _stalker_tag: int | None = None
    _zealot_tag: int | None = None

    async def on_start(self):
        await super().on_start()  # sets game_step: keep it
        # Reveal the whole map: the Zealot must stay visible even if the Stalker runs far away,
        # otherwise it vanishes from self.enemy_units and looks dead.
        await self.client.debug_show_map()
        self._rng = np.random.default_rng()

    # ---- Helpers ----

    def _stalker(self) -> Unit | None:
        """The agent's Stalker, or None if it's dead."""
        if self._stalker_tag is None:
            return None
        return self.units.find_by_tag(self._stalker_tag)

    def _zealot(self) -> Unit | None:
        """The enemy Zealot, or None if it's dead."""
        if self._zealot_tag is None:
            return None
        return self.enemy_units.find_by_tag(self._zealot_tag)

    @staticmethod
    def _hp(unit: Unit | None) -> float:
        """Health + shields, 0 for a dead unit."""
        return 0.0 if unit is None else unit.health + unit.shield

    # ---- Scenario methods ----

    async def reset_episode(self) -> bool:
        """Kill everything left from the last fight, spawn a fresh pair, wait until both exist.

        Called once per step until it returns True. Same phases as the arena in
        zealot_vs_stalker.py: start -> clearing -> spawning -> start.
        """
        leftovers = self.units(UnitTypeId.STALKER) | self.enemy_units(UnitTypeId.ZEALOT)

        if self._reset_phase == "start":
            if leftovers:
                await self.client.debug_kill_unit(leftovers)
            self._reset_phase = "clearing"
            return False

        if self._reset_phase == "clearing":
            if leftovers:
                return False  # kills take effect on a later step
            # Random position and orientation, so the agent can't learn one fixed layout.
            stalker_pos = self.game_info.map_center.offset(Point2(self._rng.uniform(-5, 5, size=2)))
            angle = self._rng.uniform(0, 2 * math.pi)
            distance = self._rng.uniform(*SPAWN_DISTANCE_RANGE)
            zealot_pos = stalker_pos.offset(Point2((math.cos(angle), math.sin(angle))) * distance)
            await self.client.debug_create_unit(
                [
                    [UnitTypeId.STALKER, 1, stalker_pos, 1],
                    [UnitTypeId.ZEALOT, 1, zealot_pos, 2],
                ]
            )
            self._reset_phase = "spawning"
            return False

        # "spawning": wait until both units exist
        stalkers = self.units(UnitTypeId.STALKER)
        zealots = self.enemy_units(UnitTypeId.ZEALOT)
        if not stalkers or not zealots:
            return False
        self._stalker_tag = stalkers.first.tag
        self._zealot_tag = zealots.first.tag
        # Starting point for the reward and the timeout.
        self._prev_stalker_hp = self._hp(stalkers.first)
        self._prev_zealot_hp = self._hp(zealots.first)
        self._episode_start_loop = self.state.game_loop
        self._reset_phase = "start"  # ready for the next reset
        return True

    def get_observation(self) -> np.ndarray:
        """12 features, all in [-1, 1]. A dead unit's features are 0."""
        obs = np.zeros(OBS_SIZE, dtype=np.float32)
        stalker, zealot = self._stalker(), self._zealot()

        if stalker is not None:
            obs[0] = stalker.health / stalker.health_max
            obs[1] = stalker.shield / stalker.shield_max
            # 0 = ready to shoot, 1 = just shot
            obs[4] = min(stalker.weapon_cooldown / STALKER_MAX_COOLDOWN, 1.0)

            # Distance to the 4 playable map edges: left, right, bottom, top
            area = self.game_info.playable_area
            pos = stalker.position
            edges = [pos.x - area.x, area.x + area.width - pos.x, pos.y - area.y, area.y + area.height - pos.y]
            obs[8:12] = np.clip(np.array(edges) / EDGE_SCALE, 0.0, 1.0)

        if zealot is not None:
            obs[2] = zealot.health / zealot.health_max
            obs[3] = zealot.shield / zealot.shield_max

        if stalker is not None and zealot is not None:
            distance = stalker.distance_to(zealot)
            obs[5] = min(distance / DISTANCE_SCALE, 1.0)
            # Direction as a unit vector (dx, dy) rather than an angle: no jump at +-pi.
            if distance > 0:
                direction = (zealot.position - stalker.position) / distance
                obs[6], obs[7] = direction.x, direction.y

        return obs

    def get_reward(self) -> float:
        """Damage dealt - damage taken (each scaled to [0, 1] of the unit's total HP+shields),
        minus a small time penalty, plus +-WIN_BONUS when the fight ends."""
        stalker, zealot = self._stalker(), self._zealot()
        stalker_hp, zealot_hp = self._hp(stalker), self._hp(zealot)

        # Shield regeneration shows up as negative damage. That's on purpose: it's a real
        # change of state, and it rewards giving the shields time to come back.
        damage_dealt = (self._prev_zealot_hp - zealot_hp) / (150.0)  # Zealot: 100 HP + 50 shields
        damage_taken = (self._prev_stalker_hp - stalker_hp) / (160.0)  # Stalker: 80 HP + 80 shields
        self._prev_stalker_hp, self._prev_zealot_hp = stalker_hp, zealot_hp

        reward = damage_dealt - damage_taken - TIME_PENALTY
        if zealot is None:
            reward += WIN_BONUS
        elif stalker is None:
            reward -= WIN_BONUS
        return reward

    def get_done(self) -> tuple[bool, bool]:
        """terminated: a unit died (a real end of the fight).
        truncated: the time limit cut the fight short (the fight itself wasn't over)."""
        terminated = self._stalker() is None or self._zealot() is None
        timed_out = self.state.game_loop - self._episode_start_loop > FIGHT_TIMEOUT
        return terminated, timed_out and not terminated

    # ---- Your part (step 2.5) ----

    def get_action_mask(self) -> np.ndarray:
        raise NotImplementedError

    async def apply_action(self, action: int) -> None:
        raise NotImplementedError


def make_env(log_path=None) -> SC2Env:
    return SC2Env(
        StalkerVsZealotBot,
        ZealotBot,
        MAP_NAME,
        observation_space=gym.spaces.Box(-1.0, 1.0, shape=(OBS_SIZE,), dtype=np.float32),
        action_space=gym.spaces.Discrete(9),
        game_step=GAME_STEP,
        log_path=log_path,
    )
