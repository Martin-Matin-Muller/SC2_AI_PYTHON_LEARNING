"""Stalker vs Zealot scenario: the agent controls 1 Stalker against 1 attack-moving Zealot.

This is a GymBot subclass: the bridge (envs/sc2_env.py) stays generic, and everything
specific to this fight lives here: reset, observation, reward, done, action mask, actions.
"""

import math

import gymnasium as gym
import numpy as np
from loguru import logger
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

# ---- Actions ----
# Moves are relative to the Zealot: 0 deg = toward it, 180 deg = away from it, positive
# angles turn counter-clockwise. The same action means the same thing whatever the map
# orientation, so the agent learns kiting once instead of once per compass direction.
#
#   id | action
#   ---+---------------------------------------------
#    0 | attack the Zealot     (allowed: weapon ready AND Zealot in range)
#    1 | move toward    (0)    (allowed for every move: the path stays walkable
#    2 | move  +45             (    and inside the playable area)
#    3 | move  +90 (side)
#    4 | move +135
#    5 | move away    (180)
#    6 | move -135
#    7 | move  -90 (side)
#    8 | move  -45
ATTACK = 0
MOVE_ANGLES_DEG = (0, 45, 90, 135, 180, -135, -90, -45)  # actions 1..8
N_ACTIONS = 1 + len(MOVE_ANGLES_DEG)
# A Stalker covers ~1.5 distance in 8 frames (movement_speed 2.95 per game second / 16 frames
# per second * 8). Slightly more, so it never stops before the next decision.
# Check against your step 2.2 measurement.
MOVE_DISTANCE = 2.0
PATH_CHECK_POINTS = 4  # points checked along each move for walls / cliffs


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

    def get_info(self) -> dict:
        # SB3 reads "is_success" on the last step of each episode and logs the win rate
        # (rollout/success_rate in training, eval/success_rate in evaluation).
        return {"is_success": self._stalker() is not None and self._zealot() is None}

    # ---- Actions (step 2.5) ----

    def _move_target(self, stalker: Unit, zealot: Unit, action: int) -> Point2:
        """Where move action `action` (1-8) sends the Stalker: MOVE_DISTANCE away, at
        MOVE_ANGLES_DEG[action - 1] from the direction of the Zealot."""
        offset = zealot.position - stalker.position
        distance = offset.length
        # Units on top of each other: no direction to the Zealot, pick an arbitrary one.
        toward = offset / distance if distance > 1e-6 else Point2((1.0, 0.0))
        angle = math.radians(MOVE_ANGLES_DEG[action - 1])
        cos_a, sin_a = math.cos(angle), math.sin(angle)
        # Rotate the "toward the Zealot" unit vector by the action's angle.
        direction = Point2((toward.x * cos_a - toward.y * sin_a, toward.x * sin_a + toward.y * cos_a))
        return stalker.position + direction * MOVE_DISTANCE

    def _is_walkable_path(self, start: Point2, end: Point2) -> bool:
        """True if every point checked along start -> end is inside the playable area and
        walkable. Checking intermediate points catches a cliff between two walkable points."""
        area = self.game_info.playable_area
        for i in range(1, PATH_CHECK_POINTS + 1):
            point = start + (end - start) * (i / PATH_CHECK_POINTS)
            inside = area.x <= point.x < area.x + area.width and area.y <= point.y < area.y + area.height
            if not inside or not self.in_pathing_grid(point):
                return False
        return True

    def get_action_mask(self) -> np.ndarray:
        """True = allowed. See the action table at the top of the file."""
        stalker, zealot = self._stalker(), self._zealot()
        if stalker is None or zealot is None:
            # Terminal observation: the mask is sent but never used. It just has to be valid.
            return np.ones(N_ACTIONS, dtype=bool)

        mask = np.zeros(N_ACTIONS, dtype=bool)
        # Attack only means "shoot now": weapon ready and Zealot in range. target_in_range
        # includes both units' radii (center-to-center distance would be wrong by ~1.1).
        # Walking to the Zealot is the "toward" move, so out of range attack isn't needed.
        mask[ATTACK] = stalker.weapon_cooldown == 0 and stalker.target_in_range(zealot)
        for action in range(1, N_ACTIONS):
            target = self._move_target(stalker, zealot, action)
            mask[action] = self._is_walkable_path(stalker.position, target)

        if not mask.any():
            # Cornered with the weapon on cooldown. MaskablePPO crashes on an all-False mask,
            # so allow attack: in range the Stalker holds and fires as soon as it's ready,
            # out of range it walks toward the Zealot.
            mask[ATTACK] = True
        return mask

    async def apply_action(self, action: int) -> None:
        stalker, zealot = self._stalker(), self._zealot()
        if stalker is None or zealot is None:
            # Shouldn't happen (SB3 resets after a terminal step). Raising here would freeze
            # the env until its timeout, so log it and do nothing.
            logger.warning(f"apply_action({action}) called with a dead unit: ignored")
            return
        if action == ATTACK:
            stalker.attack(zealot)  # queues the command: no self.do(), no await
        elif 1 <= action < N_ACTIONS:
            stalker.move(self._move_target(stalker, zealot, action))
        else:
            logger.error(f"Invalid action {action}: ignored")

def make_env(log_path=None) -> SC2Env:
    return SC2Env(
        StalkerVsZealotBot,
        ZealotBot,
        MAP_NAME,
        observation_space=gym.spaces.Box(-1.0, 1.0, shape=(OBS_SIZE,), dtype=np.float32),
        action_space=gym.spaces.Discrete(N_ACTIONS),
        game_step=GAME_STEP,
        log_path=log_path,
    )
