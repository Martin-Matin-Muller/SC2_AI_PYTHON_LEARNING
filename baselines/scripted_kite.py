"""Baseline #2: scripted kite for the Stalker vs Zealot env.

Shoot when the weapon is ready and the Zealot in range, step away during the cooldown.
The policy only sees what PPO sees: the observation and the action mask.
"""

import numpy as np

from envs.stalker_vs_zealot import ATTACK

# Move actions are relative to the Zealot (see the action table in envs/stalker_vs_zealot.py).
MOVE_TOWARD = 1
MOVE_AWAY = 5
# During the cooldown: straight away first, then away at an angle, then sideways (circling
# out of a corner), then anything left. Always the same side first (+ before -), so a
# cornered Stalker circles in one direction instead of zigzagging in place.
RETREAT_PREFERENCE = [MOVE_AWAY, 4, 6, 3, 7, 2, 8, MOVE_TOWARD]

# Observation indices used here
OBS_WEAPON_COOLDOWN = 4  # 0 = ready


def first_allowed(preference: list[int], mask: np.ndarray) -> int:
    """The first action of `preference` that the mask allows, else any allowed action."""
    for action in preference:
        if mask[action]:
            return action
    # The env's mask always allows at least one action.
    return int(np.flatnonzero(mask)[0])


def kite_policy(obs: np.ndarray, mask: np.ndarray) -> int:
    # 1. Can shoot: shoot.
    if mask[ATTACK]:
        return ATTACK
    weapon_ready = obs[OBS_WEAPON_COOLDOWN] == 0
    # 2. Weapon ready but out of range (that's why attack is masked): close the gap.
    if weapon_ready:
        return first_allowed([MOVE_TOWARD, 2, 8], mask)
    # 3-5. On cooldown: retreat, or circle when a wall blocks the way back.
    return first_allowed(RETREAT_PREFERENCE, mask)
