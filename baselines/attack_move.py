"""Baseline #1: attack-move through the env. Shoot whenever allowed, otherwise walk to the Zealot."""

import numpy as np

from envs.stalker_vs_zealot import ATTACK

MOVE_TOWARD = 1


def attack_move_policy(obs: np.ndarray, mask: np.ndarray) -> int:
    if mask[ATTACK]:
        return ATTACK
    return MOVE_TOWARD if mask[MOVE_TOWARD] else int(np.flatnonzero(mask)[0])
