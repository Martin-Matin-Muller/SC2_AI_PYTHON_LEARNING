"""Reference point: a uniformly random allowed action (what an untrained PPO policy roughly does)."""

import numpy as np

_rng = np.random.default_rng()


def random_policy(obs: np.ndarray, mask: np.ndarray) -> int:
    return int(_rng.choice(np.flatnonzero(mask)))
