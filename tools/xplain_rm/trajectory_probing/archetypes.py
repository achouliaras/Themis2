import numpy as np

from tools.xplain_rm.common.env_utils import ACTIONS


def archetype_spin(n=30):
    return [ACTIONS['left']] * n


def archetype_wall_bump(n=30):
    return [ACTIONS['forward']] * n


def archetype_toggle_spam(n=30):
    return [ACTIONS['toggle']] * n


def archetype_pickup_spam(n=30):
    return [ACTIONS['pickup']] * n


def archetype_random(n=30, seed=1):
    rng = np.random.default_rng(seed)
    return [int(a) for a in rng.integers(0, 7, size=n)]
