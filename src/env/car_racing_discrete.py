"""
Discrete-action CarRacing (registered as `CarRacingDiscrete-v3` in `src.env.box2d_envs`).

In gymnasium 1.0.0, `CarRacing.step` casts the action to float64 (with `.astype`, so plain ints fail)
before checking it against `Discrete(5)`, which rejects every discrete action. Actions are converted to numpy,
and the action space below also accepts integral floats. (Fixed upstream: the cast only applies to continuous actions.)
"""
import numpy as np
from gymnasium import spaces
from gymnasium.envs.box2d.car_racing import CarRacing


class IntegralDiscrete(spaces.Discrete):
    """`Discrete` space that also contains integral floats (e.g. 3.0)."""
    def contains(self, x) -> bool:
        if np.ndim(x) == 0 and np.issubdtype(np.asarray(x).dtype, np.floating) and float(x).is_integer():
            x = np.int64(x)
        return super().contains(x)


class DiscreteCarRacing(CarRacing):
    def __init__(self, **kwargs):
        kwargs["continuous"] = False
        super().__init__(**kwargs)
        self.action_space = IntegralDiscrete(self.action_space.n)

    def step(self, action):
        return super().step(None if action is None else np.asarray(action))
