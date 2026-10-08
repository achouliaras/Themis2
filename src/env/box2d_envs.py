"""
Box2D environments, plus a discrete-action variant of CarRacing registered as `CarRacingDiscrete-v3`
(mirroring gymnasium's own `LunarLanderContinuous-v3` for the continuous variant of LunarLander).

The env factory is a module-level function so that subprocess workers import this module
(and hence register the additional ids) when unpickling it.
"""
import gymnasium as gym

CAR_RACING_DISCRETE_ID = "CarRacingDiscrete-v3"

if CAR_RACING_DISCRETE_ID not in gym.registry:
    _car_racing = gym.spec("CarRacing-v3")
    gym.register(
        id=CAR_RACING_DISCRETE_ID,
        # Imported lazily, so that Box2D is only required when creating the env
        entry_point="src.env.car_racing_discrete:DiscreteCarRacing",
        max_episode_steps=_car_racing.max_episode_steps,
        reward_threshold=_car_racing.reward_threshold,
        kwargs={**_car_racing.kwargs, "continuous": False},
    )


def make_box2d_env(env_id: str, **kwargs) -> gym.Env:
    return gym.make(env_id, **kwargs)
