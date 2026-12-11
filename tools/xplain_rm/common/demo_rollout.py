"""Step-by-step driver for the introductory RL-agent + reward-model demo rollout.

Note: the original notebook version of these functions read `env`, `r_model`, and
`clipped_actions` as implicit notebook globals. That only works inside a notebook's own
namespace, so moving them into an importable module required making those explicit parameters
instead (same logic otherwise).
"""
import gymnasium as gym
import numpy as np
import torch as th
from stable_baselines3.common.utils import obs_as_tensor

from src.algo.buffers.preference_buffer import rl_next_inputs


def get_action(model, env):
    with th.no_grad():
        obs_tensor = obs_as_tensor(model._last_obs, model.device)
        actions, values, log_probs, policy_mems = model.policy.forward(obs_tensor, model._last_policy_mems)
        actions = actions.cpu().numpy()

    clipped_actions = actions
    if isinstance(env.action_space, gym.spaces.Box):
        clipped_actions = np.clip(actions, env.action_space.low, env.action_space.high)
    return actions, clipped_actions, policy_mems


def calculate_rewards(model, r_model, new_obs, actions, clipped_actions, rewards, dones, infos=None):
    # If using reward model, modify the extrinsic rewards
    extrinsic_rewards = rewards.copy()
    with th.no_grad():
        obs_tensor = obs_as_tensor(model._last_obs, model.device)
        clipped_actions_tensor = th.as_tensor(clipped_actions, dtype=th.int64, device=model.device)
        rm_next = {}
        if getattr(r_model.policy, 'transition', False):
            # A transition-aware reward model also reads the next observation, as in RL (pass the step's `infos`, so
            # that a time-limit truncation gives the episode's last observation)
            next_obs, next_valid = rl_next_inputs(new_obs, dones, infos if infos is not None else [{}] * len(dones))
            rm_next = dict(next_obs=obs_as_tensor(next_obs, model.device),
                           next_valid=th.as_tensor(next_valid, dtype=th.bool, device=model.device))
        if getattr(r_model.policy, 'own_memories', False):
            # The reward model's own memories, carried over the episode and reset when it ends (as in RL)
            if getattr(model, '_last_rm_mems', None) is None:
                model._last_rm_mems = r_model.policy.init_memories(len(obs_tensor), model.device)
            rewards, disagreement = r_model.policy.r_hat(
                obs_tensor, clipped_actions_tensor, model._last_rm_mems, get_disagreement=True, **rm_next
            )
            rm_mems = r_model.policy.next_memories(obs_tensor, model._last_rm_mems)
            rm_mems[th.as_tensor(dones, dtype=th.bool, device=model.device)] = 0.0
            model._last_rm_mems = rm_mems
        else:
            rewards, disagreement = r_model.policy.r_hat(
                obs_tensor, clipped_actions_tensor, model._last_policy_mems, get_disagreement=True, **rm_next
            )
        rewards = rewards.cpu().numpy()

    # IR Generation
    intrinsic_rewards, model_mems = model.create_intrinsic_rewards(new_obs, actions, dones)
    return intrinsic_rewards, extrinsic_rewards, rewards, model_mems


def update_vars(model, n_steps, new_obs, dones, policy_mems=None, model_mems=None):
    # Clear episodic memories when an episode ends
    model.clear_on_episode_end(dones, policy_mems, model_mems)

    n_steps += 1
    model._last_obs = new_obs
    model._last_episode_starts = dones
    if policy_mems is not None:
        model._last_policy_mems = policy_mems.detach().clone()
    if model_mems is not None:
        model._last_model_mems = model_mems.detach().clone()
    return n_steps
