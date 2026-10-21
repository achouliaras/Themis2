from typing import NamedTuple, Optional
import torch as th

class RolloutBufferSamples(NamedTuple):
    observations: th.Tensor
    new_observations: th.Tensor
    last_policy_mems: th.Tensor
    last_model_mems: th.Tensor
    episode_starts: th.Tensor
    episode_dones: th.Tensor
    actions: th.Tensor
    old_values: th.Tensor
    old_log_prob: th.Tensor
    advantages: th.Tensor
    returns: th.Tensor
    curr_key_status: Optional[th.Tensor]
    curr_door_status: Optional[th.Tensor]
    curr_target_dists: Optional[th.Tensor]
    # Log-probabilities of every action under the KL reference policy (only with a KL penalty)
    ref_log_probs: Optional[th.Tensor] = None

class TrajectoryData(NamedTuple):
    curr_obs: th.Tensor
    actions: th.Tensor
    last_mems: th.Tensor
    # True for the steps of the episode, False for the padding up to the longest episode
    mask: Optional[th.Tensor] = None
    # For transition-aware reward models: the observation after each step, and whether it is the step's outcome
    # (False after a success, where the recorded next observation is the next episode's reset observation)
    next_obs: Optional[th.Tensor] = None
    next_valid: Optional[th.Tensor] = None

class PreferenceBufferSamples(NamedTuple):
    data1: TrajectoryData
    data2: TrajectoryData
    labels: th.Tensor
