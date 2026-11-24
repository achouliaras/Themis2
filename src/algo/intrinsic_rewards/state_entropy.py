import numpy as np
import torch as th

from torch import nn, Tensor
from typing import Any, Dict, Tuple

# c of log(c + distance): a state with k exact copies among the recent ones (common with MiniGrid's views) gets 0, not
# log(0). The same as in APT and RE3; PEBBLE's log(distance) has no such term
STATE_ENTROPY_C = 1.0
# Stored states per distance computation (as Themis' compute_state_entropy)
DISTANCE_BATCH_SIZE = 100


class StateEntropyModel(nn.Module):
    """
    State entropy intrinsic reward (PEBBLE, Lee et al. 2021): r_int(s) = log(c + ||s - s_k||), with s_k the k-th nearest
    neighbour of s, a particle estimate of the entropy of the agent's state distribution.

    There is nothing to learn, so this is not an `IntrinsicRewardBaseModel`, which builds networks and needs a discrete
    action space. The states are the raw flattened observations, compared with a FIFO store of the most recent ones and
    not a replay buffer: PPO has none, and this way PPO and SAC share the reward. The reward is computed when a state is
    collected, before it enters the store, so that a state is not its own neighbour. The store is rebuilt by collecting:
    it is neither in the state_dict nor in the checkpoints.
    """
    def __init__(self, state_entropy_k: int = 5, state_entropy_capacity: int = 10000):
        super().__init__()
        if state_entropy_k < 1:
            raise ValueError(f"--state_entropy_k must be at least 1, not {state_entropy_k}")
        if state_entropy_capacity < state_entropy_k:
            raise ValueError(f"--state_entropy_capacity ({state_entropy_capacity}) must hold at least "
                             f"--state_entropy_k ({state_entropy_k}) states")
        self.state_entropy_k = state_entropy_k
        self.state_entropy_capacity = state_entropy_capacity
        # Allocated with the first states, whose size and device the model does not know before
        self.state_store = None
        self.state_store_pos = 0
        self.state_store_filled = 0

    def get_knn_distances(self, states: Tensor) -> Tensor:
        """Distance from each of `states` [n, d] to its k-th nearest stored state (the farthest one while fewer are stored)."""
        if self.state_store_filled == 0:
            return th.zeros(len(states), device=states.device)
        stored = self.state_store[:self.state_store_filled]
        # Without cdist's matrix multiplication shortcut: its error on similar frames is as large as their distance
        dists = th.cat([th.cdist(states, stored[start:start + DISTANCE_BATCH_SIZE],
                                 compute_mode='donot_use_mm_for_euclid_dist')
                        for start in range(0, len(stored), DISTANCE_BATCH_SIZE)], dim=1)
        return th.kthvalue(dists, k=min(self.state_entropy_k, len(stored)), dim=1).values

    def add_states(self, states: Tensor) -> None:
        if self.state_store is None:
            self.state_store = states.new_zeros((self.state_entropy_capacity, states.shape[1]))
        states = states[-self.state_entropy_capacity:]  # (more envs than capacity)
        positions = (self.state_store_pos + th.arange(len(states), device=states.device)) % self.state_entropy_capacity
        self.state_store[positions] = states
        self.state_store_pos = (self.state_store_pos + len(states)) % self.state_entropy_capacity
        self.state_store_filled = min(self.state_store_filled + len(states), self.state_entropy_capacity)

    def get_intrinsic_rewards(self, curr_obs: Tensor, stats_logger) -> Tuple[np.ndarray, None]:
        # float32 whatever the observations' type: the vec env's float64 would double the store, for nothing
        states = curr_obs.flatten(start_dim=1).float()
        knn_dists = self.get_knn_distances(states)
        self.add_states(states)
        stats_logger.add(state_entropy_dist=knn_dists.mean())
        return th.log(STATE_ENTROPY_C + knn_dists).cpu().numpy(), None

    def optimize(self, rollout_data, stats_logger, int_rew_source=None) -> None:
        pass

    # (the trainers call these on every IR model)
    def get_checkpoint_state(self) -> Dict[str, Any]:
        return {}

    def set_checkpoint_state(self, state: Dict[str, Any]) -> None:
        pass
