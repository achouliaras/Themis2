import numpy as np
import torch as th

from gymnasium import spaces
from gymnasium.spaces import Dict
from typing import NamedTuple, Optional, Union

from stable_baselines3.common.buffers import BaseBuffer
from stable_baselines3.common.vec_env import VecNormalize

from src.utils.common_func import normalize_rewards
from src.utils.running_mean_std import RunningMeanStd


class SACReplayBufferSamples(NamedTuple):
    # Field names shared with `RolloutBufferSamples` so that intrinsic reward
    # models can be optimized with replay samples without modification
    observations: th.Tensor
    new_observations: th.Tensor
    last_policy_mems: th.Tensor
    next_policy_mems: th.Tensor
    last_model_mems: th.Tensor
    episode_starts: th.Tensor
    episode_dones: th.Tensor
    actions: th.Tensor
    # SAC-specific
    rewards: th.Tensor  # Final rewards used in TD targets (extrinsic/RM + intrinsic)
    dones: th.Tensor  # Episode terminations (timeouts excluded) used for bootstrapping
    true_rewards: th.Tensor
    intrinsic_rewards: th.Tensor  # Normalized and rescaled intrinsic rewards
    curr_key_status: Optional[th.Tensor]
    curr_door_status: Optional[th.Tensor]
    curr_target_dists: Optional[th.Tensor]
    # The KL reference policy's action distribution: its log-probabilities of every action, or the mean and log-std of
    # continuous ones (with a KL penalty, see `enable_ref_log_probs`)
    ref_log_probs: Optional[th.Tensor] = None


class SACReplayBuffer(BaseBuffer):
    """
    Replay buffer for SAC with the same reward options as `PPORolloutBuffer`.

    Rewards are stored raw and composed at sampling time, because transitions stay in
    the buffer across many updates:
    - Intrinsic rewards are normalized with running statistics that are updated with
      every batch of newly collected transitions (`update_reward_stats`).
    - Extrinsic reward coefficients follow the current pretraining/training phase.
    - Reward model outputs can be relabelled for the whole buffer whenever the
      reward model is updated (`relabel_rm_rewards`), as in PEBBLE.
    """
    def __init__(
        self,
        buffer_size: int,
        observation_space: spaces.Space,
        action_space: spaces.Space,
        device: Union[th.device, str] = "cpu",
        n_envs: int = 1,
        features_dim: int = 0,
        dim_policy_traj: int = 0,
        dim_model_traj: int = 0,
        int_rew_coef: float = 1.0,
        ext_rew_coef: float = 1.0,
        ext_rew_pretrain_coef: float = 0.0,
        rm_rew_coef: float = 0.0,
        int_rew_norm: int = 0,
        int_rew_clip: float = 0.0,
        int_rew_eps: float = 1e-8,
        rm_rew_norm: int = 0,
        rm_rew_clip: float = 0.0,
        rm_rew_eps: float = 1e-8,
        gru_layers: int = 1,
        int_rew_momentum: Optional[float] = None,
        rm_rew_momentum: Optional[float] = None,
        int_rew_decay: bool = False,
        use_status_predictor: int = 0,
        curr_timesteps: int = 0,
        total_timesteps: int = 1e6,
        obs_dtype: np.dtype = np.float32,
        handle_timeout_termination: bool = True,
        _pretrain: bool = False,
        _merge_rm_true_rew: bool = False
    ):
        if isinstance(observation_space, Dict):
            observation_space = list(observation_space.values())[0]
        # `buffer_size` is the total capacity, split among the parallel envs
        buffer_size = max(buffer_size // n_envs, 1)
        super(SACReplayBuffer, self)\
            .__init__(buffer_size, observation_space, action_space, device, n_envs=n_envs)
        self.int_rew_coef = int_rew_coef
        self.int_rew_norm = int_rew_norm
        self.int_rew_clip = int_rew_clip
        self.rm_rew_norm = rm_rew_norm
        self.rm_rew_clip = rm_rew_clip
        self.ext_rew_coef = ext_rew_coef
        self.ext_rew_pretrain_coef = ext_rew_pretrain_coef
        self.rm_rew_coef = rm_rew_coef
        self.features_dim = features_dim
        self.dim_policy_traj = dim_policy_traj
        self.dim_model_traj = dim_model_traj
        self.int_rew_eps = int_rew_eps
        self.rm_rew_eps = rm_rew_eps if rm_rew_eps != 0 else int_rew_eps
        self.gru_layers = gru_layers
        self.int_rew_momentum = int_rew_momentum
        self.rm_rew_momentum = rm_rew_momentum
        self.int_rew_decay = int_rew_decay
        self.use_status_predictor = use_status_predictor
        self.obs_dtype = obs_dtype
        self.handle_timeout_termination = handle_timeout_termination
        self.int_rew_stats = RunningMeanStd(momentum=self.int_rew_momentum)
        self.rm_rew_stats = RunningMeanStd(momentum=self.rm_rew_momentum)
        self.int_rew_mean = self.int_rew_stats.mean
        self.int_rew_std = np.sqrt(self.int_rew_stats.var)
        self.rm_rew_mean = self.rm_rew_stats.mean
        self.rm_rew_std = np.sqrt(self.rm_rew_stats.var)

        self.curr_timesteps = curr_timesteps
        self.total_steps = total_timesteps
        self._pretrain = _pretrain
        self._merge_rm_true_rew = _merge_rm_true_rew
        # Whether the stored transitions carry reward model outputs
        self.use_rm_rewards = False
        # Values of the KL reference policy's action distribution, `kl_reference_size` (0: no KL penalty, see
        # `enable_ref_log_probs`)
        self.n_ref_actions = 0
        self.reset()

    def reset(self) -> None:
        self.observations = np.zeros((self.buffer_size, self.n_envs) + self.obs_shape, dtype=self.obs_dtype)
        self.new_observations = np.zeros((self.buffer_size, self.n_envs) + self.obs_shape, dtype=self.obs_dtype)
        self.last_policy_mems = np.zeros((self.buffer_size, self.n_envs, self.gru_layers, self.dim_policy_traj), dtype=np.float32)
        self.next_policy_mems = np.zeros((self.buffer_size, self.n_envs, self.gru_layers, self.dim_policy_traj), dtype=np.float32)
        self.last_model_mems = np.zeros((self.buffer_size, self.n_envs, self.gru_layers, self.dim_model_traj), dtype=np.float32)
        self.actions = np.zeros((self.buffer_size, self.n_envs, self.action_dim), dtype=np.float32)
        self.true_rewards = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
        self.rm_rewards = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
        self.intrinsic_rewards = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
        self.episode_starts = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
        self.episode_dones = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
        self.timeouts = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
        if self.use_status_predictor:
            self.curr_key_status = np.zeros((self.buffer_size, self.n_envs), dtype=np.int32)
            self.curr_door_status = np.zeros((self.buffer_size, self.n_envs), dtype=np.int32)
            self.curr_target_dists = np.zeros((self.buffer_size, self.n_envs, 3), dtype=np.float32)
        if getattr(self, 'n_ref_actions', 0):
            self.ref_log_probs = np.zeros((self.buffer_size, self.n_envs, self.n_ref_actions), dtype=np.float32)
        self.use_rm_rewards = False
        super(SACReplayBuffer, self).reset()

    def enable_ref_log_probs(self, n_actions: int, ref_log_probs_of_stored=None, batch_size: int = 1024) -> None:
        """
        Store the KL reference policy's action distribution with each transition (`add`): its log-probabilities of
        every action, or the mean and log-std of continuous ones (`n_actions` values, `kl_reference_size`). The
        transitions already stored (e.g. those of pretraining, loaded with the checkpoint) get theirs from
        `ref_log_probs_of_stored(obs, last_policy_mems)`, with the memories stored with them.
        """
        if getattr(self, 'n_ref_actions', 0) == n_actions and getattr(self, 'ref_log_probs', None) is not None:
            return
        self.n_ref_actions = n_actions
        self.ref_log_probs = np.zeros((self.buffer_size, self.n_envs, n_actions), dtype=np.float32)
        upper_bound = self.size()
        if upper_bound == 0 or ref_log_probs_of_stored is None:
            return
        n_samples = upper_bound * self.n_envs
        obs = self.observations[:upper_bound].reshape((n_samples,) + self.obs_shape)
        mems = self.last_policy_mems[:upper_bound].reshape(n_samples, self.gru_layers, self.dim_policy_traj)
        log_probs = np.zeros((n_samples, n_actions), dtype=np.float32)
        with th.no_grad():
            for start_idx in range(0, n_samples, batch_size):
                end_idx = min(start_idx + batch_size, n_samples)
                obs_tensor = th.as_tensor(obs[start_idx:end_idx], dtype=th.float32, device=self.device)
                mem_tensor = th.as_tensor(mems[start_idx:end_idx], device=self.device)
                log_probs[start_idx:end_idx] = ref_log_probs_of_stored(obs_tensor, mem_tensor).cpu().numpy()
        self.ref_log_probs[:upper_bound] = log_probs.reshape(upper_bound, self.n_envs, n_actions)

    def add(
        self,
        obs: np.ndarray,
        new_obs: np.ndarray,
        last_policy_mem: th.Tensor,
        next_policy_mem: th.Tensor,
        last_model_mem: th.Tensor,
        action: np.ndarray,
        true_reward: np.ndarray,
        rm_reward: np.ndarray,
        intrinsic_reward: np.ndarray,
        episode_start: np.ndarray,
        episode_done: np.ndarray,
        timeout: np.ndarray,
        curr_key_status: Optional[np.ndarray],
        curr_door_status: Optional[np.ndarray],
        curr_target_dist: Optional[np.ndarray],
        ref_log_prob: Optional[th.Tensor] = None,
    ) -> None:
        # Reshape needed when using multiple envs with discrete observations
        # as numpy cannot broadcast (n_discrete,) to (n_discrete, 1)
        if isinstance(self.observation_space, spaces.Discrete):
            obs = obs.reshape((self.n_envs,) + self.obs_shape)
            new_obs = new_obs.reshape((self.n_envs,) + self.obs_shape)

        self.observations[self.pos] = np.array(obs).copy()
        self.new_observations[self.pos] = np.array(new_obs).copy()
        self.last_policy_mems[self.pos] = last_policy_mem.clone().cpu().numpy()
        self.next_policy_mems[self.pos] = next_policy_mem.clone().cpu().numpy()
        self.last_model_mems[self.pos] = last_model_mem.clone().cpu().numpy()
        self.actions[self.pos] = np.array(action).reshape((self.n_envs, self.action_dim)).copy()
        self.true_rewards[self.pos] = np.array(true_reward).copy()
        self.rm_rewards[self.pos] = np.array(rm_reward).copy()
        self.intrinsic_rewards[self.pos] = np.array(intrinsic_reward).copy()
        self.episode_starts[self.pos] = np.array(episode_start).copy()
        self.episode_dones[self.pos] = np.array(episode_done).copy()
        self.timeouts[self.pos] = np.array(timeout).copy()
        if self.use_status_predictor:
            self.curr_key_status[self.pos] = np.array(curr_key_status).copy()
            self.curr_door_status[self.pos] = np.array(curr_door_status).copy()
            self.curr_target_dists[self.pos] = np.array(curr_target_dist).copy()
        if getattr(self, 'n_ref_actions', 0) and ref_log_prob is not None:
            self.ref_log_probs[self.pos] = ref_log_prob.clone().cpu().numpy()

        self.pos += 1
        if self.pos == self.buffer_size:
            self.full = True
            self.pos = 0

    def _last_positions(self, n_steps: int) -> np.ndarray:
        # Buffer indices of the last `n_steps` insertions (handles wrap-around)
        n_steps = min(n_steps, self.size())
        return (self.pos - np.arange(n_steps, 0, -1)) % self.buffer_size

    def update_reward_stats(self, n_new_steps: int, update_rm: bool = False) -> None:
        # Update normalization statistics with the newly collected transitions
        if n_new_steps <= 0 or self.size() == 0:
            return
        new_steps = self._last_positions(n_new_steps)
        self.int_rew_stats.update(self.intrinsic_rewards[new_steps].reshape(-1))
        self.int_rew_mean = self.int_rew_stats.mean
        self.int_rew_std = np.sqrt(self.int_rew_stats.var)
        if update_rm:
            self.rm_rew_stats.update(self.rm_rewards[new_steps].reshape(-1))
            self.rm_rew_mean = self.rm_rew_stats.mean
            self.rm_rew_std = np.sqrt(self.rm_rew_stats.var)

    def relabel_rm_rewards(self, reward_model: th.nn.Module, batch_size: int = 1024) -> None:
        """
        Recompute reward model outputs for all stored transitions after the
        reward model has been updated, and reset the RM reward statistics.
        """
        upper_bound = self.size()
        self.use_rm_rewards = True
        if upper_bound == 0:
            return

        n_samples = upper_bound * self.n_envs
        obs = self.observations[:upper_bound].reshape((n_samples,) + self.obs_shape)
        actions = self.actions[:upper_bound].reshape(n_samples, self.action_dim)
        mems = self.last_policy_mems[:upper_bound].reshape(n_samples, self.gru_layers, self.dim_policy_traj)
        # A transition-aware reward model also reads the next observations (the episode's last one where it ended):
        # none where the env ended the episode, the stored one at a time-limit truncation (as in the rollouts, see
        # `rl_next_inputs`)
        transition = getattr(reward_model, 'transition', False)
        if transition:
            next_obs = self.new_observations[:upper_bound].reshape((n_samples,) + self.obs_shape)
            next_valid = (self.episode_dones[:upper_bound] == 0) | (self.timeouts[:upper_bound] > 0)
            next_valid = next_valid.reshape(n_samples)
        if isinstance(self.action_space, spaces.Discrete):
            actions = actions.reshape(-1)
            act_dtype = th.int64
        else:
            # The reward model reads the actions that the env took (`env_actions`): the stored ones are the policy's,
            # in [-1, 1]
            low, high = self.action_space.low.reshape(-1), self.action_space.high.reshape(-1)
            actions = np.clip(low + 0.5 * (actions + 1.0) * (high - low), low, high)
            act_dtype = th.float32

        was_training = reward_model.training
        reward_model.eval()
        rm_rewards = np.zeros(n_samples, dtype=np.float32)
        with th.no_grad():
            for start_idx in range(0, n_samples, batch_size):
                end_idx = min(start_idx + batch_size, n_samples)
                obs_tensor = th.as_tensor(obs[start_idx:end_idx], dtype=th.float32, device=self.device)
                act_tensor = th.as_tensor(actions[start_idx:end_idx], dtype=act_dtype, device=self.device)
                mem_tensor = th.as_tensor(mems[start_idx:end_idx], device=self.device)
                rm_next = {}
                if transition:
                    rm_next = dict(
                        next_obs=th.as_tensor(next_obs[start_idx:end_idx], dtype=th.float32, device=self.device),
                        next_valid=th.as_tensor(next_valid[start_idx:end_idx], device=self.device))
                rm_rewards[start_idx:end_idx] = \
                    reward_model.r_hat(obs_tensor, act_tensor, mem_tensor, **rm_next).reshape(-1).cpu().numpy()
        reward_model.train(was_training)
        self.rm_rewards[:upper_bound] = rm_rewards.reshape(upper_bound, self.n_envs)

        # Restart the RM reward statistics from the relabelled distribution
        self.rm_rew_stats.clear()
        self.rm_rew_stats.mean = np.float64(rm_rewards.mean())
        self.rm_rew_stats.var = np.float64(rm_rewards.var())
        self.rm_rew_stats.std = np.sqrt(self.rm_rew_stats.var)
        self.rm_rew_stats.count = n_samples
        self.rm_rew_mean = self.rm_rew_stats.mean
        self.rm_rew_std = self.rm_rew_stats.std

    def get_curr_int_rew_coef(self) -> float:
        if not self._pretrain and self.int_rew_decay:
            # Decay intrinsic rewards during training to allow the reward model to take over
            progress = min(1.0, self.curr_timesteps / self.total_steps)
            return self.int_rew_coef * (1.0 - progress)
        return self.int_rew_coef

    def compute_intrinsic_rewards(self, intrinsic_rewards: np.ndarray) -> np.ndarray:
        # Same processing as `PPORolloutBuffer.compute_intrinsic_rewards`
        intrinsic_rewards = normalize_rewards(
            norm_type=self.int_rew_norm,
            rewards=intrinsic_rewards,
            mean=self.int_rew_mean,
            std=self.int_rew_std,
            eps=self.int_rew_eps,
        )
        intrinsic_rewards = intrinsic_rewards * self.get_curr_int_rew_coef()
        if self.int_rew_clip > 0:
            intrinsic_rewards = np.clip(intrinsic_rewards, -self.int_rew_clip, self.int_rew_clip)
        return intrinsic_rewards

    def compute_rewards(self, true_rewards: np.ndarray, rm_rewards: np.ndarray) -> np.ndarray:
        # Same processing as `PPORolloutBuffer.compute_rm_rewards` and `compute_returns_and_advantage`
        if self.use_rm_rewards:
            rewards = normalize_rewards(
                norm_type=self.rm_rew_norm,
                rewards=rm_rewards,
                mean=self.rm_rew_mean,
                std=self.rm_rew_std,
                eps=self.rm_rew_eps,
            )
            rewards = rewards * self.rm_rew_coef
            if self.rm_rew_clip > 0:
                rewards = np.clip(rewards, -self.rm_rew_clip, self.rm_rew_clip)
        else:
            rewards = true_rewards.copy()

        # Rescale extrinsic rewards based on pretraining/training phase
        rewards = rewards * self.get_curr_ext_rew_coef()

        # If using Reward Model, merge true rewards with RM rewards based on flag
        if self._merge_rm_true_rew and self.use_rm_rewards:
            rewards = rewards + true_rewards
        return rewards

    def sample(self, batch_size: int, env: Optional[VecNormalize] = None) -> SACReplayBufferSamples:
        upper_bound = self.size()
        assert upper_bound > 0, "Cannot sample from an empty replay buffer"
        batch_inds = np.random.randint(0, upper_bound, size=batch_size)
        env_inds = np.random.randint(0, self.n_envs, size=batch_size)
        return self._get_samples(batch_inds, env_inds)

    def _get_samples(self, batch_inds: np.ndarray, env_inds: np.ndarray, env: Optional[VecNormalize] = None) -> SACReplayBufferSamples:
        true_rewards = self.true_rewards[batch_inds, env_inds]
        rewards = self.compute_rewards(true_rewards, self.rm_rewards[batch_inds, env_inds])
        intrinsic_rewards = self.compute_intrinsic_rewards(self.intrinsic_rewards[batch_inds, env_inds])
        episode_dones = self.episode_dones[batch_inds, env_inds]
        if self.handle_timeout_termination:
            # Keep bootstrapping from the terminal observation when an episode is truncated
            dones = episode_dones * (1.0 - self.timeouts[batch_inds, env_inds])
        else:
            dones = episode_dones

        data = (
            self.observations[batch_inds, env_inds].astype(np.float32),
            self.new_observations[batch_inds, env_inds].astype(np.float32),
            self.last_policy_mems[batch_inds, env_inds],
            self.next_policy_mems[batch_inds, env_inds],
            self.last_model_mems[batch_inds, env_inds],
            self.episode_starts[batch_inds, env_inds].reshape(-1, 1),
            episode_dones.reshape(-1, 1),
            self.actions[batch_inds, env_inds],
            (rewards + intrinsic_rewards).reshape(-1, 1).astype(np.float32),
            dones.reshape(-1, 1),
            true_rewards.reshape(-1, 1),
            intrinsic_rewards.reshape(-1, 1).astype(np.float32),
        )
        if self.use_status_predictor:
            data += (
                self.curr_key_status[batch_inds, env_inds].flatten(),
                self.curr_door_status[batch_inds, env_inds].flatten(),
                self.curr_target_dists[batch_inds, env_inds].flatten(),
            )

        # Fancy indexing already returns copies
        samples = tuple(map(lambda x: self.to_torch(x, copy=False), data))
        if not self.use_status_predictor:
            samples += (None, None, None,)
        ref_log_probs = self.to_torch(self.ref_log_probs[batch_inds, env_inds], copy=False) \
            if getattr(self, 'n_ref_actions', 0) else None
        return SACReplayBufferSamples(*samples, ref_log_probs=ref_log_probs)

    def update_curr_timesteps(self, curr_timesteps: int) -> None:
        self.curr_timesteps = curr_timesteps

    def get_curr_ext_rew_coef(self) -> float:
        # Get extrinsic rewards coef based on pretraining/training phase
        if self._pretrain:
            return self.ext_rew_pretrain_coef
        else:
            return self.ext_rew_coef

    @property
    def pretrain(self) -> None:
        self._pretrain = True

    @property
    def train(self) -> None:
        self._pretrain = False

    @property
    def include_true_rewards(self) -> None:
        if not self._merge_rm_true_rew:
            self._merge_rm_true_rew = True
