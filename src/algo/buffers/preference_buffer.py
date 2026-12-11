import numpy as np
import torch as th
import torch.nn.functional as F

from gymnasium import spaces
from gymnasium.spaces import Dict
from typing import Generator, Optional, Union

from stable_baselines3.common.buffers import BaseBuffer
from stable_baselines3.common.preprocessing import get_action_dim, get_obs_shape

from src.algo.buffers.type_aliases import PreferenceBufferSamples, TrajectoryData
from src.algo.reward_models.sampling_strategies.bpref import distinct_queries, segment_starts, uniform_pairs, \
    uniform_segment_pairs
from src.utils.common_func import normalize_rewards
from src.utils.running_mean_std import RunningMeanStd

def preference_buffer_bytes(buffer_size: int, observation_space: spaces.Space, action_space: spaces.Space,
                            n_envs: int = 1, dim_policy_traj: int = 0, gru_layers: int = 1,
                            use_status_predictor: int = 0) -> int:
    """The memory of the arrays of `PreferenceBuffer.reset`, computed without allocating them."""
    if isinstance(observation_space, Dict):
        observation_space = list(observation_space.values())[0]
    # observations, new observations: one byte per value for images (uint8), four otherwise (`PreferenceBuffer.reset`)
    obs_bytes = 2 * int(np.prod(get_obs_shape(observation_space))) * np.dtype(stored_obs_dtype(observation_space)).itemsize
    float_values = gru_layers * dim_policy_traj + get_action_dim(action_space)
    float_values += 4  # rewards, intrinsic rewards, episode starts, episode dones
    if use_status_predictor:
        float_values += 2 + 3  # key and door status (int32, 4 bytes as well), target distances
    return buffer_size * n_envs * (obs_bytes + 4 * float_values + 1)  # + next_valid (bool)


def stored_obs_dtype(observation_space: spaces.Space):
    """
    The type the preference buffer keeps observations in: uint8 for image spaces (MiniGrid, Atari, Procgen), whose
    values it holds exactly in a quarter of float32's memory, and float32 for the others.
    """
    return np.uint8 if observation_space.dtype == np.uint8 else np.float32

def pad_to_max_length(arr_list, pad_value=0.0, dtype=np.float32):
    max_len = max(a.shape[0] for a in arr_list)
    # Determine full shape for padding
    sample_shape = arr_list[0].shape[1:]  # all dims except time
    padded = np.full((len(arr_list), max_len, *sample_shape), pad_value, dtype=dtype)
    mask = np.zeros((len(arr_list), max_len), dtype=bool)
    for i, a in enumerate(arr_list):
        l = a.shape[0]
        padded[i, :l] = a
        mask[i, :l] = True
    return padded, mask

def recorded_next_valid(rewards: np.ndarray, dones: np.ndarray) -> np.ndarray:
    """
    Whether the next observation of each step of a recorded clip is the step's outcome. The recorder
    (src/generate_trajectories.py) stores the VecEnv's next observation, which after an episode the env ended is the
    next episode's reset observation. With MiniGrid clips shorter than the time limit, the env ends an
    episode only on a success, the only step with a positive reward; a clip the recorder cut keeps its true next
    observation (its last done is set by the recorder). Clips that can end otherwise save what the env did
    (`rl_next_inputs`) as their own next_valid, which `add_traj` reads instead.
    """
    return ~(np.asarray(dones, dtype=bool) & (np.asarray(rewards) > 0))

def rl_next_inputs(new_obs: np.ndarray, dones: np.ndarray, infos) -> tuple:
    """
    The next observations of a VecEnv step for a transition-aware reward model, and whether each is the step's
    outcome: (next_obs, next_valid). Where an episode ended, VecEnvs return the next episode's reset observation. At a
    time-limit truncation the step's outcome is the episode's last observation (the infos' terminal_observation);
    where the env itself ended the episode (in MiniGrid, a success) there is none, as in the recorded clips the reward
    models learn from (`recorded_next_valid`), so the reward model reads no change there.
    """
    next_obs = np.array(new_obs, copy=True)
    dones = np.asarray(dones, dtype=bool)
    next_valid = ~dones
    for env_id in np.flatnonzero(dones):
        terminal_obs = infos[env_id].get("terminal_observation")
        if infos[env_id].get("TimeLimit.truncated", False) and terminal_obs is not None:
            if isinstance(terminal_obs, dict):
                terminal_obs = terminal_obs["rgb"]
            next_obs[env_id] = terminal_obs
            next_valid[env_id] = True
    return next_obs, next_valid

def myopic_returns(rewards, mask, gamma):
    """
    B-Pref's myopic returns of padded reward sequences (Eq. 1): sum_t gamma^(H - t) r_t over t = 1..H, H each
    episode's own length, so that its last step weighs 1 and earlier steps less (gamma = 1: the plain return).
    rewards: (batch, max_len)
    mask: (batch, max_len) — True where valid
    """
    lengths = mask.sum(axis=1, keepdims=True)
    exponents = lengths - 1 - np.arange(rewards.shape[1])[None]
    weights = np.where(mask, float(gamma) ** np.clip(exponents, 0, None), 0.0)
    return (rewards * weights).sum(axis=1)

def teacher_labels(returns1, returns2, myopic1, myopic2, teacher: dict, rng=None):
    """
    B-Pref's simulated teacher (SimTeacher, Alg. 1) on pairs of episodes: which pairs it answers and its labels, the
    probability that the second episode is preferred (0.5: equally preferable).
      skip      a pair is skipped when both returns are below thres_skip (only when thres_skip > 0)
      equal     0.5 when the returns differ by less than thres_equal
      prefer    from the myopic returns (`myopic_returns`): with beta > 0 drawn with probability
                sigmoid(beta (R2 - R1)) (Bradley-Terry, Eq. 1), otherwise the rational choice (beta -> infinity). An
                exact tie follows the teacher's `tie` (TIE_LABELS): by default 0.5, the limit of Eq. 1 as beta grows;
                B-Pref's code labels it 0 ('first') and its text 1 ('second'), which matters little with its dense
                rewards and much with sparse ones
      mistake   a preference is flipped with probability eps_mistake
    The skip and equal tests use the plain returns, the preferences the myopic ones (as B-Pref).
    Returns (keep, labels), each per pair. The noise comes from `rng`, a numpy Generator (default NumPy's global one).
    """
    rng = np.random if rng is None else rng
    returns1, returns2 = np.asarray(returns1, dtype=float), np.asarray(returns2, dtype=float)
    keep = np.ones(len(returns1), dtype=bool)
    if teacher["thres_skip"] > 0:
        keep = np.maximum(returns1, returns2) >= teacher["thres_skip"]
    diff = np.asarray(myopic2, dtype=float) - np.asarray(myopic1, dtype=float)
    if teacher["beta"] > 0:
        p_second = 0.5 * (1.0 + np.tanh(0.5 * teacher["beta"] * diff))  # the sigmoid, without overflow
        labels = (rng.random(len(diff)) < p_second).astype(float)
    else:
        labels = np.where(diff > 0, 1.0, np.where(diff < 0, 0.0, TIE_LABELS[teacher["tie"]]))
    mistake = rng.random(len(labels)) < teacher["eps_mistake"]
    labels[mistake] = 1.0 - labels[mistake]
    labels[np.abs(returns1 - returns2) < teacher["thres_equal"]] = 0.5
    return keep, labels

def mean_observation(obs: np.ndarray) -> np.ndarray:
    # The mean of a slice's observations (steps, ...), flattened: its KCenter 'mean' features (`slice_features`)
    # (in float32 also for observations stored as uint8, whose mean numpy would take in float64)
    return obs.reshape(len(obs), -1).mean(axis=0, dtype=np.float32)


class CompactFrameStacks:
    """
    The observations of clips from a frame-stacked env (Atari's stacks of 4 frames), kept without the frames that
    each step repeats from the step before: for each clip the frames of its first stack and then the newest frame of
    every later step, a quarter of the stacks' memory for long clips. It stands for the zero-padded array
    (clips, steps, frames, height, width) of `PreferenceBuffer._episode_arrays`, has its shape and dtype, and rebuilds
    exactly that array's rows when indexed.
    """
    def __init__(self, frames: np.ndarray, lengths: np.ndarray, stack: int):
        self.frames = frames  # (clips, stack + steps - 1, height, width), zeros after each clip's last frame
        self.lengths = np.asarray(lengths, dtype=np.int64)  # each clip's steps (the rest is padding)
        self.stack = stack

    @classmethod
    def from_padded(cls, obs: np.ndarray, lengths: np.ndarray) -> Optional["CompactFrameStacks"]:
        """
        The clips of a padded array (clips, steps, frames, height, width), or None when they cannot be kept so:
        other observations than uint8 images, or a step whose stack is not the previous one moved by one frame.
        """
        if not isinstance(obs, np.ndarray) or obs.ndim != 5 or obs.dtype != np.uint8 or obs.shape[2] < 2:
            return None
        lengths = np.asarray(lengths, dtype=np.int64)
        if len(lengths) != len(obs) or (lengths < 1).any():
            return None
        if not all(np.array_equal(clip[1:length, :-1], clip[:length - 1, 1:]) for clip, length in zip(obs, lengths)):
            return None
        clips, steps, stack = obs.shape[:3]
        frames = np.zeros((clips, stack + steps - 1) + obs.shape[3:], dtype=obs.dtype)
        frames[:, :stack] = obs[:, 0]
        for clip, length in enumerate(lengths):
            frames[clip, stack:stack + length - 1] = obs[clip, 1:length, -1]
        return cls(frames, lengths, stack)

    @classmethod
    def from_clips(cls, clips: list) -> Optional["CompactFrameStacks"]:
        """
        The same from the clips themselves, each an array (steps, frames, height, width), without the padded array
        of all (`PreferenceBuffer._side_observations`: a round's clips at their full size would take as much memory
        again as those kept compact, many times over with long clips); None when they cannot be kept so.
        """
        if not clips:
            return None
        first = clips[0]
        if not all(isinstance(clip, np.ndarray) and clip.ndim == 4 and clip.dtype == np.uint8
                   and clip.shape[1:] == first.shape[1:] and len(clip) >= 1 for clip in clips) or first.shape[1] < 2:
            return None
        if not all(np.array_equal(clip[1:, :-1], clip[:-1, 1:]) for clip in clips):
            return None
        lengths = np.array([len(clip) for clip in clips], dtype=np.int64)
        stack = first.shape[1]
        frames = np.zeros((len(clips), stack + int(lengths.max()) - 1) + first.shape[2:], dtype=np.uint8)
        for row, clip in enumerate(clips):
            frames[row, :stack] = clip[0]
            frames[row, stack:stack + len(clip) - 1] = clip[1:, -1]
        return cls(frames, lengths, stack)

    @property
    def shape(self) -> tuple:
        return (self.frames.shape[0], self.frames.shape[1] - self.stack + 1, self.stack) + self.frames.shape[2:]

    @property
    def dtype(self):
        return self.frames.dtype

    @property
    def nbytes(self) -> int:
        return self.frames.nbytes + self.lengths.nbytes

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, index) -> np.ndarray:
        """The rows of the padded array at `index` (an int, a slice or an array of positions), as numpy gives them."""
        rows = np.arange(len(self))[index]
        frames, lengths = self.frames[np.atleast_1d(rows)], self.lengths[np.atleast_1d(rows)]
        # Each step's stack is a window of its clip's frames
        stacks = np.lib.stride_tricks.sliding_window_view(frames, self.stack, axis=1)
        out = np.array(np.moveaxis(stacks, -1, 2))  # (a copy, in the array's own layout)
        out[np.arange(out.shape[1]) >= lengths[:, None]] = 0  # (the padding after each clip)
        return out[0] if np.ndim(rows) == 0 else out

    def full(self) -> np.ndarray:
        return self[:]

    def joined(self, other: "CompactFrameStacks") -> "CompactFrameStacks":
        """Its clips followed by another's, both padded to the longer steps (as `_concat_padded`)."""
        width = max(self.frames.shape[1], other.frames.shape[1])
        padded = [np.concatenate([x.frames, np.zeros((len(x), width - x.frames.shape[1]) + x.frames.shape[2:],
                                                     dtype=x.dtype)], axis=1) for x in (self, other)]
        return CompactFrameStacks(np.concatenate(padded, axis=0), np.concatenate([self.lengths, other.lengths]),
                                  self.stack)


class PairBlocks:
    """
    One array of the prepared pairs (observations, memories, actions: those with values per step) over several rounds,
    kept as each round's block (an array or `CompactFrameStacks`, padded to its own longest clip) and read as the
    array of all the pairs, padded to the longest clip of all, as numpy gives its rows. Adding a round adds its block:
    joining the arrays would copy all the pairs labelled so far at each round, with a peak of about three times their
    memory (what earlyoom killed Atari runs on).
    """
    def __init__(self, blocks: list):
        self.blocks = list(blocks)
        self.starts = np.cumsum([0] + [len(block) for block in self.blocks])

    def appended(self, block) -> "PairBlocks":
        return PairBlocks(self.blocks + [block])

    @property
    def shape(self) -> tuple:
        return (int(self.starts[-1]), max(block.shape[1] for block in self.blocks)) + tuple(self.blocks[0].shape[2:])

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def dtype(self):
        return np.result_type(*[block.dtype for block in self.blocks])

    @property
    def nbytes(self) -> int:
        return sum(block.nbytes for block in self.blocks)

    def __len__(self) -> int:
        return int(self.starts[-1])

    def __getitem__(self, index) -> np.ndarray:
        """The rows at `index` (an int, a slice or an array of positions or booleans), padded to the longest clip."""
        rows = np.arange(len(self))[index]
        flat = np.atleast_1d(rows)
        out = np.zeros((len(flat),) + self.shape[1:], dtype=self.dtype)
        block_of = np.searchsorted(self.starts, flat, side='right') - 1
        for k in np.unique(block_of):
            where = np.flatnonzero(block_of == k)
            part = self.blocks[k][flat[where] - self.starts[k]]
            out[where, :part.shape[1]] = part
        return out[0] if np.ndim(rows) == 0 else out

    def full(self) -> np.ndarray:
        return self[:]

    def __array__(self, dtype=None, copy=None):
        whole = self.full()
        return whole if dtype is None else whole.astype(dtype)


def _concat_padded(a: np.ndarray, b: np.ndarray):
    # Pairs of two preparations, each padded to its own longest episode (axis 1). Arrays with values per step are
    # kept as blocks (`PairBlocks`); the others (labels, masks) are padded to the longer and stacked
    if isinstance(a, PairBlocks):
        return a.appended(b)
    if any(isinstance(x, CompactFrameStacks) for x in (a, b)) or a.ndim > 2:
        return PairBlocks([a, b])
    if a.ndim > 1 and a.shape[1] != b.shape[1]:
        length = max(a.shape[1], b.shape[1])
        a, b = (np.concatenate([x, np.zeros((x.shape[0], length - x.shape[1]) + x.shape[2:], dtype=x.dtype)], axis=1)
                for x in (a, b))
    return np.concatenate([a, b], axis=0)

# The label of an exact tie of a rational teacher (`teacher_labels`)
TIE_LABELS = dict(equal=0.5, first=0.0, second=1.0)

# The arrays of the prepared pairs (`prepare_pair_data`), by name: '<name>1_array' / '<name>2_array' for the two sides
PAIR_ARRAYS = ("obs", "acts", "mems", "mask")
NEXT_PAIR_ARRAYS = ("next_obs", "next_valid")

class PreferenceBuffer(BaseBuffer):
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
        int_rew_norm: int = 0,
        int_rew_clip: float = 0.0,
        int_rew_eps: float = 1e-8,
        gru_layers: int = 1,
        int_rew_momentum: Optional[float] = None,
        use_status_predictor: int = 0,
        synthetic_teacher: bool = True,
        with_next_obs: bool = False,
        ):
        if isinstance(observation_space, Dict):
            observation_space = list(observation_space.values())[0]
        super(PreferenceBuffer, self).__init__(
            buffer_size, observation_space, action_space, device, n_envs)
        self.int_rew_coef = int_rew_coef
        self.int_rew_norm = int_rew_norm
        self.int_rew_clip = int_rew_clip
        self.ext_rew_coef = ext_rew_coef
        self.ext_rew_pretrain_coef = ext_rew_pretrain_coef
        self.features_dim = features_dim
        self.dim_policy_traj = dim_policy_traj
        self.dim_model_traj = dim_model_traj
        self.int_rew_eps = int_rew_eps
        self.use_status_predictor = use_status_predictor
        self.gru_layers = gru_layers
        self.int_rew_momentum = int_rew_momentum
        self.int_rew_stats = RunningMeanStd(momentum=self.int_rew_momentum)
        self.synthetic_teacher = synthetic_teacher
        # Whether the pairs also carry each step's next observation (for transition-aware reward models)
        self.with_next_obs = with_next_obs

        self.generator_ready = False
        self.first_update = True
        self.reset()


    def reset(self):
        # Image observations are kept in uint8 while they arrive so (see `add`)
        self._allocate_observations(stored_obs_dtype(self.observation_space))
        self.last_policy_mems = np.zeros((self.buffer_size, self.n_envs, self.gru_layers, self.dim_policy_traj), dtype=np.float32)
        # self.last_model_mems = np.zeros((self.buffer_size, self.n_envs, self.gru_layers, self.dim_model_traj), dtype=np.float32)
        self.actions = np.zeros((self.buffer_size, self.n_envs, self.action_dim), dtype=np.float32)
        self.rewards = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
        self.intrinsic_rewards = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
        self.episode_starts = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
        self.episode_dones = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
        # Whether each step's next observation is its outcome (see `add`)
        self.next_valid = np.ones((self.buffer_size, self.n_envs), dtype=bool)
        if self.use_status_predictor:
            self.curr_key_status = np.zeros((self.buffer_size, self.n_envs), dtype=np.int32)
            self.curr_door_status = np.zeros((self.buffer_size, self.n_envs), dtype=np.int32)
            self.curr_target_dists = np.zeros((self.buffer_size, self.n_envs, 3), dtype=np.float32)
        # self.generator_ready = False
        # The episode index refers to positions in the arrays above, so it is cleared with them
        # (episode ids are local to the data collected since the last reset)
        self.episode_index_dict = {}
        self.next_episode_id = 0
        self.episode_ids = np.array([], dtype=np.int32)
        self.episode_index = np.empty((0, 2), dtype=np.int32)
        self.episode_envs = np.array([], dtype=np.int32)
        super(PreferenceBuffer, self).reset()
    

    def _allocate_observations(self, dtype) -> None:
        self.observations = np.zeros((self.buffer_size, self.n_envs) + self.obs_shape, dtype=dtype)
        self.new_observations = np.zeros((self.buffer_size, self.n_envs) + self.obs_shape, dtype=dtype)

    def _keep_observations_exact(self, obs: np.ndarray, new_obs: np.ndarray) -> None:
        """
        The uint8 stores hold uint8 observations exactly. Any other observation in an image space (MiniGrid's noisy
        images, the floats of a recorded clip) turns them to float32, in which every observation was kept before.
        """
        if self.observations.dtype != np.uint8 or (obs.dtype == np.uint8 and new_obs.dtype == np.uint8):
            return
        if self.pos == 0:
            self._allocate_observations(np.float32)
        else:
            self.observations = self.observations.astype(np.float32)
            self.new_observations = self.new_observations.astype(np.float32)

    def add(
        self,
        obs: np.ndarray,
        new_obs: np.ndarray,
        last_policy_mem: th.Tensor,
        last_model_mem: th.Tensor,
        action: np.ndarray,
        reward: np.ndarray,
        intrinsic_reward: np.ndarray,
        episode_start: np.ndarray,
        episode_done: np.ndarray,
        curr_key_status: Optional[np.ndarray],
        curr_door_status: Optional[np.ndarray],
        curr_target_dist: Optional[np.ndarray],
        next_valid: Optional[np.ndarray] = None,
    ) -> None:
        # `next_valid`: whether `new_obs` is the outcome of the step. By default, where the episode did not end: VecEnvs
        # return the next episode's reset observation after an episode ends
        if self.pos == self.buffer_size:
            raise ValueError(f"The preference buffer is full ({self.buffer_size} steps): "
                             "raise --preference_buffer_capacity, or --max_episode_steps")
        # Reshape needed when using multiple envs with discrete observations
        # as numpy cannot broadcast (n_discrete,) to (n_discrete, 1)
        if isinstance(self.observation_space, spaces.Discrete):
            obs = obs.reshape((self.n_envs,) + self.obs_shape)

        obs, new_obs = np.asarray(obs), np.asarray(new_obs)
        self._keep_observations_exact(obs, new_obs)
        self.observations[self.pos] = obs
        if self.with_next_obs:
            # (only a transition-aware reward model reads them: otherwise the rows are not written, and take no memory)
            self.new_observations[self.pos] = new_obs
        self.last_policy_mems[self.pos] = last_policy_mem.clone().cpu().numpy()
        # self.last_model_mems[self.pos] = last_model_mem.clone().cpu().numpy()
        self.actions[self.pos] = np.array(action).copy()
        self.rewards[self.pos] = np.array(reward).copy()
        self.intrinsic_rewards[self.pos] = np.array(intrinsic_reward).copy()
        self.episode_starts[self.pos] = np.array(episode_start).copy()
        self.episode_dones[self.pos] = np.array(episode_done).copy()
        if next_valid is None:
            next_valid = ~np.asarray(episode_done, dtype=bool)
        self.next_valid[self.pos] = np.array(next_valid, dtype=bool).copy()
        if self.use_status_predictor:
            self.curr_key_status[self.pos] = np.array(curr_key_status).copy()
            self.curr_door_status[self.pos] = np.array(curr_door_status).copy()
            self.curr_target_dists[self.pos] = np.array(curr_target_dist).copy()

        self.pos += 1
        if self.pos == self.buffer_size:
            self.full = True


    def add_traj(
        self,
        traj_obs: np.ndarray,
        traj_new_obs: np.ndarray,
        traj_last_policy_mems: np.ndarray,
        traj_actions: np.ndarray,
        traj_rewards: np.ndarray,
        traj_episode_starts: np.ndarray,
        traj_episode_dones: np.ndarray,
        traj_next_valid: Optional[np.ndarray] = None,
    ) -> None:
        n_traj = traj_obs.shape[0]
        if traj_next_valid is None:
            traj_next_valid = recorded_next_valid(traj_rewards, traj_episode_dones)
        for i in range(n_traj):
            self.add(
                obs=traj_obs[i],
                new_obs=traj_new_obs[i],
                last_policy_mem= th.as_tensor(traj_last_policy_mems[i], dtype=th.float32, device=self.device),
                last_model_mem= None, # placeholder
                action=traj_actions[i],
                reward=traj_rewards[i],
                intrinsic_reward=0.0, # placeholder
                episode_start=traj_episode_starts[i],
                episode_done=traj_episode_dones[i],
                curr_key_status=None, # placeholder
                curr_door_status=None, # placeholder
                curr_target_dist=None, # placeholder
                next_valid=traj_next_valid[i],
            )


    def add_clip(self, clip) -> None:
        """A recorded clip: the arrays of a trajectory file of `generate_trajectories.py` (traj_data/<name>.npz)."""
        self.add_traj(
            traj_obs=clip['last_obs'],
            traj_new_obs=clip['next_obs'],
            traj_last_policy_mems=clip['last_policy_mems'],
            traj_actions=clip['actions'],
            traj_rewards=clip['rewards'],
            traj_episode_starts=clip['episode_starts'],
            traj_episode_dones=clip['dones'],
            traj_next_valid=clip.get('next_valid'),
        )


    def get(self, batch_size: Optional[int] = None, shuffle: bool = True) -> Generator[PreferenceBufferSamples, None, None]:
        """
        Batches of the prepared pairs. With shuffle (training), the pairs are in a new random order at each call; without
        (validation), they are in their stored order and no numpy random number is drawn, so that every call yields
        the same batches.
        """
        num_generated_pairs = self.labels_array.shape[0]

        if batch_size is None:
            batch_size = min(num_generated_pairs // 4, 64) # 64 pairs per batch or 4 minibatches

        indices = np.random.permutation(num_generated_pairs) if shuffle else np.arange(num_generated_pairs)
        
        start_idx = 0
        end_idx = num_generated_pairs

        while start_idx < end_idx:
            # print(f'    Start_idx={start_idx}, end_idx={start_idx + batch_size}')
            yield self._get_samples(indices[start_idx:start_idx + batch_size])
            start_idx += batch_size


    def get_member_batches(self, batch_size: int, member_pairs: list) -> Generator[list, None, None]:
        """
        Batches of the prepared pairs when each ensemble member has its own: at each step a list with one batch per
        member. `member_pairs` holds each member's dataset, as positions in the pairs (repeated ones are drawn again
        within the epoch); each one is in a new random order at each call (B-Pref's permutation per member).
        """
        orders = [np.random.permutation(pairs) for pairs in member_pairs]
        for start_idx in range(0, len(orders[0]), batch_size):
            yield [self._get_samples(order[start_idx:start_idx + batch_size]) for order in orders]


    def _get_samples(self, batch_inds: np.ndarray) -> PreferenceBufferSamples:
        next1, next2 = {}, {}
        if self.with_next_obs:
            next1 = dict(next_obs=th.tensor(self.next_obs1_array[batch_inds], dtype=th.float32).to(self.device),
                         next_valid=th.tensor(self.next_valid1_array[batch_inds], dtype=th.bool).to(self.device))
            next2 = dict(next_obs=th.tensor(self.next_obs2_array[batch_inds], dtype=th.float32).to(self.device),
                         next_valid=th.tensor(self.next_valid2_array[batch_inds], dtype=th.bool).to(self.device))
        data1 = TrajectoryData( 
            curr_obs=th.tensor(self.obs1_array[batch_inds], dtype=th.float32).to(self.device),
            actions=th.tensor(self.acts1_array[batch_inds], dtype=th.float32).to(self.device),
            last_mems=th.tensor(self.mems1_array[batch_inds], dtype=th.float32).to(self.device),
            mask=th.tensor(self.mask1_array[batch_inds], dtype=th.bool).to(self.device),
            **next1,
        )

        data2 = TrajectoryData(
            curr_obs=th.tensor(self.obs2_array[batch_inds], dtype=th.float32).to(self.device),
            actions=th.tensor(self.acts2_array[batch_inds], dtype=th.float32).to(self.device),
            last_mems=th.tensor(self.mems2_array[batch_inds], dtype=th.float32).to(self.device),
            mask=th.tensor(self.mask2_array[batch_inds], dtype=th.bool).to(self.device),
            **next2,
        )

        labels = th.tensor(self.labels_array[batch_inds], dtype=th.float32).to(self.device)

        return PreferenceBufferSamples(data1=data1, data2=data2, labels=labels)


    def compute_intrinsic_rewards(self) -> None:
        # Normalize intrinsic rewards per rollout buffer
        self.int_rew_stats.update(self.intrinsic_rewards.reshape(-1))
        self.int_rew_mean = self.int_rew_stats.mean
        self.int_rew_std = self.int_rew_stats.std
        self.intrinsic_rewards = normalize_rewards(
            norm_type=self.int_rew_norm,
            rewards=self.intrinsic_rewards,
            mean=self.int_rew_mean,
            std=self.int_rew_std,
            eps=self.int_rew_eps,
        )

        # Rescale by IR coef
        self.intrinsic_rewards *= self.int_rew_coef

        # Clip after normalization
        if self.int_rew_clip > 0:
            self.intrinsic_rewards = np.clip(self.intrinsic_rewards, -self.int_rew_clip, self.int_rew_clip)

    
    def separate_episodes(self) -> None:
        """
        Identify complete episodes in the collected rollout buffer
        and record their indices for fast trajectory-level access.
        Discards incomplete episodes at the end of collection.
        """
        dones = self.episode_dones[:self.pos]  # (steps, envs)
        starts = self.episode_starts[:self.pos]
        n_steps, n_envs = dones.shape

        # Flatten into a single axis
        flat_dones = dones.reshape(-1)
        flat_starts = starts.reshape(-1)
        step_ids = np.repeat(np.arange(n_steps), n_envs)
        env_ids = np.tile(np.arange(n_envs), n_steps)
        
        # Filter all starts and dones with their env+step
        start_mask = flat_starts.astype(bool)
        done_mask = flat_dones.astype(bool)

        start_envs = env_ids[start_mask]
        start_steps = step_ids[start_mask]
        done_envs = env_ids[done_mask]
        done_steps = step_ids[done_mask]

        # Sort by environment then step
        start_order = np.lexsort((start_steps, start_envs))
        done_order = np.lexsort((done_steps, done_envs))

        start_envs = start_envs[start_order]
        start_steps = start_steps[start_order]
        done_envs = done_envs[done_order]
        done_steps = done_steps[done_order]

        self.episode_index_dict = getattr(self, "episode_index_dict", {})
        next_id = getattr(self, "next_episode_id", 0)
        new_episodes = []
        # Episodes indexed by an earlier call since the last reset keep their ids (they are not added again)
        indexed = {(v["env"], v["start"]) for v in self.episode_index_dict.values()}

        # Vectorized matching: first done after each start, within the same environment
        # (an env can have starts without dones, e.g. an episode still running when collection ended)
        for env_idx in np.unique(start_envs):
            starts_env = start_steps[start_envs == env_idx]
            dones_env = done_steps[done_envs == env_idx]
            if dones_env.size == 0:
                continue  # incomplete episode
            # For each start, find first done >= start (an episode of one step starts and ends on the same row)
            # Broadcasting comparison -> (n_starts, n_dones)
            after_mask = dones_env[None, :] >= starts_env[:, None]
            # Get index of first True per row (if any)
            first_done_idx = after_mask.argmax(axis=1)
            valid_mask = after_mask.any(axis=1)
            for s_idx, d_idx, valid in zip(starts_env, first_done_idx, valid_mask):
                if not valid or (int(env_idx), int(s_idx)) in indexed:
                    continue  # incomplete, or already indexed
                e_idx = dones_env[d_idx]
                self.episode_index_dict[next_id] = {
                    "env": int(env_idx),
                    "start": int(s_idx),
                    "end": int(e_idx) + 1,
                }
                next_id += 1
                new_episodes.append(next_id - 1)

        self.next_episode_id = next_id

        # Arrays for fast indexing, of every episode indexed since the last reset
        self.episode_ids = np.array(list(self.episode_index_dict.keys()), dtype=np.int32)
        self.episode_index = np.array([(v["start"], v["end"]) for v in self.episode_index_dict.values()],
                                      dtype=np.int32).reshape(-1, 2)
        self.episode_envs = np.array([v["env"] for v in self.episode_index_dict.values()], dtype=np.int32)
        return new_episodes


    def sample_queries(self, n_pairs: int, episode_length: int = 0, segment_length: int = 0) -> np.ndarray:
        """
        Queries for the teacher, drawn uniformly from the complete episodes separated since the last reset: (n, 2, 3),
        the (start, end, env) rows of the two sides of each pair. By default the sides are whole episodes
        (`uniform_pairs`: min(n_pairs, N (N - 1) / 2) distinct pairs). With episode_length, they are cut to their first
        episode_length steps (a common start, as the clips the recorder cuts). With segment_length they are B-Pref's
        segments (`uniform_segment_pairs`, `segment_starts`): a random window of an episode each, and no pair twice.
        An episode shorter than the length stays whole (B-Pref's episodes all have one length, so it has no such case;
        here successes end early), so two sides can still differ in length. The other strategies select among such
        queries (`RewardModelTrainer._query_pairs`).
        """
        if not hasattr(self, "episode_index"):
            raise RuntimeError("Episodes have not been separated yet. Call separate_episodes() first.")

        n_episodes = len(self.episode_index)
        if n_episodes < 2:
            raise RuntimeError(f"Not enough episodes to create pairs: {n_episodes}")
        episodes = np.array([self._episode_slice(i) for i in self.episode_ids], dtype=np.int64)
        if segment_length:
            return self._segment_queries(episodes, n_pairs, segment_length)
        queries = episodes[uniform_pairs(self.episode_ids, n_pairs)]
        if episode_length:
            queries[..., 1] = np.minimum(queries[..., 0] + episode_length, queries[..., 1])
        return queries

    def _segment_queries(self, episodes: np.ndarray, n_pairs: int, length: int, draws: int = 20) -> np.ndarray:
        # B-Pref's segment queries, without repeated pairs (`distinct_queries`): drawn again until there are n_pairs,
        # or fewer if the episodes have too few distinct windows
        queries = np.empty((0, 2, 3), dtype=np.int64)
        for _ in range(draws):
            drawn = episodes[uniform_segment_pairs(self.episode_ids, n_pairs)]
            starts = segment_starts(drawn[..., 0].ravel(), drawn[..., 1].ravel(), length).reshape(drawn.shape[:2])
            drawn[..., 1] = np.minimum(starts + length, drawn[..., 1])
            drawn[..., 0] = starts
            queries = distinct_queries(np.concatenate([queries, drawn]))
            if len(queries) >= n_pairs:
                break
        return queries[:n_pairs]

    def _episode_slice(self, episode_id):
        # The rows and env of a complete episode of the collected data
        start, end = self.episode_index[episode_id]
        env = self.episode_envs[episode_id]
        self._check_episode_slice(episode_id, start, end, env)
        return start, end, env

    def _episode_arrays(self, episodes, with_obs: bool = True) -> dict:
        """
        The data of episodes given as (start, end, env) slices, each padded to the longest: observations (not with
        `with_obs` False), actions, last policy memories, rewards and the mask of the episodes' steps, and with
        `with_next_obs` the next observations and whether they are the steps' outcomes (False at the padding).
        """
        out = {}
        obs_dtype = self.observations.dtype
        if with_obs:
            out["obs"], _ = pad_to_max_length([self.observations[s:e, env] for s, e, env in episodes], dtype=obs_dtype)
        out["acts"], _ = pad_to_max_length([self.actions[s:e, env] for s, e, env in episodes])
        out["mems"], _ = pad_to_max_length([self.last_policy_mems[s:e, env] for s, e, env in episodes])
        out["rewards"], out["mask"] = pad_to_max_length([self.rewards[s:e, env] for s, e, env in episodes])
        if self.with_next_obs:
            out["next_obs"], _ = pad_to_max_length([self.new_observations[s:e, env] for s, e, env in episodes],
                                                   dtype=obs_dtype)
            out["next_valid"] = pad_to_max_length([self.next_valid[s:e, env] for s, e, env in episodes])[0].astype(bool)
        return out

    def _side_observations(self, episodes):
        """
        The observations of one side of the pairs, (start, end, env) slices: kept compact for the clips of a
        frame-stacked env (`CompactFrameStacks`), otherwise padded to the longest (as `_episode_arrays`).
        """
        clips = [self.observations[s:e, env] for s, e, env in episodes]
        compact = CompactFrameStacks.from_clips(clips)
        return compact if compact is not None else pad_to_max_length(clips, dtype=self.observations.dtype)[0]

    def slice_data(self, slices) -> TrajectoryData:
        """(start, end, env) slices of the collected data as one side of the pairs (padded to the longest), to score them."""
        arrays = self._episode_arrays([tuple(row) for row in slices])
        def tensor(x, dtype):
            return th.tensor(x, dtype=dtype).to(self.device)
        nexts = dict(next_obs=tensor(arrays["next_obs"], th.float32),
                     next_valid=tensor(arrays["next_valid"], th.bool)) if self.with_next_obs else {}
        return TrajectoryData(curr_obs=tensor(arrays["obs"], th.float32), actions=tensor(arrays["acts"], th.float32),
                              last_mems=tensor(arrays["mems"], th.float32), mask=tensor(arrays["mask"], th.bool),
                              **nexts)

    def episode_returns(self) -> np.ndarray:
        """The true return of each episode separated since the last reset."""
        return np.array([self.rewards[s:e, env].sum() for s, e, env in map(self._episode_slice, self.episode_ids)],
                        dtype=float)

    def slice_features(self, slices, kind: str = "mean", length: int = 0) -> np.ndarray:
        """
        A fixed-size description of each (start, end, env) slice, for KCenter: its mean observation, at any length, or
        with kind 'states' its observations flattened and zero-padded to `length` steps (B-Pref's states).
        """
        if kind == "mean":
            return np.stack([mean_observation(self.observations[s:e, env]) for s, e, env in slices])
        arrays = [self.observations[s:e, env].reshape(e - s, -1).astype(np.float32) for s, e, env in slices]
        return np.stack([np.pad(a, ((0, length - len(a)), (0, 0))).reshape(-1) for a in arrays])

    def pair_features(self, kind: str = "mean", length: int = 0) -> np.ndarray:
        """The prepared pairs' features (KCenter): those of their two sides (`slice_features`), joined."""
        def mean_obs(obs, mask):
            flat = obs.reshape(obs.shape[0], obs.shape[1], -1)
            # (summed in float32, as when the observations were stored in it)
            return ((flat * mask[..., None]).sum(axis=1, dtype=np.float32)
                    / np.maximum(mask.sum(axis=1, keepdims=True), 1))

        def states(obs, mask):
            flat = (obs * mask.reshape(mask.shape + (1,) * (obs.ndim - 2))).reshape(obs.shape[0], obs.shape[1], -1)
            flat = flat.astype(np.float32, copy=False)
            return np.pad(flat, ((0, 0), (0, length - flat.shape[1]), (0, 0))).reshape(obs.shape[0], -1)
        features = mean_obs if kind == "mean" else states
        if not self.num_pairs:
            return np.empty((0, 2 * int(np.prod(self.obs_shape)) * (1 if kind == "mean" else length)))

        def side_features(obs, mask):
            if isinstance(obs, (CompactFrameStacks, PairBlocks)):
                # (rebuilt a few clips at a time: the features of a clip do not depend on the others)
                return np.concatenate([features(obs[i:i + 64], mask[i:i + 64]) for i in range(0, len(obs), 64)])
            return features(obs, mask)
        return np.concatenate([side_features(self.obs1_array, self.mask1_array),
                               side_features(self.obs2_array, self.mask2_array)], axis=1)

    @property
    def num_pairs(self) -> int:
        """The number of prepared pairs (`prepare_pair_data`)."""
        return len(self.labels_array) if getattr(self, "labels_array", None) is not None else 0

    def clear_pairs(self) -> None:
        """Drops the prepared pairs (`reset` keeps them, so that they can be accumulated over rounds)."""
        for name in PAIR_ARRAYS + NEXT_PAIR_ARRAYS:
            for side in (1, 2):
                if hasattr(self, f"{name}{side}_array"):
                    delattr(self, f"{name}{side}_array")
        self.labels_array = None


    def _check_episode_slice(self, episode_id, start, end, env) -> None:
        # Each indexed slice must hold exactly one complete episode of the collected data
        upper_bound = self.buffer_size if self.full else self.pos
        if not (0 <= start < end <= upper_bound) or not self.episode_starts[start, env] \
                or not self.episode_dones[end - 1, env]:
            raise ValueError(f"Episode {episode_id} indexes rows [{start}, {end}) of env {env}, which do not hold "
                             f"a complete collected episode (collected rows: {upper_bound})")

    def prepare_pair_data(self,
        pair_indices: Optional[np.ndarray] = None,
        pair_mask: Optional[np.ndarray] = None,
        pair_labels: Optional[np.ndarray] = None,
        teacher: Optional[dict] = None,
        debug: bool = False,
        accumulate: bool = False,
        queries: Optional[np.ndarray] = None,
        ) -> int:
        """
        For each pair of episode indices, or of slices of them (`queries`, see `sample_queries`), extract the data
        (observations, actions, last policy mems, rewards) and pad them to the maximum length in the batch.
        Then, generate preference labels using either a synthetic teacher model or real preferences. The synthetic
        teacher labels the pairs not labelled in `pair_labels` (-1, or all without it) and may skip some
        (`teacher_labels`), which are left out.
        With `accumulate`, the pairs are added to those prepared before (B-Pref's dataset of preferences, kept over the
        reward-learning rounds: `reset` does not clear it), otherwise they replace them. Returns the number of pairs
        added.
        """
        # --- The episodes of each pair ---
        if queries is not None:
            sides = [(tuple(side1), tuple(side2)) for side1, side2 in np.asarray(queries).reshape(-1, 2, 3)]
            pair_ids = np.arange(len(sides))
        else:
            pair_ids = np.asarray(pair_indices, dtype=int).reshape(-1, 2)
            sides = [(self._episode_slice(idx1), self._episode_slice(idx2)) for idx1, idx2 in pair_ids]

        if self.synthetic_teacher:
            if not len(pair_ids):
                return 0
            r_t_1, mask1 = pad_to_max_length([self.rewards[s:e, env] for (s, e, env), _ in sides])
            r_t_2, mask2 = pad_to_max_length([self.rewards[s:e, env] for _, (s, e, env) in sides])
            labels = (np.full(len(pair_ids), -1, dtype=float) if pair_labels is None
                      else np.asarray(pair_labels, dtype=float).copy())
            # --- Generate synthetic preferences only for unlabeled pairs ---
            keep, labels = self._generate_synthetic_preferences(pair_ids, r_t_1, r_t_2, mask1, mask2, labels, teacher,
                                                                debug=debug)
            sides = [side for side, kept in zip(sides, keep) if kept]
            labels = labels[keep]
            if not sides:
                if not accumulate:
                    self.clear_pairs()
                return 0
        else:
            # If pairs_mask has any False value which means invalid pairs (label=-1), raise an error since we cannot train on them
            if pair_mask is not None and not pair_mask.all():
                raise ValueError("Invalid pairs found in the preference data.")
            if not len(pair_ids):
                # No pairs (a validation split of a few labelled pairs can have none): as the synthetic teacher's,
                # the buffer is left without pairs, and `RewardModelTrainer.train` keeps the last epoch's model
                if not accumulate:
                    self.clear_pairs()
                return 0
            labels = pair_labels

        # Pad each side to its longest episode (the arrays are new ones, not views of the collected data)
        episodes1, episodes2 = [episode for episode, _ in sides], [episode for _, episode in sides]
        side1 = self._episode_arrays(episodes1, with_obs=False)
        side2 = self._episode_arrays(episodes2, with_obs=False)
        new = {"labels_array": labels.copy()}
        for name in PAIR_ARRAYS + (NEXT_PAIR_ARRAYS if self.with_next_obs else ()):
            if name != "obs":
                # (padding steps are not valid next observations either, nor steps of the episodes: see the masks)
                new[f"{name}1_array"], new[f"{name}2_array"] = side1[name], side2[name]
        # Clips of a frame-stacked env are kept without their repeated frames (`CompactFrameStacks`)
        new["obs1_array"], new["obs2_array"] = self._side_observations(episodes1), self._side_observations(episodes2)
        if accumulate and self.num_pairs:
            new = {key: _concat_padded(getattr(self, key), value) for key, value in new.items()}
        for key, value in new.items():
            setattr(self, key, value)
        return len(labels)


    def _generate_synthetic_preferences(self, pair_ids, r_t_1, r_t_2, mask1, mask2, labels, teacher: dict, debug: bool=False):
        """
        Labels the pairs not labelled yet (label -1) with the synthetic teacher, B-Pref's SimTeacher
        (`teacher_labels`): its rationality beta, myopic discount gamma, mistakes eps_mistake, and its thresholds
        thres_skip and thres_equal for skipping a pair and for equally preferable pairs. Returns which pairs to keep
        (not those it skips) and all the pairs' labels.
        """
        labels = np.array(labels, dtype=float)
        keep = np.ones(len(labels), dtype=bool)
        todo = labels == -1
        if todo.any():
            r1, r2, m1, m2 = r_t_1[todo], r_t_2[todo], mask1[todo], mask2[todo]
            keep[todo], labels[todo] = teacher_labels(r1.sum(axis=1), r2.sum(axis=1),
                                                      myopic_returns(r1, m1, teacher["gamma"]),
                                                      myopic_returns(r2, m2, teacher["gamma"]), teacher)

        # --- Sanity checks ---
        if debug:
            print("\n[Sanity Check — Synthetic Preferences]")
            print(f"{todo.sum()} pairs labelled by the teacher, {(~keep).sum()} skipped, "
                  f"{(labels[keep & todo] == 0.5).sum()} equally preferable (0.5)")
            print(f"r_t_1 shape: {np.shape(r_t_1)}, r_t_2 shape: {np.shape(r_t_2)}")
            print(f"Valid steps per episode: r_t_1 mean={mask1.sum(axis=1).mean():.1f}, "
                  f"r_t_2 mean={mask2.sum(axis=1).mean():.1f}")
            for name, arr in [("r_t_1", r_t_1), ("r_t_2", r_t_2)]:
                if np.isnan(arr).any():
                    print(f"⚠️ Warning: {name} contains NaN values")
                print(f"{name} min={arr.min():.3f}, max={arr.max():.3f}, mean={arr.mean():.3f}")
            unique_labels, counts = np.unique(labels[keep], return_counts=True)
            print("Label distribution:")
            for lbl, cnt in zip(unique_labels, counts):
                print(f"  Label {lbl}: {cnt} ({100*cnt/max(keep.sum(), 1):.1f}%)")
        return keep, labels

    def print_memory_footprint(self, name: Optional[str] = None) -> None:
        """Calculates and prints the RAM and VRAM usage of the object's arrays/tensors."""
        ram_bytes = 0
        vram_bytes = 0
        
        # vars(self) gets a dictionary of all the object's attributes
        for item in vars(self).values():
            if isinstance(item, th.Tensor):
                mem = item.element_size() * item.nelement()
                if item.is_cuda:
                    vram_bytes += mem
                else:
                    ram_bytes += mem
                    
            elif isinstance(item, (np.ndarray, CompactFrameStacks, PairBlocks)):
                ram_bytes += item.nbytes
                
        ram_mb = ram_bytes / (1024 ** 2)
        vram_mb = vram_bytes / (1024 ** 2)
        
        # self.__class__.__name__ automatically prints the actual name of your class
        print(f"[{name or self.__class__.__name__}] Memory] RAM: {ram_mb:.2f} MB | GPU VRAM: {vram_mb:.2f} MB")
        
        return ram_mb, vram_mb


    def free_space(self):
        del self.observations
        del self.new_observations
        del self.last_policy_mems
        # del self.last_model_mems
        del self.actions
        del self.rewards
        del self.intrinsic_rewards
        del self.episode_starts
        del self.episode_dones
        del self.next_valid
        if self.use_status_predictor:
            del self.curr_key_status
            del self.curr_door_status
            del self.curr_target_dists
        self.episode_ids
        self.episode_index
        self.episode_envs