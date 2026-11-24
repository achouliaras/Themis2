import glob
import os

import numpy as np
import pandas as pd
from stable_baselines3.common.save_util import load_from_zip_file

from src.algo.algo_utils import get_trainer_class
from src.algo.buffers.preference_buffer import PreferenceBuffer, mean_observation, preference_buffer_bytes
from src.algo.reward_models.rm_trainer import RewardModelTrainer, check_synthetic_options, select_queries
from src.algo.reward_models.sampling_strategies.bpref import uniform_pairs

# -------------------------------------------------------------------------------------------------------------------
# --- B-Pref's query selection for the human pipeline (video_pipeline.py --sampling_strategy) ---
# -------------------------------------------------------------------------------------------------------------------
# The synthetic teacher's six strategies (bpref.py, `select_queries`) on the recorded clips, by their names in
# video_pipeline.py: B-Pref's Uniform is BPrefUniform there, apart from the pipeline's own Uniform (`UniformSampling`,
# which pairs every new clip). Each maps to the synthetic teacher's name.
HUMAN_STRATEGIES = {
    "BPrefUniform": "Uniform",
    "Entropy": "Entropy",
    "Disagreement": "Disagreement",
    "KCenter": "KCenter",
    "KCenterEntropy": "KCenterEntropy",
    "KCenterDisagreement": "KCenterDisagreement",
}
# The labels a reward model trains on (`RewardModelTrainer.load_preference_data`): the labelled pairs of KCenter
LABELS = ("Left", "Right", "Equal")


def labelled_pairs(preferences_csv) -> list:
    """The (left, right, label) of each row of the preferences CSV (none when it is missing or empty)."""
    if not os.path.exists(preferences_csv) or os.path.getsize(preferences_csv) == 0:
        return []
    rows = pd.read_csv(preferences_csv, usecols=['filename', 'label'])
    names = rows['filename'].str.replace('.mp4', '', regex=False).str.split('__')
    return [(pair[0], pair[1], label) for pair, label in zip(names, rows['label']) if len(pair) == 2]


def draw_pairs(clips, n_pairs: int, asked=frozenset()) -> np.ndarray:
    """
    n_pairs distinct pairs of the clips drawn uniformly (B-Pref's uniform sampling, `uniform_pairs`), none of them
    asked before in either order (`asked`: frozensets of two clips), or all that are left: (n, 2) clip names.
    """
    clips = np.asarray(clips)
    present = set(clips.tolist())
    n_asked = sum(1 for pair in asked if pair <= present)
    pairs = uniform_pairs(clips, n_pairs + n_asked)
    keep = np.array([frozenset(pair) not in asked for pair in pairs.tolist()], dtype=bool)
    return pairs[keep][:n_pairs]


def clip_path(traj_dir: str, name: str) -> str:
    """A clip's trajectory file (`generate_trajectories.py`: traj_data/<name>.npz)."""
    path = os.path.join(traj_dir, f"{name}.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Trajectory file of clip {name} not found at {path}")
    return path


def load_clip(traj_dir: str, name: str) -> dict:
    """The arrays of a clip's trajectory file."""
    with np.load(clip_path(traj_dir, name)) as data:
        return {key: data[key] for key in data.files}


def clip_features(traj_dir: str, names) -> np.ndarray:
    """Each clip's KCenter features: its mean observation, as `PreferenceBuffer.slice_features` (names, features)."""
    return np.stack([mean_observation(np.asarray(load_clip(traj_dir, name)['last_obs'], dtype=np.float32))
                     for name in names])


def latest_checkpoint(patterns, exclude=()):
    # The most recent file of the patterns (as the scripts pick their checkpoints), but those in `exclude`; None
    # without any
    exclude = {os.path.normpath(path) for path in exclude}
    paths = [path for pattern in patterns for path in glob.glob(pattern) if os.path.normpath(path) not in exclude]
    return max(paths, key=os.path.getmtime) if paths else None


def reward_model_checkpoint(rm_dir: str, exclude=()):
    """The latest reward model of a run's log dir (reward_models/reward_model_*), but those in `exclude`; None without
    any. As train.py's human branch picks it, and train_rm.py --rm_retrain=continue starts from it."""
    return latest_checkpoint([os.path.join(rm_dir, 'reward_models', 'reward_model_*')], exclude)


def load_reward_model(rm_dir: str, device="cpu") -> RewardModelTrainer:
    """
    The latest reward model of a run's log dir (reward_models/reward_model_*, as train.py's human branch picks it), to
    score clips. It loads with the policy of the run's latest RL checkpoint (train_models/train_model_* or
    pretrain_model_*), whose sizes it takes (and its networks, with --rm_init_from_rl); the clips carry the agent's
    memories, so the policy is not run. Its own preference buffer is left at one step: the clips go to buffers of their
    own (`clip_member_returns`).
    """
    rm_path = reward_model_checkpoint(rm_dir)
    if rm_path is None:
        raise FileNotFoundError(f"No reward model in {os.path.join(rm_dir, 'reward_models')}: train one on the labels "
                                f"so far (train_rm.py), or point --rm_dir at the run that has it")
    rl_path = latest_checkpoint([os.path.join(rm_dir, 'train_models', 'train_model_*'),
                                 os.path.join(rm_dir, 'pretrain_model_*')])
    if rl_path is None:
        raise FileNotFoundError(f"No RL checkpoint (train_models/train_model_* or pretrain_model_*) in {rm_dir}, which "
                                f"the reward model needs to load")
    data, _, _ = load_from_zip_file(rl_path, device=device)
    trainer_class = get_trainer_class(data["policy_class"])
    # No training here, so a minimal replay buffer is allocated (SAC)
    extra = dict(buffer_size=1) if "buffer_size" in data else {}
    rl_model = trainer_class.load(rl_path, env=None, device=device, **extra)
    r_model = RewardModelTrainer.load(rm_path, env=None, device=device, rl_policy=rl_model.policy,
                                      preference_buffer_capacity=1, max_episode_steps=1, n_envs=1)
    r_model.rm_path = rm_path
    return r_model


def clip_member_returns(r_model: RewardModelTrainer, traj_dir: str, names, max_buffer_bytes: int = 2**30) -> np.ndarray:
    """
    Each ensemble member's return of each whole clip (members, names), as the synthetic teacher scores its queries
    (`RewardModelTrainer._slice_member_returns`). The clips are read into buffers of at most about max_buffer_bytes
    (or one clip), each as `load_preference_data` reads them.
    """
    rl_policy = r_model.rl_policy
    with_next_obs = getattr(r_model.policy, 'transition', False)

    def buffer_bytes(rows):
        return preference_buffer_bytes(rows, r_model.observation_space, r_model.action_space, 1,
                                       rl_policy.dim_policy_features, rl_policy.gru_layers, 0)
    lengths = []
    for name in names:
        with np.load(clip_path(traj_dir, name)) as data:
            lengths.append(len(data['actions']))
    chunks, chunk = [], []
    for i, length in enumerate(lengths):
        if chunk and buffer_bytes(sum(lengths[j] for j in chunk) + length) > max_buffer_bytes:
            chunks.append(chunk)
            chunk = []
        chunk.append(i)
    chunks.append(chunk)

    returns = []
    for chunk in chunks:
        buffer = PreferenceBuffer(sum(lengths[i] for i in chunk), r_model.observation_space, r_model.action_space,
                                  r_model.device, n_envs=1, features_dim=rl_policy.features_dim,
                                  dim_policy_traj=rl_policy.dim_policy_features,
                                  dim_model_traj=rl_policy.dim_model_features, gru_layers=rl_policy.gru_layers,
                                  synthetic_teacher=False, with_next_obs=with_next_obs)
        for i in chunk:
            buffer.add_clip(load_clip(traj_dir, names[i]))
        buffer.separate_episodes()
        if len(buffer.episode_ids) != len(chunk):
            raise ValueError(f"Expected one complete episode per trajectory file ({len(chunk)}), but found "
                             f"{len(buffer.episode_ids)} in {traj_dir}")
        slices = np.array([buffer._episode_slice(i) for i in buffer.episode_ids], dtype=np.int64)
        returns.append(r_model._slice_member_returns(buffer, slices))
    return np.concatenate(returns, axis=1)


class BPrefSampling:
    """
    B-Pref's query selection (Lee et al. 2021, App. C) for the human pipeline: the synthetic teacher's six strategies
    (HUMAN_STRATEGIES) on the recorded clips, pair_num pairs per iteration. The pairs are of the iteration's new clips,
    none of them in the preferences CSV in either order. BPrefUniform draws them uniformly (`draw_pairs`); the others
    draw query_candidates x pair_num pairs so and keep pair_num of them (`select_queries`): by the member returns of
    the latest reward model of `rm_dir` (Entropy, Disagreement and their KCenter hybrids), or by the clips' mean
    observations (KCenter, which needs no reward model, against the labelled pairs of the CSV whose clips are in
    traj_data/). As the synthetic teacher's first round, the first iteration (curr_iter 0) is uniform whatever the
    strategy: no reward model has trained and nothing is labelled. A reward model the strategy cannot use is refused
    when it is loaded, before any pair is drawn.
    """
    def __init__(self, traj_ids, new_episodes, strategy: str, n_pairs: int, preferences_csv, rm_dir: str,
                 curr_iter: int = 0, query_candidates: int = 10, device="cpu", **kwargs):
        if strategy not in HUMAN_STRATEGIES:
            raise ValueError(f"Unknown B-Pref sampling strategy '{strategy}': one of {', '.join(HUMAN_STRATEGIES)}")
        if n_pairs < 1 or query_candidates < 1:
            raise ValueError(f"pair_num and query_candidates must be at least 1, not {n_pairs} and {query_candidates}")
        self.traj_ids = traj_ids
        self.new_episodes = new_episodes
        self.strategy = HUMAN_STRATEGIES[strategy]
        self.n_pairs = n_pairs
        self.preferences_csv = preferences_csv
        self.rm_dir = rm_dir
        self.curr_iter = curr_iter
        self.round_number = kwargs.get("round_number", 0)
        self.query_candidates = query_candidates
        # (uniform until the reward model has trained)
        self.uniform = self.strategy == "Uniform" or curr_iter == 0
        self.r_model = None
        if not self.uniform and self.strategy != "KCenter":
            self.r_model = load_reward_model(rm_dir, device)
            policy = self.r_model.policy
            check_synthetic_options(self.strategy, getattr(policy, 'member_loss', False),
                                    ensemble_size=policy.ensemble_size)

    def _select(self, candidates: np.ndarray, labelled: list, traj_dir: str) -> np.ndarray:
        # The strategy's pick among the candidate pairs of clip names: the clips are scored once each
        names = sorted(set(candidates.ravel().tolist()))
        index = {name: i for i, name in enumerate(names)}
        sides = np.vectorize(index.__getitem__, otypes=[int])(candidates)
        returns = features = labelled_features = None
        if self.r_model is not None:
            returns = clip_member_returns(self.r_model, traj_dir, names)
        if "KCenter" in self.strategy:
            features = clip_features(traj_dir, names)
            pairs = [(left, right) for left, right, label in labelled if label in LABELS]
            known = [pair for pair in pairs
                     if all(os.path.exists(os.path.join(traj_dir, f"{name}.npz")) for name in pair)]
            if len(known) < len(pairs):
                print(f"Warning: KCenter leaves out {len(pairs) - len(known)} labelled pairs with clips missing from "
                      f"{traj_dir}")
            labelled_names = sorted({name for pair in known for name in pair})
            labelled_index = {name: i for i, name in enumerate(labelled_names)}
            side_features = clip_features(traj_dir, labelled_names) if known else np.empty((0, features.shape[1]))
            labelled_features = np.array([np.concatenate([side_features[labelled_index[left]],
                                                          side_features[labelled_index[right]]])
                                          for left, right in known]).reshape(len(known), 2 * features.shape[1])
        member_loss = getattr(self.r_model.policy, 'member_loss', False) if self.r_model is not None else False
        return select_queries(self.strategy, sides, self.n_pairs,
                              member_returns_of=lambda items: returns[:, items],
                              features_of=lambda items: features[items],
                              labelled_features=labelled_features, member_loss=member_loss)

    def get_all_pairs(self, input_dir: str, traj_ids: list, new_episodes: list, *args, **kwargs) -> list:
        """
        The iteration's pairs, (left, right) clip names. The clips' trajectory files are in traj_data/, next to the
        video folder (`input_dir`).
        """
        traj_dir = os.path.join(os.path.dirname(os.path.normpath(input_dir)), "traj_data")
        labelled = labelled_pairs(self.preferences_csv)
        asked = {frozenset((left, right)) for left, right, _ in labelled if left != right}
        clips = sorted(new_episodes)
        n_draw = self.n_pairs if self.uniform else self.query_candidates * self.n_pairs
        candidates = draw_pairs(clips, n_draw, asked)
        if self.uniform or len(candidates) <= self.n_pairs:
            pairs = candidates[:self.n_pairs]
        else:
            pairs = candidates[self._select(candidates, labelled, traj_dir)]
        queried_by = "Uniform" if self.uniform else self.strategy
        source = f", reward model {self.r_model.rm_path}" if self.r_model is not None else ""
        print(f"B-Pref sampling: {len(pairs)} pairs of {len(clips)} new clips ({queried_by}, among {len(candidates)} "
              f"candidates{source})")
        return [tuple(pair) for pair in pairs.tolist()]
