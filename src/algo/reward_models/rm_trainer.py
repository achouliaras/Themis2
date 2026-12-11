import os
import re
import copy
import hashlib
import warnings
import gymnasium as gym
import numpy as np
import pandas as pd
import time
import torch as th
import wandb
from minigrid.core.world_object import Key, Door, Goal
from src.algo.buffers.preference_buffer import PreferenceBuffer, TIE_LABELS, preference_buffer_bytes, rl_next_inputs
from src.algo.reward_models.mlp_ensemble import MLPEnsemble, check_ensemble_design
from src.algo.reward_models.sampling_strategies.bpref import KCENTER_FEATURES, MEMBER_STRATEGIES, SYNTHETIC_STRATEGIES, \
    select_pairs
from src.env.subproc_vec_env import set_obs_options, obs_options_changed
from src.utils.loggers import StatisticsLogger, LocalLogger, episode_mean
from src.utils.common_func import env_actions, set_random_seed
from src.utils.enum_types import ModelType, EnvSrc

from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.save_util import load_from_zip_file
from stable_baselines3.common.type_aliases import GymEnv, MaybeCallback, Schedule
from stable_baselines3.common.utils import obs_as_tensor, safe_mean
from stable_baselines3.common.vec_env import VecEnv

from typing import Any, Dict, Iterable, Optional, Type, Union

# The synthetic teacher's options (train.py's --teacher_* options) and their defaults: B-Pref's SimTeacher (Alg. 1) as a
# rational teacher (beta <= 0), not myopic (gamma 1), without mistakes, skipping (eps_skip 0) or adaptive equal
# threshold (eps_equal 0), with a fixed equal threshold of 0.01 (B-Pref's Oracle has none: thres_equal 0) and exact ties
# equally preferable; on whole episodes (teacher_episode_length: their first steps; teacher_segment_length: B-Pref's
# random segments)
TEACHER_DEFAULTS = dict(teacher_beta=-1.0, teacher_gamma=1.0, teacher_eps_mistake=0.0, teacher_eps_skip=0.0,
                        teacher_eps_equal=0.0, teacher_thres_equal=0.01, teacher_tie="equal",
                        teacher_episode_length=0, teacher_segment_length=0)


def synthetic_teacher(config: Optional[dict] = None) -> dict:
    """The simulated teacher of the options given (TEACHER_DEFAULTS for the others); raises for values it cannot take."""
    config = dict(config or {})
    unknown = set(config) - set(TEACHER_DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown synthetic teacher options {sorted(unknown)}: {sorted(TEACHER_DEFAULTS)}")
    config = {**TEACHER_DEFAULTS, **config}
    if not 0 < config["teacher_gamma"] <= 1:
        raise ValueError(f"teacher_gamma must be in (0, 1], not {config['teacher_gamma']}")
    for key in ("teacher_eps_mistake", "teacher_eps_skip", "teacher_eps_equal"):
        if not 0 <= config[key] <= 1:
            raise ValueError(f"{key} must be in [0, 1], not {config[key]}")
    if config["teacher_tie"] not in TIE_LABELS:
        raise ValueError(f"teacher_tie must be one of {list(TIE_LABELS)}, not '{config['teacher_tie']}'")
    for key in ("teacher_episode_length", "teacher_segment_length"):
        # (a pair of one-step sides alone in a batch would leave the normalisation layers one row)
        if config[key] < 0 or config[key] == 1:
            raise ValueError(f"{key} must be 0 (off) or at least 2, not {config[key]}")
    # thres_skip and an adaptive thres_equal are set per round (`RewardModelTrainer.set_teacher_thresholds`)
    return {
        "beta": config["teacher_beta"],
        "gamma": config["teacher_gamma"],
        "eps_mistake": config["teacher_eps_mistake"],
        "eps_skip": config["teacher_eps_skip"],
        "eps_equal": config["teacher_eps_equal"],
        "thres_equal": config["teacher_thres_equal"],
        "thres_skip": 0.0,
        "tie": config["teacher_tie"],
        "episode_length": config["teacher_episode_length"],
        "segment_length": config["teacher_segment_length"],
    }


def validation_ratio(episode_num: int) -> float:
    # The validation episodes of a round, as a share of its training episodes
    return 0.125 if episode_num > 100 else 0.25


def check_round_options(episode_num: int, pair_num: int, preference_buffer_capacity: int, query_candidates: int = 1,
                        max_feedback: int = 0, init_pair_num: int = 0, init_reward_epochs: int = 0,
                        reward_learning_decay: int = 0) -> None:
    """Raises for sizes of a reward-learning round, or of the rounds' schedule, that cannot work."""
    if episode_num <= 0:
        raise ValueError(f"episode_num must be greater than 0, not {episode_num}")
    if episode_num > preference_buffer_capacity:
        raise ValueError(f"episode_num ({episode_num}) must not exceed preference_buffer_capacity "
                         f"({preference_buffer_capacity})")
    if episode_num * validation_ratio(episode_num) < 2:
        raise ValueError(f"episode_num {episode_num} leaves fewer than 2 episodes for validation")
    if pair_num < 1 or query_candidates < 1 or max_feedback < 0:
        raise ValueError(f"pair_num and query_candidates must be at least 1 and max_feedback not negative, not "
                         f"{pair_num}, {query_candidates} and {max_feedback}")
    if init_pair_num < 0 or init_reward_epochs < 0 or reward_learning_decay < 0:
        raise ValueError(f"init_pair_num, init_reward_epochs and reward_learning_decay must not be negative, not "
                         f"{init_pair_num}, {init_reward_epochs} and {reward_learning_decay}")
    if reward_learning_decay and not max_feedback:
        raise ValueError("--reward_learning_decay spreads the rounds that spend a budget of queries over the run: "
                         "set --max_feedback")


def check_synthetic_options(sampling_strategy: str, member_loss: bool, kcenter_features: str = "mean",
                            episode_length: int = 0, segment_length: int = 0, own_memories: bool = False,
                            ensemble_size: int = 3) -> None:
    """Raises for options of the synthetic teacher's queries that it does not have or that do not go together."""
    if episode_length and segment_length:
        raise ValueError("Set one of --teacher_episode_length (a common start) and --teacher_segment_length (random "
                         "segments), not both")
    if segment_length and own_memories:
        raise ValueError("Random segments start inside episodes, but a reward model's own memories start from the "
                         "episode start (--teacher_episode_length keeps the common start)")
    if kcenter_features not in KCENTER_FEATURES:
        raise ValueError(f"Unknown KCenter features '{kcenter_features}': one of {', '.join(KCENTER_FEATURES)}")
    if kcenter_features == "states" and "KCenter" in sampling_strategy and not (episode_length or segment_length):
        raise ValueError("The KCenter 'states' features concatenate fixed-length queries: set "
                         "--teacher_episode_length or --teacher_segment_length")
    if sampling_strategy not in SYNTHETIC_STRATEGIES:
        raise ValueError(f"Unknown sampling strategy '{sampling_strategy}' for the synthetic teacher: one of "
                         f"{', '.join(SYNTHETIC_STRATEGIES)} (the human pipeline's samplers are video_pipeline.py's)")
    if sampling_strategy in MEMBER_STRATEGIES and ensemble_size < 2:
        raise ValueError(f"The {sampling_strategy} sampling needs an RM ensemble of at least 2 members")
    if sampling_strategy in MEMBER_STRATEGIES and not member_loss:
        raise ValueError(f"The {sampling_strategy} sampling needs RM ensemble members trained each on its own loss "
                         f"(--rm_loss=member_mean or member_sum; --rm_member_loss=1 is the former): with the loss on "
                         f"their mean return, their spread is not an uncertainty")


def select_queries(strategy: str, candidates: np.ndarray, n_queries: int, member_returns_of=None, features_of=None,
                   labelled_features=None, member_loss: bool = False) -> np.ndarray:
    """
    Indices of the n_queries candidate pairs that a strategy selects (`select_pairs`), from the reward model's member
    returns of their sides or the pairs' features (KCenter, against `labelled_features`, the pairs labelled so far).
    candidates (C, 2, ...): the two sides of each pair, e.g. (start, end, env) slices of a buffer (the synthetic
    teacher's rounds, `RewardModelTrainer._query_pairs`) or clips (the human pipeline's, `BPrefSampling`).
    member_returns_of(sides) -> (members, sides) and features_of(sides) -> (sides, features) take distinct sides.
    """
    # Each distinct side is scored once (whole episodes appear in many pairs)
    candidates = np.asarray(candidates)
    items, sides = np.unique(candidates.reshape((-1,) + candidates.shape[2:]), axis=0, return_inverse=True)
    sides = sides.reshape(-1, 2)
    member_returns = predictor_returns = features = None
    if strategy != "KCenter":
        member_returns = member_returns_of(items)
        # The predictors whose entropies B-Pref averages: each member when trained on its own loss, otherwise the
        # reward model itself (its members' mean return)
        predictor_returns = member_returns if member_loss else member_returns.mean(axis=0, keepdims=True)
    if "KCenter" in strategy:
        side_features = features_of(items)
        features = np.concatenate([side_features[sides[:, 0]], side_features[sides[:, 1]]], axis=1)
    return select_pairs(strategy, sides, n_queries, member_returns=member_returns, predictor_returns=predictor_returns,
                        candidate_features=features, labelled_features=labelled_features)


def check_rm_design(rm_encoder: str = "shared", rm_member_data: str = "same", rm_loss: str = "mean_return",
                    rm_update: str = "joint", rm_init_from_rl: str = "none", rm_transition: bool = False,
                    rm_own_memories: bool = False, atari: bool = False) -> None:
    """Raises for a reward model design that does not go together, before any training (warns for a costly one)."""
    check_ensemble_design(rm_encoder, rm_member_data, rm_loss, rm_update, rm_own_memories, rm_transition)
    if rm_encoder == "none" and rm_init_from_rl != "none":
        raise ValueError(f"--rm_encoder=none has no encoder to start from the RL agent (--rm_init_from_rl="
                         f"{rm_init_from_rl}): the agent's layers take the outputs of its GRU, not raw observations")
    if rm_encoder == "separate" and rm_init_from_rl != "none":
        warnings.warn(f"--rm_init_from_rl={rm_init_from_rl} freezes the encoders: --rm_encoder=separate makes frozen "
                      f"copies of the agent's, which differ from a shared one only in memory and time")
    if rm_encoder == "none" and atari:
        warnings.warn("--rm_encoder=none flattens Atari's stacked frames: each member's first layer takes 28,224 "
                      "inputs, and nothing in it knows that they are pixels")


# How the reward model is retrained at each feedback iteration (--rm_retrain): from scratch, or from its last weights
RM_RETRAIN = ("fresh", "continue")


def retrain_seed(run_seed: int, round_number: int) -> int:
    """
    The seed of a reward model initialised anew at round round_number (>= 1) of a run (--rm_retrain=fresh), from the
    run's seed (that of its first reward model, round 0): a draw of numpy's SeedSequence, so that no round starts from
    the weights of another round, nor of another run's (the weights follow the seed, `init_module_with_name`).
    """
    if round_number < 1:
        raise ValueError(f"Round 0 keeps the run's seed: the round number must be at least 1, not {round_number}")
    return int(np.random.SeedSequence([int(run_seed), int(round_number)]).generate_state(1)[0])


def stable_validation_draw(left: str, right: str) -> float:
    """
    A number in [0, 1), uniform over pairs, of the unordered pair of clips named left and right (--rm_retrain=continue
    puts the pair in validation when it is below the validation ratio, `load_preference_data`): the same in both
    orders, at any row of the labels and at every iteration.
    """
    key = "\n".join(sorted((str(left), str(right)))).encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") / 2**64


def check_start_model(data: dict, policy_kwargs: dict, rm_init_from_rl: str, observation_space, action_space,
                      path: str) -> None:
    """
    Raises unless a saved reward model (`data`, as `load_from_zip_file` reads it) has the options of this run's, so
    that --rm_retrain=continue can start from its weights: the same policy kwargs (as SB3 compares them on load, the
    design among them), --rm_init_from_rl, and observation and action spaces.
    """
    stored_kwargs = data.get("policy_kwargs", {})
    problems = []
    if stored_kwargs != policy_kwargs:
        stored, given = design_flags(stored_kwargs), design_flags(policy_kwargs)
        flags = [f"{flag}={value}" for flag, value in stored.items() if given[flag] != value]
        if flags:
            problems.append(f"its design needs {' '.join(flags)}")
        # (the design's keys are compared as flags: one left out is at its default)
        design_keys = {"encoder", "member_data", "member_loss", "member_sum", "member_update", "own_memories",
                       "transition", "blank_rows", "dropout", "l2", "l2_adapt"}
        others = sorted(key for key in (set(stored_kwargs) | set(policy_kwargs)) - design_keys
                        if stored_kwargs.get(key) != policy_kwargs.get(key))
        problems += [f"{key} is {stored_kwargs.get(key)!r} there and {policy_kwargs.get(key)!r} here" for key in others]
    stored_init = data.get("rm_init_from_rl", "none")  # (older reward models have none)
    if stored_init != rm_init_from_rl:
        problems.append(f"it was started from the RL agent with --rm_init_from_rl={stored_init}, not "
                        f"{rm_init_from_rl}")
    for name, space in (("observation", observation_space), ("action", action_space)):
        stored_space = data.get(f"{name}_space")
        if stored_space is not None and stored_space != space:
            problems.append(f"its {name} space is {stored_space}, not {space}")
    if problems:
        raise ValueError(f"--rm_retrain=continue cannot start from the reward model {path}, which has other options "
                         f"than this run's: {'; '.join(problems)}. Pass the options it was trained with, or "
                         f"--rm_retrain=fresh to train a new reward model")


def design_flags(policy_kwargs: dict) -> dict:
    """The flags of the design in a reward model's policy kwargs, which leave out what is at its default."""
    return {
        "--rm_encoder": policy_kwargs.get("encoder", "shared"),
        "--rm_member_data": policy_kwargs.get("member_data", "same"),
        "--rm_loss": ("member_sum" if policy_kwargs.get("member_sum") else
                      "member_mean" if policy_kwargs.get("member_loss") else "mean_return"),
        "--rm_update": policy_kwargs.get("member_update", "joint"),
        "--rm_own_memories": int(bool(policy_kwargs.get("own_memories"))),
        "--rm_transition": int(bool(policy_kwargs.get("transition"))),
        "--rm_blank_score": int(bool(policy_kwargs.get("blank_rows"))),
        "--rm_dropout": policy_kwargs.get("dropout", 0.0),
        "--rm_l2": policy_kwargs.get("l2", 0.0),
        "--rm_l2_adapt": int(bool(policy_kwargs.get("l2_adapt"))),
    }


class RewardModelTrainer(BaseAlgorithm):
    def __init__(
        self,
        policy: Union[str, Type[MLPEnsemble]],
        env: Union[GymEnv, str],
        run_id: int = 0,
        reward_epochs: int = 100,
        reward_batch_size: int = 32,
        learning_rate: Union[float, Schedule] = 3e-4,
        preference_buffer_capacity: int = int(1e4),
        rl_policy: ActorCriticPolicy = None,
        int_rew_source: ModelType = ModelType.NoModel,
        int_rew_coef: float = 1e-2,
        int_rew_norm : int = 1,
        int_rew_momentum: Optional[float] = None,
        int_rew_eps : float = 1e-5,
        int_rew_clip : float = -1,
        image_noise_scale : float = 0.0,
        can_see_walls : int = 1,
        use_sde: bool = False,
        sde_sample_freq: int = -1,
        enable_plotting: int = 0,
        policy_kwargs: Optional[Dict[str, Any]] = None,
        verbose: int = 0,
        seed: Optional[int] = None,
        device: Union[th.device, str] = "auto",
        _init_setup_model: bool = True,
        env_source: Optional[EnvSrc] = None,
        env_render: Optional[int] = None,
        fixed_seed: Optional[int] = None,
        log_explored_states: Optional[int] = None,
        local_logger: Optional[LocalLogger] = None,
        use_wandb: bool = False,
        sampling_strategy: str = "Uniform",
        synthetic_teacher: Optional[bool] = True,
        rm_init_from_rl: str = "none",
        max_feedback: int = 0,
        query_candidates: int = 10,
        kcenter_features: str = "mean",
        max_episode_steps: int = 0,
        rm_retrain: str = "continue",
    ):
        super(RewardModelTrainer, self).__init__(
            policy=policy,
            env=env,
            learning_rate=learning_rate,
            policy_kwargs=policy_kwargs,
            verbose=verbose,
            device=device,
            use_sde=use_sde,
            sde_sample_freq=sde_sample_freq,
            support_multi_env=True,
            seed=seed,
        )
        # 'policy' / 'value': start the reward model from the RL agent's policy / value network (see
        # `MLPEnsemble.init_from_rl_model`); 'none': a randomly initialised reward model
        if rm_init_from_rl not in ('none', 'policy', 'value'):
            raise ValueError(f"rm_init_from_rl must be 'none', 'policy' or 'value', not '{rm_init_from_rl}'")
        self.rm_init_from_rl = rm_init_from_rl
        # How the synthetic teacher's rounds retrain the reward model: 'continue' from its weights and optimizer of the
        # previous round, or 'fresh', a new one each round (`_reinit_reward_model`). The human pipeline's iterations
        # are train_rm.py's (`learn_from_human`'s start_from)
        if rm_retrain not in RM_RETRAIN:
            raise ValueError(f"rm_retrain must be one of {', '.join(RM_RETRAIN)}, not '{rm_retrain}'")
        self.rm_retrain = rm_retrain
        self.run_id = run_id
        self.reward_epochs = reward_epochs
        self.reward_batch_size = reward_batch_size
        self.preference_buffer_capacity = preference_buffer_capacity
        self.rl_policy = rl_policy
        self.int_rew_source = int_rew_source
        self.int_rew_coef = int_rew_coef
        self.int_rew_norm = int_rew_norm
        self.int_rew_eps = int_rew_eps
        self.int_rew_clip = int_rew_clip
        self.image_noise_scale = image_noise_scale
        self.can_see_walls = can_see_walls
        self.int_rew_momentum = int_rew_momentum
        self.env_source = env_source
        self.env_render = env_render
        self.fixed_seed = fixed_seed
        self.log_explored_states = log_explored_states
        self.local_logger = local_logger
        self.use_wandb = use_wandb
        self.enable_plotting = enable_plotting
        self.sampling_strategy = sampling_strategy
        self.synthetic_teacher = synthetic_teacher
        # The synthetic teacher's budget of queries over the run (B-Pref's maximum budget; 0: none), and the candidate
        # pairs its samplers other than Uniform score per query (B-Pref's large_batch)
        self.max_feedback = max_feedback
        self.query_candidates = query_candidates
        self.kcenter_features = kcenter_features
        # --max_episode_steps, in agent steps (0: the env's own limit, see `max_episode_length`)
        self.max_episode_steps = max_episode_steps
        
        # Sanity check, otherwise it will lead to noisy gradient and NaN
        # because of the advantage normalization
        assert (
            reward_batch_size > 1
        ), "`reward_batch_size` must be greater than 1. See https://github.com/DLR-RM/stable-baselines3/issues/440"
        assert self.preference_buffer_capacity > 0, "`preference_buffer_capacity` must be greater than 0"
        
        if _init_setup_model:
            self._setup_model()

    @property
    def max_episode_length(self) -> int:
        """
        The longest an episode can last in agent steps, which sizes the preference buffers: --max_episode_steps when set
        (`TrainingConfig.get_max_agent_steps`), otherwise the env's limit. Read once, as it can take a reset
        (`_max_steps_after_reset`).
        """
        # Older checkpoints have no such attributes
        if getattr(self, '_max_episode_length', None) is None:
            max_episode_steps = getattr(self, 'max_episode_steps', 0)
            self._max_episode_length = max_episode_steps if max_episode_steps > 0 else self._env_episode_limit()
        return self._max_episode_length

    def _excluded_save_params(self) -> list:
        # The length is read again for the env of each load, and the options are left out at their defaults, as they
        # were before them
        excluded = super()._excluded_save_params() + ['_max_episode_length']
        if not getattr(self, 'max_episode_steps', 0):
            excluded.append('max_episode_steps')
        if getattr(self, 'rm_retrain', 'continue') == 'continue':
            excluded.append('rm_retrain')
        return excluded

    def _env_episode_limit(self) -> int:
        # MiniGrid's `max_steps`, otherwise the time limit in the env spec. Through has_attr, since get_attr of a missing
        # attribute does not raise in a SubprocVecEnv: it kills the worker (and Atari has neither limit)
        if self.env is not None:
            if self.env.has_attr('max_steps'):
                max_steps = max(self.env.get_attr('max_steps'))
                if max_steps <= 0:
                    max_steps = self._max_steps_after_reset()
                if max_steps > 0:
                    return max_steps
            specs = self.env.get_attr('spec') if self.env.has_attr('spec') else []
            limits = [spec.max_episode_steps for spec in specs if spec is not None and spec.max_episode_steps]
            if limits:
                return max(limits)
        raise AttributeError("Could not determine max episode length from environment: pass --max_episode_steps")

    def _max_steps_after_reset(self) -> int:
        # BabyAI levels set `max_steps` at each reset, 0 before the first. Read from a new env, not from self.env:
        # train_rm.py and train.py's human branch hand the trainer the agent's envs, whose seeds a reset would use up
        spec = self.env.get_attr('spec')[0]
        if spec is None:
            return 0
        env = gym.make(spec.id, **spec.kwargs)
        try:
            env.reset(seed=0)
            return env.unwrapped.max_steps
        finally:
            env.close()

    def _build_reward_model(self, announce: bool = True) -> None:
        # The reward model and its optimizer (`_setup_model`, and each round's new one with --rm_retrain=fresh)
        self.policy = self.policy_class(
            self.observation_space,
            self.action_space,
            **self.policy_kwargs
        )
        self.policy = self.policy.to(self.device)
        # The reward model learns at the trainer's learning rate (--reward_learning_rate). The policy builds its
        # optimizer with model_learning_rate, which belongs to the RL agent's kwargs.
        reward_lr = self.learning_rate(1.0) if callable(self.learning_rate) else self.learning_rate
        for group in self.policy.model_optimizer.param_groups:
            group['lr'] = reward_lr
        # Older checkpoints have no such attribute
        if getattr(self, 'rm_init_from_rl', 'none') != 'none':
            self.policy.init_from_rl_model(self.rl_policy, self.rm_init_from_rl)
        if not announce:
            return
        if getattr(self, 'rm_init_from_rl', 'none') != 'none':
            print(f"Reward model encoder: copied from the RL agent's {self.rm_init_from_rl} network (frozen)")
        elif getattr(self.policy, 'encoder', 'shared') == 'none':
            print("Reward model encoder: none (an MLP per member on the flattened observation and the action)")
        else:
            print("Reward model encoder: not copied from the RL agent, trained with the reward model")
        if getattr(self.policy, 'encoder', 'shared') == 'separate':
            print(f"Reward model encoder: one per member, {self.policy.ensemble_size} independently initialised")
        if getattr(self.policy, 'transition', False):
            print("Reward model: transition-aware (also reads the change of the CNN features over each step)")

    def _reinit_reward_model(self, round_number: int) -> None:
        """
        --rm_retrain=fresh: a new reward model and optimizer for round round_number (>= 1) of the synthetic teacher,
        before it trains on all the pairs labelled so far (the buffers keep them). Its weights come from a seed of the
        run and the round (`retrain_seed`), the run's being that of its first reward model (the global seed of the
        scripts); with --rm_init_from_rl, the RL agent's current networks are copied again. The global random number
        generators are left as they were, so that the rest of the run draws as with --rm_retrain=continue.
        The trainer stays the same object: the RL trainers read `reward_model.policy` anew at each rollout (PPO), or
        relabel their replay buffer when its fingerprint changes (SAC, `SACRollout.relabel_rm_rewards`).
        """
        seed = retrain_seed(th.initial_seed(), round_number)
        # (th.manual_seed seeds the CUDA devices too)
        devices = list(range(th.cuda.device_count())) if th.cuda.is_initialized() else []
        with th.random.fork_rng(devices=devices):
            th.manual_seed(seed)
            self._build_reward_model(announce=False)
        init_from_rl = getattr(self, 'rm_init_from_rl', 'none')
        source = f", copied from the RL agent's {init_from_rl} network" if init_from_rl != 'none' else ""
        print(f'--RM-- run: {self.run_id:2d}  --rm_retrain=fresh: a new reward model for round {round_number} (seed '
              f'{seed}{source}), trained on all {self.preference_buffer.num_pairs} pairs so far')

    def _setup_model(self) -> None:
        set_random_seed(self.seed)
        self._build_reward_model()

        if self.verbose>0: print(f"Max episode length: {self.max_episode_length}")
        buffer_size = self.preference_buffer_capacity*self.max_episode_length
        # Before the allocation, so that a wrong capacity x length shows (the validation buffer comes on top: a part of
        # this with the synthetic teacher, a deep copy of it with human labels)
        buffer_bytes = preference_buffer_bytes(buffer_size, self.observation_space, self.action_space, self.n_envs,
                                               self.rl_policy.dim_policy_features, self.rl_policy.gru_layers,
                                               self.rl_policy.use_status_predictor)
        print(f"Preference buffer: {self.preference_buffer_capacity} episodes x {self.max_episode_length} steps x "
              f"{self.n_envs} envs, about {buffer_bytes / 1024**2:,.0f} MB")
        self.preference_buffer = PreferenceBuffer(
            buffer_size,
            self.observation_space,
            self.action_space,
            self.device,
            n_envs=self.n_envs,
            features_dim=self.rl_policy.features_dim,
            dim_policy_traj=self.rl_policy.dim_policy_features,
            dim_model_traj=self.rl_policy.dim_model_features,
            int_rew_coef=self.int_rew_coef,
            int_rew_norm=self.int_rew_norm,
            int_rew_clip=self.int_rew_clip,
            int_rew_eps=self.int_rew_eps,
            int_rew_momentum=self.int_rew_momentum,
            gru_layers=self.rl_policy.gru_layers,
            use_status_predictor=self.rl_policy.use_status_predictor,
            synthetic_teacher=self.synthetic_teacher,
            # A transition-aware reward model also reads each step's next observation
            with_next_obs=getattr(self.policy, 'transition', False),
        )

    def _setup_synthetic_teacher(self, config: Optional[dict]=None) -> None:
        self.teacher = synthetic_teacher(config)

    def _check_sampling_strategy(self) -> str:
        # Before any collection
        check_synthetic_options(self.sampling_strategy, getattr(self.policy, 'member_loss', False),
                                self.kcenter_features, self.teacher["episode_length"],
                                self.teacher["segment_length"], getattr(self.policy, 'own_memories', False),
                                self.policy.ensemble_size)
        return self.sampling_strategy

    def set_teacher_thresholds(self, new_margin: float) -> None:
        """
        B-Pref's adaptive skip and equal thresholds (App. D, Eq. 9): delta = new_margin x eps, with new_margin = (H / T)
        R_avg, the mean return of the current policy scaled to the queries' length (`_length_scale`). Only for eps > 0:
        with eps_equal 0 the fixed thres_equal is kept, and with eps_skip 0 no pair is skipped. (As Eq. 9: B-Pref's
        training scripts multiply by eps twice after the first round, here it is once in every round.)
        """
        if self.teacher["eps_skip"] > 0:
            self.teacher["thres_skip"] = new_margin * self.teacher["eps_skip"]
        if self.teacher["eps_equal"] > 0:
            self.teacher["thres_equal"] = new_margin * self.teacher["eps_equal"]

    def on_training_start(self):
        if isinstance(self._last_obs, Dict):
            self._last_obs = self._last_obs["rgb"]

        if self.env_source == EnvSrc.MiniGrid:
            # Set advanced options for MiniGrid envs (on the CustomSubprocVecEnv inside SB3's wrappers), so that they
            # apply from the first observations of the reset below. One noise generator per trainer, so that every
            # reward-learning round draws new noise; seeded apart from the agent's env (run_id + 1313)
            if getattr(self, "_image_rng", None) is None:
                self._image_rng = np.random.default_rng(seed=self.run_id + 1314)
            set_obs_options(self.env, self.can_see_walls, self.image_noise_scale, image_rng=self._image_rng)
            self._last_obs = self.env.reset()

            # Init variables for logging
            self.width = self.env.get_attr('width')[0]
            self.height = self.env.get_attr('height')[0]
            self.global_visit_counts = np.zeros([self.width, self.height], dtype=np.int32)
            self.global_reward_map_maxs = np.zeros([self.width, self.height], dtype=np.float64)
            self.global_reward_map_sums = np.zeros([self.width, self.height], dtype=np.float64)
            self.global_reward_map_nums = np.zeros([self.width, self.height], dtype=np.int32)
            self.global_value_map_sums = np.zeros([self.width, self.height], dtype=np.float64)
            self.global_value_map_nums = np.zeros([self.width, self.height], dtype=np.int32)
        elif obs_options_changed(self.can_see_walls, self.image_noise_scale):
            raise ValueError("--can_see_walls=0 and --image_noise_scale>0 are only supported for MiniGrid envs")

        self.global_episode_rewards = np.zeros(self.n_envs, dtype=np.float32)
        self.global_episode_intrinsic_rewards = np.zeros(self.n_envs, dtype=np.float32)

        self.global_episode_unique_states = np.zeros(self.n_envs, dtype=np.float32)
        self.global_episode_visited_states = [dict() for _ in range(self.n_envs)]
        self.global_lifelong_unique_states = 0
        self.global_lifelong_visited_states = dict()
        self.global_episode_visited_positions = [dict() for _ in range(self.n_envs)]
        self.global_episode_visited_pos_sum = np.zeros(self.n_envs, dtype=np.float32)

        self.global_episode_steps = np.zeros(self.n_envs, dtype=np.int32)
        if self.rl_policy.use_status_predictor:
            self.global_has_keys = np.zeros(self.n_envs, dtype=np.int32)
            self.global_open_doors = np.zeros(self.n_envs, dtype=np.int32)
            self.curr_key_status = np.zeros(self.n_envs, dtype=np.float32)
            self.curr_door_status = np.zeros(self.n_envs, dtype=np.float32)
            self.curr_agent_pos = np.zeros((self.n_envs, 2), dtype=np.float32)
            self.curr_target_dists = np.zeros((self.n_envs, 3), dtype=np.float32)
        else:
            self.global_has_keys = None
            self.global_open_doors = None
            self.curr_key_status = None
            self.curr_door_status = None
            self.curr_agent_pos = None
            self.curr_target_dists = None

        self.episodic_obs_emb_history = [None for _ in range(self.n_envs)]
        self.episodic_trj_emb_history = [None for _ in range(self.n_envs)]

        def float_zeros(tensor_shape):
            return th.zeros(tensor_shape, device=self.device, dtype=th.float32)

        self._last_policy_mems = float_zeros([self.n_envs, self.rl_policy.gru_layers, self.rl_policy.dim_policy_features])
        self._last_model_mems = float_zeros([self.n_envs, self.rl_policy.gru_layers, self.rl_policy.dim_model_features])

        if self.int_rew_source in [ModelType.AEGIS, ModelType.AEGIS_global_only, ModelType.AEGIS_local_only]:
            self._last_global_novelty = np.zeros(self.n_envs, dtype=np.float32)
        
    def init_on_rollout_start(self):
        # Log statistics data per each rollout
        self.rollout_stats = StatisticsLogger(mode='rollout')
        self.rollout_done_episodes = 0
        self.rollout_done_episode_steps = 0
        self.rollout_sum_rewards = 0
        self.rollout_episode_unique_states = 0
        self.rollout_done_episode_unique_states = 0
    
    def log_before_transition(self, values):
        if self.env_source == EnvSrc.MiniGrid:
            self._last_state_hash_vals = self.env.env_method('hash')

        # Update Key and Door Status
        agent_positions = None
        if self.rl_policy.use_status_predictor:
            agent_positions = np.array(self.env.get_attr('agent_pos'))
            agent_carryings = self.env.get_attr('carrying')
            env_grids = self.env.get_attr('grid')

            self.curr_door_pos = np.zeros((self.n_envs, 2), dtype=np.int32)
            self.curr_key_pos = np.copy(agent_positions).reshape(self.n_envs, 2)
            self.curr_goal_pos = np.zeros((self.n_envs, 2), dtype=np.int32)
            for env_id in range(self.n_envs):
                # The only possible carrying in DoorKey is the key
                self.global_has_keys[env_id] = int(isinstance(agent_carryings[env_id], Key))

                # Door, Key, Goal positions
                for env_id, grid in enumerate(env_grids[env_id].grid):
                    col = env_id % self.width
                    row = env_id // self.width
                    if isinstance(grid, Door):
                        self.curr_door_pos[env_id] = np.array((col, row))
                        self.global_open_doors[env_id] = int(grid.is_open)
                    elif isinstance(grid, Key):
                        self.curr_key_pos[env_id] = np.array((col, row))
                    elif isinstance(grid, Goal):
                        self.curr_goal_pos[env_id] = np.array((col, row))

            self.curr_key_status = np.copy(self.global_has_keys)
            self.curr_door_status = np.copy(self.global_open_doors)
            self.rollout_stats.add(
                key_status=np.mean(self.global_has_keys),
                door_status=np.mean(self.global_open_doors),
            )
        
        # Update agent position and visit count
        if self.rl_policy.use_status_predictor or self.enable_plotting:
            if agent_positions is None:
                agent_positions = np.array(self.env.get_attr('agent_pos'))
            for i in range(self.n_envs):
                c, r = agent_positions[i]
                self.global_visit_counts[r, c] += 1
                self.global_value_map_sums[r, c] += values[i].item()
                self.global_value_map_nums[r, c] += 1

            # Current agent position
            self.curr_agent_pos = np.copy(agent_positions)

            # Define the target of position prediction loss
            if self.rl_policy.use_status_predictor:
                # Manhattan Distance to the Door
                key_dists = np.abs(self.curr_agent_pos - self.curr_key_pos)
                key_dists = np.sum(key_dists, axis=1) / (self.width + self.height)
                door_dists = np.abs(self.curr_agent_pos - self.curr_door_pos)
                door_dists = np.sum(door_dists, axis=1) / (self.width + self.height)
                goal_dists = np.abs(self.curr_agent_pos - self.curr_goal_pos)
                goal_dists = np.sum(goal_dists, axis=1) / (self.width + self.height)
                self.curr_target_dists = np.stack([key_dists, door_dists, goal_dists], axis=1)

    def log_after_transition(self, rewards, intrinsic_rewards):
        self.global_episode_rewards += rewards
        self.global_episode_intrinsic_rewards += intrinsic_rewards
        self.global_episode_steps += 1

        # Logging episodic/lifelong visited states, reward map
        if self.log_explored_states:
            # 0 - Not to log
            # 1 - Log both episodic and lifelong states
            # 2 - Log episodic visited states only
            if self.env_source == EnvSrc.MiniGrid:
                agent_positions = np.array(self.env.get_attr('agent_pos'))
                for env_id in range(self.n_envs):
                    c, r = agent_positions[env_id]

                    # count the visited positions
                    pos = c * self.width + r
                    pos_visit_count = self.global_episode_visited_positions[env_id]
                    if pos not in pos_visit_count:
                        pos_visit_count[pos] = 1
                        self.global_episode_visited_pos_sum[env_id] += 1
                    else:
                        pos_visit_count[pos] += 1

                    env_hash = self._last_state_hash_vals[env_id]
                    if env_hash in self.global_episode_visited_states[env_id]:
                        self.global_episode_visited_states[env_id][env_hash] += 1
                    else:
                        self.global_episode_visited_states[env_id][env_hash] = 1
                        self.global_episode_unique_states[env_id] += 1
                        self.rollout_episode_unique_states += 1

                    if self.log_explored_states == 1:
                        if env_hash in self.global_lifelong_visited_states:
                            self.global_lifelong_visited_states[env_hash] += 1
                        else:
                            self.global_lifelong_visited_states[env_hash] = 1
                            self.global_lifelong_unique_states += 1

                    if self.enable_plotting:
                        self.global_reward_map_maxs[r, c] = np.maximum(
                            self.global_reward_map_maxs[r, c],
                            intrinsic_rewards[env_id]
                        )
                        self.global_reward_map_sums[r, c] += intrinsic_rewards[env_id]
                        self.global_reward_map_nums[r, c] += 1

            elif self.env_source == EnvSrc.ProcGen:
                for env_id in range(self.n_envs):
                    # In Procgen games, the counted "states" are observations, kept as 64-bit hashes: a tuple of a
                    # 64x64x3 frame takes about 100 KB, and the lifelong count keeps every distinct one
                    env_hash = int.from_bytes(hashlib.blake2b(
                        np.ascontiguousarray(self._last_obs[env_id]).tobytes(), digest_size=8).digest(), 'little')

                    if env_hash in self.global_episode_visited_states[env_id]:
                        self.global_episode_visited_states[env_id][env_hash] += 1
                    else:
                        self.global_episode_visited_states[env_id][env_hash] = 1
                        self.global_episode_unique_states[env_id] += 1
                        self.rollout_episode_unique_states += 1

                    if self.log_explored_states == 1:
                        if env_hash in self.global_lifelong_visited_states:
                            self.global_lifelong_visited_states[env_hash] += 1
                        else:
                            self.global_lifelong_visited_states[env_hash] = 1
                            self.global_lifelong_unique_states += 1

    def clear_on_episode_end(self, dones, policy_mems, model_mems):
        for env_id in range(self.n_envs):
            if dones[env_id]:
                if policy_mems is not None: policy_mems[env_id] *= 0.0
                if model_mems is not None: model_mems[env_id] *= 0.0
                if self.int_rew_source in [ModelType.AEGIS, ModelType.AEGIS_global_only, ModelType.AEGIS_local_only]:
                    if self._last_global_novelty is not None: self._last_global_novelty[env_id] = 0.0
                self.episodic_obs_emb_history[env_id] = None
                self.episodic_trj_emb_history[env_id] = None
                self.rollout_sum_rewards += self.global_episode_rewards[env_id]
                self.rollout_done_episode_steps += self.global_episode_steps[env_id]
                self.rollout_done_episode_unique_states += self.global_episode_unique_states[env_id]
                self.rollout_done_episodes += 1
                self.global_episode_rewards[env_id] = 0
                self.global_episode_intrinsic_rewards[env_id] = 0
                self.global_episode_unique_states[env_id] = 0
                self.global_episode_visited_states[env_id] = dict()  # logging use
                self.global_episode_visited_positions[env_id] = dict()  # logging use
                self.global_episode_visited_pos_sum[env_id] = 0  # logging use
                self.global_episode_steps[env_id] = 0
                if self.rl_policy.use_status_predictor:
                    self.global_has_keys[env_id] = 0
                    self.global_open_doors[env_id] = 0
                    self.curr_key_status[env_id] = 0
                    self.curr_door_status[env_id] = 0

    def log_on_rollout_end(self, log_interval):
        if log_interval is not None and self.iteration % log_interval == 0:
            log_data = {
                "iterations": self.iteration,
                "time/fps": int(self.num_timesteps / (time.time() - self.start_time)),
                "time/time_elapsed": int(time.time() - self.start_time),
                "time/total_timesteps": self.num_timesteps,
                "rollout/ep_rew_mean": episode_mean(self.rollout_sum_rewards, self.rollout_done_episodes),
                "rollout/ep_len_mean": episode_mean(self.rollout_done_episode_steps, self.rollout_done_episodes),
                # unique states / positions
                "rollout/ep_unique_states": episode_mean(self.rollout_done_episode_unique_states, self.rollout_done_episodes),
                "rollout/ll_unique_states": self.global_lifelong_unique_states,
                "rollout/ep_unique_states_per_step": self.rollout_episode_unique_states / (
                            self.preference_buffer.buffer_size * self.n_envs),
                "rollout/ll_unique_states_per_step": self.global_lifelong_unique_states / self.num_timesteps,
                # intrinsic rewards
                "rollout/int_rew_coef": self.preference_buffer.int_rew_coef,
                "rollout/int_rew_buffer_mean": self.preference_buffer.int_rew_mean,
                "rollout/int_rew_buffer_std": self.preference_buffer.int_rew_std,
            }

            if len(self.ep_info_buffer) > 0 and len(self.ep_info_buffer[0]) > 0:
                log_data.update({
                    "rollout/ep_info_true_rew_mean": safe_mean([ep_info["r"] for ep_info in self.ep_info_buffer]),
                    "rollout/ep_info_len_mean": safe_mean([ep_info["l"] for ep_info in self.ep_info_buffer]),
                })
            else:
                log_data.update({
                    "rollout/ep_info_rew_mean": 0.0,
                    "rollout/ep_info_len_mean": np.nan,
                })

            if self.int_rew_coef > 0:
                log_data.update({
                    "rollout/int_rew_mean": np.mean(self.preference_buffer.intrinsic_rewards),
                    "rollout/int_rew_std": np.std(self.preference_buffer.intrinsic_rewards),
                    "rollout/pos_int_rew_mean": np.maximum(self.preference_buffer.intrinsic_rewards, 0.0).mean(),
                    "rollout/neg_int_rew_mean": np.minimum(self.preference_buffer.intrinsic_rewards, 0.0).mean(),
                })

            # Update with other stats
            log_data.update(self.rollout_stats.to_dict())
            # The synthetic teacher's queries and labels of the round (`learn_from_synthetic`)
            log_data.update(getattr(self, 'feedback_log', {}))

            # Logging with wandb
            if self.use_wandb:
                wandb.log(log_data)
            # Logging with local logger
            if self.local_logger is not None:
                self.local_logger.write(log_data, log_type='rm_rollout')

    def collect_rollouts(
        self,
        env: VecEnv,
        callback: BaseCallback,
        buffer: PreferenceBuffer,
        episode_num: int,
        verbose: int = 0,
    ) -> tuple:
        # Collects until episode_num episodes are complete in the buffer; returns their number and ids
        assert self._last_obs is not None, "No previous observation was provided"
        
        n_episodes = 0
        buffer.reset()
        # Whether each env's current episode started in this collection: only those are complete in the buffer
        # (`separate_episodes`), so only they count (an env continued from an earlier collection is mid-episode)
        started = np.zeros(self.n_envs, dtype=bool)

        # Sample new weights for the state dependent exploration
        if self.use_sde:
            self.rl_policy.reset_noise(env.num_envs)

        callback.on_rollout_start()
        self.init_on_rollout_start()

        while n_episodes < episode_num:

            if self.use_sde and self.sde_sample_freq > 0 and n_episodes % self.sde_sample_freq == 0:
                # Sample a new noise matrix
                self.rl_policy.reset_noise(env.num_envs)

            with th.no_grad():
                # Convert to pytorch tensor or to TensorDict
                obs_tensor = obs_as_tensor(self._last_obs, self.device)
                actions, values, _, policy_mems = \
                    self.rl_policy.forward(obs_tensor, self._last_policy_mems)
                actions = actions.cpu().numpy()

            # The actions as the env takes them (continuous ones clipped to its bounds, SAC's unscaled first): these
            # are the actions that the preference data keeps and the reward model reads
            actions = env_actions(self.rl_policy, self.action_space, actions)
            clipped_actions = actions

            # Log before a transition
            self.log_before_transition(values)

            # Transition
            new_obs, rewards, dones, infos = env.step(clipped_actions)
            if isinstance(new_obs, Dict):
                new_obs = new_obs["rgb"]
            if self.env_render:
                env.render()

            # Reward learning does not use intrinsic rewards: the RL agent's intrinsic reward model (and its
            # novelty memory, shared with RL training) is not involved in collecting preference data
            intrinsic_rewards = np.zeros(self.n_envs, dtype=np.float32)
            model_mems = None

            # Log after the transition
            self.log_after_transition(rewards, intrinsic_rewards)

            # Clear episodic memories when an episode ends
            self.clear_on_episode_end(dones, policy_mems, model_mems)

            # Update global stats
            self.num_timesteps += self.n_envs
            self._update_info_buffer(infos)
            # Count the episodes complete in the buffer
            started |= np.asarray(self._last_episode_starts, dtype=bool)
            n_episodes += int((np.asarray(dones, dtype=bool) & started).sum())
            started[np.asarray(dones, dtype=bool)] = False
            
            if verbose>0 and dones.sum().item() > 0:
                print(f"Finished {dones.sum().item()} at step {self.num_timesteps/self.n_envs}")

            # Add to buffer, with each step's outcome (for transition-aware reward models): none where the env ended
            # the episode, the episode's last observation at a time-limit truncation (as RL queries the RM)
            if isinstance(self.action_space, gym.spaces.Discrete):
                actions = actions.reshape(-1, 1)
            next_obs, next_valid = rl_next_inputs(new_obs, dones, infos)
            buffer.add(
                self._last_obs,
                next_obs,
                self._last_policy_mems,
                self._last_model_mems,
                actions,
                rewards,
                intrinsic_rewards,
                self._last_episode_starts,
                dones,
                self.curr_key_status,
                self.curr_door_status,
                self.curr_target_dists,
                next_valid=next_valid,
            )
            self._last_obs = new_obs
            self._last_episode_starts = dones
            if policy_mems is not None:
                self._last_policy_mems = policy_mems.detach().clone()
            if model_mems is not None:
                self._last_model_mems = model_mems.detach().clone()
        
        buffer.compute_intrinsic_rewards()
        new_episodes = buffer.separate_episodes()
        callback.on_rollout_end()
        return n_episodes, new_episodes

    def _query_length(self) -> int:
        # The steps of a query's sides (0: whole episodes)
        return self.teacher["segment_length"] or self.teacher["episode_length"]

    def _length_scale(self) -> float:
        # H / T of B-Pref's Eq. 9: the queries' length over the episode length (1 for whole episodes)
        length = self._query_length()
        return min(length, self.max_episode_length) / self.max_episode_length if length else 1.0

    def _sample_queries(self, buffer: PreferenceBuffer, n_queries: int) -> np.ndarray:
        return buffer.sample_queries(n_queries, self.teacher["episode_length"], self.teacher["segment_length"])

    def _slice_member_returns(self, buffer: PreferenceBuffer, slices: np.ndarray, batch_size: int = 32) -> np.ndarray:
        """Each ensemble member's return of each (start, end, env) slice, (members, slices), from the reward model in
        eval mode (as it rewards RL)."""
        self.policy.eval()
        returns = []
        with th.no_grad():
            for start in range(0, len(slices), batch_size):
                data = buffer.slice_data(slices[start:start + batch_size])
                returns.append(self.policy.member_returns(data).cpu().numpy())
        return np.concatenate(returns, axis=1)

    def _query_pairs(self, n_queries: int, uniform: bool) -> np.ndarray:
        """
        The round's queries (B-Pref, App. C), see `PreferenceBuffer.sample_queries`: n_queries pairs from the round's
        episodes, drawn uniformly (Uniform, and every strategy while `uniform`: the reward model is untrained) or
        selected by the strategy among query_candidates x n_queries pairs drawn uniformly, from the reward model's
        member returns of their sides or the pairs' features (KCenter, against the pairs labelled so far).
        """
        buffer = self.preference_buffer
        if uniform or self.sampling_strategy == "Uniform":
            return self._sample_queries(buffer, n_queries)
        candidates = self._sample_queries(buffer, self.query_candidates * n_queries)
        if len(candidates) <= n_queries:
            return candidates
        length = self._query_length()
        labelled = (buffer.pair_features(self.kcenter_features, length) if "KCenter" in self.sampling_strategy
                    else None)
        chosen = select_queries(self.sampling_strategy, candidates, n_queries,
                                member_returns_of=lambda slices: self._slice_member_returns(buffer, slices),
                                features_of=lambda slices: buffer.slice_features(slices, self.kcenter_features, length),
                                labelled_features=labelled, member_loss=getattr(self.policy, 'member_loss', False))
        return candidates[chosen]

    def learn(self,
        episode_num: int,
        pair_num: int,
        timestep_log: int = 0,
        callback: MaybeCallback = None,
        log_interval: int = 1,
        tb_log_name: str = "CustomOnPolicyAlgorithm",
        reset_num_timesteps: bool = True,
        teacher_config: Optional[dict] = None,
        init: bool = True,
    ) -> None:
        return self.learn_from_synthetic(
            episode_num=episode_num,
            pair_num=pair_num,
            timestep_log=timestep_log,
            callback=callback,
            log_interval=log_interval,
            tb_log_name=tb_log_name,
            reset_num_timesteps=reset_num_timesteps,
            teacher_config=teacher_config,
            init=init,
        )

    def learn_from_synthetic(self,
        episode_num: int,
        pair_num: int,
        timestep_log: int = 0,
        callback: MaybeCallback = None,
        log_interval: int = 1,
        tb_log_name: str = "CustomOnPolicyAlgorithm",
        reset_num_timesteps: bool = True,
        teacher_config: Optional[dict] = None,
        init: bool = True,
        reward_epochs: int = 0,
    ) -> None:
        """
        One reward-learning round of the synthetic teacher (B-Pref's Alg. 3, lines 6-13). It collects episode_num
        episodes with the current RL policy, queries pair_num pairs of them (--sampling_strategy, `_query_pairs`; at
        most the budget left, --max_feedback), labels them with the simulated teacher (`teacher_labels`, with its
        adaptive thresholds from the round's mean return) and adds them to the pairs labelled in the earlier rounds, on
        all of which the reward model then trains (from its weights of the previous round, or a new one with
        --rm_retrain=fresh, `_reinit_reward_model`). The validation pairs, drawn uniformly from episodes collected after
        the training ones, accumulate likewise (they are not counted in the budget: B-Pref has no validation split, and
        without any, the reward model trains on all its epochs).
        `init` starts a run: no labelled pairs yet, and the queries are drawn uniformly until the RM has trained.
        `reward_epochs`: the epochs of this round's training, when other than the trainer's (0: --reward_epochs; the
        first round's --init_reward_epochs).
        """
        self._setup_synthetic_teacher(teacher_config)
        self._check_sampling_strategy()  # before any collection
        if init or getattr(self, 'total_feedback', None) is None:
            self.iteration = 0
            self.total_feedback = 0  # queries asked so far (B-Pref's budget counts them, the skipped ones included)
            self.feedback_rounds = 0  # rounds that trained the reward model
            self.preference_buffer.clear_pairs()
            self.val_buffer = None
        check_round_options(episode_num, pair_num, self.preference_buffer_capacity, self.query_candidates,
                            self.max_feedback)
        val_ratio = validation_ratio(episode_num)
        n_queries = pair_num if not self.max_feedback else min(pair_num, self.max_feedback - self.total_feedback)
        if n_queries <= 0:
            # As B-Pref: once the budget is spent, the reward model is no longer trained
            print(f'--RM-- run: {self.run_id:2d}  the budget of {self.max_feedback} queries is spent: the reward model '
                  f'is not trained again')
            return self

        episode_num, callback = self._setup_learn(
                                            total_timesteps = episode_num, 
                                            callback=callback, 
                                            reset_num_timesteps=reset_num_timesteps, 
                                            tb_log_name=tb_log_name
                                        )
        self.episode_num = episode_num
        callback.on_training_start(locals(), globals())
        self.on_training_start()

        collect_start_time = time.time()
        # print('Collecting rollouts ...')
        n_episodes, _ = self.collect_rollouts(
            self.env,
            callback,
            self.preference_buffer,
            episode_num=episode_num,
            verbose=self.verbose,
        )
        # B-Pref's adaptive thresholds (Eq. 9) from the mean true return of the current policy: of the round's episodes
        self.set_teacher_thresholds(float(np.mean(self.preference_buffer.episode_returns())) * self._length_scale())
        # (uniform until the reward model has trained)
        queried_by = self.sampling_strategy if self.feedback_rounds else "Uniform"
        train_pair_indices = self._query_pairs(n_queries, uniform=self.feedback_rounds == 0)

        if self.val_buffer is None:
            self.val_buffer = PreferenceBuffer(
                int(self.preference_buffer_capacity * val_ratio)*self.max_episode_length,
                self.observation_space,
                self.action_space,
                self.device,
                n_envs=self.n_envs,
                features_dim=self.rl_policy.features_dim,
                dim_policy_traj=self.rl_policy.dim_policy_features,
                dim_model_traj=self.rl_policy.dim_model_features,
                int_rew_coef=self.int_rew_coef,
                int_rew_norm=self.int_rew_norm,
                int_rew_clip=self.int_rew_clip,
                int_rew_eps=self.int_rew_eps,
                gru_layers=self.rl_policy.gru_layers,
                int_rew_momentum=self.int_rew_momentum,
                use_status_predictor=self.rl_policy.use_status_predictor,
                with_next_obs=getattr(self.policy, 'transition', False),
            )

        # print('Collecting validation rollouts ...')
        self.num_timesteps = 0
        self._episode_num = 0
        self.collect_rollouts(
            self.env,
            callback,
            self.val_buffer,
            episode_num=int(episode_num * val_ratio),
            verbose=1,
        )
        # Uniform, whatever the strategy: the validation pairs stand for the pairs in general
        val_pair_indices = self._sample_queries(self.val_buffer, max(1, int(len(train_pair_indices) * val_ratio)))
        print(f'Collecting validation pairs: {len(val_pair_indices)} pairs')
        collect_end_time = time.time()

    
        if self.verbose>0: print('Preparing preference pair data ...')
        # Labels for the training and validation pairs, added to the earlier rounds' (B-Pref's dataset of preferences)
        labelled = self.preference_buffer.prepare_pair_data(queries=train_pair_indices, teacher=self.teacher,
                                                            accumulate=True)
        val_labelled = self.val_buffer.prepare_pair_data(queries=val_pair_indices, teacher=self.teacher, accumulate=True)
        self.total_feedback += len(train_pair_indices)
        new_labels = self.preference_buffer.labels_array[-labelled:] if labelled else np.array([])
        self.feedback_log = {
            "feedback/queries": len(train_pair_indices),
            "feedback/labelled": labelled,
            "feedback/skipped": len(train_pair_indices) - labelled,
            "feedback/equal": int((new_labels == 0.5).sum()),
            "feedback/total_queries": self.total_feedback,
            "feedback/pairs": self.preference_buffer.num_pairs,
            "feedback/val_pairs": self.val_buffer.num_pairs,
            "feedback/thres_skip": self.teacher["thres_skip"],
            "feedback/thres_equal": self.teacher["thres_equal"],
        }
        print(f'--RM-- teacher: {len(train_pair_indices)} queries ({queried_by}), {labelled} labelled '
              f'({len(train_pair_indices) - labelled} skipped, {self.feedback_log["feedback/equal"]} equal), '
              f'{val_labelled} validation; pairs so far {self.preference_buffer.num_pairs} + '
              f'{self.val_buffer.num_pairs} validation, {self.total_feedback} queries')
        
        # Uploading rollout infos
        self.iteration += 1
        self._update_current_progress_remaining(self.num_timesteps, episode_num)
        self.log_on_rollout_end(log_interval)

        if not self.preference_buffer.num_pairs:
            print(f'--RM-- run: {self.run_id:2d}  no labelled pairs yet (the teacher skipped them): the reward model is '
                  f'not trained this round')
            callback.on_training_end()
            return self
        self.feedback_rounds += 1
        if getattr(self, 'rm_retrain', 'continue') == 'fresh' and self.feedback_rounds > 1:
            # A new reward model for the round, after the queries (which the previous one selected); the first round's
            # is new anyway
            self._reinit_reward_model(self.feedback_rounds - 1)
        
        # Train the reward model
        train_start_time = time.time()
        usual_epochs = self.reward_epochs
        if reward_epochs:
            self.reward_epochs = reward_epochs  # (this round's only)
        try:
            epochs_completed, best_val_loss = self.train(timestep_log=timestep_log)
            round_epochs = self.reward_epochs
        finally:
            self.reward_epochs = usual_epochs
        train_end_time = time.time()
        
        # Print to the console
        rews = [ep_info["r"] for ep_info in self.ep_info_buffer]
        rew_mean = 0.0 if len(rews) == 0 else np.mean(rews)
        print(f'--RM-- '
              f'run: {self.run_id:2d}  '
              f'iters: {self.iteration}  '
              f'frames: {self.num_timesteps}  '
              f'eps: {n_episodes} '
              f'epochs: {epochs_completed}/{round_epochs} '
              f'bestval: {best_val_loss:.6f}  '
              f'rollout: {collect_end_time - collect_start_time:.3f} sec  '
              f'train: {train_end_time - train_start_time:.3f} sec')
        callback.on_training_end()
        return self

    def load_preference_data(self, 
                             data_path: str, 
                             preference_path: str,
                             traj_data_subdir: str = "traj_data",
                             stable_split: bool = False,
    ) -> None:
        # The trajectories are in data_path/traj_data_subdir (default traj_data). With stable_split, the validation
        # pairs are drawn by their clips' names, not at random (see below)
        data_input_path = os.path.join(data_path, traj_data_subdir)
        preferences_input_path = os.path.join(preference_path, "labels/preferences_raw.csv")

        # Load Episode data from data_input_path
        # Trajectories are named 'traj{run_id:02}_{episode:02}_{trial:02}.npz' (e.g. traj00_03_01.npz),
        # or 'traj{run_id:02}{index:03}.npz' (e.g. traj00012.npz) with the older naming scheme.
        # The labels refer to trajectories of every run (the run id is part of each name), so all runs are
        # loaded; the directory may hold one run's trajectories or all runs' (e.g. an aggregated test/0).
        name_patterns = [
            re.compile(r"^traj\d{2}_\d{2}_\d{2}$"),
            re.compile(r"^traj\d{2}\d{3}$"),
        ]
        traj_names = []
        for pattern in name_patterns:
            traj_names = sorted(f.removesuffix(".npz") for f in os.listdir(data_input_path)
                                if f.endswith(".npz") and pattern.match(f.removesuffix(".npz")))
            if traj_names:
                break
        if not traj_names:
            raise FileNotFoundError(f"No trajectory data found in {data_input_path}")
        episode_num = len(traj_names)
        # Episodes are indexed in the preference buffer in the order they are added
        traj_indices = {name: idx for idx, name in enumerate(traj_names)}

        for traj_name in traj_names:
            with np.load(os.path.join(data_input_path, f"{traj_name}.npz")) as loaded:
                data_dict = {key: loaded[key] for key in loaded.files}
            self.preference_buffer.add_clip(data_dict)
        self.preference_buffer.separate_episodes()
        n_separated = len(self.preference_buffer.episode_index)
        if n_separated != episode_num:
            raise ValueError(f"Expected one episode per trajectory file ({episode_num}), but found {n_separated} episodes in {data_input_path}")
        self.val_buffer = copy.deepcopy(self.preference_buffer)

        # Load preference data from preferences_input_path
        # Pairs are named '{left}__{right}.mp4' (or '{left}_{right}.mp4' with the older naming scheme)
        preference_data = pd.read_csv(preferences_input_path, usecols=['filename', 'label'])
        pair_names = preference_data['filename'].str.replace('.mp4', '', regex=False)
        pair_names = pair_names.apply(lambda name: name.split('__') if '__' in name else name.split('_'))
        preference_data['left_traj_id'] = pair_names.str[0].map(traj_indices)
        preference_data['right_traj_id'] = pair_names.str[1].map(traj_indices)
        preference_data['left_name'] = pair_names.str[0]
        preference_data['right_name'] = pair_names.str[1]
        is_known_pair = preference_data[['left_traj_id', 'right_traj_id']].notna().all(axis=1) & (pair_names.str.len() == 2)
        if not is_known_pair.any():
            raise ValueError(f"None of the labelled pairs in {preferences_input_path} refer to trajectories in {data_input_path}")
        if not is_known_pair.all():
            print(f"Warning: skipping {(~is_known_pair).sum()} labelled pairs with trajectories missing from {data_input_path}")
            preference_data = preference_data[is_known_pair].reset_index(drop=True)
        pair_indices = preference_data[['left_traj_id', 'right_traj_id']].to_numpy(dtype=int)
        label_mapping = {
            'Left': 0.0,
            'Right': 1.0,
            'Equal': 0.5
        }
        pair_labels = preference_data['label'].map(label_mapping).fillna(-1.0).to_numpy(dtype=np.float32)
        pair_num = len(pair_indices)
        val_ratio = 0.2 if pair_num > 100 else 0.1
        # The validation split is drawn over unordered pairs: both orders of a pair (labels may store A__B and B__A,
        # as group C's do) go to the same split, so that no validation pair has its mirror image in training
        if stable_split:
            # --rm_retrain=continue: a reward model trained at an earlier iteration must not have trained on this
            # iteration's validation pairs, so each unordered pair has its side for good, by its clips' names
            # (`stable_validation_draw`): both orders of it on the same side, whatever its row or iteration, and no
            # random number drawn. As the random split, it may leave no validation pair (`train` then keeps the last
            # epoch's model). The ratio still doubles past 100 pairs: the pairs drawn in [0.1, 0.2) then move from
            # training to validation, once
            draws = np.array([stable_validation_draw(left, right) for left, right in
                              zip(preference_data['left_name'], preference_data['right_name'])], dtype=np.float64)
            val_idx = np.flatnonzero(draws < val_ratio)
        else:
            _, pair_group = np.unique(np.sort(pair_indices, axis=1), axis=0, return_inverse=True)
            pair_group = pair_group.reshape(-1)
            group_num = int(pair_group.max()) + 1 if pair_num else 0
            val_groups = np.random.choice(group_num, int(group_num * val_ratio), replace=False)
            val_idx = np.flatnonzero(np.isin(pair_group, val_groups))
        train_pairs_idx = np.setdiff1d(np.arange(pair_num), val_idx, assume_unique=True)
        
        train_pair_indices = pair_indices[train_pairs_idx]
        train_pair_labels = pair_labels[train_pairs_idx]
        train_pair_mask = train_pair_labels != -1.0

        val_pair_indices = pair_indices[val_idx]
        val_pair_labels = pair_labels[val_idx]
        val_pair_mask = val_pair_labels != -1.0

        train_data = {
            'pair_indices': train_pair_indices,
            'pair_labels': train_pair_labels,
            'pair_mask': train_pair_mask,
        }
        val_data = {
            'pair_indices': val_pair_indices,
            'pair_labels': val_pair_labels,
            'pair_mask': val_pair_mask,
        }
        return train_data, val_data, episode_num, pair_num

    def learn_from_human(self, 
                         data_path: str,
                         preference_path: str,
                         traj_data_subdir: str = "traj_data",
                         curr_iter: Optional[int] = None,
                         timestep_log: int = 0,
                         callback: MaybeCallback = None, 
                         log_interval: int = 1, 
                         tb_log_name: str = "CustomOnPolicyAlgorithm", 
                         reset_num_timesteps: bool = True,
                         start_from: Optional[str] = None,
                         stable_split: bool = False,
    ) -> None:    
        """
        Trains the reward model on all the labelled pairs: a new one, or with start_from (--rm_retrain=continue, a saved
        reward model of the same options, `check_start_model`) from its weights (not its optimizer's state, which is not
        saved), the starting model being a candidate of the best epoch (`train`'s keep_start). stable_split
        (--rm_retrain=continue, from its first iteration on) keeps each pair on its side of the validation split at
        every iteration (`load_preference_data`).
        """
        if obs_options_changed(self.can_see_walls, self.image_noise_scale):
            # The recorded clips are used as stored: an RM trained on them would not see what the agent sees
            raise ValueError("--can_see_walls=0 and --image_noise_scale>0 are not applied to recorded preference clips")
        if curr_iter is None:
            self.iteration = 0
        else:
            self.iteration = curr_iter
        print(f'Using saved preference pair data from {preference_path} and {os.path.join(data_path, traj_data_subdir)}')
        self.n_envs = 1
        self.preference_buffer.n_envs = 1
        self.synthetic_teacher = False
        self._setup_model()
        if start_from is not None:
            # Before the labels are read, so that a reward model of other options is refused at once
            self._load_start_model(start_from)
        if stable_split:
            train_data, val_data, episode_num, pair_num = self.load_preference_data(data_path, preference_path,
                                                                                    traj_data_subdir, stable_split=True)
        else:
            train_data, val_data, episode_num, pair_num = self.load_preference_data(data_path, preference_path,
                                                                                    traj_data_subdir)

        episode_num, callback = self._setup_learn(
                                            total_timesteps = episode_num, 
                                            callback=callback, 
                                            reset_num_timesteps=reset_num_timesteps, 
                                            tb_log_name=tb_log_name
                                        )
        self.episode_num = episode_num
        callback.on_training_start(locals(), globals())

        self.preference_buffer.prepare_pair_data(pair_indices=train_data['pair_indices'], 
                                                 pair_mask=train_data['pair_mask'], 
                                                 pair_labels=train_data['pair_labels'],
                                                 teacher=None,
                                                 debug=True,
                                                )
        self.val_buffer.prepare_pair_data(pair_indices=val_data['pair_indices'], 
                                          pair_mask=val_data['pair_mask'], 
                                          pair_labels=val_data['pair_labels'],
                                          teacher=None,
                                          debug=True,
                                          )
        
        # Uploading rollout infos
        self.iteration += 1
        self._update_current_progress_remaining(self.num_timesteps, episode_num)
        
        # Deletes the collected trajectories from memory.
        self.preference_buffer.print_memory_footprint('Prefeference Buffer')
        self.val_buffer.print_memory_footprint('Validation Buffer  ')
        self.preference_buffer.free_space()
        self.val_buffer.free_space()
        self.preference_buffer.print_memory_footprint('Prefeference Buffer')
        self.val_buffer.print_memory_footprint('Validation Buffer  ')
        
        # Train the reward model
        train_start_time = time.time()
        if start_from is None:
            epochs_completed, best_val_loss = self.train(timestep_log=timestep_log)
        else:
            epochs_completed, best_val_loss = self.train(timestep_log=timestep_log, keep_start=True)
        train_end_time = time.time()
        
        # Print to the console
        rews = [ep_info["r"] for ep_info in self.ep_info_buffer]
        rew_mean = 0.0 if len(rews) == 0 else np.mean(rews)
        print(f'--RM-- '
              f'run: {self.run_id:2d}, '
              f'iters: {self.iteration}, '
              f'frames: {self.num_timesteps}, '
              f'eps: {episode_num}, '
              f'pairs: {pair_num}, '
              f'epochs: {epochs_completed}/{self.reward_epochs}, '
              f'bestval: {best_val_loss:.6f}, '
              f'train: {train_end_time - train_start_time:.3f} sec')
        callback.on_training_end()

    def _load_start_model(self, path: str) -> None:
        # --rm_retrain=continue: the weights of the saved reward model at path, into the one `_setup_model` built (with
        # --rm_init_from_rl, its frozen encoder stays frozen, with the saved weights); its options must be this run's
        data, params, _ = load_from_zip_file(path, device=self.device)
        check_start_model(data, self.policy_kwargs, getattr(self, 'rm_init_from_rl', 'none'), self.observation_space,
                          self.action_space, path)
        self.policy.load_state_dict(params["policy"])
        print(f"--rm_retrain=continue: the reward model starts from {path} (a new optimizer)")

    def add_rl_policy_models(self, rl_policy: ActorCriticPolicy) -> None:
        self.rl_policy = rl_policy
        self.rl_policy.eval()

    def init_encoder_from_rl_policy(self, rl_policy: ActorCriticPolicy) -> None:
        self.policy.init_encoder_from_rl_policy(rl_policy)

    def validation_loss(self) -> float:
        """
        The preference loss of the reward model on the validation pairs: the mean of the pairs' losses. Each batch's
        loss (`MLPEnsemble.evaluate`) is the mean over its pairs of the BCE of the members' mean returns (padding steps
        add nothing), so it is weighted by its number of pairs: the short last batch does not weigh more than the
        others, and the loss does not depend on the batch size. The pairs are taken in a fixed order (no shuffling,
        no random number drawn), so that a model has the same validation loss at every epoch. NaN without validation
        pairs (the synthetic teacher can skip them all): `train` then keeps the last epoch's model.
        """
        return self._pairs_loss(self.val_buffer)

    def _pairs_loss(self, buffer: PreferenceBuffer) -> float:
        # The mean preference loss of the model as it is (in the mode it is in) on a buffer's pairs (`validation_loss`)
        if not buffer.num_pairs:
            return float('nan')
        loss_sum, num_pairs = 0.0, 0
        for val_traj_data in buffer.get(self.reward_batch_size, shuffle=False):
            val_loss, _, _ = self.policy.evaluate(val_traj_data)
            batch_pairs = val_traj_data.labels.shape[0]
            loss_sum += val_loss.item() * batch_pairs
            num_pairs += batch_pairs
        return loss_sum / num_pairs

    def _member_datasets(self) -> Optional[list]:
        """
        What each ensemble member trains on over one training call, as positions in the training pairs (the validation
        pairs are not concerned: one split for all the members). None when all the members share every batch; all
        the pairs (shuffled: `get_member_batches` gives each member its own order); or Christiano et al.'s bootstrap:
        as many pairs as there are, drawn with replacement.
        """
        member_data = getattr(self.policy, 'member_data', 'same')
        if member_data == 'same':
            return None
        n_pairs = self.preference_buffer.num_pairs
        if member_data == 'shuffled':
            return [np.arange(n_pairs) for _ in range(self.policy.ensemble_size)]
        return [np.random.randint(n_pairs, size=n_pairs) for _ in range(self.policy.ensemble_size)]

    def train(self, timestep_log: int, keep_start: bool = False) -> None:
        # Keeps the model of the epoch with the lowest validation loss (`validation_loss`); with keep_start, the
        # starting model too (epoch 0: --rm_retrain=continue of the human pipeline), so that training on from it never
        # ends with a higher validation loss than it started with
        best_val_loss = float('inf')
        best_model_state = None
        best_epoch = None
        if keep_start:
            self.policy.eval()
            start_val_loss = self.validation_loss()
            print(f"   Starting model (epoch 0): val loss {start_val_loss:.6f}")
            if not np.isnan(start_val_loss):  # (without validation pairs, the last epoch's model is kept)
                best_val_loss = start_val_loss
                best_model_state = {k: v.detach().clone().cpu() for k, v in self.policy.state_dict().items()}
                best_epoch = 0

        # print(self.policy)
        log_frequency = max(1, self.reward_epochs // 10)
        member_datasets = self._member_datasets()

        # Train Reward model
        for epoch in range(self.reward_epochs):
            # Training stats of this epoch (logged per epoch, not as a running mean over the epochs so far)
            self.training_stats = StatisticsLogger(mode='train')
            # --- Training phase ---
            self.policy.train()
            batch_pairs = []
            if member_datasets is None:
                batches = self.preference_buffer.get(self.reward_batch_size)
            else:
                batches = self.preference_buffer.get_member_batches(self.reward_batch_size, member_datasets)
            for traj_data in batches:
                self.policy.optimize(traj_data=traj_data, stats_logger=self.training_stats)
                batch_pairs.append((traj_data[0] if isinstance(traj_data, list) else traj_data).labels.shape[0])
            # Mean over the training pairs of the epoch (each batch's loss, a mean over its pairs, weighted by its
            # number of pairs); logging only
            train_losses=self.training_stats.data['rew_model_loss']
            avg_train_loss = float(np.average(train_losses, weights=batch_pairs))
            
            # --- Validation phase ---
            # In eval mode, so that the validation data neither uses nor updates the batch statistics of the
            # normalisation layers
            self.policy.eval()
            avg_val_loss = self.validation_loss()
            # The L2 coefficient of this epoch (logged), then adapted for the next one (--rm_l2_adapt), from the
            # training pairs' loss measured as the validation loss (in eval mode, at the epoch's end): the epoch's
            # training loss is a mean over its steps, with dropout on, so it is higher (logged)
            l2_coef = getattr(self.policy, 'l2', 0.0)
            eval_train_loss = None
            if getattr(self.policy, 'l2_adapt', False):
                eval_train_loss = self._pairs_loss(self.preference_buffer)
                self.policy.adapt_l2(eval_train_loss, avg_val_loss)

            if self.verbose>0 and epoch % log_frequency == 0: 
                print(f"[Epoch {epoch+1}/{self.reward_epochs}] Train loss: {avg_train_loss:.6f}, Val loss: {avg_val_loss:.6f}")

            # --- Best model check ---
            if avg_val_loss < best_val_loss:  # strictly lower: on a tie, the earlier epoch is kept
                best_val_loss = avg_val_loss
                best_model_state = {
                    k: v.detach().clone().cpu() for k, v in self.policy.state_dict().items()
                }
                best_epoch = epoch + 1
                print(f"   New best model found at epoch {epoch+1} with val loss: {best_val_loss:.6f}")
            # --- Logging ---
            log_data = {
                "time/total_timesteps": timestep_log,
                "time/epochs": epoch + 1,
                "train/loss": avg_train_loss,
                "val/loss": avg_val_loss,
            }
            if l2_coef > 0:
                log_data["train/l2_coef"] = l2_coef
            if eval_train_loss is not None:
                log_data["train/eval_loss"] = eval_train_loss
            # Update with other stats
            log_data.update(self.training_stats.to_dict())
            # Logging with wandb
            if self.use_wandb:
                wandb.log(log_data)
            # Logging with local logger
            if self.local_logger is not None:
                self.local_logger.write(log_data, log_type='rm_train')
        if best_model_state is not None:
            self.policy.load_state_dict(best_model_state)
        if best_epoch == 0:
            print(f"   Kept the starting model: no epoch had a lower val loss than its {best_val_loss:.6f}")
        # The trained model is used for inference (rewards for RL), see `PPORollout.collect_rollouts`
        self.policy.eval()
        return epoch+1, best_val_loss
        
    def save(self, path: str, include: Optional[Iterable[str]] = None, exclude: Optional[Iterable[str]] = None,) -> None:
        include_list = list(include) if include is not None else []
        include_list.extend([
            "run_id",
            "reward_epochs",
            "reward_batch_size",
            "preference_buffer_capacity",
            "episodic_obs_emb_history", 
            "episodic_trj_emb_history", 
            "_last_policy_mems", 
            "_last_model_mems",

        ])
        # Only the reward model is needed to restore/deploy it: the preference and validation buffers are
        # not saved (they can take tens of GBs, and are rebuilt empty by `_setup_model` when loading), and
        # neither is the RL policy (saved in its own checkpoint, and passed to `load` when needed)
        exclude_list = list(exclude) if exclude is not None else []
        exclude_list.extend([
            "preference_buffer",
            "val_buffer",
            "rl_policy",
            "_image_rng",
        ])
        super(RewardModelTrainer, self).save(path, include=include_list, exclude=exclude_list)

    @classmethod
    def load(cls, load_path: str, env=None, device="auto", custom_objects=None, **kwargs):
        # Note: If you uncomment custom_objects to inject zeros, you will overwrite 
        # the memories you just saved! Only use custom_objects if you are changing 
        # self.n_envs between pretraining and training and need to reshape the arrays.
        
        # The RL policy is not saved with the reward model (see `save`)
        if kwargs.get("rl_policy") is None:
            raise ValueError("`rl_policy` must be passed to RewardModelTrainer.load (e.g. the policy of the loaded RL agent)")

        # We let SB3's BaseAlgorithm load everything automatically
        try:
            model = super().load(
                path = load_path, 
                env=env, 
                device=device, 
                custom_objects=custom_objects, 
                **kwargs
            )
        except ValueError as error:
            # Its message on the policy kwargs is both dictionaries, without what to pass
            if "policy_kwargs" not in kwargs:
                raise
            data = load_from_zip_file(load_path, device=device, custom_objects=custom_objects)[0]
            stored, given = design_flags(data["policy_kwargs"]), design_flags(kwargs["policy_kwargs"])
            flags = [f"{flag}={value}" for flag, value in stored.items() if given[flag] != value]
            if not flags:
                raise
            raise ValueError(f"The policy kwargs of the design differ from those of this reward model: pass "
                             f"{' '.join(flags)}, as it was trained") from error
        return model