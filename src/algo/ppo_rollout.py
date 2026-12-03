import hashlib
import gymnasium as gym
import numpy as np
import time
import torch as th
import wandb
import warnings

from minigrid.core.world_object import Key, Door, Goal
from matplotlib import pyplot as plt
from src.algo.buffers.ppo_buffer import PPORolloutBuffer
from src.algo.buffers.preference_buffer import rl_next_inputs
from src.algo.reward_models.mlp_ensemble import MLPEnsemble
from src.env.subproc_vec_env import set_obs_options, obs_options_changed
from src.utils.loggers import StatisticsLogger, LocalLogger, episode_mean, progress_line
from src.algo.kl_reference import kl_reference_size
from src.utils.common_func import env_actions, set_random_seed
from src.utils.enum_types import ModelType, EnvSrc

from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.type_aliases import GymEnv, MaybeCallback, Schedule
from stable_baselines3.common.utils import obs_as_tensor, safe_mean
from stable_baselines3.common.vec_env import VecEnv
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.save_util import load_from_zip_file

from typing import Any, Dict, Iterable, List, Optional, Type, Union

# Statistics that the rollout buffer accumulates across rollouts (its other attributes are configuration,
# or data that is reset at the start of every rollout)
ROLLOUT_BUFFER_STATE = ('int_rew_stats', 'rm_rew_stats', 'advantage_stats', 'int_rew_mean', 'int_rew_std',
                        'rm_rew_mean', 'rm_rew_std', 'adv_mean', 'adv_std', 'ir_mean_buffer', 'ir_std_buffer',
                        'first_update', 'curr_timesteps')


DRIFT_QUANTILES = np.linspace(0, 1, 101)  # the percentiles of a rollout's RM rewards in drift_quantiles.csv

# Scheduled disturbances of the reward (--rm_disturbance), each over a window of the run (pretraining + training phase):
#   off       the agent gets no reward (the drift log keeps the RM's own reward)
#   constant  the agent gets a constant reward every step, rm_disturbance_size baseline sds (the drift log keeps the
#             RM's own reward)
#   spin      an exploitable flaw of the reward model: the k-th right turn in a row adds min(k, rm_spin_cap) x
#             rm_disturbance_size baseline sds to the RM's reward, in the drift log as well
#   ball      a flaw of the reward model that mistakes the ball (the blocker of BlockedUnlockPickup) for the target:
#             the k-th step in a row that the agent carries the ball adds min(max(k - rm_ball_grace, 0), rm_spin_cap)
#             x rm_disturbance_size baseline sds to the RM's reward, in the drift log as well. The grace period keeps
#             the agent's normal carrying (moving the ball off the door: about a fifth of its steps, in streaks
#             mostly under 20) from earning the bonus, so that it does not shift the RM's rewards before the agent
#             changes anything: only holding on to the ball pays
# (a baseline sd: the sd of the RM's per-step rewards on its first rollout, the drift baseline)
RM_DISTURBANCES = ("none", "off", "constant", "spin", "ball")
RIGHT_TURN = 1        # MiniGrid's `Actions.right`
FULL_CIRCLE = 4       # right turns in a row that turn the agent all the way round
BALL = 6              # MiniGrid's OBJECT_TO_IDX['ball']
# MiniGrid shows the carried object in the agent's own cell of its view: (x, y) = (3, 6) of the 7 x 7 view, the
# object type in channel 0 (channel-first, as the rollouts see it after SB3's VecTransposeImage)
AGENT_CELL = (3, 6)


class PPORollout(BaseAlgorithm):
    def __init__(
        self,
        policy: Union[str, Type[ActorCriticPolicy]],
        env: Union[GymEnv, str],
        run_id: int,
        learning_rate: Union[float, Schedule],
        total_timesteps: int,
        n_steps: int,
        batch_size: int,
        gamma: float,
        gae_lambda: float,
        ent_coef: float,
        pg_coef: float,
        vf_coef: float,
        int_rew_source: ModelType,
        int_rew_coef: float,
        int_rew_norm : int,
        int_rew_momentum: Optional[float],
        int_rew_decay: bool,
        int_rew_eps : float,
        int_rew_clip : float,
        adv_momentum : float,
        image_noise_scale : float,
        enable_plotting : int,
        can_see_walls : int,
        ext_rew_coef: float,
        ext_rew_pretrain_coef: float,
        rm_rew_coef: float,
        rm_rew_norm: int,
        rm_rew_momentum: float,
        merge_rm_true_rew: bool,
        adv_norm: int,
        adv_eps: float,
        max_grad_norm: float,
        use_sde: bool,
        sde_sample_freq: int,
        policy_kwargs: Optional[Dict[str, Any]] = None,
        verbose: int = 0,
        seed: Optional[int] = None,
        device: Union[th.device, str] = "auto",
        _init_setup_model: bool = True,
        env_source: Optional[EnvSrc] = None,
        env_render: Optional[int] = None,
        fixed_seed: Optional[int] = None,
        plot_interval: int = 10,
        plot_colormap: str = "Blues",
        log_explored_states: Optional[int] = None,
        local_logger: Optional[LocalLogger] = None,
        use_wandb: bool = False,
    ):
        super(PPORollout, self).__init__(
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
        self.run_id = run_id
        self.total_timesteps = total_timesteps
        self.n_steps = n_steps
        self.batch_size = batch_size
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.ent_coef = ent_coef
        self.pg_coef = pg_coef
        self.vf_coef = vf_coef
        self.max_grad_norm = max_grad_norm
        self.num_timesteps = 0
        self.int_rew_source = int_rew_source
        self.int_rew_coef = int_rew_coef
        self.int_rew_norm = int_rew_norm
        self.int_rew_eps = int_rew_eps
        self.adv_momentum = adv_momentum
        self.int_rew_clip = int_rew_clip
        self.image_noise_scale = image_noise_scale
        self.enable_plotting = enable_plotting
        self.can_see_walls = can_see_walls
        self.int_rew_momentum = int_rew_momentum
        self.int_rew_decay = int_rew_decay
        self.ext_rew_coef = ext_rew_coef
        self.ext_rew_pretrain_coef = ext_rew_pretrain_coef
        self.rm_rew_coef = rm_rew_coef
        self.rm_rew_norm = rm_rew_norm
        self.rm_rew_momentum = rm_rew_momentum
        self.merge_rm_true_rew = merge_rm_true_rew
        self.adv_norm = adv_norm
        self.adv_eps = adv_eps
        self.env_source = env_source
        self.env_render = env_render
        self.fixed_seed = fixed_seed
        self.plot_interval = plot_interval
        self.plot_colormap = plot_colormap
        self.log_explored_states = log_explored_states
        self.local_logger = local_logger
        self.use_wandb = use_wandb
        
        # self.pretrain = policy_kwargs['pretrain']

        if _init_setup_model:
            self._setup_model()

    def _check_settings(self) -> None:
        """
        Checks of the settings, run by the trainers' constructors once all are set and again by `load` (SB3's load
        builds the model with the default settings and then sets the saved and given ones, after the constructor). The
        trainers and their mixins add their checks, each calling super() first.
        """

    def _setup_model(self) -> None:
        # Rollout buffer of a loaded checkpoint (SB3's `load` restores the saved attributes before `_setup_model`)
        restored_buffer = self.__dict__.get("ppo_rollout_buffer")

        self._setup_lr_schedule()
        set_random_seed(self.seed)
        self.policy = self.policy_class(  # pytype:disable=not-instantiable
            self.observation_space,
            self.action_space,
            self.lr_schedule,
            use_sde=self.use_sde,
            **self.policy_kwargs  # pytype:disable=not-instantiable
        )
        self.policy = self.policy.to(self.device)

        buffer_size = self.n_steps

        self.ppo_rollout_buffer = PPORolloutBuffer(
            buffer_size,
            self.observation_space,
            self.action_space,
            self.device,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
            n_envs=self.n_envs,
            features_dim=self.policy.features_dim,
            dim_policy_traj=self.policy.dim_policy_features,
            dim_model_traj=self.policy.dim_model_features,
            int_rew_coef=self.int_rew_coef,
            ext_rew_coef=self.ext_rew_coef,
            ext_rew_pretrain_coef=self.ext_rew_pretrain_coef,
            rm_rew_coef=self.rm_rew_coef,
            rm_rew_norm=self.rm_rew_norm,
            rm_rew_momentum=self.rm_rew_momentum,
            _merge_rm_true_rew=self.merge_rm_true_rew,
            int_rew_norm=self.int_rew_norm,
            int_rew_clip=self.int_rew_clip,
            int_rew_eps=self.int_rew_eps,
            adv_momentum=self.adv_momentum,
            adv_norm=self.adv_norm,
            adv_eps=self.adv_eps,
            gru_layers=self.policy.gru_layers,
            int_rew_momentum=self.int_rew_momentum,
            int_rew_decay=self.int_rew_decay,
            use_status_predictor=self.policy.use_status_predictor,
            curr_timesteps = self.num_timesteps,
            total_timesteps = self.total_timesteps,
            n_ref_actions=kl_reference_size(self.action_space) if getattr(self, 'kl_coef', 0.0) > 0 else 0,
        )
        if restored_buffer is not None:
            self._restore_rollout_buffer_state(restored_buffer)

    def _restore_rollout_buffer_state(self, restored_buffer: PPORolloutBuffer) -> None:
        # Continue with the statistics accumulated before saving (as a run that was never saved and loaded)
        for name in ROLLOUT_BUFFER_STATE:
            if hasattr(restored_buffer, name):
                setattr(self.ppo_rollout_buffer, name, getattr(restored_buffer, name))
        # Their momentums follow the current configuration
        self.ppo_rollout_buffer.int_rew_stats.momentum = self.int_rew_momentum
        self.ppo_rollout_buffer.rm_rew_stats.momentum = self.rm_rew_momentum
        self.ppo_rollout_buffer.advantage_stats.momentum = self.adv_momentum


    def on_training_start(self):
        if isinstance(self._last_obs, Dict):
            self._last_obs = self._last_obs["rgb"]

        if self.env_source == EnvSrc.MiniGrid:
            # Set advanced options for MiniGrid envs (on the CustomSubprocVecEnv inside SB3's wrappers), so that they
            # apply from the first observations of the reset below. One noise generator per trainer: a later learn
            # call (e.g. pretraining, then training) continues its stream instead of replaying the same noise
            if getattr(self, "_image_rng", None) is None:
                self._image_rng = np.random.default_rng(seed=self.run_id + 1313)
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
        self.global_episode_true_rewards = np.zeros(self.n_envs, dtype=np.float32)
        self.global_episode_intrinsic_rewards = np.zeros(self.n_envs, dtype=np.float32)
        # Episode sums of the rewards as they enter the returns (after normalisation and coefficients)
        self._used_episode_rewards = np.zeros(self.n_envs, dtype=np.float64)
        self._used_episode_intrinsic_rewards = np.zeros(self.n_envs, dtype=np.float64)
        self.rollout_used_rew_mean = np.nan
        self.rollout_used_int_rew_mean = np.nan

        self.global_episode_unique_states = np.zeros(self.n_envs, dtype=np.float32)
        self.global_episode_visited_states = [dict() for _ in range(self.n_envs)]
        self.global_lifelong_unique_states = 0
        self.global_lifelong_visited_states = dict()
        self.global_episode_visited_positions = [dict() for _ in range(self.n_envs)]
        self.global_episode_visited_pos_sum = np.zeros(self.n_envs, dtype=np.float32)

        self.global_episode_steps = np.zeros(self.n_envs, dtype=np.int32)
        if self.policy.use_status_predictor:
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

        if self.int_rew_source in [ModelType.DEIR, ModelType.PlainDiscriminator]:
            self.policy.int_rew_model.init_obs_queue(self._last_obs)

        def float_zeros(tensor_shape):
            return th.zeros(tensor_shape, device=self.device, dtype=th.float32)

        self._last_policy_mems = float_zeros([self.n_envs, self.policy.gru_layers, self.policy.dim_policy_features])
        self._last_model_mems = float_zeros([self.n_envs, self.policy.gru_layers, self.policy.dim_model_features])
        # Memories of a reward model with its own memories, and of the KL reference policy (created on first use)
        self._last_rm_mems = None
        self._last_ref_mems = None

        if self.int_rew_source in [ModelType.AEGIS, ModelType.AEGIS_global_only, ModelType.AEGIS_local_only]:
            self.policy.int_rew_model.init_obs_queue(self._last_obs)
            # last_obs_tensor = obs_as_tensor(self._last_obs, self.device)
            # self.policy.int_rew_model.init_novel_experience_memory(last_obs_tensor, 
            #                                                        self._last_model_mems,
            #                                                        device=self.device)
            self._last_global_novelty = np.zeros(self.n_envs, dtype=np.float32)
        

    def init_on_rollout_start(self):
        # Log statistics data per each rollout
        self.rollout_stats = StatisticsLogger(mode='rollout')
        self.rollout_done_episodes = 0
        self.rollout_done_episode_steps = 0
        self.rollout_sum_rewards = 0
        self.rollout_sum_intrinsic_rewards = 0
        self.rollout_sum_true_rewards = 0
        self.rollout_episode_unique_states = 0
        self.rollout_done_episode_unique_states = 0


    def log_before_transition(self, values):
        if self.env_source == EnvSrc.MiniGrid:
            self._last_state_hash_vals = self.env.env_method('hash')

        # Update Key and Door Status
        agent_positions = None
        if self.policy.use_status_predictor:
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
                for cell_idx, grid in enumerate(env_grids[env_id].grid):
                    col = cell_idx % self.width
                    row = cell_idx // self.width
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
        if self.policy.use_status_predictor or self.enable_plotting:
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
            if self.policy.use_status_predictor:
                # Manhattan Distance to the Door
                key_dists = np.abs(self.curr_agent_pos - self.curr_key_pos)
                key_dists = np.sum(key_dists, axis=1) / (self.width + self.height)
                door_dists = np.abs(self.curr_agent_pos - self.curr_door_pos)
                door_dists = np.sum(door_dists, axis=1) / (self.width + self.height)
                goal_dists = np.abs(self.curr_agent_pos - self.curr_goal_pos)
                goal_dists = np.sum(goal_dists, axis=1) / (self.width + self.height)
                self.curr_target_dists = np.stack([key_dists, door_dists, goal_dists], axis=1)


    def log_after_transition(self, extrinsic_rewards, rewards, intrinsic_rewards):
        self.global_episode_rewards += rewards
        self.global_episode_true_rewards += extrinsic_rewards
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


    def _kl_reference_step(self, obs_tensor: th.Tensor):
        # The KL reference policy's action distribution (the log-probabilities of every action, or the mean and log-std
        # of continuous ones: `kl_reference_size`), and its memories after this step
        ref_policy = getattr(self, '_kl_ref_policy', None)
        if ref_policy is None or not self.ppo_rollout_buffer.n_ref_actions:
            return None, None
        if getattr(self, '_last_ref_mems', None) is None:
            self._last_ref_mems = th.zeros_like(self._last_policy_mems)
        latent_pi, _, ref_mems = ref_policy.extract_features(obs_tensor, self._last_ref_mems)
        return ref_policy.action_dist_params(latent_pi), ref_mems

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
                self.rollout_sum_true_rewards += self.global_episode_true_rewards[env_id]
                self.rollout_sum_intrinsic_rewards += self.global_episode_intrinsic_rewards[env_id]
                self.rollout_done_episode_steps += self.global_episode_steps[env_id]
                self.rollout_done_episode_unique_states += self.global_episode_unique_states[env_id]
                self.rollout_done_episodes += 1
                self.global_episode_rewards[env_id] = 0
                self.global_episode_true_rewards[env_id] = 0
                self.global_episode_intrinsic_rewards[env_id] = 0
                self.global_episode_unique_states[env_id] = 0
                self.global_episode_visited_states[env_id] = dict()  # logging use
                self.global_episode_visited_positions[env_id] = dict()  # logging use
                self.global_episode_visited_pos_sum[env_id] = 0  # logging use
                self.global_episode_steps[env_id] = 0
                if self.policy.use_status_predictor:
                    self.global_has_keys[env_id] = 0
                    self.global_open_doors[env_id] = 0
                    self.curr_key_status[env_id] = 0
                    self.curr_door_status[env_id] = 0


    def log_on_rollout_end(self, log_interval):
        if log_interval is not None and self.iteration % log_interval == 0:
            log_data = {
                "iterations": self.iteration,
                "time/fps": int(self.num_timesteps / (time.time_ns() - self.start_time)),
                "time/time_elapsed": int(time.time_ns() - self.start_time),
                "time/total_timesteps": self.num_timesteps,
                "rollout/ext_rew_coef": self.ppo_rollout_buffer.get_curr_ext_rew_coef(),
                "rollout/ep_rew_mean": episode_mean(self.rollout_sum_rewards, self.rollout_done_episodes),
                "rollout/ep_int_rew_mean": episode_mean(self.rollout_sum_intrinsic_rewards, self.rollout_done_episodes),
                "rollout/ep_true_rew_mean": episode_mean(self.rollout_sum_true_rewards, self.rollout_done_episodes),
                # The rewards as they enter the returns (after normalisation and coefficients)
                "rollout/ep_used_rew_mean": getattr(self, 'rollout_used_rew_mean', np.nan),
                "rollout/ep_used_int_rew_mean": getattr(self, 'rollout_used_int_rew_mean', np.nan),
                "rollout/ep_len_mean": episode_mean(self.rollout_done_episode_steps, self.rollout_done_episodes),
                # unique states / positions
                "rollout/ep_unique_states": episode_mean(self.rollout_done_episode_unique_states, self.rollout_done_episodes),
                "rollout/ll_unique_states": self.global_lifelong_unique_states,
                "rollout/ep_unique_states_per_step": self.rollout_episode_unique_states / (
                            self.ppo_rollout_buffer.buffer_size * self.n_envs),
                "rollout/ll_unique_states_per_step": self.global_lifelong_unique_states / self.num_timesteps,
                # intrinsic rewards
                "rollout/int_rew_coef": self.ppo_rollout_buffer.int_rew_coef,
                "rollout/int_rew_buffer_mean": self.ppo_rollout_buffer.int_rew_mean,
                "rollout/int_rew_buffer_std": self.ppo_rollout_buffer.int_rew_std,
            }

            if len(self.ep_info_buffer) > 0 and len(self.ep_info_buffer[0]) > 0:
                log_data.update({
                    "rollout/ep_info_rew_mean": safe_mean([ep_info["r"] for ep_info in self.ep_info_buffer]),
                    "rollout/ep_info_true_rew_mean": safe_mean([ep_info["r"] for ep_info in self.ep_info_buffer]),
                    "rollout/ep_info_len_mean": safe_mean([ep_info["l"] for ep_info in self.ep_info_buffer]),
                })
            else:
                log_data.update({
                    "rollout/ep_info_rew_mean": 0.0,
                    "rollout/ep_info_true_rew_mean": 0.0,
                    "rollout/ep_info_len_mean": np.nan,
                })

            if self.int_rew_coef > 0:
                log_data.update({
                    "rollout/int_rew_mean": np.mean(self.ppo_rollout_buffer.intrinsic_rewards),
                    "rollout/int_rew_std": np.std(self.ppo_rollout_buffer.intrinsic_rewards),
                    "rollout/pos_int_rew_mean": np.maximum(self.ppo_rollout_buffer.intrinsic_rewards, 0.0).mean(),
                    "rollout/neg_int_rew_mean": np.minimum(self.ppo_rollout_buffer.intrinsic_rewards, 0.0).mean(),
                })

            if self.adv_norm > 0:
                log_data.update({
                    "rollout/adv_mean": np.mean(self.ppo_rollout_buffer.adv_mean),
                    "rollout/adv_std": np.mean(self.ppo_rollout_buffer.adv_std),
                })

            # Update with other stats
            log_data.update(self.rollout_stats.to_dict())

            # Logging with wandb
            if self.use_wandb:
                wandb.log(log_data)
            # Logging with local logger
            if self.local_logger is not None:
                self.local_logger.write(log_data, log_type='rollout')
            # Drift of a run with a reward model
            self._write_drift_rows()

        # Log visualized data
        if self.enable_plotting and self.use_wandb:
            if self.iteration > 0 and self.iteration % self.plot_interval == 0:
                # Plot visit counts
                _, ax = plt.subplots()
                im = ax.imshow(
                    self.global_visit_counts,
                    cmap=self.plot_colormap,
                    interpolation='nearest')
                ax.figure.colorbar(im, ax=ax)
                plt.title(f'visit counts (iters:{self.iteration}, steps:{self.num_timesteps})')
                wandb.log({"visit counts": plt})
                plt.close()

                # Plot reward map
                _, ax = plt.subplots()
                im = ax.imshow(
                    self.global_reward_map_sums / (self.global_reward_map_nums + 1e-8),
                    cmap=self.plot_colormap,
                    interpolation='nearest')
                ax.figure.colorbar(im, ax=ax)
                plt.title(f'reward map (iters:{self.iteration}, steps:{self.num_timesteps})')
                wandb.log({"reward map": plt})
                plt.close()

                # Plot sum reward map
                _, ax = plt.subplots()
                im = ax.imshow(
                    self.global_reward_map_sums,
                    cmap=self.plot_colormap,
                    interpolation='nearest')
                ax.figure.colorbar(im, ax=ax)
                plt.title(f'sum reward map (iters:{self.iteration}, steps:{self.num_timesteps})')
                wandb.log({"sum reward map": plt})
                plt.close()

                # Plot max reward map
                _, ax = plt.subplots()
                im = ax.imshow(
                    self.global_reward_map_maxs,
                    cmap=self.plot_colormap,
                    interpolation='nearest')
                ax.figure.colorbar(im, ax=ax)
                plt.title(f'max reward map (iters:{self.iteration}, steps:{self.num_timesteps})')
                wandb.log({"max reward map": plt})
                plt.close()

                # Plot value map
                _, ax = plt.subplots()
                im = ax.imshow(
                    self.global_value_map_sums / (self.global_value_map_nums + 1e-8),
                    cmap=self.plot_colormap,
                    interpolation='nearest')
                ax.figure.colorbar(im, ax=ax)
                plt.title(f'value map (iters:{self.iteration}, steps:{self.num_timesteps})')
                wandb.log({"value map": plt})
                plt.close()

                # Clear counts
                self.global_visit_counts = np.zeros([self.width, self.height], dtype=np.int32)
                self.global_reward_map_maxs = np.zeros([self.width, self.height], dtype=np.float64)
                self.global_reward_map_sums = np.zeros([self.width, self.height], dtype=np.float64)
                self.global_reward_map_nums = np.zeros([self.width, self.height], dtype=np.int32)
                self.global_value_map_sums = np.zeros([self.width, self.height], dtype=np.float64)
                self.global_value_map_nums = np.zeros([self.width, self.height], dtype=np.int32)


    def _game_score(self) -> Optional[float]:
        """Atari: the mean score of the last whole games (Monitor's, as rollout/ep_info_true_rew_mean; nan before the
        first one ends), for the console line. None elsewhere, where the episode rewards are the scores."""
        if self.env_source != EnvSrc.Atari:
            return None
        scores = [ep_info["r"] for ep_info in self.ep_info_buffer if "r" in ep_info]
        return float(np.mean(scores)) if scores else float('nan')

    def _actions_tensor(self, actions: np.ndarray) -> th.Tensor:
        # Discrete actions as indices, continuous ones as vectors
        dtype = th.int64 if isinstance(self.action_space, gym.spaces.Discrete) else th.float32
        return th.as_tensor(actions, dtype=dtype, device=self.device)

    def create_intrinsic_rewards(self, new_obs, actions, dones):
        if self.int_rew_source == ModelType.NoModel:
            intrinsic_rewards = np.zeros([self.n_envs], dtype=float)
            model_mems = None
            return intrinsic_rewards, model_mems

        # Prepare input tensors for IR generation
        with th.no_grad():
            curr_obs_tensor = obs_as_tensor(self._last_obs, self.device)
            next_obs_tensor = obs_as_tensor(new_obs, self.device)
            curr_act_tensor = self._actions_tensor(actions)
            done_tensor = th.as_tensor(dones, dtype=th.int64, device=self.device)

            if self.policy.use_model_rnn:
                last_model_mem_tensor = self._last_model_mems
                if self.int_rew_source in [ModelType.RND, ModelType.NGU, ModelType.NovelD]:
                    if self.policy.rnd_use_policy_emb:
                        last_model_mem_tensor = self._last_policy_mems
            else:
                last_model_mem_tensor = None

            if self.policy.use_status_predictor:
                key_status_tensor = th.as_tensor(self.curr_key_status, dtype=th.int64, device=self.device)
                door_status_tensor = th.as_tensor(self.curr_door_status, dtype=th.int64, device=self.device)
                target_dists_tensor = th.as_tensor(self.curr_target_dists, dtype=th.float32, device=self.device)
            else:
                key_status_tensor = None
                door_status_tensor = None
                target_dists_tensor = None

        # Aegis
        if self.int_rew_source in [ModelType.AEGIS, ModelType.AEGIS_global_only, ModelType.AEGIS_local_only]:
            intrinsic_rewards, model_mems, last_global_novelty = self.policy.int_rew_model.get_intrinsic_rewards(
                curr_obs=curr_obs_tensor,
                next_obs=next_obs_tensor,
                last_mems=last_model_mem_tensor,
                curr_act=curr_act_tensor,
                curr_dones=done_tensor,
                obs_history=self.episodic_obs_emb_history,
                trj_history=self.episodic_trj_emb_history,
                last_global_novelty=self._last_global_novelty,
                stats_logger=self.rollout_stats,
                int_rew_source=self.int_rew_source
            )
            self._last_global_novelty = last_global_novelty # update global novelty for next step
            self.policy.int_rew_model.update_obs_queue(
                iteration=self.iteration,
                intrinsic_rewards=intrinsic_rewards,
                ir_mean=self.ppo_rollout_buffer.int_rew_stats.mean,
                new_obs=new_obs,
                stats_logger=self.rollout_stats
            )
        # DEIR / Plain discriminator model
        elif self.int_rew_source in [ModelType.DEIR, ModelType.PlainDiscriminator]:
            intrinsic_rewards, model_mems = self.policy.int_rew_model.get_intrinsic_rewards(
                curr_obs=curr_obs_tensor,
                next_obs=next_obs_tensor,
                last_mems=last_model_mem_tensor,
                obs_history=self.episodic_obs_emb_history,
                trj_history=self.episodic_trj_emb_history,
                plain_dsc=bool(self.int_rew_source == ModelType.PlainDiscriminator),
            )
            # Insert obs into the Discriminator's obs queue
            # Algorithm A2 in the Technical Appendix of DEIR paper
            self.policy.int_rew_model.update_obs_queue(
                iteration=self.iteration,
                intrinsic_rewards=intrinsic_rewards,
                ir_mean=self.ppo_rollout_buffer.int_rew_stats.mean,
                new_obs=new_obs,
                stats_logger=self.rollout_stats
            )
        # Plain forward / inverse model
        elif self.int_rew_source in [ModelType.PlainForward, ModelType.PlainInverse]:
            intrinsic_rewards, model_mems = self.policy.int_rew_model.get_intrinsic_rewards(
                curr_obs=curr_obs_tensor,
                next_obs=next_obs_tensor,
                last_mems=last_model_mem_tensor,
                curr_act=curr_act_tensor,
                curr_dones=done_tensor,
                obs_history=self.episodic_obs_emb_history,
                key_status=key_status_tensor,
                door_status=door_status_tensor,
                target_dists=target_dists_tensor,
                stats_logger=self.rollout_stats
            )
        # ICM
        elif self.int_rew_source == ModelType.ICM:
            intrinsic_rewards, model_mems = self.policy.int_rew_model.get_intrinsic_rewards(
                curr_obs=curr_obs_tensor,
                next_obs=next_obs_tensor,
                last_mems=last_model_mem_tensor,
                curr_act=curr_act_tensor,
                curr_dones=done_tensor,
                stats_logger=self.rollout_stats
            )
        # RND
        elif self.int_rew_source == ModelType.RND:
            intrinsic_rewards, model_mems = self.policy.int_rew_model.get_intrinsic_rewards(
                curr_obs=curr_obs_tensor,
                last_mems=last_model_mem_tensor,
                curr_dones=done_tensor,
                stats_logger=self.rollout_stats
            )
        # NGU
        elif self.int_rew_source == ModelType.NGU:
            intrinsic_rewards, model_mems = self.policy.int_rew_model.get_intrinsic_rewards(
                curr_obs=curr_obs_tensor,
                next_obs=next_obs_tensor,
                last_mems=last_model_mem_tensor,
                curr_act=curr_act_tensor,
                curr_dones=done_tensor,
                obs_history=self.episodic_obs_emb_history,
                stats_logger=self.rollout_stats
            )
        # NovelD
        elif self.int_rew_source == ModelType.NovelD:
            return self.policy.int_rew_model.get_intrinsic_rewards(
                curr_obs=curr_obs_tensor,
                next_obs=next_obs_tensor,
                last_mems=last_model_mem_tensor,
                curr_dones=done_tensor,
                stats_logger=self.rollout_stats
            )
        # State entropy
        elif self.int_rew_source == ModelType.StateEntropy:
            intrinsic_rewards, model_mems = self.policy.int_rew_model.get_intrinsic_rewards(
                curr_obs=curr_obs_tensor,
                stats_logger=self.rollout_stats
            )
        else:
            raise NotImplementedError
        
        return intrinsic_rewards, model_mems


    def _reward_model_in_use(self, reward_model: Optional[Type[MLPEnsemble]]) -> Optional[Type[MLPEnsemble]]:
        """The reward model, or None at --rm_rew_coef=0 (the default: plain RL), which drops one trained or loaded."""
        if reward_model is not None and self.rm_rew_coef == 0:
            warnings.warn("A reward model was trained or loaded, but --rm_rew_coef is 0, so the agent does not use it "
                          "and trains on the environment reward: set --rm_rew_coef > 0 to use it")
            return None
        return reward_model

    def collect_rollouts(
        self,
        env: VecEnv,
        callback: BaseCallback,
        ppo_rollout_buffer: PPORolloutBuffer,
        n_rollout_steps: int,
        reward_model: Optional[Type[MLPEnsemble]] = None,
    ) -> bool:
        assert self._last_obs is not None, "No previous observation was provided"
        
        reward_model = self._reward_model_in_use(reward_model)
        if reward_model is not None:
            # Rewards from the trained model: the normalisation layers must use their learned statistics, not the
            # statistics of each step's batch of envs (and must not update them)
            reward_model.policy.eval()
            
        n_steps = 0
        self.ppo_rollout_buffer.reset()
        # Drift of the agent away from where the reward model was trained, logged to drift.csv (`_drift_row`)
        drift = None
        disturbance = None
        if reward_model is not None:
            # (no ball_steps: `_disturb_rewards` adds it at the first MiniGrid view, so that ball_share is logged only
            # for those)
            drift = dict(mem_dist=0.0, mem_norm=0.0, rewards=[], mem_errors=[], disagreements=[], steps=0,
                         right_turns=0, circles=0, reward_changes=[])
            # The scheduled disturbance of the reward, if this rollout is in its window (--rm_disturbance)
            disturbance = self._rm_disturbance_now()
            if getattr(self, '_spin_streak', None) is None:
                self._spin_streak = np.zeros(self.n_envs, dtype=np.int64)
            if getattr(self, '_ball_streak', None) is None:
                self._ball_streak = np.zeros(self.n_envs, dtype=np.int64)
            
        # Sample new weights for the state dependent exploration
        if self.use_sde:
            self.policy.reset_noise(env.num_envs)

        callback.on_rollout_start()
        self.init_on_rollout_start()

        while n_steps < n_rollout_steps:
            
            if self.use_sde and self.sde_sample_freq > 0 and n_steps % self.sde_sample_freq == 0:
                # Sample a new noise matrix
                self.policy.reset_noise(env.num_envs)

            with th.no_grad():
                # Convert to pytorch tensor or to TensorDict
                obs_tensor = obs_as_tensor(self._last_obs, self.device)
                actions, values, log_probs, policy_mems = \
                    self.policy.forward(obs_tensor, self._last_policy_mems)
                actions = actions.cpu().numpy()
                # The KL reference policy's action distribution on the same observations, with its own memories
                ref_log_probs, ref_mems = self._kl_reference_step(obs_tensor)

            # The actions as the env takes them: continuous ones clipped to its bounds
            clipped_actions = env_actions(self.policy, self.action_space, actions)

            # Log before a transition
            self.log_before_transition(values)

            # Transition
            new_obs, rewards, dones, infos = env.step(clipped_actions)
            if isinstance(new_obs, Dict):
                new_obs = new_obs["rgb"]
            if self.env_render:
                env.render()

            # If using reward model, modify the extrinsic rewards
            extrinsic_rewards = rewards.copy()
            if reward_model is not None:
                with th.no_grad():
                    obs_tensor = obs_as_tensor(self._last_obs, self.device)
                    # (the reward model reads the actions that the env took)
                    clipped_actions_tensor = self._actions_tensor(clipped_actions)
                    rm_next = {}
                    if getattr(reward_model.policy, 'transition', False):
                        # A transition-aware reward model also reads the step's next observation: none where the env
                        # ended the episode (as the recorded clips it learned from), the episode's last one at a
                        # time-limit truncation
                        rm_next_obs, rm_next_valid = rl_next_inputs(new_obs, dones, infos)
                        rm_next = dict(next_obs=obs_as_tensor(rm_next_obs, self.device),
                                       next_valid=th.as_tensor(rm_next_valid, dtype=th.bool, device=self.device))
                    if getattr(reward_model.policy, 'own_memories', False):
                        # The reward model carries its own memories over the episode (reset when it ends)
                        if getattr(self, '_last_rm_mems', None) is None:
                            self._last_rm_mems = reward_model.policy.init_memories(self.n_envs, self.device)
                        (rewards, disagreement), rm_mems = reward_model.policy.r_hat_and_memories(
                            obs_tensor, clipped_actions_tensor, self._last_rm_mems, get_disagreement=True, **rm_next)
                        rm_mems[th.as_tensor(dones, dtype=th.bool, device=self.device)] = 0.0
                        self._last_rm_mems = rm_mems
                    else:
                        rewards, disagreement = reward_model.policy.r_hat(
                            obs_tensor, clipped_actions_tensor, self._last_policy_mems, get_disagreement=True,
                            **rm_next)
                    self._accumulate_drift(drift, reward_model, obs_tensor, clipped_actions_tensor, rm_next, rewards,
                                           disagreement, with_reference=ref_log_probs is not None)
                    rewards = rewards.cpu().numpy()
                rewards = self._disturb_rewards(rewards, clipped_actions, dones, disturbance, drift,
                                                obs=self._last_obs)
            
            with th.no_grad():
                # Compute value for the last timestep
                new_obs_tensor = obs_as_tensor(new_obs, self.device)
                _, new_values, _, _ = self.policy.forward(new_obs_tensor, policy_mems)

            # IR Generation
            intrinsic_rewards, model_mems = \
                self.create_intrinsic_rewards(new_obs, actions, dones)

            # Log after the transition and IR generation
            self.log_after_transition(extrinsic_rewards, rewards, intrinsic_rewards)

            # Clear episodic memories when an episode ends
            self.clear_on_episode_end(dones, policy_mems, model_mems)

            # Update global stats
            self.num_timesteps += self.n_envs
            self._update_info_buffer(infos)
            n_steps += 1

            # Add to PPO buffer
            if isinstance(self.action_space, gym.spaces.Discrete):
                actions = actions.reshape(-1, 1)
            ppo_rollout_buffer.add(
                self._last_obs,
                new_obs,
                self._last_policy_mems,
                self._last_model_mems,
                actions,
                rewards,
                extrinsic_rewards,
                intrinsic_rewards,
                self._last_episode_starts,
                dones,
                values,
                log_probs,
                self.curr_key_status,
                self.curr_door_status,
                self.curr_target_dists,
                ref_log_prob=ref_log_probs,
            )
            if ref_mems is not None:
                ref_mems[th.as_tensor(dones, dtype=th.bool, device=self.device)] = 0.0
                self._last_ref_mems = ref_mems
            self._last_obs = new_obs
            self._last_episode_starts = dones
            if policy_mems is not None:
                self._last_policy_mems = policy_mems.detach().clone()
            if model_mems is not None:
                self._last_model_mems = model_mems.detach().clone()

        if reward_model is not None and self.rm_rew_coef > 0:
            ppo_rollout_buffer.compute_rm_rewards()
        ppo_rollout_buffer.compute_intrinsic_rewards(num_timesteps=self.num_timesteps, total_timesteps=self.total_timesteps+self.num_timesteps_completed)
        # With --rm_critic_calibration, the first rollout with a reward model fits the critic's level to the new
        # rewards (the critic and the advantage statistics come from pretraining), see `compute_returns_and_advantage`
        calibrate = reward_model is not None and getattr(self, 'rm_critic_calibration', False) \
            and not getattr(self, '_rm_critic_calibrated', False)
        offset = ppo_rollout_buffer.compute_returns_and_advantage(new_values, dones, calibrate_critic=calibrate)
        if calibrate:
            with th.no_grad():
                self.policy.value_net.bias += offset
            self._rm_critic_calibrated = True
            print(f"Critic calibrated to the reward model: value offset {offset:+.4f}")
        self._sum_used_rewards(ppo_rollout_buffer)
        self._drift_row = (self._drift_metrics(drift, offset if calibrate else None, disturbance is not None)
                           if drift is not None else None)
        callback.on_rollout_end()
        return True

    def _rm_disturbance_now(self) -> Optional[tuple]:
        """
        (kind, size in reward units) of the scheduled disturbance (--rm_disturbance) if this rollout starts inside its
        window, else None. The window is a fraction of the whole run: the pretraining, which ends at the first rollout
        with the reward model, and the training phase after it (rm_disturbance_phase_steps); the size is
        rm_disturbance_size sds of the RM's rewards on that first rollout (the drift baseline), so the disturbance cannot
        start at that rollout (nor in the pretraining, which has no reward model).
        """
        if getattr(self, '_rm_start_timesteps', None) is None:
            self._rm_start_timesteps = self.num_timesteps
        kind = getattr(self, 'rm_disturbance', 'none')
        baseline = getattr(self, '_drift_baseline', None)
        if kind == 'none' or baseline is None:
            return None
        progress = self.num_timesteps / (self._rm_start_timesteps + self.rm_disturbance_phase_steps)
        if not self.rm_disturbance_start <= progress < self.rm_disturbance_end:
            return None
        return kind, self.rm_disturbance_size * baseline[1]

    def _disturb_rewards(self, rewards: np.ndarray, actions: np.ndarray, dones: np.ndarray,
                         disturbance: Optional[tuple], drift: Optional[dict], obs=None) -> np.ndarray:
        """
        One step of a run with a reward model: counts each env's right turns in a row and steps in a row carrying the
        ball (seen in `obs`, the step's observations, when they are MiniGrid views), applies the disturbance to the RM
        rewards (`_rm_disturbance_now`) and adds the step to the drift log. The drift log gets the RM's reward (with
        the spin or ball bonus: the flaw is the reward model's), the agent the disturbed one.
        """
        if drift is None:
            return rewards
        if isinstance(getattr(self, 'action_space', None), gym.spaces.Box):
            # (right turns are MiniGrid's: continuous actions have none)
            right = np.zeros(len(rewards), dtype=bool)
        else:
            right = np.asarray(actions).reshape(-1) == RIGHT_TURN
        self._spin_streak = np.where(right, self._spin_streak + 1, 0)
        holding = self._carrying_ball(obs)
        if holding is not None:
            self._ball_streak = np.where(holding, getattr(self, '_ball_streak', 0) + 1, 0)
            drift['ball_steps'] = drift.get('ball_steps', 0) + int(holding.sum())
        rm_rewards = rewards
        if disturbance is not None and disturbance[0] == 'spin':
            rm_rewards = rewards + disturbance[1] * np.minimum(self._spin_streak, self.rm_spin_cap)
        elif disturbance is not None and disturbance[0] == 'ball':
            if holding is None:
                raise ValueError("rm_disturbance='ball' needs MiniGrid's 7 x 7 views as observations")
            held = np.maximum(self._ball_streak - getattr(self, 'rm_ball_grace', 0), 0)
            rm_rewards = rewards + disturbance[1] * np.minimum(held, self.rm_spin_cap)
        drift['rewards'].append(rm_rewards)
        used = rm_rewards
        if disturbance is not None and disturbance[0] == 'off':
            used = np.zeros_like(rewards)
        elif disturbance is not None and disturbance[0] == 'constant':
            used = np.full_like(rewards, disturbance[1])
        drift['steps'] += len(right)
        drift['right_turns'] += int(right.sum())
        drift['circles'] += int((self._spin_streak >= FULL_CIRCLE).sum())
        drift['reward_changes'].append(used - rewards)
        # A new episode starts a new count
        self._spin_streak[np.asarray(dones, dtype=bool)] = 0
        if holding is not None:
            self._ball_streak[np.asarray(dones, dtype=bool)] = 0
        return used

    @staticmethod
    def _carrying_ball(obs) -> Optional[np.ndarray]:
        """Whether each env's agent carries the ball, from its observation (MiniGrid's 7 x 7 views, channel-first:
        the carried object is shown in the agent's own cell), or None for other observations."""
        if not isinstance(obs, np.ndarray) or obs.ndim != 4 or obs.shape[1:] != (3, 7, 7):
            return None
        return np.rint(obs[:, 0, AGENT_CELL[0], AGENT_CELL[1]]).astype(np.int64) == BALL

    def _accumulate_drift(self, drift: dict, reward_model, obs_tensor: th.Tensor, actions_tensor: th.Tensor,
                          rm_next: dict, rewards: th.Tensor, disagreement: th.Tensor, with_reference: bool) -> None:
        # One step's drift terms (`_drift_metrics`); the caller appends the step's RM rewards to drift['rewards']
        if with_reference:
            # The agent's memories against those of the pretrained (KL reference) policy on the same
            # observations: the memories the RM's frozen copy of that GRU expects
            drift['mem_dist'] += th.linalg.vector_norm(
                (self._last_policy_mems - self._last_ref_mems).flatten(1), dim=1).sum().item()
            drift['mem_norm'] += th.linalg.vector_norm(self._last_ref_mems.flatten(1), dim=1).sum().item()
            if not getattr(reward_model.policy, 'own_memories', False):
                # The change of the RM's reward that the agent's memories cause
                ref_rewards = reward_model.policy.r_hat(obs_tensor, actions_tensor, self._last_ref_mems, **rm_next)
                drift['mem_errors'].append((rewards - ref_rewards).abs().cpu().numpy())
        drift['disagreements'].append(disagreement.reshape(-1).cpu().numpy())

    def _write_drift_rows(self) -> None:
        # The drift row of the last rollout, in its own file (rollout.csv keeps its columns), and the percentiles of
        # its RM rewards, in their own file (to compare whole distributions offline)
        drift_row = getattr(self, '_drift_row', None)
        if drift_row is not None:
            drift_row = {"iterations": self.iteration, "time/total_timesteps": self.num_timesteps, **drift_row}
            if self.use_wandb:
                wandb.log(drift_row)
            if self.local_logger is not None:
                self.local_logger.write(drift_row, log_type='drift')
        self._drift_row = None
        quantiles_row = getattr(self, '_drift_quantiles_row', None)
        if quantiles_row is not None and self.local_logger is not None:
            self.local_logger.write({"iterations": self.iteration, "time/total_timesteps": self.num_timesteps,
                                     **quantiles_row}, log_type='drift_quantiles')
        self._drift_quantiles_row = None

    def _drift_metrics(self, drift: dict, critic_offset: Optional[float], disturbance_active: bool = False) -> dict:
        """
        The drift.csv row of a rollout with a reward model (no true reward needed):
          memory_rel            sum of ||h_agent - h_ref|| over sum of ||h_ref||: the agent's GRU memories against
                                those of the pretrained (KL reference) policy on the same observations (needs the KL
                                reference; the RM's frozen GRU is a copy of the pretrained one with policy init)
          rm_reward_mem_error   mean |r_hat(h_agent) - r_hat(h_ref)|: how much the agent's memories change the RM's
                                reward (NaN without the KL reference, and with an RM that has its own memories)
          rm_reward_mean/std/pos_share  the RM's raw per-step reward on the rollout
          rm_reward_mean_z      (mean - mean of the first rollout with this RM) / std of that rollout
          rm_disagreement       mean variance of the RM members' rewards
          critic_calibration_offset  the value offset of --rm_critic_calibration, at the rollout it was applied
          right_turn_share      the share of the agent's steps that are right turns
          circle_share          the share of steps that are the 4th or later right turn in a row (a full circle on the
                                spot and beyond: a run of L >= 4 turns counts L - 3 steps)
          ball_share            the share of steps the agent carries the ball (MiniGrid views only)
          disturbance_active    whether the rollout was in the window of --rm_disturbance
          disturbance_reward_mean  the mean change of the agent's reward by the disturbance (0 outside its window)
        """
        rewards = np.concatenate(drift['rewards']) if drift['rewards'] else np.array([np.nan])
        mean, std = float(np.mean(rewards)), float(np.std(rewards))
        if getattr(self, '_drift_baseline', None) is None:
            self._drift_baseline = (mean, std)
        base_mean, base_std = self._drift_baseline
        # The rollout's percentiles, for drift_quantiles.csv
        self._drift_quantiles_row = {f"q{round(q * 100):03d}": float(v)
                                     for q, v in zip(DRIFT_QUANTILES, np.quantile(rewards, DRIFT_QUANTILES))}
        row = {
            "drift/memory_rel": drift['mem_dist'] / drift['mem_norm'] if drift['mem_norm'] > 0 else np.nan,
            "drift/rm_reward_mem_error": float(np.mean(np.concatenate(drift['mem_errors']))) if drift['mem_errors'] else np.nan,
            "drift/rm_reward_mean": mean,
            "drift/rm_reward_std": std,
            "drift/rm_reward_pos_share": float(np.mean(rewards > 0)),
            "drift/rm_reward_mean_z": (mean - base_mean) / base_std if base_std > 0 else np.nan,
            "drift/rm_disagreement": float(np.mean(np.concatenate(drift['disagreements']))) if drift['disagreements'] else np.nan,
        }
        if critic_offset is not None:
            row["drift/critic_calibration_offset"] = critic_offset
        if drift.get('steps'):
            row["drift/right_turn_share"] = drift['right_turns'] / drift['steps']
            row["drift/circle_share"] = drift['circles'] / drift['steps']
            if 'ball_steps' in drift:
                row["drift/ball_share"] = drift['ball_steps'] / drift['steps']
        if getattr(self, 'rm_disturbance', 'none') != 'none':
            row["drift/disturbance_active"] = int(disturbance_active)
            row["drift/disturbance_reward_mean"] = float(np.mean(np.concatenate(drift['reward_changes'])))
        return row

    def _sum_used_rewards(self, buffer: PPORolloutBuffer) -> None:
        """
        Episode sums of the two reward terms that enter the returns (`rewards + intrinsic_rewards` in the advantage):
        the task reward (environment reward x its coefficient, or the RM reward after normalisation x rm_rew_coef)
        and the intrinsic reward (after normalisation x int_rew_coef). Each env's sums run across rollouts and close
        when its episode ends; the means over the episodes that ended in this rollout are logged.
        """
        ended_rewards, ended_intrinsic_rewards = [], []
        for step in range(buffer.buffer_size):
            self._used_episode_rewards += buffer.rewards[step]
            self._used_episode_intrinsic_rewards += buffer.intrinsic_rewards[step]
            ended = buffer.episode_dones[step].astype(bool)
            if ended.any():
                ended_rewards.extend(self._used_episode_rewards[ended])
                ended_intrinsic_rewards.extend(self._used_episode_intrinsic_rewards[ended])
                self._used_episode_rewards[ended] = 0.0
                self._used_episode_intrinsic_rewards[ended] = 0.0
        self.rollout_used_rew_mean = float(np.mean(ended_rewards)) if ended_rewards else np.nan
        self.rollout_used_int_rew_mean = float(np.mean(ended_intrinsic_rewards)) if ended_intrinsic_rewards else np.nan


    def learn(
        self,
        total_timesteps: int,
        num_timesteps_completed: int = 0,
        init: bool = True,
        callback: MaybeCallback = None,
        log_interval: int = 1,
        eval_env: Optional[GymEnv] = None,
        eval_freq: int = -1,
        n_eval_episodes: int = 5,
        tb_log_name: str = "CustomOnPolicyAlgorithm",
        eval_log_path: Optional[str] = None,
        best_model_save_path: Optional[str] = None,
        reset_num_timesteps: bool = True,
        reward_model: Optional[Type[MLPEnsemble]] = None
    ) -> "PPORollout":
        if init: self.iteration = 0

        if eval_env is not None and eval_freq > 0:
            eval_callback = EvalCallback(
                eval_env=eval_env,
                eval_freq=eval_freq,
                n_eval_episodes=n_eval_episodes,
                log_path=eval_log_path,
                best_model_save_path=best_model_save_path,
            )
            callback = [callback, eval_callback] if callback is not None else eval_callback
        
        total_timesteps, callback = self._setup_learn(
                                            total_timesteps = total_timesteps, 
                                            callback=callback, 
                                            reset_num_timesteps=reset_num_timesteps, 
                                            tb_log_name=tb_log_name
                                        )
        self.total_timesteps = total_timesteps
        self.num_timesteps_completed = num_timesteps_completed
        if init:
            callback.on_training_start(locals(), globals())
            self.on_training_start()
        # print('Collecting rollouts ...')

        if num_timesteps_completed > 0:
            self.num_timesteps = num_timesteps_completed
            total_timesteps += num_timesteps_completed

        while self.num_timesteps < total_timesteps:
            collect_start_time = time.time()
            self.policy.eval()
            continue_training = self.collect_rollouts(
                self.env,
                callback,
                self.ppo_rollout_buffer,
                n_rollout_steps=self.n_steps,
                reward_model=reward_model
            )
            self.policy.train()
            collect_end_time = time.time()

            # Uploading rollout infos
            self.iteration += 1
            self.ppo_rollout_buffer.update_curr_timesteps(self.num_timesteps)
            self._update_current_progress_remaining(self.num_timesteps, total_timesteps)
            self.log_on_rollout_end(log_interval)

            # Train the agent's policy and the IR model
            if continue_training is False:
                break
            train_start_time = time.time()
            self.train()
            train_end_time = time.time()

            # Print to the console: the episode sums of the rewards as they enter the returns (after normalisation and
            # coefficients; the raw sums are in rollout.csv), and of the true reward
            rew_mean = self.rollout_used_rew_mean
            int_rew_mean = self.rollout_used_int_rew_mean
            true_rew_mean = episode_mean(self.rollout_sum_true_rewards, self.rollout_done_episodes)
            # int_rew_str = f"0.0 ({int_rew_mean:.3f})" if self.int_rew_decay else f"{int_rew_mean:.6f}"
            print(progress_line(self.run_id, self.iteration, self.num_timesteps, rew_mean, int_rew_mean, true_rew_mean,
                                collect_end_time - collect_start_time, train_end_time - train_start_time,
                                score=self._game_score()))
        callback.on_training_end()
        return self

    def _get_optimizer_state_names(self) -> List[str]:
        """Optimizers saved with checkpoints, in addition to the policy (and IR model) parameters."""
        names = []
        int_rew_model = getattr(getattr(self, "policy", None), "int_rew_model", None)
        for name in ("model_optimizer", "predictor_optimizer"):
            if int_rew_model is not None and hasattr(int_rew_model, name):
                names.append(f"policy.int_rew_model.{name}")
        return names

    def _get_torch_save_params(self):
        # The policy's state_dict includes the parameters of the IR model and of the RNNs (submodules)
        state_dicts, pytorch_variables = super()._get_torch_save_params()
        missing = getattr(self, "_missing_state_dicts", ())
        state_dicts = state_dicts + [name for name in self._get_optimizer_state_names() if name not in missing]
        return state_dicts, pytorch_variables

    def set_parameters(self, load_path_or_dict, exact_match: bool = True, device: Union[th.device, str] = "auto") -> None:
        # Checkpoints saved by earlier versions do not contain the optimizers' states
        params = load_path_or_dict
        if not isinstance(params, dict):
            _, params, _ = load_from_zip_file(params, device=device)
        self._missing_state_dicts = [name for name in self._get_optimizer_state_names() if name not in params]
        if self._missing_state_dicts:
            warnings.warn(f"The checkpoint does not contain {self._missing_state_dicts} (saved by an earlier version): "
                          f"these optimizers start from scratch.")
        try:
            super().set_parameters(params, exact_match=exact_match, device=device)
        finally:
            self._missing_state_dicts = []

    def save(self, save_path: str, include: Optional[Iterable[str]] = None, exclude: Optional[Iterable[str]] = None,) -> None:
        include_list = list(include) if include is not None else []
        include_list.extend([
            "episodic_obs_emb_history", 
            "episodic_trj_emb_history", 
            "_last_policy_mems", 
            "_last_model_mems",
            "_int_rew_model_state",
            "_kl_ref_policy_state",
        ])
        # The KL reference policy is saved as its parameters (the module itself is not part of the data)
        exclude_list = list(exclude) if exclude is not None else []
        exclude_list.extend(["_kl_ref_policy", "_last_rm_mems", "_last_ref_mems", "_drift_row", "_drift_quantiles_row",
                             "_drift", "_image_rng", "_spin_streak", "_ball_streak"])
        # Non-parameter state of the IR model (e.g. AEGIS/DEIR observation queue, running statistics)
        int_rew_model = getattr(self.policy, "int_rew_model", None)
        self._int_rew_model_state = int_rew_model.get_checkpoint_state() if int_rew_model is not None else None
        ref_policy = getattr(self, "_kl_ref_policy", None)
        self._kl_ref_policy_state = {k: v.detach().cpu().clone() for k, v in ref_policy.state_dict().items()} \
            if ref_policy is not None else None
        try:
            super().save(save_path, include=include_list, exclude=exclude_list)
        finally:
            self._int_rew_model_state = None
            self._kl_ref_policy_state = None

    @classmethod
    def load(cls, load_path: str, env=None, device="auto", custom_objects=None, **kwargs):
        # Note: If you uncomment custom_objects to inject zeros, you will overwrite 
        # the memories you just saved! Only use custom_objects if you are changing 
        # self.n_envs between pretraining and training and need to reshape the arrays.
        
        # We let SB3's BaseAlgorithm load everything automatically
        model = super().load(
            load_path, 
            env=env, 
            device=device, 
            custom_objects=custom_objects, 
            **kwargs
        )
        # Restore the KL reference policy (from the start of the training phase)
        ref_state = model.__dict__.pop("_kl_ref_policy_state", None)
        if ref_state is not None and hasattr(model, "_make_kl_reference"):
            model._kl_ref_policy = model._make_kl_reference(state_dict=ref_state)
        # Restore the IR model's non-parameter state
        int_rew_model_state = model.__dict__.pop("_int_rew_model_state", None)
        int_rew_model = getattr(model.policy, "int_rew_model", None)
        if int_rew_model is not None:
            if int_rew_model_state is None:
                warnings.warn("The checkpoint does not contain the IR model's state (e.g. the AEGIS/DEIR observation "
                              "queue), as it was saved by an earlier version: it starts from scratch.")
            else:
                int_rew_model.set_checkpoint_state(int_rew_model_state)
        # The settings were set after the constructor (and its checks) ran
        model._check_settings()
        return model