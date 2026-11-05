import gymnasium as gym
import numpy as np
import time
import torch as th
import wandb

from src.algo.buffers.preference_buffer import rl_next_inputs
from src.algo.buffers.sac_buffer import SACReplayBuffer
from src.algo.ppo_rollout import PPORollout
from src.algo.reward_models.mlp_ensemble import MLPEnsemble
from src.utils.loggers import StatisticsLogger, LocalLogger, episode_mean, progress_line
from src.utils.common_func import set_random_seed
from src.utils.enum_types import ModelType, EnvSrc

from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.policies import BasePolicy
from stable_baselines3.common.preprocessing import is_image_space
from stable_baselines3.common.save_util import load_from_pkl, save_to_pkl
from stable_baselines3.common.type_aliases import GymEnv, MaybeCallback, Schedule
from stable_baselines3.common.utils import obs_as_tensor, safe_mean
from stable_baselines3.common.vec_env import VecEnv
from stable_baselines3.common.callbacks import EvalCallback

from typing import Any, Dict, Optional, Type, Union


class SACRollout(PPORollout):
    """
    Off-policy counterpart of `PPORollout`. Episode bookkeeping, logging helpers
    and intrinsic reward generation are inherited from `PPORollout`; transitions
    are stored in a `SACReplayBuffer` and the policy is updated every `train_freq`
    steps. One iteration (used for logging) spans `n_steps` steps per env.
    """
    def __init__(
        self,
        policy: Union[str, Type[BasePolicy]],
        env: Union[GymEnv, str],
        run_id: int,
        learning_rate: Union[float, Schedule],
        total_timesteps: int,
        n_steps: int,
        batch_size: int,
        buffer_size: int,
        learning_starts: int,
        train_freq: int,
        gradient_steps: int,
        gamma: float,
        ent_coef: Union[str, float],
        int_rew_source: ModelType,
        int_rew_coef: float,
        int_rew_norm : int,
        int_rew_momentum: Optional[float],
        int_rew_decay: bool,
        int_rew_eps : float,
        int_rew_clip : float,
        image_noise_scale : float,
        enable_plotting : int,
        can_see_walls : int,
        ext_rew_coef: float,
        ext_rew_pretrain_coef: float,
        rm_rew_coef: float,
        rm_rew_norm: int,
        rm_rew_momentum: float,
        merge_rm_true_rew: bool,
        max_grad_norm: Optional[float],
        handle_timeout_termination: bool = True,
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
        # PPO-specific arguments (GAE, PG/VF coefficients, advantage normalization) are unused by SAC
        super(SACRollout, self).__init__(
            policy=policy,
            env=env,
            run_id=run_id,
            learning_rate=learning_rate,
            total_timesteps=total_timesteps,
            n_steps=n_steps,
            batch_size=batch_size,
            gamma=gamma,
            gae_lambda=1.0,
            ent_coef=ent_coef,
            pg_coef=0.0,
            vf_coef=0.0,
            int_rew_source=int_rew_source,
            int_rew_coef=int_rew_coef,
            int_rew_norm=int_rew_norm,
            int_rew_momentum=int_rew_momentum,
            int_rew_decay=int_rew_decay,
            int_rew_eps=int_rew_eps,
            int_rew_clip=int_rew_clip,
            adv_momentum=0.0,
            image_noise_scale=image_noise_scale,
            enable_plotting=enable_plotting,
            can_see_walls=can_see_walls,
            ext_rew_coef=ext_rew_coef,
            ext_rew_pretrain_coef=ext_rew_pretrain_coef,
            rm_rew_coef=rm_rew_coef,
            rm_rew_norm=rm_rew_norm,
            rm_rew_momentum=rm_rew_momentum,
            merge_rm_true_rew=merge_rm_true_rew,
            adv_norm=0,
            adv_eps=0.0,
            max_grad_norm=max_grad_norm,
            use_sde=False,
            sde_sample_freq=-1,
            policy_kwargs=policy_kwargs,
            verbose=verbose,
            seed=seed,
            device=device,
            _init_setup_model=False,
            env_source=env_source,
            env_render=env_render,
            fixed_seed=fixed_seed,
            plot_interval=plot_interval,
            plot_colormap=plot_colormap,
            log_explored_states=log_explored_states,
            local_logger=local_logger,
            use_wandb=use_wandb,
        )
        self.buffer_size = buffer_size
        self.learning_starts = learning_starts
        self.train_freq = train_freq
        self.gradient_steps = gradient_steps
        self.handle_timeout_termination = handle_timeout_termination
        # Parameter fingerprint of the reward model used to relabel the replay buffer
        self._rm_fingerprint = None

        if _init_setup_model:
            self._setup_model()

    @property
    def ppo_rollout_buffer(self) -> SACReplayBuffer:
        # Methods inherited from `PPORollout` (e.g. `create_intrinsic_rewards`)
        # read the intrinsic reward statistics from `ppo_rollout_buffer`
        return self.replay_buffer

    def _setup_model(self) -> None:
        self._setup_lr_schedule()
        set_random_seed(self.seed)
        self.policy = self.policy_class(  # pytype:disable=not-instantiable
            self.observation_space,
            self.action_space,
            self.lr_schedule,
            **self.policy_kwargs  # pytype:disable=not-instantiable
        )
        self.policy = self.policy.to(self.device)

        # Store images as uint8 unless noise is added to the observations
        obs_space = self.policy.observation_space
        if is_image_space(obs_space) and self.image_noise_scale <= 0:
            obs_dtype = obs_space.dtype
        else:
            obs_dtype = np.float32

        self.replay_buffer = SACReplayBuffer(
            self.buffer_size,
            self.observation_space,
            self.action_space,
            self.device,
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
            gru_layers=self.policy.gru_layers,
            int_rew_momentum=self.int_rew_momentum,
            int_rew_decay=self.int_rew_decay,
            use_status_predictor=self.policy.use_status_predictor,
            curr_timesteps=self.num_timesteps,
            total_timesteps=self.total_timesteps,
            obs_dtype=obs_dtype,
            handle_timeout_termination=self.handle_timeout_termination,
        )


    def init_on_rollout_start(self):
        super(SACRollout, self).init_on_rollout_start()
        self.rollout_steps = 0


    def log_on_rollout_end(self, log_interval):
        if log_interval is not None and self.iteration % log_interval == 0:
            n_rollout_transitions = max(self.rollout_steps * self.n_envs, 1)
            log_data = {
                "iterations": self.iteration,
                "time/fps": int(self.num_timesteps / ((time.time_ns() - self.start_time) / 1e9)),
                "time/time_elapsed": int(time.time_ns() - self.start_time),
                "time/total_timesteps": self.num_timesteps,
                "rollout/ext_rew_coef": self.replay_buffer.get_curr_ext_rew_coef(),
                "rollout/ep_rew_mean": episode_mean(self.rollout_sum_rewards, self.rollout_done_episodes),
                "rollout/ep_int_rew_mean": episode_mean(self.rollout_sum_intrinsic_rewards, self.rollout_done_episodes),
                "rollout/ep_true_rew_mean": episode_mean(self.rollout_sum_true_rewards, self.rollout_done_episodes),
                "rollout/ep_len_mean": episode_mean(self.rollout_done_episode_steps, self.rollout_done_episodes),
                # unique states / positions
                "rollout/ep_unique_states": episode_mean(self.rollout_done_episode_unique_states, self.rollout_done_episodes),
                "rollout/ll_unique_states": self.global_lifelong_unique_states,
                "rollout/ep_unique_states_per_step": self.rollout_episode_unique_states / n_rollout_transitions,
                "rollout/ll_unique_states_per_step": self.global_lifelong_unique_states / self.num_timesteps,
                # intrinsic rewards
                "rollout/int_rew_coef": self.replay_buffer.get_curr_int_rew_coef(),
                "rollout/int_rew_buffer_mean": self.replay_buffer.int_rew_mean,
                "rollout/int_rew_buffer_std": self.replay_buffer.int_rew_std,
                # replay buffer
                "rollout/replay_buffer_size": self.replay_buffer.size() * self.n_envs,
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

            # Update with other stats (incl. raw intrinsic rewards of this iteration)
            log_data.update(self.rollout_stats.to_dict())

            # Logging with wandb
            if self.use_wandb:
                wandb.log(log_data)
            # Logging with local logger
            if self.local_logger is not None:
                self.local_logger.write(log_data, log_type='rollout')
            # Drift of a run with a reward model (`PPORollout._write_drift_rows`)
            self._write_drift_rows()

        # Log visualized data (reuses PPO's plots)
        super(SACRollout, self).log_on_rollout_end(log_interval=None)


    def sample_random_actions(self) -> np.ndarray:
        # Uniformly sampled actions for warm-up, in the policy's action scale
        actions = np.array([self.action_space.sample() for _ in range(self.n_envs)])
        if isinstance(self.action_space, gym.spaces.Box):
            actions = self.policy.scale_action(actions)
        return actions


    def get_next_obs_for_buffer(self, new_obs, dones, infos) -> np.ndarray:
        # VecEnvs reset finished episodes automatically, so the actual last
        # observation of an episode is only available in the infos
        next_obs = np.array(new_obs).copy()
        for env_id, done in enumerate(dones):
            if done and infos[env_id].get("terminal_observation") is not None:
                terminal_obs = infos[env_id]["terminal_observation"]
                if isinstance(terminal_obs, Dict):
                    terminal_obs = terminal_obs["rgb"]
                next_obs[env_id] = terminal_obs
        return next_obs


    def _ref_log_probs_of(self, obs_tensor: th.Tensor, mems: th.Tensor):
        # Log-probabilities of every action under the KL reference policy, and its memories after the step
        features, ref_mems = self._kl_ref_policy.extract_features(obs_tensor, mems)
        _, ref_log_probs = self._kl_ref_policy.action_probs(features)
        return ref_log_probs, ref_mems

    def _kl_reference_step(self, obs_tensor: th.Tensor):
        # As `PPORollout._kl_reference_step`: the reference runs along its own memories over the episode
        if getattr(self, '_kl_ref_policy', None) is None or not getattr(self.replay_buffer, 'n_ref_actions', 0) \
                or getattr(self, 'kl_coef', 0.0) <= 0:
            return None, None
        if getattr(self, '_last_ref_mems', None) is None:
            self._last_ref_mems = th.zeros_like(self._last_policy_mems)
        return self._ref_log_probs_of(obs_tensor, self._last_ref_mems)

    def _enable_kl_reference_in_buffer(self) -> None:
        """
        With a KL reference policy, the replay buffer stores its log-probabilities with each transition, as the PPO
        rollout buffer does. The transitions already stored (pretraining's, loaded with the checkpoint) get the
        reference's log-probabilities with the agent's memories stored with them, which are the memories the actor
        loss reads; when the reference is created they are the pretrained policy's own.
        """
        # (as PPO's rollout buffer, only with a KL penalty: a reference loaded with a checkpoint is unused otherwise)
        if getattr(self, '_kl_ref_policy', None) is None or getattr(self, 'kl_coef', 0.0) <= 0:
            return
        if not isinstance(self.action_space, gym.spaces.Discrete):
            raise NotImplementedError("The KL penalty of SAC is only implemented for discrete actions")
        self.replay_buffer.enable_ref_log_probs(
            int(self.action_space.n), lambda obs, mems: self._ref_log_probs_of(obs, mems)[0],
            batch_size=max(self.batch_size, 1024))

    def collect_rollouts(
        self,
        env: VecEnv,
        callback: BaseCallback,
        replay_buffer: SACReplayBuffer,
        n_rollout_steps: int,
        reward_model: Optional[Type[MLPEnsemble]] = None,
    ) -> bool:
        assert self._last_obs is not None, "No previous observation was provided"

        # For Debugging: if reward model is not used, set it to None to avoid unnecessary computation
        if reward_model is not None and self.rm_rew_coef == 0:
            reward_model = None
        if reward_model is not None:
            self._check_rm_memories(reward_model)
            # Rewards from the trained model: the normalisation layers must use their learned statistics, not the
            # statistics of each step's batch of envs (and must not update them)
            reward_model.policy.eval()

        n_steps = 0
        callback.on_rollout_start()

        while n_steps < n_rollout_steps:
            with th.no_grad():
                # Convert to pytorch tensor or to TensorDict
                obs_tensor = obs_as_tensor(self._last_obs, self.device)
                actions, values, log_probs, policy_mems = \
                    self.policy.forward(obs_tensor, self._last_policy_mems)
                actions = actions.cpu().numpy()
                # The KL reference policy's action distribution on the same observations, with its own memories
                ref_log_probs, ref_mems = self._kl_reference_step(obs_tensor)

            # Sample random actions during warm-up
            if self.num_timesteps < self.learning_starts:
                actions = self.sample_random_actions()

            # Rescale and perform action
            clipped_actions = actions
            if isinstance(self.action_space, gym.spaces.Box):
                # Policy actions lie in [-1, 1]
                clipped_actions = np.clip(self.policy.unscale_action(actions), self.action_space.low, self.action_space.high)

            # Log before a transition
            self.log_before_transition(values)

            # Transition
            new_obs, rewards, dones, infos = env.step(clipped_actions)
            if isinstance(new_obs, Dict):
                new_obs = new_obs["rgb"]
            if self.env_render:
                env.render()

            # If using reward model, replace the extrinsic rewards
            extrinsic_rewards = rewards.copy()
            rm_rewards = np.zeros_like(extrinsic_rewards, dtype=np.float32)
            if reward_model is not None:
                with th.no_grad():
                    act_dtype = th.int64 if isinstance(self.action_space, gym.spaces.Discrete) else th.float32
                    actions_tensor = th.as_tensor(actions, dtype=act_dtype, device=self.device)
                    rm_next = {}
                    if getattr(reward_model.policy, 'transition', False):
                        # As in `PPORollout.collect_rollouts` (and `SACReplayBuffer.relabel_rm_rewards`): no next
                        # observation where the env ended the episode, the episode's last one at a truncation
                        rm_next_obs, rm_next_valid = rl_next_inputs(new_obs, dones, infos)
                        rm_next = dict(next_obs=obs_as_tensor(rm_next_obs, self.device),
                                       next_valid=th.as_tensor(rm_next_valid, dtype=th.bool, device=self.device))
                    rm_rewards, disagreement = reward_model.policy.r_hat(
                        obs_tensor, actions_tensor, self._last_policy_mems, get_disagreement=True, **rm_next)
                    drift = getattr(self, '_drift', None)
                    if drift is not None:
                        # Drift of the agent away from where the reward model was trained (drift.csv), over the
                        # iteration (`learn`)
                        self._accumulate_drift(drift, reward_model, obs_tensor, actions_tensor, rm_next, rm_rewards,
                                               disagreement, with_reference=ref_log_probs is not None)
                    rm_rewards = rm_rewards.cpu().numpy()
                    if drift is not None:
                        drift['rewards'].append(rm_rewards)
                rewards = rm_rewards

            # IR Generation
            intrinsic_rewards, model_mems = \
                self.create_intrinsic_rewards(new_obs, actions, dones)
            self.rollout_stats.add(int_rew_raw=np.mean(intrinsic_rewards))

            # Log after the transition and IR generation
            self.log_after_transition(extrinsic_rewards, rewards, intrinsic_rewards)

            # Memories after observing `self._last_obs` (needed before being cleared on episode end)
            next_policy_mems = policy_mems.detach().clone()
            next_obs = self.get_next_obs_for_buffer(new_obs, dones, infos)
            timeouts = np.array([info.get("TimeLimit.truncated", False) for info in infos], dtype=np.float32)

            # Clear episodic memories when an episode ends
            self.clear_on_episode_end(dones, policy_mems, model_mems)

            # Update global stats
            self.num_timesteps += self.n_envs
            self._update_info_buffer(infos, dones)
            n_steps += 1
            self.rollout_steps += 1

            # Give access to local variables
            callback.update_locals(locals())
            if not callback.on_step():
                return False

            # Add to replay buffer
            if isinstance(self.action_space, gym.spaces.Discrete):
                actions = actions.reshape(-1, 1)
            replay_buffer.add(
                self._last_obs,
                next_obs,
                self._last_policy_mems,
                next_policy_mems,
                self._last_model_mems,
                actions,
                extrinsic_rewards,
                rm_rewards,
                intrinsic_rewards,
                self._last_episode_starts,
                dones,
                timeouts,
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

        # Update reward normalization statistics with the new transitions
        replay_buffer.update_reward_stats(n_steps, update_rm=reward_model is not None)
        callback.on_rollout_end()
        return True


    @staticmethod
    def _get_reward_model_fingerprint(reward_model: MLPEnsemble):
        with th.no_grad():
            params = [p.detach().double() for p in reward_model.policy.parameters()]
            return (
                id(reward_model.policy),
                sum(p.sum().item() for p in params),
                sum(p.abs().sum().item() for p in params),
            )


    @staticmethod
    def _check_rm_memories(reward_model) -> None:
        if getattr(reward_model.policy, 'own_memories', False):
            # Relabelling the replay buffer would need the RM's GRU replayed over the stored trajectories
            raise NotImplementedError("Reward models with their own memories are only supported with PPO")

    def relabel_rm_rewards(self, reward_model: Optional[Type[MLPEnsemble]]) -> None:
        # Relabel the replay buffer whenever the reward model has changed since last time
        if reward_model is None or self.rm_rew_coef == 0:
            # Without a reward model, the stored transitions are rewarded as without one (as `PPORollout`), also when
            # the buffer carries RM rewards of an earlier run; the next reward model relabels them all again
            self.replay_buffer.use_rm_rewards = False
            self._rm_fingerprint = None
            return
        self._check_rm_memories(reward_model)
        reward_model.policy.eval()  # As in `collect_rollouts`
        fingerprint = self._get_reward_model_fingerprint(reward_model)
        if fingerprint != self._rm_fingerprint:
            self.replay_buffer.relabel_rm_rewards(reward_model.policy, batch_size=max(self.batch_size, 1024))
            self._rm_fingerprint = fingerprint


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
        tb_log_name: str = "CustomOffPolicyAlgorithm",
        eval_log_path: Optional[str] = None,
        best_model_save_path: Optional[str] = None,
        reset_num_timesteps: bool = True,
        reward_model: Optional[Type[MLPEnsemble]] = None
    ) -> "SACRollout":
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

        if num_timesteps_completed > 0:
            self.num_timesteps = num_timesteps_completed
            total_timesteps += num_timesteps_completed
        self.replay_buffer.total_steps = self.total_timesteps + self.num_timesteps_completed

        # Off-policy data must be rewarded by the latest reward model
        self.relabel_rm_rewards(reward_model)

        continue_training = True
        while continue_training and self.num_timesteps < total_timesteps:
            self.init_on_rollout_start()
            self.training_stats = StatisticsLogger(mode='train')
            rollout_time, train_time, n_train_calls = 0.0, 0.0, 0
            # Drift of the agent away from where the reward model was trained, over the iteration's n_steps per env
            # (`collect_rollouts` is called every train_freq steps), logged to drift.csv as PPO's rollouts
            self._drift = dict(mem_dist=0.0, mem_norm=0.0, rewards=[], mem_errors=[], disagreements=[]) \
                if reward_model is not None and self.rm_rew_coef != 0 else None

            while self.rollout_steps < self.n_steps and self.num_timesteps < total_timesteps:
                collect_start_time = time.time()
                self.policy.eval()
                n_rollout_steps = min(self.train_freq, self.n_steps - self.rollout_steps)
                continue_training = self.collect_rollouts(
                    self.env,
                    callback,
                    self.replay_buffer,
                    n_rollout_steps=n_rollout_steps,
                    reward_model=reward_model
                )
                self.policy.train()
                rollout_time += time.time() - collect_start_time
                if not continue_training:
                    break

                self.replay_buffer.update_curr_timesteps(self.num_timesteps)
                self._update_current_progress_remaining(self.num_timesteps, total_timesteps)

                # Train the agent's policy and the IR model
                if self.replay_buffer.size() * self.n_envs > self.learning_starts:
                    gradient_steps = self.gradient_steps if self.gradient_steps >= 0 else n_rollout_steps
                    if gradient_steps > 0:
                        train_start_time = time.time()
                        self.train(gradient_steps=gradient_steps, batch_size=self.batch_size)
                        train_time += time.time() - train_start_time
                        n_train_calls += 1

            # Uploading rollout infos
            self.iteration += 1
            if self._drift is not None:
                self._drift_row = self._drift_metrics(self._drift, None)
            else:  # (rows of an earlier iteration that log_interval skipped are not written for this one)
                self._drift_row = self._drift_quantiles_row = None
            self._drift = None
            self.log_on_rollout_end(log_interval)
            if n_train_calls > 0:
                self.log_on_train_end(log_interval)
                self._end_train_iteration()

            # Print to the console
            rew_mean = episode_mean(self.rollout_sum_rewards, self.rollout_done_episodes)
            int_rew_mean = episode_mean(self.rollout_sum_intrinsic_rewards, self.rollout_done_episodes)
            true_rew_mean = episode_mean(self.rollout_sum_true_rewards, self.rollout_done_episodes)
            print(progress_line(self.run_id if self.run_id is not None else 0, self.iteration, self.num_timesteps,
                                rew_mean, int_rew_mean, true_rew_mean, rollout_time, train_time))
        callback.on_training_end()
        return self


    def _end_train_iteration(self) -> None:
        # After an iteration with training (see `SACTrainer`)
        pass

    def save_replay_buffer(self, path: str) -> None:
        # The replay buffer is not included in `save` (see `_excluded_save_params`)
        save_to_pkl(path, self.replay_buffer, self.verbose)


    def load_replay_buffer(self, path: str) -> None:
        replay_buffer = load_from_pkl(path, self.verbose)
        assert isinstance(replay_buffer, SACReplayBuffer), "The replay buffer must inherit from SACReplayBuffer class"
        assert replay_buffer.n_envs == self.n_envs, \
            f"The replay buffer was collected with {replay_buffer.n_envs} envs, but the model uses {self.n_envs}"
        replay_buffer.device = self.device
        # Rewards are composed when sampling, so use the reward settings of the current run
        replay_buffer.int_rew_coef = self.int_rew_coef
        replay_buffer.int_rew_norm = self.int_rew_norm
        # The normalisation statistics continue with the current run's momentum (as PPO's `_restore_rollout_buffer_state`)
        replay_buffer.int_rew_momentum = replay_buffer.int_rew_stats.momentum = self.int_rew_momentum
        replay_buffer.rm_rew_momentum = replay_buffer.rm_rew_stats.momentum = self.rm_rew_momentum
        replay_buffer.int_rew_clip = self.int_rew_clip
        replay_buffer.int_rew_eps = self.int_rew_eps
        replay_buffer.int_rew_decay = self.int_rew_decay
        replay_buffer.ext_rew_coef = self.ext_rew_coef
        replay_buffer.ext_rew_pretrain_coef = self.ext_rew_pretrain_coef
        replay_buffer.rm_rew_coef = self.rm_rew_coef
        replay_buffer.rm_rew_norm = self.rm_rew_norm
        replay_buffer._merge_rm_true_rew = self.merge_rm_true_rew
        replay_buffer.handle_timeout_termination = self.handle_timeout_termination
        replay_buffer._pretrain = self.replay_buffer._pretrain
        self.replay_buffer = replay_buffer
        # Force relabelling with the next reward model
        self._rm_fingerprint = None
        # A buffer loaded after `train_mode` also stores the KL reference's log-probabilities
        self._enable_kl_reference_in_buffer()
