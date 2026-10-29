import numpy as np
import torch as th
import wandb
import warnings
import time
from gymnasium import spaces
from torch import Tensor

from src.utils.loggers import StatisticsLogger, LocalLogger
from src.algo.ppo_rollout import PPORollout
from src.algo.reward_models.mlp_ensemble import MLPEnsemble
from src.utils.enum_types import ModelType
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.type_aliases import GymEnv, MaybeCallback, Schedule
from stable_baselines3.common.utils import FloatSchedule, explained_variance

from torch.nn import functional as F

from typing import Any, Dict, Optional, Type, Union


KL_SCHEDULES = ("none", "linear", "exponential", "adaptive")


class PPOTrainer(PPORollout):

    def __init__(
        self,
        policy: Union[str, Type[ActorCriticPolicy]],
        env: Union[GymEnv, str],
        run_id: Union[None, int] = None,
        learning_rate: Union[float, Schedule] = 3e-4,
        model_learning_rate: Union[float, Schedule] = 3e-4,
        total_timesteps: int = 1_000_000,
        n_steps: int = 2048,
        batch_size: Optional[int] = 64,
        n_epochs: int = 4,
        model_n_epochs: int = 4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_range: Union[float, Schedule] = 0.2,
        clip_range_vf: Union[None, float, Schedule] = None,
        ent_coef: float = 0.0,
        pg_coef: float = 1.0,
        vf_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        use_sde: bool = False,
        sde_sample_freq: int = -1,
        target_kl: Optional[float] = None,
        int_rew_source: ModelType = ModelType.AEGIS,
        int_rew_norm: int = 0,
        int_rew_coef: float = 1e-3,
        int_rew_momentum: float = 1,
        int_rew_decay: bool = False,
        int_rew_eps: float = 0.0,
        adv_momentum: float = 0.0,
        image_noise_scale: float = 0.0,
        int_rew_clip: float = 0.0,
        enable_plotting: int = 0,
        can_see_walls: int = 1,
        policy_kwargs: Optional[Dict[str, Any]] = None,
        verbose: int = 0,
        seed: Optional[int] = None,
        device: Union[th.device, str] = "auto",
        _init_setup_model: bool = True,
        ext_rew_coef: float = 1.0,
        ext_rew_pretrain_coef: float = 0.0,
        rm_rew_coef: float = 0.0,
        rm_rew_norm: int = 0,
        rm_rew_momentum: float = 1,
        merge_rm_true_rew: bool = False,
        adv_norm: int = 1,
        adv_eps: float = 1e-8,
        env_source: Optional[str] = None,
        env_render: Optional[int] = None,
        fixed_seed: Optional[int] = None,
        plot_interval: int = 10,
        plot_colormap: str = 'Blues',
        log_explored_states: Optional[int] = None,
        local_logger: Optional[LocalLogger] = None,
        use_wandb: bool = False,
        kl_coef: float = 0.0,
        kl_schedule: str = "none",
        kl_target: float = 0.0,
        kl_horizon: int = 10000,
        kl_anneal_steps: int = 0,
        kl_final_ratio: float = 0.01,
        rm_critic_calibration: bool = False,
    ):
        super(PPOTrainer, self).__init__(
            policy,
            env,
            run_id,
            learning_rate=learning_rate,
            total_timesteps=total_timesteps,
            n_steps=n_steps,
            gamma=gamma,
            gae_lambda=gae_lambda,
            ent_coef=ent_coef,
            pg_coef=pg_coef,
            vf_coef=vf_coef,
            int_rew_coef=int_rew_coef,
            int_rew_norm=int_rew_norm,
            int_rew_momentum=int_rew_momentum,
            int_rew_decay=int_rew_decay,
            int_rew_eps=int_rew_eps,
            int_rew_clip=int_rew_clip,
            adv_momentum=adv_momentum,
            image_noise_scale=image_noise_scale,
            enable_plotting=enable_plotting,
            can_see_walls=can_see_walls,
            ext_rew_coef=ext_rew_coef,
            ext_rew_pretrain_coef=ext_rew_pretrain_coef,
            rm_rew_coef=rm_rew_coef,
            rm_rew_norm=rm_rew_norm,
            rm_rew_momentum=rm_rew_momentum,
            merge_rm_true_rew=merge_rm_true_rew,
            adv_norm=adv_norm,
            adv_eps=adv_eps,
            max_grad_norm=max_grad_norm,
            use_sde=use_sde,
            sde_sample_freq=sde_sample_freq,
            policy_kwargs=policy_kwargs,
            verbose=verbose,
            device=device,
            seed=seed,
            batch_size=batch_size,
            int_rew_source=int_rew_source,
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

        # Sanity check, otherwise it will lead to noisy gradient and NaN
        # because of the advantage normalization
        assert (
            batch_size > 1
        ), "`batch_size` must be greater than 1. See https://github.com/DLR-RM/stable-baselines3/issues/440"

        if self.env is not None:
            # Check that `n_steps * n_envs > 1` to avoid NaN
            # when doing advantage normalization
            buffer_size = self.env.num_envs * self.n_steps
            assert (
                buffer_size > 1
            ), f"`n_steps * n_envs` must be greater than 1. Currently n_steps={self.n_steps} and n_envs={self.env.num_envs}"
            # Check that the rollout buffer size is a multiple of the mini-batch size
            untruncated_batches = buffer_size // batch_size
            if buffer_size % batch_size > 0:
                warnings.warn(
                    f"You have specified a mini-batch size of {batch_size},"
                    f" but because the `RolloutBuffer` is of size `n_steps * n_envs = {buffer_size}`,"
                    f" after every {untruncated_batches} untruncated mini-batches,"
                    f" there will be a truncated mini-batch of size {buffer_size % batch_size}\n"
                    f"We recommend using a `batch_size` that is a factor of `n_steps * n_envs`.\n"
                    f"Info: (n_steps={self.n_steps} and n_envs={self.env.num_envs})"
                )
        self.run_id = run_id
        self.batch_size = batch_size
        self.n_epochs = n_epochs
        self.model_n_epochs = model_n_epochs
        self.model_learning_rate = model_learning_rate
        self.clip_range = clip_range
        self.clip_range_vf = clip_range_vf
        self.target_kl = target_kl
        self.adv_norm = adv_norm
        self.adv_eps = adv_eps
        self.pg_loss_avg = None
        self.ent_loss_avg = None
        self.ent_coef_init = ent_coef
        # KL penalty to the policy at the start of the training phase (the pretrained policy), as in RLHF:
        # kl_coef * KL(policy || reference) is added to the loss. The reference is created by `train_mode`.
        self.kl_coef = kl_coef
        # How the KL coefficient changes over the training phase, starting from kl_coef:
        #   none:        stays at kl_coef
        #   linear:      decreases linearly to 0 over kl_anneal_steps (samples since the start of the training phase)
        #   exponential: decreases exponentially to kl_coef * kl_final_ratio over kl_anneal_steps
        #   adaptive:    adapted after every iteration to keep the measured KL near kl_target (Ziegler et al., 2019, as in
        #                RLHF for LLMs; `_adapt_kl_coef`), kl_horizon (in samples) setting how fast
        if kl_schedule not in KL_SCHEDULES:
            raise ValueError(f"kl_schedule must be one of {KL_SCHEDULES}, not '{kl_schedule}'")
        if kl_coef > 0 and kl_schedule == "adaptive" and kl_target <= 0:
            raise ValueError("kl_schedule='adaptive' needs kl_target > 0")
        if kl_coef > 0 and kl_schedule in ("linear", "exponential") and kl_anneal_steps <= 0:
            raise ValueError(f"kl_schedule='{kl_schedule}' needs kl_anneal_steps > 0")
        self.kl_schedule = kl_schedule
        self.kl_target = kl_target
        self.kl_horizon = kl_horizon
        self.kl_anneal_steps = kl_anneal_steps
        self.kl_final_ratio = kl_final_ratio
        self._kl_coef_value = kl_coef
        self._kl_start_timesteps = None
        # Fit the critic's level to the reward model at its first rollout (`PPORollout.collect_rollouts`)
        self.rm_critic_calibration = rm_critic_calibration
        self._kl_ref_policy = None
        if _init_setup_model:
            self._setup_model()

    def _setup_model(self) -> None:
        super(PPOTrainer, self)._setup_model()
        # Initialize schedules for policy/value clipping
        self.clip_range = FloatSchedule(self.clip_range)
        if self.clip_range_vf is not None:
            if isinstance(self.clip_range_vf, (float, int)):
                assert self.clip_range_vf > 0, "`clip_range_vf` must be positive or `None`"
            self.clip_range_vf = FloatSchedule(self.clip_range_vf)

    def train_policy_and_models(self, clip_range, clip_range_vf, model_to_train="Both") -> Tensor:
        loss = None
        continue_training = True
        epochs = max(self.n_epochs, self.model_n_epochs)
        for epoch in range(epochs):
            for rollout_data in self.ppo_rollout_buffer.get(self.batch_size):
                # Train intrinsic reward models
                if epoch < self.model_n_epochs and model_to_train in ["IntRew", "Both"]:
                    if self.policy.int_rew_source != ModelType.NoModel:
                        self.policy.int_rew_model.optimize(
                            rollout_data=rollout_data,
                            stats_logger=self.training_stats,
                            int_rew_source=self.policy.int_rew_source,
                        )
                # Training for policy and value nets
                if epoch < self.n_epochs and model_to_train in ["Policy", "Both"]:
                    loss, continue_training = self.ppo_update(epoch, rollout_data, clip_range, clip_range_vf)
                # END OF A TRAINING BATCH
                if not continue_training:
                    break
        return loss

    def ppo_update(self, epoch, rollout_data, clip_range, clip_range_vf):
        actions = rollout_data.actions
        if isinstance(self.action_space, spaces.Discrete):
            # Convert discrete action from float to long
            actions = rollout_data.actions.long().flatten()

        # Re-sample the noise matrix because the log_std has changed
        # if that line is commented (as in SAC)
        if self.use_sde:
            self.policy.reset_noise(self.batch_size)

        values, log_prob, entropy, memories = \
            self.policy.evaluate_policy(
                rollout_data.observations,
                actions,
                rollout_data.last_policy_mems,
            )
        values = values.flatten()

        # Normalize advantage
        advantages = rollout_data.advantages
        # Normalize Advangages per mini-batch
        if self.adv_norm == 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + self.adv_eps)
        # ratio between old and new policy, should be one at the first iteration
        ratio = th.exp(log_prob - rollout_data.old_log_prob)
        # clipped surrogate loss
        policy_loss_1 = advantages * ratio
        policy_loss_2 = advantages * th.clamp(ratio, 1 - clip_range, 1 + clip_range)
        policy_loss = -th.min(policy_loss_1, policy_loss_2).mean()
        # Logging
        clip_fraction = th.mean((th.abs(ratio - 1) > clip_range).float()).item()

        if self.clip_range_vf is None:
            # No clipping
            values_pred = values
        else:
            # Clip the different between old and new value
            # NOTE: this depends on the reward scaling
            values_pred = rollout_data.old_values + th.clamp(
                values - rollout_data.old_values, -clip_range_vf, clip_range_vf
            )
        # Value loss using the TD(gae_lambda) target
        value_loss = F.mse_loss(rollout_data.returns, values_pred)

        # Entropy loss favor exploration
        if entropy is None:
            # Approximate entropy when no analytical form
            entropy_loss = -th.mean(-log_prob)
        else:
            entropy_loss = -th.mean(entropy)

        # Policy & Value Losses
        loss = self.pg_coef * policy_loss + \
                self.ent_coef * entropy_loss + \
                self.vf_coef * value_loss

        # KL penalty to the reference policy: KL(policy || reference) over all actions
        kl_ref = None
        if self.kl_coef > 0 and self._kl_ref_policy is not None and rollout_data.ref_log_probs is not None:
            latent_pi, _, _ = self.policy.extract_features(rollout_data.observations, rollout_data.last_policy_mems)
            log_probs_all = self.policy._get_action_dist_from_latent(latent_pi).distribution.logits
            kl_ref = (log_probs_all.exp() * (log_probs_all - rollout_data.ref_log_probs)).sum(dim=-1).mean()
            loss = loss + self._kl_coef_value * kl_ref

        with th.no_grad():
            log_ratio = log_prob - rollout_data.old_log_prob
            approx_kl_div = th.mean((th.exp(log_ratio) - 1) - log_ratio).cpu().numpy()

        if self.target_kl is not None and approx_kl_div > 1.5 * self.target_kl:
            continue_training = False
            if self.verbose >= 1:
                print(f"Early stopping at step {epoch} due to reaching max kl: {approx_kl_div:.2f}")
            return continue_training

        # Logging
        self.training_stats.add(
            policy_loss=policy_loss,
            value_loss=value_loss,
            entropy_loss=entropy_loss,
            adv=advantages.mean(),
            adv_std=advantages.std(),
            clip_fraction=clip_fraction,
            approx_kl_div=approx_kl_div,
        )
        if kl_ref is not None:
            self.training_stats.add(kl_ref=kl_ref)

        # Optimization step
        self.policy.optimizer.zero_grad()
        loss.backward()
        th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
        self.policy.optimizer.step()
        continue_training = True
        return loss, continue_training

    def train(self) -> None:
        # Update optimizer learning rate
        self._update_learning_rate(self.policy.optimizer)
        # Compute current clip range
        clip_range = self.clip_range(self._current_progress_remaining)
        # Optional: clip range for the value function
        clip_range_vf = None
        if self.clip_range_vf is not None:
            clip_range_vf = self.clip_range_vf(self._current_progress_remaining)

        # Log training stats per each iteration
        self.training_stats = StatisticsLogger(mode='train')

        # Train PPO policy (+value function) and intrinsic reward models
        self._schedule_kl_coef()
        kl_coef_used = self._kl_coef_value
        ppo_loss = self.train_policy_and_models(clip_range, clip_range_vf, "Both")
        self._adapt_kl_coef()
        
        # Update stats
        self._n_updates += self.n_epochs
        explained_var = explained_variance(self.ppo_rollout_buffer.values.flatten(), self.ppo_rollout_buffer.returns.flatten())

        # Logging
        log_data = {
            "time/total_timesteps": self.num_timesteps,
            "train/loss": ppo_loss.item(),
            "train/explained_variance": explained_var,
            "train/n_updates": self._n_updates,
        }
        if hasattr(self.policy, "log_std"):
            log_data.update({"train/std": th.exp(self.policy.log_std).mean().item()})
        if self._kl_ref_policy is not None:
            log_data.update({"train/kl_coef": kl_coef_used})
        # Update with other stats
        log_data.update(self.training_stats.to_dict())
        # Logging with wandb
        if self.use_wandb:
            wandb.log(log_data)
        # Logging with local logger
        if self.local_logger is not None:
            self.local_logger.write(log_data, log_type='train')

    def learn(
        self,
        total_timesteps: int,
        num_timesteps_completed: Optional[int] = 0,
        init: bool = True,
        callback: MaybeCallback = None,
        log_interval: int = 1,
        eval_env: Optional[GymEnv] = None,
        eval_freq: int = -1,
        n_eval_episodes: int = 5,
        tb_log_name: str = "CustomPPOAlgo",
        eval_log_path: Optional[str] = None,
        reset_num_timesteps: bool = True,
        reward_model: Optional[Type[MLPEnsemble]] = None,
    ) -> BaseAlgorithm:

        return super(PPOTrainer, self).learn(
            total_timesteps=total_timesteps,
            num_timesteps_completed=num_timesteps_completed,
            init=init,
            callback=callback,
            log_interval=log_interval,
            eval_env=eval_env,
            eval_freq=eval_freq,
            n_eval_episodes=n_eval_episodes,
            tb_log_name=tb_log_name,
            eval_log_path=eval_log_path,
            reset_num_timesteps=reset_num_timesteps,
            reward_model=reward_model,
        )

    def pretrain_mode(self) -> None:
        self.ppo_rollout_buffer.pretrain
    
    def train_mode(self) -> None:
        self.ppo_rollout_buffer.train
        if self.kl_coef > 0 and self._kl_ref_policy is None:
            self._kl_ref_policy = self._make_kl_reference()
            # The training phase starts with the initial coefficient (a resumed run keeps its scheduled or adapted one)
            self._kl_coef_value = self.kl_coef
            self._kl_start_timesteps = self.num_timesteps

    def _schedule_kl_coef(self) -> None:
        # Linear / exponential annealing, from the samples collected since the start of the training phase
        if self.kl_schedule not in ("linear", "exponential") or self._kl_ref_policy is None:
            return
        if getattr(self, '_kl_start_timesteps', None) is None:  # Checkpoints saved before the schedules existed
            self._kl_start_timesteps = self.num_timesteps
        progress = min(max((self.num_timesteps - self._kl_start_timesteps) / self.kl_anneal_steps, 0.0), 1.0)
        if self.kl_schedule == "linear":
            self._kl_coef_value = self.kl_coef * (1.0 - progress)
        else:
            self._kl_coef_value = self.kl_coef * self.kl_final_ratio ** progress

    def _adapt_kl_coef(self) -> None:
        # Proportional controller of Ziegler et al. (2019), as in TRL's AdaptiveKLController: the error is clipped to
        # +-20% and scaled by the samples of this iteration over the horizon
        kl_values = self.training_stats.data.get('kl_ref') if hasattr(self, 'training_stats') else None
        if self.kl_schedule != "adaptive" or self._kl_ref_policy is None or not kl_values:
            return
        kl = float(np.mean([float(v) for v in kl_values]))
        error = float(np.clip(kl / self.kl_target - 1.0, -0.2, 0.2))
        self._kl_coef_value *= 1.0 + error * self.n_steps * self.n_envs / self.kl_horizon

    def _make_kl_reference(self, state_dict: Optional[Dict[str, th.Tensor]] = None):
        """A frozen copy of the policy without its IR model (of `state_dict` if given, else of the current policy)."""
        ref_policy = self.policy_class(
            self.observation_space,
            self.action_space,
            self.lr_schedule,
            use_sde=self.use_sde,
            **dict(self.policy_kwargs, int_rew_source=ModelType.NoModel),
        ).to(self.device)
        if state_dict is None:
            state_dict = {k: v for k, v in self.policy.state_dict().items() if not k.startswith('int_rew_model.')}
        missing, unexpected = ref_policy.load_state_dict(state_dict, strict=False)
        if missing or unexpected:
            raise ValueError(f"The KL reference policy does not match the policy (missing: {missing}, unexpected: {unexpected})")
        ref_policy.optimizer = None
        ref_policy.requires_grad_(False)
        ref_policy.eval()
        return ref_policy

    def _get_optimizer_state_names(self):
        return ["policy.optimizer"] + super(PPOTrainer, self)._get_optimizer_state_names()

    def save(self, path: str) -> None:
        super(PPOTrainer, self).save(path, include=["run_id"])
    