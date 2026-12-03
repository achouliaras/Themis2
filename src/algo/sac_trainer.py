import numpy as np
import torch as th
import wandb
from gymnasium import spaces

from src.utils.loggers import LocalLogger
from src.algo.kl_reference import KLReferenceMixin, kl_to_reference
from src.algo.sac_rollout import SACRollout
from src.algo.buffers.sac_buffer import SACReplayBufferSamples
from src.algo.reward_models.mlp_ensemble import MLPEnsemble
from src.utils.enum_types import ModelType
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.policies import BasePolicy
from stable_baselines3.common.type_aliases import GymEnv, MaybeCallback, Schedule
from stable_baselines3.common.utils import update_learning_rate

from torch.nn import functional as F

from typing import Any, Dict, List, Optional, Tuple, Type, Union


# Options that are left out of the trainer kwargs and checkpoints at their defaults, so that those stay as they were
SAC_TRAINER_DEFAULTS = dict(sac_actor_lr=-1.0, sac_critic_lr=-1.0, sac_alpha_lr=-1.0, actor_update_frequency=1)


class SACTrainer(KLReferenceMixin, SACRollout):
    """
    Soft Actor-Critic for discrete (Christodoulou, 2019) and continuous
    (Haarnoja et al., 2018) action spaces, with the same intrinsic reward and
    reward model options as `PPOTrainer`.

    :param ent_coef: Entropy coefficient. 'auto' learns it (initialized to 1.0),
        'auto_0.1' learns it starting from 0.1, a float fixes it.
    :param target_entropy: Target entropy when learning `ent_coef`. 'auto' uses
        -dim(A) for continuous actions and `target_entropy_scale * log(n)` for discrete ones.
    :param backup_entropy: Whether to include the entropy bonus in the TD targets (standard SAC).
        With sparse rewards given on termination (e.g. MiniGrid), the entropy bonus accumulated
        until a (bootstrapped) timeout can exceed the goal reward, so that the agent learns to
        avoid the goal. Disabling it keeps the entropy term in the actor loss only.
    :param kl_coef: Coefficient of a KL penalty to the policy at the start of the training phase (the pretrained
        policy), as `PPOTrainer`'s (discrete actions; see `sac_update`), with the same schedules (`kl_schedule`,
        `kl_target`, `kl_horizon`, `kl_anneal_steps`, `kl_final_ratio`, see `KLReferenceMixin`).
    :param sac_actor_lr: Fixed learning rate of the actor head (negative: follow `learning_rate`).
    :param sac_critic_lr: Same, for the critics and the shared CNN + GRU encoder, which the critic loss trains.
    :param sac_alpha_lr: Same, for the entropy coefficient (when it is learnt).
    :param actor_update_frequency: Update the actor and the entropy coefficient every X gradient steps. The critics, the
        encoder (with the KL penalty of the critic loss) and the target networks keep their own pace.
    """
    def __init__(
        self,
        policy: Union[str, Type[BasePolicy]],
        env: Union[GymEnv, str],
        run_id: Union[None, int] = None,
        learning_rate: Union[float, Schedule] = 3e-4,
        model_learning_rate: Union[float, Schedule] = 3e-4,
        total_timesteps: int = 1_000_000,
        n_steps: int = 512,
        buffer_size: int = 100_000,
        learning_starts: int = 1_000,
        batch_size: int = 256,
        tau: float = 0.005,
        gamma: float = 0.99,
        train_freq: int = 1,
        gradient_steps: int = 1,
        ent_coef: Union[str, float] = "auto",
        target_entropy: Union[str, float] = "auto",
        target_entropy_scale: float = 0.3,
        target_update_interval: int = 1,
        backup_entropy: bool = True,
        max_grad_norm: Optional[float] = None,
        handle_timeout_termination: bool = True,
        int_rew_source: ModelType = ModelType.AEGIS,
        int_rew_norm: int = 0,
        int_rew_coef: float = 1e-3,
        int_rew_momentum: float = 1,
        int_rew_decay: bool = False,
        int_rew_eps: float = 0.0,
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
        sac_actor_lr: float = -1.0,
        sac_critic_lr: float = -1.0,
        sac_alpha_lr: float = -1.0,
        actor_update_frequency: int = 1,
    ):
        super(SACTrainer, self).__init__(
            policy,
            env,
            run_id,
            learning_rate=learning_rate,
            total_timesteps=total_timesteps,
            n_steps=n_steps,
            batch_size=batch_size,
            buffer_size=buffer_size,
            learning_starts=learning_starts,
            train_freq=train_freq,
            gradient_steps=gradient_steps,
            gamma=gamma,
            ent_coef=ent_coef,
            int_rew_coef=int_rew_coef,
            int_rew_norm=int_rew_norm,
            int_rew_momentum=int_rew_momentum,
            int_rew_decay=int_rew_decay,
            int_rew_eps=int_rew_eps,
            int_rew_clip=int_rew_clip,
            image_noise_scale=image_noise_scale,
            enable_plotting=enable_plotting,
            can_see_walls=can_see_walls,
            ext_rew_coef=ext_rew_coef,
            ext_rew_pretrain_coef=ext_rew_pretrain_coef,
            rm_rew_coef=rm_rew_coef,
            rm_rew_norm=rm_rew_norm,
            rm_rew_momentum=rm_rew_momentum,
            merge_rm_true_rew=merge_rm_true_rew,
            max_grad_norm=max_grad_norm,
            handle_timeout_termination=handle_timeout_termination,
            policy_kwargs=policy_kwargs,
            verbose=verbose,
            device=device,
            seed=seed,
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
        # because of the normalization layers
        assert (
            batch_size > 1
        ), "`batch_size` must be greater than 1. See https://github.com/DLR-RM/stable-baselines3/issues/440"

        self.run_id = run_id
        self.model_learning_rate = model_learning_rate
        self.tau = tau
        self.target_entropy = target_entropy
        self.target_entropy_scale = target_entropy_scale
        self.target_update_interval = target_update_interval
        self.backup_entropy = backup_entropy
        self.log_ent_coef = None
        self.ent_coef_optimizer = None
        self.ent_coef_tensor = None
        self.sac_actor_lr = sac_actor_lr
        self.sac_critic_lr = sac_critic_lr
        self.sac_alpha_lr = sac_alpha_lr
        self.actor_update_frequency = actor_update_frequency
        # KL penalty to the policy at the start of the training phase (the pretrained policy), as in RLHF
        self._init_kl(kl_coef, kl_schedule, kl_target, kl_horizon, kl_anneal_steps, kl_final_ratio)
        self._check_settings()
        if _init_setup_model:
            self._setup_model()

    def _check_settings(self) -> None:
        super()._check_settings()
        if getattr(self, 'actor_update_frequency', 1) < 1:
            raise ValueError("actor_update_frequency must be at least 1")

    def _excluded_save_params(self) -> list:
        return super()._excluded_save_params() + [name for name, default in SAC_TRAINER_DEFAULTS.items()
                                                  if getattr(self, name, default) == default]

    def _setup_model(self) -> None:
        super(SACTrainer, self)._setup_model()

        # Target entropy is used when learning the entropy coefficient
        if self.target_entropy == "auto":
            if isinstance(self.action_space, spaces.Discrete):
                # Fraction of the maximum entropy of a uniform policy
                self.target_entropy = float(self.target_entropy_scale * np.log(self.action_space.n))
            else:
                self.target_entropy = float(-np.prod(self.action_space.shape).astype(np.float32))
        else:
            self.target_entropy = float(self.target_entropy)

        # Entropy coefficient (a.k.a. entropy temperature alpha), as in SB3's SAC
        if isinstance(self.ent_coef, str) and self.ent_coef.startswith("auto"):
            init_value = 1.0
            if "_" in self.ent_coef:
                init_value = float(self.ent_coef.split("_")[1])
                assert init_value > 0.0, "The initial value of ent_coef must be greater than 0"
            # Optimize the log of the entropy coef to keep it positive
            self.log_ent_coef = th.log(th.ones(1, device=self.device) * init_value).requires_grad_(True)
            self.ent_coef_optimizer = th.optim.Adam([self.log_ent_coef], lr=self.lr_schedule(1))
        else:
            self.ent_coef_tensor = th.tensor(float(self.ent_coef), device=self.device)

    def get_ent_coef(self) -> th.Tensor:
        if self.ent_coef_optimizer is not None:
            return th.exp(self.log_ent_coef.detach())
        return self.ent_coef_tensor

    def _clip_grad_norm(self, params: List[th.nn.Parameter]) -> None:
        if self.max_grad_norm is not None and self.max_grad_norm > 0:
            th.nn.utils.clip_grad_norm_(params, self.max_grad_norm)

    def compute_target_q_values(self, data: SACReplayBufferSamples, ent_coef: th.Tensor) -> th.Tensor:
        with th.no_grad():
            # Next-state actions come from the online actor, values from the target critic
            next_features, _ = self.policy.extract_features(data.new_observations, data.next_policy_mems)
            next_target_features, _ = self.policy.extract_features(
                data.new_observations, data.next_policy_mems, target=True)
            if isinstance(self.action_space, spaces.Discrete):
                next_probs, next_log_probs = self.policy.action_probs(next_features)
                next_q_values = self.policy.min_q_values(next_target_features, target=True)
                next_values = (next_probs * (next_q_values - ent_coef * next_log_probs)).sum(dim=-1, keepdim=True)
            else:
                next_actions, next_log_prob = self.policy.action_log_prob(next_features)
                next_q_values = self.policy.min_q_values(next_target_features, next_actions, target=True)
                next_values = next_q_values - ent_coef * next_log_prob.reshape(-1, 1)
            return data.rewards + (1 - data.dones) * self.gamma * next_values

    def sac_update(self, data: SACReplayBufferSamples) -> None:
        is_discrete = isinstance(self.action_space, spaces.Discrete)
        ent_coef = self.get_ent_coef()
        # KL penalty to the reference policy, KL(policy || reference), over all actions (discrete) or between the two
        # Gaussians (continuous), from the reference's action distribution stored with the transitions
        # (`SACRollout._enable_kl_reference_in_buffer`). In PPO it is
        # part of one loss, so it also pulls the shared CNN + GRU encoder (whose memories the reward model reads) back
        # toward the reference's. SAC trains the encoder with the critic loss only, so the penalty is added to both
        # losses: to the critic loss for the encoder (the gradients it leaves on the actor head are cleared before the
        # actor update), and to the actor loss for the actor head
        use_kl = self.kl_coef > 0 and self._kl_ref_policy is not None and data.ref_log_probs is not None
        # Counted on the gradient steps, of which one env step can have several. The first one always includes the actor,
        # and a resumed run keeps the pace (`_n_updates` is saved)
        update_actor = self._n_updates % getattr(self, 'actor_update_frequency', 1) == 0

        def kl_of(dist_params, probs=None):
            return kl_to_reference(dist_params, data.ref_log_probs, self.action_space, probs).mean()

        # Critic update (also trains the shared CNN + GRU encoder)
        target_q_values = self.compute_target_q_values(data, ent_coef if self.backup_entropy else th.zeros_like(ent_coef))
        features, _ = self.policy.extract_features(data.observations, data.last_policy_mems)
        if is_discrete:
            actions = data.actions.long()
            current_q_values = [q.gather(1, actions) for q in self.policy.q_values(features)]
        else:
            current_q_values = self.policy.q_values(features, data.actions)
        critic_loss = 0.5 * sum(F.mse_loss(current_q, target_q_values) for current_q in current_q_values)
        encoder_loss = critic_loss
        kl_ref = None
        if use_kl:
            kl_ref = kl_of(self.policy.action_dist_params(features))
            encoder_loss = critic_loss + self._kl_coef_value * kl_ref

        self.policy.critic_optimizer.zero_grad()
        encoder_loss.backward()
        self._clip_grad_norm(self.policy.critic_parameters())
        self.policy.critic_optimizer.step()

        # Actor and entropy coefficient updates. Between them the KL penalty still reaches the encoder through the critic
        # loss; the gradients it leaves on the actor head are cleared with those of the next actor update
        actor_loss, entropy, ent_coef_loss = None, None, None
        if update_actor:
            # Actor update, on detached features so that the encoder is only trained by the critic
            features = features.detach()
            if is_discrete:
                probs, log_probs = self.policy.action_probs(features)
                with th.no_grad():
                    min_q_values = self.policy.min_q_values(features)
                actor_loss = (probs * (ent_coef * log_probs - min_q_values)).sum(dim=-1).mean()
                entropy = -(probs * log_probs).sum(dim=-1)
                if use_kl:
                    # (with the probabilities of the actor loss, so that both terms share them)
                    kl_ref = kl_of(log_probs, probs)
                    actor_loss = actor_loss + self._kl_coef_value * kl_ref
            else:
                mean_actions, log_std = self.policy.actor(features)
                actions_pi, log_prob = self.policy.action_dist.log_prob_from_params(mean_actions, log_std)
                min_q_values = self.policy.min_q_values(features, actions_pi)
                actor_loss = (ent_coef * log_prob.reshape(-1, 1) - min_q_values).mean()
                entropy = -log_prob
                if use_kl:
                    kl_ref = kl_of(th.cat([mean_actions, log_std], dim=-1))
                    actor_loss = actor_loss + self._kl_coef_value * kl_ref

            self.policy.actor_optimizer.zero_grad()
            actor_loss.backward()
            self._clip_grad_norm(list(self.policy.actor.parameters()))
            self.policy.actor_optimizer.step()

            # Entropy coefficient update: decrease it when the entropy exceeds the target, and vice versa
            if self.ent_coef_optimizer is not None:
                ent_coef_loss = (self.log_ent_coef * (entropy - self.target_entropy).detach()).mean()
                self.ent_coef_optimizer.zero_grad()
                ent_coef_loss.backward()
                self.ent_coef_optimizer.step()

        # Logging
        self.training_stats.add(
            critic_loss=critic_loss,
            actor_loss=actor_loss,
            ent_coef_loss=ent_coef_loss,
            ent_coef=ent_coef,
            entropy=None if entropy is None else entropy.mean(),
            q_values=th.stack(current_q_values).mean(),
            target_q_values=target_q_values.mean(),
            rewards=data.rewards.mean(),
            intrinsic_rewards=data.intrinsic_rewards.mean(),
        )
        if use_kl:
            self.training_stats.add(kl_ref=kl_ref)

    def _apply_network_learning_rates(self) -> None:
        # `_update_learning_rate` writes the one schedule of --learning_rate into every optimizer at every train() call,
        # so the rates of the networks have to go on top of it (-1 and checkpoints from before these options: no rate)
        for optimizer, name in ((self.policy.actor_optimizer, 'sac_actor_lr'),
                                (self.policy.critic_optimizer, 'sac_critic_lr'),
                                (self.ent_coef_optimizer, 'sac_alpha_lr')):
            learning_rate = getattr(self, name, -1.0)
            if optimizer is not None and learning_rate >= 0:
                update_learning_rate(optimizer, learning_rate)

    def train(self, gradient_steps: int, batch_size: int = 256) -> None:
        # Update optimizers learning rate
        optimizers = [self.policy.actor_optimizer, self.policy.critic_optimizer]
        if self.ent_coef_optimizer is not None:
            optimizers.append(self.ent_coef_optimizer)
        self._update_learning_rate(optimizers)
        self._apply_network_learning_rates()
        # The KL coefficient of these updates (annealed with the samples collected since the start of training)
        self._schedule_kl_coef()

        for _ in range(gradient_steps):
            replay_data = self.replay_buffer.sample(batch_size)

            # Train intrinsic reward models
            if self.policy.int_rew_source != ModelType.NoModel:
                self.policy.int_rew_model.optimize(
                    rollout_data=replay_data,
                    stats_logger=self.training_stats,
                    int_rew_source=self.policy.int_rew_source,
                )

            # Train SAC policy and Q-networks
            self.sac_update(replay_data)
            self._n_updates += 1

            # Update target networks
            if self._n_updates % self.target_update_interval == 0:
                self.policy.update_target_networks(self.tau)

    def log_on_train_end(self, log_interval: int = 1) -> None:
        if log_interval is None or self.iteration % log_interval != 0:
            return
        log_data = {
            "time/total_timesteps": self.num_timesteps,
            "train/n_updates": self._n_updates,
            "train/target_entropy": self.target_entropy,
        }
        if self._kl_ref_policy is not None:
            log_data.update({"train/kl_coef": self._kl_coef_value})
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
        tb_log_name: str = "CustomSACAlgo",
        eval_log_path: Optional[str] = None,
        reset_num_timesteps: bool = True,
        reward_model: Optional[Type[MLPEnsemble]] = None,
    ) -> BaseAlgorithm:

        return super(SACTrainer, self).learn(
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

    def _get_torch_save_params(self) -> Tuple[List[str], List[str]]:
        state_dicts, pytorch_variables = super(SACTrainer, self)._get_torch_save_params()
        state_dicts = state_dicts + ["policy.actor_optimizer", "policy.critic_optimizer"]
        if self.ent_coef_optimizer is not None:
            state_dicts.append("ent_coef_optimizer")
            pytorch_variables = pytorch_variables + ["log_ent_coef"]
        else:
            pytorch_variables = pytorch_variables + ["ent_coef_tensor"]
        return state_dicts, pytorch_variables

    def pretrain_mode(self) -> None:
        self.replay_buffer.pretrain

    def train_mode(self) -> None:
        self.replay_buffer.train
        self._start_kl_reference()
        self._enable_kl_reference_in_buffer()

    def _end_train_iteration(self) -> None:
        # The adaptive KL coefficient follows the KL measured over the iteration's updates, as PPO's
        self._adapt_kl_coef()

    def save(self, path: str) -> None:
        super(SACTrainer, self).save(path, include=["run_id"])
