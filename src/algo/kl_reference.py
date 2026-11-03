import numpy as np
import torch as th

from src.utils.enum_types import ModelType

from typing import Dict, Optional


KL_SCHEDULES = ("none", "linear", "exponential", "adaptive")


class KLReferenceMixin:
    """
    KL penalty to the policy at the start of the training phase (the pretrained policy), as in RLHF, shared by
    `PPOTrainer` and `SACTrainer`: kl_coef * KL(policy || reference) is added to the policy's loss. The reference is
    created by `_start_kl_reference` (called by the trainers' `train_mode`).
    """

    def _init_kl(self, kl_coef: float, kl_schedule: str, kl_target: float, kl_horizon: int, kl_anneal_steps: int,
                 kl_final_ratio: float) -> None:
        self.kl_coef = kl_coef
        # How the KL coefficient changes over the training phase, starting from kl_coef:
        #   none:        stays at kl_coef
        #   linear:      decreases linearly to 0 over kl_anneal_steps (samples since the start of the training phase)
        #   exponential: decreases exponentially to kl_coef * kl_final_ratio over kl_anneal_steps
        #   adaptive:    adapted after every iteration to keep the measured KL near kl_target (Ziegler et al., 2019, as in
        #                RLHF for LLMs; `_adapt_kl_coef`), kl_horizon (in samples) setting how fast
        self.kl_schedule = kl_schedule
        self.kl_target = kl_target
        self.kl_horizon = kl_horizon
        self.kl_anneal_steps = kl_anneal_steps
        self.kl_final_ratio = kl_final_ratio
        self._kl_coef_value = kl_coef
        self._kl_start_timesteps = None
        self._kl_ref_policy = None

    def _check_settings(self) -> None:
        super()._check_settings()
        if self.kl_schedule not in KL_SCHEDULES:
            raise ValueError(f"kl_schedule must be one of {KL_SCHEDULES}, not '{self.kl_schedule}'")
        if self.kl_coef > 0 and self.kl_schedule == "adaptive" and self.kl_target <= 0:
            raise ValueError("kl_schedule='adaptive' needs kl_target > 0")
        if self.kl_coef > 0 and self.kl_schedule in ("linear", "exponential") and self.kl_anneal_steps <= 0:
            raise ValueError(f"kl_schedule='{self.kl_schedule}' needs kl_anneal_steps > 0")

    def _start_kl_reference(self) -> None:
        # At the start of the training phase: the reference is the current (pretrained) policy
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
        for name in ("actor_optimizer", "critic_optimizer"):  # SAC's
            if hasattr(ref_policy, name):
                setattr(ref_policy, name, None)
        ref_policy.requires_grad_(False)
        ref_policy.eval()
        return ref_policy
