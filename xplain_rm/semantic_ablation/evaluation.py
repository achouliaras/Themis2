"""Batched reward-model evaluation over all actions (r_hat, disagreement, per-member logits), plus the eval-mode, bitwise-equality and batch-independence checks."""
from dataclasses import dataclass

import numpy as np
import torch as th
from stable_baselines3.common.utils import obs_as_tensor


@dataclass
class EvalResult:
    """Per frame and action: r_hat = mean member logit (as MLPEnsemble.r_hat; equal to mean_logit), disagreement =
    unbiased variance of the member logits, mean_logit, member_logits (N, A, E)."""
    r_hat: np.ndarray
    disagreement: np.ndarray
    mean_logit: np.ndarray
    member_logits: np.ndarray


def assert_eval_mode(*modules):
    """Every module and submodule must be in eval mode, so BatchNorm uses running statistics."""
    for module in modules:
        training = [name or type(module).__name__ for name, m in module.named_modules() if m.training]
        if training:
            raise RuntimeError(f"not in eval mode (BatchNorm would use batch statistics): {training[:5]}")


class Evaluator:
    """Evaluates frames for all actions. Each RM call sees exactly `eval_batch_frames * n_actions` rows,
    padded when needed: GPU results are only bitwise reproducible at a fixed batch shape, and with it an
    identical input gives an identical output wherever it sits in a batch."""

    def __init__(self, model, r_model, eval_batch_frames):
        self.model, self.r_model = model, r_model
        self.rm = r_model.policy
        self.device = r_model.device
        self.n_actions = self.rm.action_num
        self.n_members = self.rm.ensemble_size
        self.rows = eval_batch_frames * self.n_actions
        self.startup_checked = False
        self.raw_batch_max_abs_diff = None

    # --- core --------------------------------------------------------------------------------
    def _padded_inputs(self, obs, mems, actions):
        n = len(actions)
        assert 0 < n <= self.rows
        pad = self.rows - n
        obs = np.concatenate([obs, np.repeat(obs[:1], pad, axis=0)]) if pad else obs
        mems = th.cat([mems, mems[:1].repeat(pad, 1, 1)]) if pad else mems
        actions = th.cat([actions, actions[:1].repeat(pad)]) if pad else actions
        return obs_as_tensor(obs, self.device), mems, actions, n

    def _chunk(self, obs, mems, actions):
        """One fixed-shape r_hat_members call on n <= rows (frame, action) rows. r_hat and disagreement are
        recomposed from the member logits exactly as MLPEnsemble.r_hat does, on the same padded tensor."""
        obs_t, mems_t, act_t, n = self._padded_inputs(obs, mems, actions)
        with th.no_grad():
            members = self.rm.r_hat_members(obs_t, act_t, mems_t)      # (E, rows, 1)
            mean_logit = members.mean(dim=0).squeeze(-1)               # as in r_hat
            r_hat = mean_logit                                         # r_hat is the unsquashed mean
            disagreement = members.var(dim=0)                          # (rows, 1), as in r_hat
        return r_hat[:n], disagreement[:n, 0], mean_logit[:n], members[:, :n, 0]

    def _rows(self, obs, mems):
        n, a = len(obs), self.n_actions
        return (np.repeat(np.asarray(obs), a, axis=0), mems.to(self.device).repeat_interleave(a, dim=0),
                th.arange(a, device=self.device).repeat(n))

    def evaluate(self, obs, mems):
        """obs: uint8 (N, 3, 7, 7); mems: (N, layers, dim) tensor. Returns EvalResult with arrays (N, A)."""
        assert_eval_mode(self.model.policy, self.rm)
        n, a = len(obs), self.n_actions
        rep_obs, rep_mems, rep_act = self._rows(obs, mems)
        parts = [self._chunk(rep_obs[i:i + self.rows], rep_mems[i:i + self.rows], rep_act[i:i + self.rows])
                 for i in range(0, n * a, self.rows)]
        r_hat, disagreement, mean_logit, members = (th.cat([p[k] for p in parts], dim=-1) for k in range(4))
        return EvalResult(
            r_hat=r_hat.reshape(n, a).cpu().numpy(),
            disagreement=disagreement.reshape(n, a).cpu().numpy(),
            mean_logit=mean_logit.reshape(n, a).cpu().numpy(),
            member_logits=members.T.reshape(n, a, self.n_members).cpu().numpy(),
        )

    # --- checks ------------------------------------------------------------------------------
    def check_recomposition(self, obs, mems):
        """evaluate()'s r_hat and disagreement, recomposed from per-member logits, must be bitwise equal to
        r_model.policy.r_hat on the identical padded inputs."""
        n_frames = min(len(obs), self.rows // self.n_actions)
        obs, mems = np.asarray(obs)[:n_frames], mems[:n_frames]
        ours = self.evaluate(obs, mems)
        rep_obs, rep_mems, rep_act = self._rows(obs, mems)
        obs_t, mems_t, act_t, n = self._padded_inputs(rep_obs, rep_mems, rep_act)
        with th.no_grad():
            r_ref, d_ref = self.rm.r_hat(obs_t, act_t, mems_t, get_disagreement=True)
        if not np.array_equal(ours.r_hat.reshape(-1), r_ref[:n].cpu().numpy()):
            raise AssertionError("r_hat recomposed from member logits is not bitwise equal to r_model.policy.r_hat")
        if not np.array_equal(ours.disagreement.reshape(-1), d_ref[:n, 0].cpu().numpy()):
            raise AssertionError("disagreement recomposed from member logits is not bitwise equal to r_model.policy.r_hat")

    def check_batch_independence(self, obs, mems):
        """Frames evaluated together must give exactly the results they give one at a time. Also records,
        for information, how far an unpadded batch drifts from unpadded singles on this device."""
        batched = self.evaluate(obs, mems)
        for i in range(len(obs)):
            single = self.evaluate(obs[i:i + 1], mems[i:i + 1])
            if not (np.array_equal(single.r_hat[0], batched.r_hat[i])
                    and np.array_equal(single.disagreement[0], batched.disagreement[i])):
                raise AssertionError(f"frame {i}: batched and one-by-one evaluation differ")
        self.raw_batch_max_abs_diff = self._raw_batch_drift(obs, mems)

    def _raw_batch_drift(self, obs, mems):
        n, a = len(obs), self.n_actions
        act = th.arange(a, device=self.device).repeat(n)
        with th.no_grad():
            together = self.rm.r_hat_members(obs_as_tensor(np.repeat(obs, a, axis=0), self.device), act,
                                             mems.to(self.device).repeat_interleave(a, dim=0))
            alone = th.cat([self.rm.r_hat_members(obs_as_tensor(np.repeat(obs[i:i + 1], a, axis=0), self.device),
                                                  act[:a], mems[i:i + 1].to(self.device).repeat_interleave(a, dim=0))
                            for i in range(n)], dim=1)
        return float((together - alone).abs().max())

    def startup_checks(self, obs, mems):
        """Run the one-time checks (recomposition, batch independence) on the first edited frames."""
        if self.startup_checked:
            return
        assert_eval_mode(self.model.policy, self.rm)
        self.check_recomposition(obs, mems)
        self.check_batch_independence(obs, mems)
        self.startup_checked = True
