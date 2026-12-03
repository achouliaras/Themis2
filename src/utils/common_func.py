import numpy as np
import torch as th

from gymnasium import spaces
from torch import nn
from typing import Optional, Callable


def env_actions(policy, action_space: spaces.Space, actions: np.ndarray) -> np.ndarray:
    """
    The policy's actions as the env takes them. Continuous ones (Box) are clipped to the space's bounds, after undoing
    the [-1, 1] scaling of squashed policies (SAC's). These are also the actions that reward models read and that
    the recorded clips keep. Discrete actions stay as they are.
    """
    if isinstance(action_space, spaces.Box):
        if getattr(policy, 'squash_output', False):
            actions = policy.unscale_action(actions)
        actions = np.clip(actions, action_space.low, action_space.high)
    return actions


def action_count(action_space: spaces.Space) -> int:
    """The number of discrete actions, or the size of the action vector of continuous ones."""
    if isinstance(action_space, spaces.Discrete):
        return int(action_space.n)
    if isinstance(action_space, spaces.Box):
        return int(np.prod(action_space.shape))
    raise ValueError(f"Themis2 supports Discrete and Box action spaces, not {action_space}")


def bkdr_hash(inputs, seed=131, mask=0x7fffffff):
    """
    A simple deterministic hashing algorithm by
    Kernighan, Brian W., and Dennis M. Ritchie.
    "The C programming language." (2002).
    """
    if isinstance(inputs, np.ndarray):
        data = inputs.reshape(-1)
    else:
        data = inputs
    res = 0
    is_str = isinstance(data, str)
    get_val = lambda x: ord(val) if is_str else val
    for val in data:
        int_val = get_val(val)
        res = (res * seed) & mask
        res = (res + int_val) & mask
    return res


REDRAW_SEED_OFFSET = 100_000  # far from every run_id, so that no redraw reuses another run's seed


def run_seed(run_id: int, redraw: int = 0) -> int:
    """The global seed of a run (network initialisation, action sampling): its run_id, or with --redraw K > 0 another
    draw of them. The environments keep the run_id's seeds, so the run plays the same layouts."""
    return run_id + REDRAW_SEED_OFFSET * redraw


def normalize_rewards(norm_type, rewards, mean, std, eps=1e-5):
    """
    Normalize the input rewards using a specified normalization method (norm_type).
    [0] No normalization
    [1] Standardization with the given mean and std (the callers pass running statistics)
    [2] Min-max normalization of the given rewards: centred on the middle of their range, divided by the range
    [3] Standardization without subtracting the average reward
    """
    if norm_type <= 0:
        return rewards

    if norm_type == 1:
        # Standardization
        return (rewards - mean) / (std + eps)

    if norm_type == 2:
        # Min-max normalization
        min_int_rew = np.min(rewards)
        max_int_rew = np.max(rewards)
        mean_int_rew = (max_int_rew + min_int_rew) / 2
        return (rewards - mean_int_rew) / (max_int_rew - min_int_rew + eps)

    if norm_type == 3:
        # Standardization without subtracting the mean
        return rewards / (std + eps)


def set_random_seed(self, seed: Optional[int] = None) -> None:
    """
    From Stable Baslines 3.
    Set the seed of the pseudo-random generators
    (python, numpy, pytorch, gym, action_space)
    """
    if seed is None:
        return
    set_random_seed(seed, using_cuda=self.device.type == th.device("cuda").type)
    self.action_space.seed(seed)

    if self.env is not None:
        seed_method = getattr(self.env, "seed_method", None)
        if seed_method is not None:
            self.env.seed(seed)
    if self.eval_env is not None:
        seed_method = getattr(self.eval_env, "seed_method", None)
        if seed_method is not None:
            self.eval_env.seed(seed)


def init_module_with_name(n: str, m: nn.Module, fn: Callable[['Module'], None] = None) -> nn.Module:
    """
    Initialize the parameters of a neural network module using the hash of the module name
    as a random seed. The purpose of this feature is to ensure that experimentally adding or
    removing submodules does not affect the initialization of other modules.
    """
    def _reset_parameters(module: nn.Module) -> None:
        if hasattr(module, 'reset_parameters'):
            module.reset_parameters()

    has_child = False
    for name, module in m.named_children():
        has_child = True
        init_module_with_name(n + '.' + name, module, fn)
    if not has_child:
        run_id = th.initial_seed()
        hash_val = bkdr_hash(n)
        hash_val = bkdr_hash([hash_val, run_id])
        th.manual_seed(hash_val)
        if fn is None:
            _reset_parameters(m)
        else:
            fn(m)
        th.manual_seed(run_id)
    return m
