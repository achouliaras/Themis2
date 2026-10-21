"""The GRU memories stored in every clip (SPEC.md, Memories). A layout's memory seed s selects the explicit pretraining
checkpoint cfg.checkpoint_path(s) (XAI_EVAL/<s>/pretrain_model_462848.zip: never chosen by mtime, never the trained
checkpoint), recorded with its md5. The recipe runs on CPU with torch's thread count fixed, every clip as its own
batch of 1 from zero memory:

    m[0] = 0;  m[t + 1] = policy.extract_features(last_obs[t], m[t])[2]

so last_policy_mems[t] is the memory entering step t. forward(...)[3] gives the same memories but samples an action,
which advances torch's RNG."""
import hashlib
import os
import warnings

import numpy as np
import torch as th

from semantic_prefs.config import repo_path
from xplain_rm.common.model_loading import load_policy

PRETRAIN_PREFIX = "pretrain_model_"
MEMORY_SHAPE = (1, 64)  # (gru_layers, dim) of a stored memory: npz last_policy_mems is (T, 1, 64)


def md5_of(path):
    digest = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_checkpoint(path):
    """Only a pretraining checkpoint may give the memories (the trained one made the real try-03 clips)."""
    if not os.path.basename(path).startswith(PRETRAIN_PREFIX):
        raise ValueError(f"memories come from a pretraining checkpoint ({PRETRAIN_PREFIX}*.zip), got {path}")


def load_memory_policy(path):
    """The policy of the PPO agent at `path`, in eval mode (required: BatchNorm must use its running statistics), on
    CPU."""
    check_checkpoint(path)
    with warnings.catch_warnings():
        # Unused here: the rollout state saved with the checkpoint (CUDA tensors, not deserializable on CPU) and the
        # optimizer and intrinsic-reward state older checkpoints lack
        warnings.filterwarnings("ignore", message="Could not deserialize object")
        warnings.filterwarnings("ignore", message="The checkpoint does not contain")
        model = load_policy(path, None)
    policy = model.policy.to("cpu")
    assert not policy.training, "the memory policy must be in eval mode"
    assert (policy.gru_layers, policy.dim_policy_features) == MEMORY_SHAPE, (policy.gru_layers,
                                                                           policy.dim_policy_features)
    return policy


def policy_memories(policy, last_obs):
    """(T, 1, 64) float32: the memory entering each step of a clip, from zeros, the clip as a batch of 1. `last_obs`
    is the npz array (T, 3, 7, 7) uint8. It is made C-contiguous, as an npz loads: the convolutions take another
    path on other memory layouts (a stack of transposed observations is channels-last), about 3e-7 off."""
    last_obs = np.ascontiguousarray(last_obs)
    assert last_obs.dtype == np.uint8 and last_obs.ndim == 4 and last_obs.shape[1:] == (3, 7, 7), last_obs.shape
    out = np.empty((len(last_obs),) + MEMORY_SHAPE, dtype=np.float32)
    m = th.zeros((1,) + MEMORY_SHAPE)
    with th.no_grad():
        for t in range(len(last_obs)):
            out[t] = m[0].numpy()
            m = policy.extract_features(th.as_tensor(last_obs[t][None]), m)[2]
    return out


class MemoryModels:
    """The memory policies of cfg.memory_seeds: explicit checkpoint paths and their md5s, each policy loaded once on
    first use. Creating it sets torch's thread count to cfg.torch_threads (process-wide)."""

    def __init__(self, cfg):
        th.set_num_threads(cfg.torch_threads)
        self.threads = th.get_num_threads()
        self.paths = {s: cfg.checkpoint_path(s) for s in cfg.memory_seeds}
        for path in self.paths.values():
            check_checkpoint(path)
            if not os.path.isfile(path):
                raise FileNotFoundError(path)
        self.md5 = {s: md5_of(path) for s, path in self.paths.items()}
        self.policies = {}

    def policy(self, seed):
        if seed not in self.policies:
            self.policies[seed] = load_memory_policy(self.paths[seed])
        return self.policies[seed]

    def load_all(self):
        """Load every memory policy now (e.g. before an addition deletes anything), so a missing or broken
        checkpoint fails first."""
        for seed in self.paths:
            self.policy(seed)
        return self

    def memories(self, seed, last_obs):
        return policy_memories(self.policy(seed), last_obs)

    def checkpoint(self, seed):
        """(path as recorded, md5) of a seed's checkpoint."""
        return repo_path(self.paths[seed]), self.md5[seed]

    def record(self):
        """{seed: {path, md5}} for the dataset JSON."""
        return {str(s): dict(path=repo_path(p), md5=self.md5[s]) for s, p in self.paths.items()}
