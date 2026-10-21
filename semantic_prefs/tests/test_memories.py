"""Memories: the recipe reproduces the real pretrain clips' stored memories with their seed's checkpoint; it is
deterministic, prefix-consistent and independent of the input's memory layout; only explicit pretraining checkpoints
are used, recorded with their md5; torch's thread count is set."""
import hashlib
import os

import numpy as np
import pytest
import torch as th

from semantic_prefs.config import REPO_ROOT, Config
from semantic_prefs.memories import MemoryModels, check_checkpoint, load_memory_policy, md5_of, policy_memories
from semantic_prefs.writer import read_npz

CFG = Config(memory_seeds=(0, 1))
REAL = os.path.join(REPO_ROOT, "logs/MiniGrid-BlockedUnlockPickup-v0/PPO/AEGIS_C_group/test/0/traj_data")
pytestmark = pytest.mark.skipif(not all(os.path.isfile(CFG.checkpoint_path(s)) for s in CFG.memory_seeds),
                                reason="needs the group C pretraining checkpoints")


@pytest.fixture(scope="module")
def policy():
    th.set_num_threads(1)
    return load_memory_policy(CFG.checkpoint_path(0))


@pytest.mark.skipif(not os.path.isdir(REAL), reason="needs the real group C clips")
@pytest.mark.parametrize("name", ["traj00_00_00", "traj00_03_01", "traj01_02_02"])
def test_recipe_reproduces_the_real_pretrain_memories(name):
    """Tries 00-02 came from their seed's pretraining checkpoint on a GPU with TF32 convolutions (within 7.9e-4)."""
    stored = read_npz(os.path.join(REAL, name + ".npz"))
    policy = load_memory_policy(CFG.checkpoint_path(int(name[4:6])))
    memories = policy_memories(policy, stored["last_obs"])
    assert memories.shape == stored["last_policy_mems"].shape and memories.dtype == np.float32
    assert not memories[0].any() and np.abs(memories - stored["last_policy_mems"]).max() < 1e-3


@pytest.mark.skipif(not os.path.isdir(REAL), reason="needs the real group C clips")
def test_the_trained_checkpoint_gives_other_memories(policy):
    """Try 03 came from the trained checkpoint: the pretraining policy's memories are far from its stored ones."""
    stored = read_npz(os.path.join(REAL, "traj00_00_03.npz"))
    assert np.abs(policy_memories(policy, stored["last_obs"]) - stored["last_policy_mems"]).max() > 0.5


def test_memories_are_deterministic_and_layout_independent(policy):
    rng = np.random.default_rng(0)
    hwc = rng.integers(0, 11, size=(40, 7, 7, 3), dtype=np.uint8)
    channels_last = np.stack([np.transpose(img, (2, 0, 1)) for img in hwc])  # what stacking transposed views gives
    assert not channels_last.flags.c_contiguous
    contiguous = np.ascontiguousarray(channels_last)
    memories = policy_memories(policy, contiguous)
    assert memories.shape == (40, 1, 64) and memories.dtype == np.float32 and not memories[0].any()
    assert np.array_equal(memories, policy_memories(policy, channels_last))  # bitwise, whatever the layout
    assert np.array_equal(memories, policy_memories(policy, contiguous))
    # Branches share their prefix's memories: a clip's first k memories depend on its first k - 1 observations only
    assert np.array_equal(memories[:25], policy_memories(policy, contiguous[:25]))
    other = contiguous.copy()
    other[30:] = 0
    assert np.array_equal(memories[:31], policy_memories(policy, other)[:31])
    assert not np.array_equal(memories[31:], policy_memories(policy, other)[31:])
    with pytest.raises(AssertionError):
        policy_memories(policy, contiguous.astype(np.float32))


def test_only_explicit_pretraining_checkpoints(tmp_path):
    trained = os.path.join(os.path.dirname(CFG.checkpoint_path(0)), "train_models", "train_model_1003520.zip")
    with pytest.raises(ValueError, match="pretraining checkpoint"):
        check_checkpoint(trained)
    with pytest.raises(ValueError, match="pretraining checkpoint"):
        MemoryModels(Config(memory_seeds=(0,), checkpoint_template=trained.replace("/0/", "/{seed}/")))
    with pytest.raises(FileNotFoundError):
        MemoryModels(Config(memory_seeds=(0,), checkpoint_template=str(tmp_path / "{seed}/pretrain_model_1.zip")))


def test_memory_models_record_paths_md5_and_threads():
    models = MemoryModels(Config(memory_seeds=(1, 0), torch_threads=2))
    assert th.get_num_threads() == models.threads == 2
    with open(CFG.checkpoint_path(1), "rb") as f:
        assert models.md5[1] == hashlib.md5(f.read()).hexdigest() == md5_of(CFG.checkpoint_path(1))
    assert models.checkpoint(0) == ("logs/MiniGrid-BlockedUnlockPickup-v0/PPO/AEGIS_C_group/XAI_EVAL/0/"
                                    "pretrain_model_462848.zip", models.md5[0])
    assert models.record() == {"1": dict(path=models.checkpoint(1)[0], md5=models.md5[1]),
                               "0": dict(path=models.checkpoint(0)[0], md5=models.md5[0])}
    assert models.md5[0] != models.md5[1] and not models.policies  # loaded on first use
    policy = models.policy(0)
    assert models.policy(0) is policy and not policy.training and next(policy.parameters()).device.type == "cpu"
    th.set_num_threads(1)
