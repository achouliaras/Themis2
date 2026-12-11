"""Shared fixtures: the explicit checkpoints, the loaded models, and the quick-preset episodes and anchors (built once per session)."""
import dataclasses
import os
import pathlib

import pytest

from tools.xplain_rm.common import load_rl_and_rm
from tools.xplain_rm.semantic_ablation.anchors import build_anchors, build_episodes, rm_train_layouts
from tools.xplain_rm.semantic_ablation.config import AblationConfig, PolicySpec, RMSpec
from tools.xplain_rm.semantic_ablation.evaluation import Evaluator
from tools.xplain_rm.semantic_ablation.memory import PolicyMemoryProvider
from tools.xplain_rm.semantic_ablation.runner import RMBundle
from tools.xplain_rm.semantic_ablation.study import run_study

REPO = pathlib.Path(__file__).resolve().parents[4]
RUN_DIR = REPO / "logs/MiniGrid-BlockedUnlockPickup-v0/PPO/AEGIS_test/XAI_EVAL/0"
POLICY_CHECKPOINT = os.environ.get("XRM_POLICY_CHECKPOINT", str(RUN_DIR / "pretrain_model_462848.zip"))
RM_CHECKPOINT = os.environ.get("XRM_RM_CHECKPOINT", str(RUN_DIR / "reward_models/reward_model_step_462848.zip"))
# Every seed's traj_data/ of the RM's experiment: the RM-training layouts to reconstruct and verify.
RM_TRAIN_TRAJ_DIRS = tuple(str(RUN_DIR.parent / str(s) / "traj_data") for s in range(10))


@pytest.fixture(scope="session", autouse=True)
def repo_cwd():
    os.chdir(REPO)


@pytest.fixture(scope="session")
def cfg(tmp_path_factory):
    for path in (POLICY_CHECKPOINT, RM_CHECKPOINT):
        if not os.path.isfile(path):
            pytest.skip(f"checkpoint not found: {path}")
    return AblationConfig.quick(rms=[RMSpec("rm0", RM_CHECKPOINT)],
                                anchor_policies=[PolicySpec("pretrain", POLICY_CHECKPOINT)],
                                rm_train_traj_dirs=RM_TRAIN_TRAJ_DIRS,
                                output_dir=str(tmp_path_factory.mktemp("semantic_ablation")), use_cache=False)


@pytest.fixture(scope="session")
def loaded(cfg):
    """(env, model, r_model, checkpoint paths)."""
    return load_rl_and_rm(env_name=cfg.env_name, policy_path=cfg.anchor_policies[0].policy_checkpoint,
                          rm_path=cfg.rms[0].rm_checkpoint, return_paths=True)


@pytest.fixture(scope="session")
def env(loaded):
    return loaded[0]


@pytest.fixture(scope="session")
def model(loaded):
    return loaded[1]


@pytest.fixture(scope="session")
def r_model(loaded):
    return loaded[2]


@pytest.fixture(scope="session")
def base_env(env):
    return env.envs[0].unwrapped


@pytest.fixture(scope="session")
def rm_train(cfg):
    """(seeds, label, verification) of the RM-training-layout split."""
    return rm_train_layouts(cfg)


@pytest.fixture(scope="session")
def episodes(cfg, env, model, loaded, rm_train):
    """The initial episodes (held-out + RM-training layouts), without the late-phase top-up."""
    seeds, label, _ = rm_train
    return build_episodes(cfg, env, model, loaded[3]["policy"], rm_train=(seeds, label))


@pytest.fixture(scope="session")
def anchors(cfg, episodes):
    return build_anchors(cfg, episodes)


@pytest.fixture(scope="session")
def provider(cfg, model):
    return PolicyMemoryProvider(model, cfg.policy_batch, cfg.stale_replay_atol)


@pytest.fixture(scope="session")
def evaluator(cfg, model, r_model):
    return Evaluator(model, r_model, cfg.eval_batch_frames)


# Scenarios the session study runs: all of them.
STUDY_SCENARIOS = ("A1", "A4", "A5", "D1", "E1", "E2", "F1", "F2")


@pytest.fixture(scope="session")
def study_cfg(cfg):
    """The quick preset with the single real RM registered under two rm_seed labels (multi-seed paths)."""
    rm = cfg.rms[0]
    return dataclasses.replace(cfg, rms=(RMSpec("rm0", rm.rm_checkpoint), RMSpec("rm0_copy", rm.rm_checkpoint)),
                               scenarios=STUDY_SCENARIOS, run_name="study", use_cache=True)


@pytest.fixture(scope="session")
def study(study_cfg):
    """The quick study, run once per session (and written to study_cfg.run_dir)."""
    return run_study(study_cfg)


@pytest.fixture(scope="session")
def study_episodes(study, study_cfg):
    return study["episodes"][study_cfg.anchor_policies[0].anchor_policy]


@pytest.fixture(scope="session")
def rms(provider, evaluator):
    """The single real RM as a one-element RM list for the runner."""
    return [RMBundle("rm0", provider, evaluator)]
