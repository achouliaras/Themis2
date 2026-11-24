"""Load the trained RL agent, reward model, and the MiniGrid env they were trained/evaluated on.

Mirrors the checkpoint-loading pattern used by the training scripts (`src/train.py`,
`src/generate_trajectories.py`): `trainer_kwargs.pkl` / `r_model_kwargs.pkl` were saved
specifically so a checkpoint can be reloaded later with `PPOTrainer.load` / `SACTrainer.load` /
`RewardModelTrainer.load`. Runs are logged under `<log_dir_root>/<env>/<ALGO>/<int_rew_source>/<group>/<run_id>`.
"""
import glob
import os
import pickle

import gymnasium as gym
from minigrid.wrappers import ImgObsWrapper
from stable_baselines3.common.vec_env import DummyVecEnv, VecTransposeImage

from src.algo.algo_utils import get_trainer_class
from src.algo.ppo_model import PPOModel
from src.algo.reward_models.rm_trainer import RewardModelTrainer
from src.env.minigrid_envs import *  # noqa: F401,F403  registers the project's own env classes


def make_single_env(env_name, rank=0):
    def _init():
        return ImgObsWrapper(gym.make(env_name, render_mode="rgb_array"))
    return _init


def make_vec_env(env_name, num_envs=1):
    env = DummyVecEnv([make_single_env(env_name, i) for i in range(num_envs)])
    return VecTransposeImage(env)


def _run_dir_containing(checkpoint_path, kwargs_filename):
    """The nearest ancestor directory of `checkpoint_path` holding `kwargs_filename` (the run dir)."""
    directory = os.path.dirname(os.path.abspath(checkpoint_path))
    while not os.path.exists(os.path.join(directory, kwargs_filename)):
        parent = os.path.dirname(directory)
        if parent == directory:
            raise FileNotFoundError(f"No {kwargs_filename} in any parent directory of {checkpoint_path}")
        directory = parent
    return directory


def load_policy(policy_path, env, num_envs=1):
    """The RL agent (PPO or SAC) at `policy_path`, in eval mode, attached to `env`. Its kwargs pickle is read
    from the run directory containing the checkpoint, and its policy class selects the trainer to load with."""
    if not os.path.isfile(policy_path):
        raise FileNotFoundError(policy_path)
    with open(os.path.join(_run_dir_containing(policy_path, "trainer_kwargs.pkl"), "trainer_kwargs.pkl"), "rb") as f:
        trainer_kwargs = pickle.load(f)
    trainer_class = get_trainer_class(trainer_kwargs.get("policy", PPOModel))
    if "buffer_size" in trainer_kwargs:
        # Off-policy agents are only evaluated here, so a minimal replay buffer is allocated
        trainer_kwargs["buffer_size"] = 1
    model = trainer_class.load(load_path=policy_path, **trainer_kwargs)
    model.policy.eval()
    if hasattr(model.policy, "int_rew_model"):
        model.policy.int_rew_model.eval()
    model.env = env
    model.n_envs = num_envs
    return model


def load_reward_model(rm_path, env, rl_policy):
    """The reward model at `rm_path`, in eval mode. Its kwargs pickle is read from the run directory
    containing the checkpoint. The RL policy is not saved with reward models, so pass the policy of a
    loaded agent (e.g. `load_policy(...).policy`)."""
    if not os.path.isfile(rm_path):
        raise FileNotFoundError(rm_path)
    with open(os.path.join(_run_dir_containing(rm_path, "r_model_kwargs.pkl"), "r_model_kwargs.pkl"), "rb") as f:
        r_model_kwargs = pickle.load(f)
    r_model_kwargs["env"] = env
    # Replaces the (stale) RL policy that older kwargs pickles contain
    r_model_kwargs["rl_policy"] = rl_policy
    r_model = RewardModelTrainer.load(load_path=rm_path, **r_model_kwargs)
    r_model.policy.eval()
    return r_model


def load_rl_and_rm(
    env_name="MiniGrid-BlockedUnlockPickup-v0",
    algo="PPO",
    exp_folder="AEGIS_test",
    exp_name="XAI_EVAL",
    run_id=0,
    log_dir_root="logs",
    num_envs=1,
    policy_path=None,
    rm_path=None,
    return_paths=False,
):
    """Returns (env, model, r_model), all loaded and set to eval mode, ready to drive.

    Pass `policy_path` / `rm_path` to load specific checkpoints; each one's kwargs pickle is read
    from the run directory containing it. A path left as None falls back to the newest-mtime
    checkpoint under the run given by (log_dir_root, env_name, algo, exp_folder, exp_name, run_id); that
    fallback exists only so older notebook calls keep working. With `return_paths=True`, also
    returns {"policy": abs_path, "rm": abs_path} for logging.
    """
    log_dir = f"{log_dir_root}/{env_name}/{algo.upper()}/{exp_folder}/{exp_name}/{run_id}"
    if policy_path is None:
        policy_path = max(glob.glob(os.path.join(log_dir, 'train_models', 'train_model_*')), key=os.path.getmtime)
    if rm_path is None:
        rm_path = max(glob.glob(os.path.join(log_dir, 'reward_models', 'reward_model_*')), key=os.path.getmtime)
    for path in (policy_path, rm_path):
        if not os.path.isfile(path):
            raise FileNotFoundError(path)

    env = make_vec_env(env_name, num_envs)
    model = load_policy(policy_path, env, num_envs)
    r_model = load_reward_model(rm_path, env, model.policy)

    if return_paths:
        return env, model, r_model, {"policy": os.path.abspath(policy_path), "rm": os.path.abspath(rm_path)}
    return env, model, r_model
