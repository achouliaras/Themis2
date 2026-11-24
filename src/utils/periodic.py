"""
Periodic evaluation (--eval_freq) and checkpoints (--checkpoint_freq) during training, as one callback that exists only
when one of them is on. Both are driven by `on_rollout_end`, since PPO never calls `on_step`, and by
`model.num_timesteps`, since the synthetic teacher's loop calls `learn` once per rollout.
"""
import contextlib
import os
import random

import gymnasium as gym
import numpy as np
import torch as th
import wandb
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import obs_as_tensor

from src.algo.algo_utils import save_checkpoint
from src.algo.sac_rollout import SACRollout
from src.env.subproc_vec_env import set_obs_options
from src.utils.enum_types import EnvSrc
from src.utils.loggers import LocalLogger

# Seed offset of the evaluation envs (the agent's envs use the run id, those of the reward model trainer are offset by
# 10_000)
EVAL_ENV_SEED_OFFSET = 20_000
# The checkpoints stay in their own folder, under a name that the `pretrain_model_*` / `train_model_*` searches of the
# resume paths do not match: they must keep finding the checkpoints of the phases
PERIODIC_MODELS_DIR = 'periodic_models'


def next_multiple(timesteps: int, frequency: int) -> int:
    return (timesteps // frequency + 1) * frequency


@contextlib.contextmanager
def kept_rng_streams():
    """Restores the python, numpy and torch generators on exit, so that the training continues on its own stream."""
    python_state, numpy_state, torch_state = random.getstate(), np.random.get_state(), th.get_rng_state()
    cuda_states = th.cuda.get_rng_state_all() if th.cuda.is_available() else None
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        th.set_rng_state(torch_state)
        if cuda_states is not None:
            th.cuda.set_rng_state_all(cuda_states)


class PeriodicCallback(BaseCallback):
    """
    Lives in the config, not in the model: the eval env cannot be pickled with a checkpoint, and it is shared by all the
    `learn` calls of a run (so it is closed by `TrainingConfig.close`, not at the end of `learn`).
    """

    def __init__(self, config, eval_freq: int = 0, eval_episodes: int = 10, checkpoint_freq: int = 0):
        super().__init__()
        if eval_freq > 0 and eval_episodes < 1:
            raise ValueError(f"--eval_episodes must be positive, not {eval_episodes}")
        self.config = config
        self.eval_freq = eval_freq
        self.eval_episodes = eval_episodes
        self.checkpoint_freq = checkpoint_freq
        self.next_eval = None
        self.next_checkpoint = None
        self.eval_env = None
        self.left_running = None

    def _on_step(self) -> bool:
        return True

    def _on_rollout_start(self) -> None:
        # Not in `_init_callback` or `_on_training_start`: the first runs at every `learn` call, the second not at all
        # in the later `learn` calls of the synthetic loop, and in both a resumed run has not restored its step count
        timesteps = self.model.num_timesteps
        if self.eval_freq > 0 and self.next_eval is None:
            self.next_eval = next_multiple(timesteps, self.eval_freq)
        if self.checkpoint_freq > 0 and self.next_checkpoint is None:
            self.next_checkpoint = next_multiple(timesteps, self.checkpoint_freq)

    def _on_rollout_end(self) -> None:
        timesteps = self.model.num_timesteps
        if self.eval_freq > 0 and timesteps >= self.next_eval:
            self.evaluate()
            self.next_eval = next_multiple(timesteps, self.eval_freq)
        if self.checkpoint_freq > 0 and timesteps >= self.next_checkpoint:
            path = os.path.join(self.config.log_dir, PERIODIC_MODELS_DIR, f'periodic_model_{timesteps}')
            save_checkpoint(self.model, path, self.config)
            print(f'Checkpoint saved to {path}')
            self.next_checkpoint = next_multiple(timesteps, self.checkpoint_freq)

    def get_eval_env(self):
        # Built at the first evaluation, under its protection of the random streams
        if self.eval_env is None:
            config = self.config
            seed = config.run_id + EVAL_ENV_SEED_OFFSET
            env = config.get_venv(config.get_wrapper_class(), seed=seed, monitor_subdir='eval_monitor',
                                  record_video=False)
            # As the trainers do with the training env
            env = BaseAlgorithm._wrap_env(env, verbose=0, monitor_wrapper=False)
            if config.env_source == EnvSrc.MiniGrid:
                # The observations the agent is trained on, with noise from a generator of their own
                set_obs_options(env, config.can_see_walls, config.image_noise_scale,
                                image_rng=np.random.default_rng(seed=seed))
            self.eval_env = env
            self.left_running = np.zeros(env.num_envs, dtype=bool)
        return self.eval_env

    def env_actions(self, actions: np.ndarray) -> np.ndarray:
        # As `collect_rollouts`: SAC's continuous actions lie in [-1, 1]
        space = self.model.action_space
        if isinstance(space, gym.spaces.Box):
            if isinstance(self.model, SACRollout):
                actions = self.model.policy.unscale_action(actions)
            actions = np.clip(actions, space.low, space.high)
        return actions

    def play_episodes(self) -> tuple:
        """Returns and lengths of the episodes as Monitor reports them: the true ones under Atari's clipping and life loss."""
        model = self.model
        env = self.get_eval_env()
        n_envs = env.num_envs
        # Each env gets a fixed share (as SB3's `evaluate_policy`): the first episodes to end among parallel envs are
        # the short ones, whatever their return
        targets = np.array([(self.eval_episodes + i) // n_envs for i in range(n_envs)])
        counts = np.zeros(n_envs, dtype=int)
        returns, lengths = [], []
        ended = np.zeros(n_envs, dtype=bool)
        # Stochastic for discrete actions and the mean for continuous ones, as T1's evaluation (`act(sample=False)`)
        deterministic = isinstance(model.action_space, gym.spaces.Box)
        # SB3's `evaluate_policy` cannot be used: `PPOModel.predict` raises and SAC's restarts the memories at each step
        memories = th.zeros(n_envs, model.policy.gru_layers, model.policy.dim_policy_features, device=model.device)
        obs = env.reset()
        while (counts < targets).any():
            with th.no_grad():
                actions, _, _, memories = model.policy.forward(obs_as_tensor(obs, model.device), memories,
                                                               deterministic=deterministic)
            obs, _, dones, infos = env.step(self.env_actions(actions.cpu().numpy()))
            # A `done` can be a lost life, where Atari's game goes on without an `episode` entry; the memories are
            # cleared as in training
            memories[th.as_tensor(dones, dtype=th.bool, device=model.device)] = 0.0
            for i, info in enumerate(infos):
                ended[i] = 'episode' in info
                if ended[i] and self.left_running[i]:
                    self.left_running[i] = False  # It started in an earlier evaluation
                elif ended[i] and counts[i] < targets[i]:
                    returns.append(float(info['episode']['r']))
                    lengths.append(int(info['episode']['l']))
                    counts[i] += 1
        # In Atari the reset above only restarts a game that is over (EpisodicLifeEnv); elsewhere it starts a new episode
        if self.config.env_source == EnvSrc.Atari:
            self.left_running = ~ended
        return returns, lengths

    def evaluate(self) -> dict:
        model = self.model
        modes = [(module, module.training) for module in model.policy.modules()]
        model.policy.eval()
        try:
            with kept_rng_streams():
                # An action stream of its own: without it, the evaluation would draw the numbers of the next rollout
                th.manual_seed(self.config.run_id + EVAL_ENV_SEED_OFFSET + model.num_timesteps)
                returns, lengths = self.play_episodes()
        finally:
            for module, mode in modes:
                module.training = mode
        row = {
            'time/total_timesteps': model.num_timesteps,
            'eval/ep_rew_mean': np.mean(returns),
            'eval/ep_rew_std': np.std(returns),
            'eval/ep_len_mean': np.mean(lengths),
            'eval/episodes': len(returns),
        }
        # Always written: --eval_freq asks for this file, whatever --write_local_logs says of the others
        LocalLogger(self.config.log_dir).write(row, 'eval')
        if wandb.run is not None:
            wandb.log(row)
        print(f"--EVAL-- frames: {model.num_timesteps:8d}, return: {row['eval/ep_rew_mean']: .6f} "
              f"+- {row['eval/ep_rew_std']:.6f}, length: {row['eval/ep_len_mean']:.1f} ({len(returns)} episodes)")
        return row

    def close(self) -> None:
        if self.eval_env is not None:
            self.eval_env.close()
            self.eval_env = None
