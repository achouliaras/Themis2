import csv
import glob
import os
import random
import types

import gymnasium as gym
import numpy as np
import pytest
import torch as th
from click.testing import CliRunner
from minigrid.wrappers import ImgObsWrapper
from stable_baselines3.common.callbacks import CallbackList
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import DummyVecEnv
from torch import nn

from src.algo.algo_utils import get_replay_buffer_path
from src.algo.ppo_trainer import PPOTrainer
from src.algo.sac_trainer import SACTrainer
from src.utils.configs import TrainingConfig, WatchOnceWandbCallback
from src.utils.enum_types import EnvSrc, ModelType
from src.utils.loggers import LocalLogger
from src.utils import periodic
from src.utils.periodic import EVAL_ENV_SEED_OFFSET, PERIODIC_MODELS_DIR, PeriodicCallback, kept_rng_streams, \
    next_multiple
from tests.common import MINIGRID_ENV, make_minigrid_env
from tests.test_checkpoints import make_trainer

TRAINERS = {'ppo': PPOTrainer, 'sac': SACTrainer}
ROLLOUT = {'ppo': 32, 'sac': 2}  # Env steps between two `on_rollout_end` (2 envs): n_steps, SAC's train_freq


def make_config(log_dir, env_source=EnvSrc.MiniGrid, **kwargs):
    def get_venv(wrapper_class=None, seed=None, monitor_subdir=None, record_video=True):
        return make_vec_env(MINIGRID_ENV, wrapper_class=ImgObsWrapper, vec_env_cls=DummyVecEnv, n_envs=2, seed=seed,
                            monitor_dir=os.path.join(log_dir, monitor_subdir))
    return types.SimpleNamespace(run_id=0, log_dir=str(log_dir), env_source=env_source, can_see_walls=1,
                                 image_noise_scale=0.0, save_replay_buffer=1, get_venv=get_venv,
                                 get_wrapper_class=lambda: None, **kwargs)


def eval_rows(log_dir):
    with open(os.path.join(log_dir, 'eval.csv')) as file:
        return list(csv.DictReader(file))


def eval_steps(log_dir):
    return [int(row['time/total_timesteps']) for row in eval_rows(log_dir)]


def run(algo, callback=None, rollouts=4, seed=0, loop=False):
    """`rollouts` iterations of training, as one `learn` or as the synthetic teacher's loop. Returns the final state."""
    set_random_seed(seed)
    env = make_minigrid_env()
    try:
        model = make_trainer(algo, env, ModelType.NoModel)
        if loop:
            for i in range(rollouts):
                model.learn(total_timesteps=32, init=(i == 0), reset_num_timesteps=(i == 0), callback=callback)
        else:
            model.learn(total_timesteps=rollouts * 32, callback=callback)
        return model, {k: v.detach().cpu().clone() for k, v in model.policy.state_dict().items()}
    finally:
        env.close()


# ----------------------------------------------------------------------------------------------------
# Options
# ----------------------------------------------------------------------------------------------------

def test_train_options_are_off_by_default():
    from src.train import main
    defaults = {p.name: p.default for p in main.params}
    assert (defaults['eval_freq'], defaults['eval_episodes'], defaults['checkpoint_freq']) == (0, 10, 0)


@pytest.mark.parametrize("options", [dict(), dict(eval_freq=0, eval_episodes=10, checkpoint_freq=0)])
def test_get_callbacks_adds_nothing_when_off(options):
    # (no options at all: train_rm.py and generate_trajectories.py)
    config = TrainingConfig()
    config.group_name = None
    config.wandb_run = None
    for key, value in options.items():
        setattr(config, key, value)
    state = th.get_rng_state()
    assert config.get_callbacks().callbacks == []
    assert not hasattr(config, 'periodic_callback')
    assert th.equal(th.get_rng_state(), state)
    config.close()


@pytest.mark.parametrize("options", [dict(eval_freq=64), dict(checkpoint_freq=64)])
def test_get_callbacks_adds_one_callback_and_closes_it(options, monkeypatch):
    config = TrainingConfig()
    config.group_name = None
    config.wandb_run = None
    for key, value in options.items():
        setattr(config, key, value)
    callbacks = config.get_callbacks().callbacks
    assert callbacks == [config.periodic_callback] and isinstance(callbacks[0], PeriodicCallback)
    assert callbacks[0].eval_env is None  # Nothing is built, and no worker started, before the first evaluation
    closed = []
    config.periodic_callback.eval_env = types.SimpleNamespace(close=lambda: closed.append(1))
    config.close()
    assert closed == [1] and config.periodic_callback.eval_env is None


def test_eval_episodes_must_be_positive(tmp_path):
    with pytest.raises(ValueError, match="--eval_episodes"):
        PeriodicCallback(make_config(tmp_path), eval_freq=64, eval_episodes=0)


def test_next_multiple():
    assert [next_multiple(t, 100) for t in (0, 99, 100, 101)] == [100, 100, 200, 200]


def test_kept_rng_streams():
    state = random.getstate(), np.random.get_state()[1].copy(), th.get_rng_state()
    with kept_rng_streams():
        random.random(), np.random.rand(), th.rand(1), th.manual_seed(5)
    assert random.getstate() == state[0]
    assert np.array_equal(np.random.get_state()[1], state[1]) and th.equal(th.get_rng_state(), state[2])


# ----------------------------------------------------------------------------------------------------
# wandb's gradient logging
# ----------------------------------------------------------------------------------------------------

class StandInWandbConfig(dict):
    def setdefaults(self, values):
        for key, value in values.items():
            self.setdefault(key, value)


@pytest.fixture
def watched(monkeypatch):
    """wandb stood in for, as in a run with a group name: the policies that `wandb.watch` was called with."""
    import wandb
    policies = []
    monkeypatch.setattr(wandb, 'run', types.SimpleNamespace(_telemetry_callback=lambda telemetry: None))
    monkeypatch.setattr(wandb, 'config', StandInWandbConfig())
    monkeypatch.setattr(wandb, 'watch', lambda policy, **kwargs: policies.append(policy))
    return policies


def test_get_callbacks_logs_to_wandb_with_the_watch_once_callback(watched):
    config = TrainingConfig()
    config.group_name = 'group'
    config.wandb_run = None
    assert [type(callback) for callback in config.get_callbacks().callbacks] == [WatchOnceWandbCallback]
    config.close()


@pytest.mark.parametrize("algo", ["ppo", "sac"])
def test_the_teachers_loop_watches_the_policy_once(algo, watched):
    """Each `learn` call runs the callback's `_init_callback`: one `wandb.watch` per iteration added a set of
    gradient hooks each time (an Atari run's iterations went from 3 to 115 seconds, its wandb file to 93 GB)."""
    model, _ = run(algo, CallbackList([WatchOnceWandbCallback(gradient_save_freq=50)]), rollouts=4, loop=True)
    assert len(watched) == 1 and watched[0] is model.policy


def test_another_policy_is_watched_as_well(watched):
    callback = WatchOnceWandbCallback(gradient_save_freq=50)
    first, second = (types.SimpleNamespace(policy=nn.Linear(1, 1)) for _ in range(2))
    for model in (first, first, second, second):
        callback.init_callback(model)
    assert len(watched) == 2 and watched[0] is first.policy and watched[1] is second.policy


# ----------------------------------------------------------------------------------------------------
# Clock
# ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("algo", list(TRAINERS))
@pytest.mark.parametrize("loop", [False, True])
def test_evaluations_follow_the_step_count_over_learn_calls(tmp_path, algo, loop):
    callback = PeriodicCallback(make_config(tmp_path), eval_freq=48, eval_episodes=2)
    try:
        run(algo, CallbackList([callback]), rollouts=4, loop=loop)
        # The first rollout end at or past each multiple of 48
        multiples = sorted({next(t for t in range(ROLLOUT[algo], 129, ROLLOUT[algo]) if t >= m) for m in (48, 96)})
        assert eval_steps(tmp_path) == multiples
    finally:
        callback.close()


def test_a_resumed_run_counts_from_its_checkpoint(tmp_path):
    callback = PeriodicCallback(make_config(tmp_path), eval_freq=48, eval_episodes=2)
    env = make_minigrid_env()
    try:
        model = make_trainer('ppo', env, ModelType.NoModel)
        model.learn(total_timesteps=64, num_timesteps_completed=1000, callback=CallbackList([callback]))
        assert eval_steps(tmp_path) == [1032, 1064]  # Not one evaluation for each multiple since step 0
    finally:
        callback.close()
        env.close()


# ----------------------------------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("algo", list(TRAINERS))
def test_training_is_unchanged_by_evaluations_and_checkpoints(tmp_path, algo):
    _, plain = run(algo)
    callback = PeriodicCallback(make_config(tmp_path), eval_freq=48, eval_episodes=2, checkpoint_freq=64)
    try:
        model, periodic = run(algo, CallbackList([callback]))
        assert len(eval_rows(tmp_path)) == 2
    finally:
        callback.close()
    assert set(plain) == set(periodic)
    for key in plain:
        assert th.equal(plain[key], periodic[key]), key


@pytest.mark.parametrize("algo", list(TRAINERS))
def test_evaluation_writes_episodes_and_keeps_the_trainer_state(tmp_path, algo):
    config = make_config(tmp_path)
    callback = PeriodicCallback(config, eval_freq=1, eval_episodes=5)
    env = make_minigrid_env()
    try:
        model = make_trainer(algo, env, ModelType.NoModel)
        model.learn(total_timesteps=32)
        callback.init_callback(model)
        model.num_timesteps = 7
        # A mix of modes, to be given back as they were
        model.policy.train()
        model.policy.features_extractor.eval()
        modes = {name: module.training for name, module in model.policy.named_modules()}
        last_obs, last_mems, train_env = model._last_obs, model._last_policy_mems, model.env
        rng = th.get_rng_state()

        row = callback.evaluate()

        assert {name: module.training for name, module in model.policy.named_modules()} == modes
        assert th.equal(th.get_rng_state(), rng)
        assert model._last_obs is last_obs and model._last_policy_mems is last_mems
        assert model.env is train_env and callback.eval_env is not train_env
        assert row['eval/episodes'] == 5
        rows = eval_rows(tmp_path)
        assert len(rows) == 1 and float(rows[0]['eval/ep_rew_mean']) == pytest.approx(row['eval/ep_rew_mean'])
        assert set(rows[0]) == {'time/total_timesteps', 'eval/ep_rew_mean', 'eval/ep_rew_std', 'eval/ep_len_mean',
                                'eval/episodes'}
        assert rows[0]['time/total_timesteps'] == '7'
        monitors = glob.glob(os.path.join(str(tmp_path), 'eval_monitor', '*.monitor.csv'))
        assert len(monitors) == 2
        # Each env plays its share, so that the short episodes of one env do not fill the evaluation
        assert sum(len(open(path).readlines()) - 2 >= 2 for path in monitors) == 2
        # The env stays out of what is pickled with the model
        model.save(str(tmp_path / 'model'))
        assert callback.eval_env is not None and not hasattr(model, 'eval_env')
    finally:
        callback.close()
        env.close()


@pytest.mark.parametrize("active", [False, True])
def test_evaluation_logs_to_wandb_only_in_an_active_run(tmp_path, monkeypatch, active):
    logged = []
    monkeypatch.setattr(periodic, 'wandb', types.SimpleNamespace(run=object() if active else None, log=logged.append))
    callback = PeriodicCallback(make_config(tmp_path), eval_freq=1, eval_episodes=1)
    env = make_minigrid_env()
    try:
        callback.init_callback(make_trainer('ppo', env, ModelType.NoModel))
        row = callback.evaluate()
        assert logged == ([row] if active else [])
    finally:
        callback.close()
        env.close()


def test_evaluation_env_has_its_own_seed(tmp_path):
    seeds = []
    config = make_config(tmp_path)
    get_venv = config.get_venv
    config.get_venv = lambda *args, **kwargs: seeds.append(kwargs) or get_venv(*args, **kwargs)
    callback = PeriodicCallback(config, eval_freq=1, eval_episodes=1)
    env = make_minigrid_env()
    try:
        callback.init_callback(make_trainer('ppo', env, ModelType.NoModel))
        callback.evaluate()
        callback.evaluate()
        assert seeds == [dict(seed=EVAL_ENV_SEED_OFFSET, monitor_subdir='eval_monitor', record_video=False)]
    finally:
        callback.close()
        env.close()


class CountingPolicy(nn.Module):
    """Actions 0; its memory counts the steps since it was last cleared."""
    gru_layers, dim_policy_features = 1, 1

    def __init__(self):
        super().__init__()
        self.seen = []

    def forward(self, obs, mem, deterministic=False):
        self.seen.append(mem.clone())
        n_envs = obs.shape[0]
        return th.zeros(n_envs, dtype=th.int64), th.zeros(n_envs), th.zeros(n_envs), mem + 1


class CountedGame(gym.Env):
    observation_space = gym.spaces.Box(0, 1, (1,), dtype=np.float32)
    action_space = gym.spaces.Discrete(2)

    def __init__(self, length):
        self.length, self.t, self.games = length, 0, 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return np.zeros(1, dtype=np.float32), {}

    def step(self, action):
        self.t += 1
        over = self.t == self.length
        self.games += over
        return np.zeros(1, dtype=np.float32), 1.0, over, False, {}


class LifeLoss(gym.Wrapper):
    """As Atari's EpisodicLifeEnv, over Monitor: a life lasts 2 steps, and a reset only restarts a game that is over."""

    def __init__(self, env):
        super().__init__(env)
        self.steps, self.game_over = 0, True

    def reset(self, **kwargs):
        if self.game_over:
            self.steps, self.game_over = 0, False
            return self.env.reset(**kwargs)
        return np.zeros(1, dtype=np.float32), {}

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.steps += 1
        self.game_over = terminated
        return obs, reward * 0.5, terminated or self.steps % 2 == 0, truncated, info


def life_loss_callback(tmp_path, lengths, eval_episodes):
    games = [CountedGame(length) for length in lengths]
    env = DummyVecEnv([lambda game=game: LifeLoss(Monitor(game)) for game in games])
    config = make_config(tmp_path, env_source=EnvSrc.Atari)
    config.get_venv = lambda *args, **kwargs: env
    callback = PeriodicCallback(config, eval_freq=1, eval_episodes=eval_episodes)
    policy = CountingPolicy()
    callback.init_callback(types.SimpleNamespace(policy=policy, device=th.device('cpu'), num_timesteps=0,
                                                 action_space=games[0].action_space))
    return callback, games, policy


def test_evaluation_keeps_the_memories_and_clears_them_at_each_done(tmp_path):
    callback, _, policy = life_loss_callback(tmp_path, [4], 1)
    callback.play_episodes()
    # Cleared at the lost lives too, as in training
    assert [mem.item() for mem in policy.seen] == [0, 1, 0, 1]


def test_evaluation_reports_monitors_true_episodes(tmp_path):
    callback, _, _ = life_loss_callback(tmp_path, [6], 2)
    returns, lengths = callback.play_episodes()
    # Whole games, through the lost lives, with the unclipped reward
    assert returns == [6.0, 6.0] and lengths == [6, 6]


def test_evaluation_drops_a_game_left_running_by_the_previous_one(tmp_path):
    callback, games, _ = life_loss_callback(tmp_path, [4, 6], 2)
    assert callback.play_episodes() == ([4.0, 6.0], [4, 6])
    assert games[0].games == 1 and games[0].t == 2  # The first game of the next evaluation has started here
    # That game goes on through the reset: the policy of the previous evaluation played half of it
    assert callback.play_episodes() == ([4.0, 6.0], [4, 6])
    assert games[0].games == 3


def test_sac_continuous_actions_are_those_of_the_env(tmp_path, pendulum_env):
    from tests.test_sac import make_trainer as make_sac
    callback = PeriodicCallback(make_config(tmp_path, env_source=EnvSrc.ClassicControl))
    callback.init_callback(make_sac(pendulum_env, EnvSrc.ClassicControl))
    # Pendulum's torque is in [-2, 2], SAC's actions in [-1, 1]
    assert np.array_equal(callback.env_actions(np.array([[1.0], [-0.5]], dtype=np.float32)), [[2.0], [-1.0]])


# ----------------------------------------------------------------------------------------------------
# Checkpoints
# ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("algo", list(TRAINERS))
def test_checkpoints_load_and_stay_out_of_the_resume_searches(tmp_path, algo):
    callback = PeriodicCallback(make_config(tmp_path), checkpoint_freq=64)
    run(algo, CallbackList([callback]), rollouts=3)
    names = sorted(os.listdir(tmp_path / PERIODIC_MODELS_DIR))
    assert names == ['periodic_model_64.zip']
    assert not glob.glob(os.path.join(str(tmp_path), 'pretrain_model_*'))
    assert not glob.glob(os.path.join(str(tmp_path), 'train_models', 'train_model_*'))
    assert not os.path.exists(tmp_path / 'eval.csv') and not os.path.exists(tmp_path / 'eval_monitor')
    env = make_minigrid_env()
    try:
        loaded = TRAINERS[algo].load(str(tmp_path / PERIODIC_MODELS_DIR / names[0]), env=env)
        assert loaded.num_timesteps == 64
    finally:
        env.close()


@pytest.mark.parametrize("save_replay_buffer", [0, 1])
def test_checkpoints_respect_save_replay_buffer(tmp_path, save_replay_buffer):
    config = make_config(tmp_path)
    config.save_replay_buffer = save_replay_buffer
    run('sac', CallbackList([PeriodicCallback(config, checkpoint_freq=64)]), rollouts=2)
    path = get_replay_buffer_path(config, str(tmp_path / PERIODIC_MODELS_DIR / 'periodic_model_64'))
    assert os.path.exists(path) == bool(save_replay_buffer)
    assert os.path.exists(tmp_path / PERIODIC_MODELS_DIR / 'periodic_model_64.zip')


# ----------------------------------------------------------------------------------------------------
# Log file
# ----------------------------------------------------------------------------------------------------

def write_eval_rows(path, steps):
    logger = LocalLogger(str(path))
    for step in steps:
        logger.write({'time/total_timesteps': step, 'eval/ep_rew_mean': 0.5}, 'eval')
    return logger


def test_eval_csv_follows_a_resume(tmp_path):
    # A run resumed from a checkpoint replays the steps after it, as the logs of the training
    logger = write_eval_rows(tmp_path, [100, 200, 300])
    logger.truncate(target_value=250)
    assert eval_steps(tmp_path) == [100, 200]


def test_eval_csv_is_flushed_with_the_logs_of_a_restarted_run(tmp_path):
    write_eval_rows(tmp_path, [100]).flush_all()
    assert not os.path.exists(tmp_path / 'eval.csv')
