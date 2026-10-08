"""Tests of the algorithm-agnostic pipeline: `algo_utils` and the human preference data loading."""
import inspect
import os
import types

import click
import numpy as np
import pandas as pd
import pytest
import torch as th
from click.testing import CliRunner
from stable_baselines3.common.vec_env import VecTransposeImage
from torch import nn

from src.algo import algo_utils
from src.algo.common_models.cnns import BatchNormCnnFeaturesExtractor
from src.algo.ppo_model import PPOModel
from src.algo.ppo_trainer import PPOTrainer
from src.algo.reward_models.mlp_ensemble import MLPEnsemble
from src.algo.reward_models.rm_trainer import RewardModelTrainer
from src.algo.sac_model import SACModel
from src.algo.sac_trainer import SACTrainer
from src.utils.configs import TrainingConfig
from src.utils.enum_types import ModelType
from tests.common import FEATURES_DIM, make_policy_kwargs, make_minigrid_env

PPO_OPTIONS = dict(n_epochs=4, model_n_epochs=4, gae_lambda=0.95, pg_coef=1.0, vf_coef=0.5, ent_coef=0.01,
                   clip_range=0.2, clip_range_vf=-1, adv_norm=2, adv_eps=1e-5, adv_momentum=0.9)
SAC_OPTIONS = dict(buffer_size=100_000, learning_starts=1_000, train_freq=1, gradient_steps=1, tau=0.005,
                   target_update_interval=1, sac_ent_coef='auto', target_entropy_scale=0.3, backup_entropy=True,
                   sac_max_grad_norm=-1.0, save_replay_buffer=1)


# ----------------------------------------------------------------------------------------------------
# Command line options
# ----------------------------------------------------------------------------------------------------

def test_option_decorators_defaults():
    received = {}

    @click.command()
    @algo_utils.ppo_options
    @algo_utils.sac_options
    def command(**kwargs):
        received.update(kwargs)

    result = CliRunner().invoke(command, [])
    assert result.exit_code == 0, result.output
    assert received == {**PPO_OPTIONS, **SAC_OPTIONS}

    result = CliRunner().invoke(command, ['--n_epochs=8', '--sac_ent_coef=0.1', '--backup_entropy=False'])
    assert result.exit_code == 0, result.output
    assert received['n_epochs'] == 8 and received['sac_ent_coef'] == '0.1' and received['backup_entropy'] is False


@pytest.mark.parametrize("script", ["train", "train_rm", "generate_trajectories"])
def test_scripts_expose_algo_options(script):
    module = __import__(f"src.{script}", fromlist=["main"])
    params = {p.name for p in module.main.params}
    assert {'algo', 'gamma', 'max_grad_norm'} | set(PPO_OPTIONS) | set(SAC_OPTIONS) <= params


def test_video_pipeline_exposes_algo():
    from src import video_pipeline
    assert 'algo' in {p.name for p in video_pipeline.main.params}


# ----------------------------------------------------------------------------------------------------
# Policy and trainer arguments
# ----------------------------------------------------------------------------------------------------

def make_config(**overrides):
    """A config with the attributes set by `train.py`."""
    config = types.SimpleNamespace(
        algo='ppo', run_id=3, num_processes=2, learning_rate=1e-3, model_learning_rate=2e-3, max_grad_norm=0.5,
        model_features_dim=FEATURES_DIM, latents_dim=32, model_latents_dim=32, policy_mlp_norm='BatchNorm',
        model_mlp_norm='BatchNorm', model_cnn_norm='BatchNorm', model_mlp_layers=1, use_status_predictor=0,
        gru_layers=1, policy_mlp_layers=1, policy_gru_norm='NoNorm', use_model_rnn=1, model_gru_norm='NoNorm',
        total_steps=1000, n_steps=16, int_rew_source=ModelType.NoModel, icm_forward_loss_coef=0.2, ngu_knn_k=10,
        ngu_dst_momentum=0.9, ngu_use_rnd=1, rnd_err_norm=1, rnd_err_momentum=-1, rnd_use_policy_emb=1,
        dsc_obs_queue_len=100, log_dsc_verbose=0, aegis_nov_exp_mem_capacity=100, aegis_knn_k=5,
        aegis_dst_momentum=0.997, can_see_walls=1, image_noise_scale=0.0, gamma=0.99, batch_size=16,
        ext_rew_coef=1.0, ext_rew_pretrain_coef=0.0, int_rew_coef=1e-2, int_rew_norm=1, int_rew_momentum=0.9,
        int_rew_eps=1e-5, int_rew_clip=-1, env_source=None, env_render=0, fixed_seed=-1, use_wandb=False,
        local_logger=None, enable_plotting=0, plot_interval=10, plot_colormap='Blues', log_explored_states=0,
        rm_rew_coef=0.01, rm_rew_norm=1, rm_rew_momentum=0.9, merge_rm_true_rew=False, int_rew_decay=False,
        **PPO_OPTIONS, **SAC_OPTIONS,
    )
    config.clip_range_vf = None  # As set by `config.init_values()`
    for key, value in overrides.items():
        setattr(config, key, value)
    return config


def get_policy_kwargs(config):
    return algo_utils.get_policy_kwargs(
        config, nn.ReLU, th.optim.Adam, dict(eps=1e-5),
        BatchNormCnnFeaturesExtractor, dict(features_dim=FEATURES_DIM, activation_fn=nn.ReLU, model_type=0),
        BatchNormCnnFeaturesExtractor, dict(features_dim=FEATURES_DIM, activation_fn=nn.ReLU, model_type=0),
    )


@pytest.mark.parametrize("policy_class", [PPOModel, SACModel])
def test_policy_kwargs_are_accepted_by_both_policies(policy_class):
    policy_kwargs = get_policy_kwargs(make_config())
    assert set(policy_kwargs) <= set(inspect.signature(policy_class.__init__).parameters)


@pytest.mark.parametrize("algo, trainer_class", [("ppo", PPOTrainer), ("sac", SACTrainer)])
def test_trainer_kwargs_build_trainers(minigrid_env, algo, trainer_class):
    config = make_config(algo=algo)
    trainer_kwargs = algo_utils.get_trainer_kwargs(config, get_policy_kwargs(config), minigrid_env)
    policy_class, expected_trainer_class = algo_utils.get_algo_classes(algo)
    assert trainer_kwargs['policy'] is policy_class and expected_trainer_class is trainer_class
    assert set(trainer_kwargs) <= set(inspect.signature(trainer_class.__init__).parameters)
    model = trainer_class(**trainer_kwargs)
    assert isinstance(model.policy, policy_class) and model.run_id == 3 and model.rm_rew_coef == 0.01
    if algo == 'sac':
        assert model.buffer_size == 100_000 and model.max_grad_norm is None and model.ent_coef == 'auto'
    else:
        assert model.n_epochs == 4 and model.max_grad_norm == 0.5


def test_trainer_kwargs_options():
    config = make_config(algo='sac', sac_ent_coef='0.2', sac_max_grad_norm=10.0)
    del config.rm_rew_norm, config.merge_rm_true_rew
    trainer_kwargs = algo_utils.get_trainer_kwargs(config, {}, None, buffer_size=1)
    assert trainer_kwargs['ent_coef'] == 0.2 and trainer_kwargs['max_grad_norm'] == 10.0
    assert trainer_kwargs['buffer_size'] == 1
    # Reward settings are only passed when defined, so that trainer defaults / saved values apply
    assert 'rm_rew_norm' not in trainer_kwargs and 'merge_rm_true_rew' not in trainer_kwargs
    assert trainer_kwargs['rm_rew_coef'] == 0.01


def test_algo_option():
    received = {}

    @click.command()
    @algo_utils.algo_option
    def command(algo):
        received['algo'] = algo

    assert CliRunner().invoke(command, []).exit_code == 0 and received['algo'] == 'ppo'
    assert CliRunner().invoke(command, ['--algo=SAC']).exit_code == 0 and received['algo'] == 'sac'
    assert CliRunner().invoke(command, ['--algo=dqn']).exit_code != 0


def test_get_trainer_class():
    assert algo_utils.get_trainer_class(PPOModel) is PPOTrainer
    assert algo_utils.get_trainer_class(SACModel) is SACTrainer
    with pytest.raises(ValueError):
        algo_utils.get_trainer_class(MLPEnsemble)


def test_unknown_algo():
    with pytest.raises(ValueError):
        algo_utils.get_algo_classes('dqn')
    with pytest.raises(ValueError):
        algo_utils.get_trainer_kwargs(make_config(algo='dqn'), {}, None)


# ----------------------------------------------------------------------------------------------------
# Log directories
# ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("algo", ["ppo", "sac"])
def test_log_dir_layout(tmp_path, algo):
    config = TrainingConfig()
    for key, value in dict(algo=algo, log_dir=str(tmp_path), env_source='minigrid', group_name=None, run_id=2,
                           int_rew_source='AEGIS', write_local_logs=1).items():
        setattr(config, key, value)
    config.init_env_name('DoorKey-8x8', None)
    config.init_logger()
    assert config.log_dir == os.path.join(str(tmp_path), 'MiniGrid-DoorKey-8x8-v0', algo.upper(), 'AEGIS', 'test', '2')
    assert os.path.isdir(config.log_dir) and config.local_logger.path == config.log_dir
    assert config.env_name == 'MiniGrid-DoorKey-8x8-v0'


def test_log_dir_defaults_to_ppo(tmp_path):
    config = TrainingConfig()
    for key, value in dict(log_dir=str(tmp_path), env_source='minigrid', group_name='grp', run_id=0,
                           int_rew_source='RND', write_local_logs=0).items():
        setattr(config, key, value)
    config.init_env_name('DoorKey-8x8', None)
    os.environ['WANDB_MODE'] = 'disabled'
    config.init_logger()
    assert config.log_dir == os.path.join(str(tmp_path), 'MiniGrid-DoorKey-8x8-v0', 'PPO', 'RND', 'grp', '0')


# ----------------------------------------------------------------------------------------------------
# Human preference data
# ----------------------------------------------------------------------------------------------------

@pytest.fixture
def reward_trainer():
    # Image observations are transposed to channel-first, as done by the RL trainers
    env = VecTransposeImage(make_minigrid_env(n_envs=1))
    rl_policy = PPOModel(env.observation_space, env.action_space, lambda _: 3e-4, **make_policy_kwargs(n_envs=1))
    rm_policy_kwargs = dict(
        optimizer_kwargs=dict(eps=1e-5),
        model_cnn_features_extractor_class=BatchNormCnnFeaturesExtractor,
        model_cnn_features_extractor_kwargs=dict(features_dim=FEATURES_DIM, activation_fn=nn.ReLU, model_type=0),
        model_features_dim=FEATURES_DIM, model_latents_dim=32, use_model_rnn=1, ensemble_size=2,
    )
    trainer = RewardModelTrainer(policy=MLPEnsemble, env=env, rl_policy=rl_policy, preference_buffer_capacity=20,
                                 policy_kwargs=rm_policy_kwargs, _init_setup_model=False)
    rl_policy.to(trainer.device)  # As the policy of a trained RL agent
    # Same setup as in `learn_from_human`
    trainer.n_envs = 1
    trainer.synthetic_teacher = False
    trainer._setup_model()
    yield trainer
    env.close()


def write_trajectories(data_dir, names_and_lengths):
    """Writes trajectories in the format of `generate_trajectories.py`."""
    traj_dir = data_dir / "traj_data"
    traj_dir.mkdir(parents=True, exist_ok=True)
    for name, length in names_and_lengths:
        episode_starts = np.zeros(length, dtype=bool)
        episode_starts[0] = True
        dones = np.zeros(length, dtype=bool)
        dones[-1] = True
        np.savez_compressed(
            traj_dir / f"{name}.npz",
            last_obs=np.zeros((length, 3, 7, 7), dtype=np.uint8),
            next_obs=np.zeros((length, 3, 7, 7), dtype=np.uint8),
            last_policy_mems=np.zeros((length, 1, FEATURES_DIM), dtype=np.float32),
            actions=np.zeros(length, dtype=np.int64),
            rewards=np.zeros(length, dtype=np.float32),
            episode_starts=episode_starts,
            dones=dones,
        )


def write_labels(pref_dir, rows):
    (pref_dir / "labels").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=['filename', 'label', 'iteration', 'round']).to_csv(
        pref_dir / "labels" / "preferences_raw.csv", index=False)


def load_pairs(trainer, data_dir, pref_dir):
    train_data, val_data, episode_num, pair_num = trainer.load_preference_data(str(data_dir), str(pref_dir))
    indices = np.concatenate([train_data['pair_indices'], val_data['pair_indices']])
    labels = np.concatenate([train_data['pair_labels'], val_data['pair_labels']])
    return {tuple(pair): label for pair, label in zip(indices.tolist(), labels.tolist())}, episode_num, pair_num


def episode_lengths(trainer):
    return [int(end - start) for start, end in trainer.preference_buffer.episode_index]


def test_load_preference_data_new_naming(reward_trainer, tmp_path):
    # Distinct lengths identify each trajectory in the preference buffer
    trajectories = [("traj00_00_00", 3), ("traj00_00_01", 4), ("traj00_01_00", 5), ("traj00_01_01", 6)]
    write_trajectories(tmp_path, trajectories + [("traj01_00_00", 7)])  # Trajectories of every run are loaded
    write_labels(tmp_path, [
        ("traj00_00_00__traj00_01_01.mp4", "Right", 0, 0),
        ("traj00_00_01__traj00_01_00.mp4", "Left", 0, 0),
        ("traj00_01_00__traj00_00_00.mp4", "Equal", 0, 0),
        ("traj00_00_01__traj00_00_00.mp4", "Skip", 0, 0),
        ("traj01_00_00__traj00_00_01.mp4", "Left", 0, 0),
    ])
    pairs, episode_num, pair_num = load_pairs(reward_trainer, tmp_path, tmp_path)
    assert episode_num == 5 and pair_num == 5
    assert episode_lengths(reward_trainer) == [3, 4, 5, 6, 7]
    assert pairs == {(0, 3): 1.0, (1, 2): 0.0, (2, 0): 0.5, (1, 0): -1.0, (4, 1): 0.0}


def test_load_preference_data_old_naming(reward_trainer, tmp_path):
    write_trajectories(tmp_path, [("traj00000", 3), ("traj00001", 4), ("traj00002", 5)])
    write_labels(tmp_path, [("traj00000_traj00002.mp4", "Left", 0, 0), ("traj00002_traj00001.mp4", "Right", 0, 0)])
    pairs, episode_num, _ = load_pairs(reward_trainer, tmp_path, tmp_path)
    assert episode_num == 3 and episode_lengths(reward_trainer) == [3, 4, 5]
    assert pairs == {(0, 2): 0.0, (2, 1): 1.0}


def test_load_preference_data_skips_unknown_trajectories(reward_trainer, tmp_path, capsys):
    write_trajectories(tmp_path, [("traj00_00_00", 3), ("traj00_00_01", 4)])
    write_labels(tmp_path, [("traj00_00_00__traj00_00_01.mp4", "Left", 0, 0),
                            ("traj00_00_00__traj00_05_00.mp4", "Right", 0, 0)])
    pairs, _, pair_num = load_pairs(reward_trainer, tmp_path, tmp_path)
    assert pairs == {(0, 1): 0.0} and pair_num == 1
    assert "skipping 1 labelled pairs" in capsys.readouterr().out


def test_load_preference_data_errors(reward_trainer, tmp_path):
    write_trajectories(tmp_path, [("traj00_00_00", 3), ("traj00_00_01", 4)])
    write_labels(tmp_path, [("traj00_07_00__traj00_08_00.mp4", "Left", 0, 0)])
    with pytest.raises(ValueError, match="None of the labelled pairs"):
        reward_trainer.load_preference_data(str(tmp_path), str(tmp_path))

    with pytest.raises(FileNotFoundError):
        reward_trainer.load_preference_data(str(tmp_path / "missing"), str(tmp_path))


def test_load_preference_data_requires_complete_episodes(reward_trainer, tmp_path):
    # A single-step trajectory is not separated into an episode by the preference buffer
    write_trajectories(tmp_path, [("traj00_00_00", 3), ("traj00_00_01", 1)])
    write_labels(tmp_path, [("traj00_00_00__traj00_00_01.mp4", "Left", 0, 0)])
    with pytest.raises(ValueError, match="one episode per trajectory file"):
        reward_trainer.load_preference_data(str(tmp_path), str(tmp_path))


# ----------------------------------------------------------------------------------------------------
# Reward model trainer
# ----------------------------------------------------------------------------------------------------

def test_synthetic_reward_learning_logs_rl_timesteps(reward_trainer, monkeypatch):
    received = {}

    def train(timestep_log):
        received['timestep_log'] = timestep_log
        return 1, 0.0
    monkeypatch.setattr(reward_trainer, "train", train)
    reward_trainer.n_envs = 1
    reward_trainer.synthetic_teacher = True
    reward_trainer._setup_model()
    reward_trainer.add_rl_policy_models(rl_policy=reward_trainer.rl_policy)  # As in `train.py`
    reward_trainer.learn_from_synthetic(episode_num=8, pair_num=16, timestep_log=12345)
    assert received['timestep_log'] == 12345


def test_reward_model_save_excludes_buffers(reward_trainer, tmp_path):
    import zipfile, json
    reward_trainer.val_buffer = reward_trainer.preference_buffer
    reward_trainer.save(str(tmp_path / "reward_model"))
    with zipfile.ZipFile(tmp_path / "reward_model.zip") as archive:
        saved_attributes = json.loads(archive.read("data"))
    assert "preference_buffer" not in saved_attributes and "val_buffer" not in saved_attributes
    assert "rl_policy" not in saved_attributes
    assert (tmp_path / "reward_model.zip").stat().st_size < 5e6
    assert "reward_epochs" in saved_attributes

    # The RL policy must be provided when loading
    with pytest.raises(ValueError, match="rl_policy"):
        RewardModelTrainer.load(str(tmp_path / "reward_model"), env=reward_trainer.env)

    # The reward model parameters are restored
    loaded = RewardModelTrainer.load(str(tmp_path / "reward_model"), env=reward_trainer.env,
                                     rl_policy=reward_trainer.rl_policy)
    for (name, p1), (_, p2) in zip(reward_trainer.policy.state_dict().items(), loaded.policy.state_dict().items()):
        th.testing.assert_close(p1.cpu(), p2.cpu(), msg=name)
