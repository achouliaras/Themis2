"""Tests of the algorithm-agnostic pipeline: `algo_utils` and the human preference data loading."""
import glob
import inspect
import os
import pathlib
import types

import click
import numpy as np
import pandas as pd
import pytest
import torch as th
import yaml
from click.testing import CliRunner
from stable_baselines3.common.vec_env import VecTransposeImage
from torch import nn

from src.algo import algo_utils
from src.algo.buffers.preference_buffer import PreferenceBuffer, preference_buffer_bytes, recorded_next_valid, \
    rl_next_inputs
from src.algo.common_models.cnns import BatchNormCnnFeaturesExtractor
from src.algo.ppo_model import PPOModel
from src.algo.ppo_trainer import PPOTrainer
from src.algo.reward_models.mlp_ensemble import MLPEnsemble
from src.algo.reward_models.rm_trainer import RewardModelTrainer
from src.algo.sac_model import SACModel
from src.algo.sac_trainer import SACTrainer, SAC_TRAINER_DEFAULTS
from src.utils.configs import TrainingConfig
from src.utils.enum_types import ModelType
from src.utils.loggers import LocalLogger
from src.utils.run_config import write_run_config, yaml_safe
from tests.common import FEATURES_DIM, make_policy_kwargs, make_minigrid_env

PPO_OPTIONS = dict(n_epochs=4, model_n_epochs=4, gae_lambda=0.95, pg_coef=1.0, vf_coef=0.5, ent_coef=0.01,
                   clip_range=0.2, clip_range_vf=-1, adv_norm=2, adv_eps=1e-5, adv_momentum=0.9, kl_coef=0.0,
                   kl_schedule='exponential', kl_target=0.0, kl_horizon=10000, kl_anneal_steps=0, kl_final_ratio=0.01,
                   rm_critic_calibration=0, rm_disturbance='none', rm_disturbance_start=0.7, rm_disturbance_end=0.8,
                   rm_disturbance_size=1.0, rm_spin_cap=8, rm_ball_grace=0, policy_init='default')
SAC_OPTIONS = dict(buffer_size=100_000, learning_starts=1_000, train_freq=1, gradient_steps=1, tau=0.005,
                   target_update_interval=1, sac_ent_coef='auto', target_entropy_scale=0.3, backup_entropy=True,
                   sac_max_grad_norm=-1.0, sac_actor_lr=-1.0, sac_critic_lr=-1.0, sac_alpha_lr=-1.0,
                   actor_update_frequency=1, save_replay_buffer=1)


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


@pytest.mark.parametrize("script", ["train", "train_rm"])
def test_scripts_expose_reward_model_options(script):
    # Off by default: the reward models of earlier runs keep loading (SB3 compares the stored policy kwargs)
    module = __import__(f"src.{script}", fromlist=["main"])
    defaults = {p.name: p.default for p in module.main.params}
    assert defaults['rm_own_memories'] == 0 and defaults['rm_transition'] == 0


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


def test_trainer_kwargs_pass_the_sac_learning_rates():
    config = make_config(algo='sac', sac_actor_lr=1e-4, sac_critic_lr=2e-4, sac_alpha_lr=5e-4, actor_update_frequency=2)
    trainer_kwargs = algo_utils.get_trainer_kwargs(config, {}, None)
    assert (trainer_kwargs['sac_actor_lr'], trainer_kwargs['sac_critic_lr'], trainer_kwargs['sac_alpha_lr']) == (1e-4, 2e-4, 5e-4)
    assert trainer_kwargs['actor_update_frequency'] == 2
    # Scripts without the SAC options, and PPO
    for name in ('sac_actor_lr', 'sac_critic_lr', 'sac_alpha_lr', 'actor_update_frequency'):
        delattr(config, name)
    assert not SAC_TRAINER_DEFAULTS.keys() & algo_utils.get_trainer_kwargs(config, {}, None).keys()
    assert not SAC_TRAINER_DEFAULTS.keys() & algo_utils.get_trainer_kwargs(make_config(algo='ppo'), {}, None).keys()
    # At their defaults they stay out as well, so that trainer_kwargs.pkl is as it was (`SACTrainer` has the same ones)
    config = make_config(algo='sac', **SAC_TRAINER_DEFAULTS)
    assert not SAC_TRAINER_DEFAULTS.keys() & algo_utils.get_trainer_kwargs(config, {}, None).keys()
    assert inspect.signature(SACTrainer).parameters['sac_actor_lr'].default == SAC_TRAINER_DEFAULTS['sac_actor_lr']
    assert inspect.signature(SACTrainer).parameters['actor_update_frequency'].default == 1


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
# Run configuration files
# ----------------------------------------------------------------------------------------------------

def test_yaml_safe_values():
    class Local:
        def __str__(self):
            return 'local object'

    converted = yaml_safe(dict(
        plain=[1, 2.5, 'text', True, None], enum=ModelType.AEGIS, path=pathlib.Path('/a/b'), function=os.path.join,
        cls=nn.ReLU, np_cls=np.ndarray, np_float=np.float64(0.5), np_int=np.int64(3), array=np.arange(3), tensor=th.tensor([1, 2]),
        nested=dict(key=(ModelType.RND, {1: pathlib.Path('c')})), set={3, 1}, device=th.device('cpu'), other=Local(),
    ))
    assert yaml.safe_load(yaml.safe_dump(converted)) == converted
    assert converted['plain'] == [1, 2.5, 'text', True, None]
    assert converted['enum'] == 'AEGIS' and converted['path'] == '/a/b'
    assert converted['function'].endswith('.join') and converted['cls'] == 'torch.nn.modules.activation.ReLU'
    assert converted['np_cls'] == 'numpy.ndarray'
    assert converted['np_float'] == 0.5 and type(converted['np_float']) is float
    assert converted['np_int'] == 3 and converted['array'] == [0, 1, 2] and converted['tensor'] == [1, 2]
    assert converted['nested'] == dict(key=['RND', {'1': 'c'}]) and converted['set'] == [1, 3]
    assert converted['device'] == 'cpu' and converted['other'] == 'local object'


def test_write_run_config(tmp_path):
    config = types.SimpleNamespace(log_dir=str(tmp_path), curr_iter=2)
    options = dict(run_id=3, int_rew_source=ModelType.AEGIS, algo_options=dict(kl_coef=0.1, kl_schedule='none'))
    path = write_run_config(config, options, 'train')
    assert path == str(tmp_path / 'run_config_train_iter2.yaml') and 'algo_options' in options
    with open(path) as file:
        text = file.read()
    # Readable, in the order of the options, without the nesting of the script's arguments
    assert text == "run_id: 3\nint_rew_source: AEGIS\nkl_coef: 0.1\nkl_schedule: none\n"
    assert yaml.safe_load(text)['kl_coef'] == 0.1


@pytest.mark.parametrize("script, entry", [("train", "train"), ("train_rm", "train"),
                                           ("generate_trajectories", "generate_trajectories")])
def test_scripts_write_their_options(tmp_path, monkeypatch, script, entry):
    module = __import__(f"src.{script}", fromlist=["main"])
    seen = []
    monkeypatch.setattr(module, entry, lambda config: seen.append(config.log_dir))
    for curr_iter in (0, 1):
        # (Later iterations keep the earlier clips: `check_traj_overwrite`)
        keep_clips = ['--traj_overwrite=False'] if script == 'generate_trajectories' and curr_iter > 0 else []
        result = CliRunner().invoke(module.main, [f'--log_dir={tmp_path}', '--run_id=3', '--algo=sac', '--kl_coef=0.25',
                                                  '--sac_actor_lr=0.001', f'--curr_iter={curr_iter}', *keep_clips])
        assert result.exit_code == 0, result.output
    log_dir = seen[0]
    assert len(seen) == 2 and seen[1] == log_dir
    # One file per script and iteration, written in the run's log dir before it starts
    names = sorted(f for f in os.listdir(log_dir) if f.endswith('.yaml'))
    assert names == [f'run_config_{script}_iter0.yaml', f'run_config_{script}_iter1.yaml']
    with open(os.path.join(log_dir, names[1])) as file:
        options = yaml.safe_load(file)
    # Every option of the script, also the ones of `ppo_options` and `sac_options`, as given
    assert set(options) == {p.name for p in module.main.params}
    assert options['run_id'] == 3 and options['kl_coef'] == 0.25 and options['sac_actor_lr'] == 0.001
    assert options['curr_iter'] == 1 and options['log_dir'] == str(tmp_path)
    # The file stays out of the checkpoint searches of the scripts
    assert not glob.glob(os.path.join(log_dir, 'pretrain_model_*'))
    assert not glob.glob(os.path.join(log_dir, 'train_model_*'))


def test_write_run_config_keeps_the_iterations_without_a_number_apart(tmp_path):
    # Pretraining runs have --curr_iter=-1, and the human teacher's loop starts at 0 in the same log dir
    config = types.SimpleNamespace(log_dir=str(tmp_path), curr_iter=-1)
    pretraining = write_run_config(config, dict(curr_iter=-1), 'train')
    config.curr_iter = 0
    assert write_run_config(config, dict(curr_iter=0), 'train') != pretraining
    assert os.path.basename(pretraining) == 'run_config_train_iter-1.yaml' and os.path.exists(pretraining)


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

def make_reward_trainer(int_rew_source=ModelType.NoModel, rm_init_from_rl='none', own_memories=False, transition=False,
                        **trainer_kwargs):
    # Image observations are transposed to channel-first, as done by the RL trainers
    env = VecTransposeImage(make_minigrid_env(n_envs=1))
    rl_policy = PPOModel(env.observation_space, env.action_space, lambda _: 3e-4,
                         **make_policy_kwargs(int_rew_source, n_envs=1))
    rm_policy_kwargs = dict(
        optimizer_kwargs=dict(eps=1e-5),
        model_cnn_features_extractor_class=BatchNormCnnFeaturesExtractor,
        model_cnn_features_extractor_kwargs=dict(features_dim=FEATURES_DIM, activation_fn=nn.ReLU, model_type=0),
        model_features_dim=FEATURES_DIM, model_latents_dim=32, use_model_rnn=1, ensemble_size=2,
    )
    if own_memories:
        rm_policy_kwargs['own_memories'] = True  # As in `train.py` / `train_rm.py` with --rm_own_memories=1
    if transition:
        rm_policy_kwargs['transition'] = True  # As with --rm_transition=1
    # Same intrinsic reward source as the RL agent, as in `train.py`
    trainer = RewardModelTrainer(policy=MLPEnsemble, env=env, rl_policy=rl_policy, preference_buffer_capacity=20,
                                 policy_kwargs=rm_policy_kwargs, int_rew_source=int_rew_source,
                                 rm_init_from_rl=rm_init_from_rl, _init_setup_model=False, **trainer_kwargs)
    rl_policy.to(trainer.device)  # As the policy of a trained RL agent
    # Same setup as in `learn_from_human`
    trainer.n_envs = 1
    trainer.synthetic_teacher = False
    trainer._setup_model()
    return trainer


@pytest.fixture
def reward_trainer():
    trainer = make_reward_trainer()
    yield trainer
    trainer.env.close()


def write_trajectories(data_dir, names_and_lengths, incomplete=(), subdir="traj_data"):
    """Writes trajectories in the format of `generate_trajectories.py` (those named in `incomplete` never end)."""
    traj_dir = data_dir / subdir
    traj_dir.mkdir(parents=True, exist_ok=True)
    for name, length in names_and_lengths:
        episode_starts = np.zeros(length, dtype=bool)
        episode_starts[0] = True
        dones = np.zeros(length, dtype=bool)
        dones[-1] = name not in incomplete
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


def load_pairs(trainer, data_dir, pref_dir, **kwargs):
    train_data, val_data, episode_num, pair_num = trainer.load_preference_data(str(data_dir), str(pref_dir), **kwargs)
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


@pytest.mark.parametrize("mirrored", [True, False])
def test_validation_split_keeps_mirrored_pairs_together(reward_trainer, tmp_path, mirrored):
    # Group C's labels store every pair in both orders (A__B and B__A): both must go to the same split, so that no
    # validation pair has its mirror image in training
    names = [f"traj00_{i:02d}_00" for i in range(12)]
    write_trajectories(tmp_path, [(name, 3) for name in names])
    unordered = [(i, j) for i in range(12) for j in (i + 1, i + 2) if j < 12][:20]
    rows = [(f"{names[i]}__{names[j]}.mp4", "Left", 0, 0) for i, j in unordered]
    if mirrored:
        rows += [(f"{names[j]}__{names[i]}.mp4", "Right", 0, 0) for i, j in unordered]
    write_labels(tmp_path, rows)
    train_data, val_data, _, pair_num = reward_trainer.load_preference_data(str(tmp_path), str(tmp_path))
    assert pair_num == len(rows)
    train_pairs = {frozenset(pair) for pair in train_data['pair_indices'].tolist()}
    val_pairs = [frozenset(pair) for pair in val_data['pair_indices'].tolist()]
    # 10% of the 20 unordered pairs go to validation, with both of their rows when mirrored
    assert len(set(val_pairs)) == 2 and len(val_pairs) == (4 if mirrored else 2)
    assert not train_pairs & set(val_pairs)
    assert len(train_data['pair_indices']) + len(val_pairs) == len(rows)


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
    # A trajectory without a done is not separated into an episode by the preference buffer
    write_trajectories(tmp_path, [("traj00_00_00", 3), ("traj00_00_01", 4)], incomplete=["traj00_00_01"])
    write_labels(tmp_path, [("traj00_00_00__traj00_00_01.mp4", "Left", 0, 0)])
    with pytest.raises(ValueError, match="one episode per trajectory file"):
        reward_trainer.load_preference_data(str(tmp_path), str(tmp_path))


def test_load_preference_data_accepts_single_step_episodes(reward_trainer, tmp_path):
    write_trajectories(tmp_path, [("traj00_00_00", 3), ("traj00_00_01", 1)])
    write_labels(tmp_path, [("traj00_00_00__traj00_00_01.mp4", "Left", 0, 0)])
    reward_trainer.load_preference_data(str(tmp_path), str(tmp_path))
    np.testing.assert_array_equal(reward_trainer.preference_buffer.episode_index, [[0, 3], [3, 4]])


@pytest.mark.parametrize("subdir", [None, "other_traj_data"])
def test_load_preference_data_reads_the_trajectory_subdir(reward_trainer, tmp_path, subdir):
    # --traj_data_subdir: the trajectories are in <data_path>/<subdir> (default traj_data), e.g. other_traj_data next
    # to traj_data. A pair of the other folder's clips is unknown.
    write_trajectories(tmp_path, [("traj00_00_00", 3), ("traj00_00_01", 4)])
    write_trajectories(tmp_path, [("traj10_00_00", 5), ("traj10_00_01", 6), ("traj10_00_02", 7)],
                       subdir="other_traj_data")
    write_labels(tmp_path, [("traj00_00_00__traj00_00_01.mp4", "Left", 0, 0),
                            ("traj10_00_02__traj10_00_00.mp4", "Right", 0, 0)])
    kwargs = {} if subdir is None else dict(traj_data_subdir=subdir)
    pairs, episode_num, pair_num = load_pairs(reward_trainer, tmp_path, tmp_path, **kwargs)
    if subdir is None:
        assert episode_lengths(reward_trainer) == [3, 4] and pairs == {(0, 1): 0.0}
    else:
        assert episode_lengths(reward_trainer) == [5, 6, 7] and pairs == {(2, 0): 1.0}
    assert episode_num == len(episode_lengths(reward_trainer)) and pair_num == 1


@pytest.mark.parametrize("subdir", [None, "other_traj_data"])
def test_learn_from_human_reads_the_trajectory_subdir(reward_trainer, tmp_path, monkeypatch, subdir):
    # As train_rm.py calls it: the subdir reaches load_preference_data (10 pairs, so that 1 is validated)
    names = [f"traj10_00_{i:02d}" for i in range(5)]
    write_trajectories(tmp_path, [(name, 3) for name in names], subdir=subdir or "traj_data")
    write_labels(tmp_path, [(f"{a}__{b}.mp4", "Left", 0, 0) for i, a in enumerate(names) for b in names[i + 1:]])
    loaded = []
    load = reward_trainer.load_preference_data
    monkeypatch.setattr(reward_trainer, "load_preference_data", lambda *args: loaded.append(args) or load(*args))
    monkeypatch.setattr(reward_trainer, "train", lambda timestep_log: (1, 0.0))
    kwargs = {} if subdir is None else dict(traj_data_subdir=subdir)
    reward_trainer.learn_from_human(data_path=str(tmp_path), preference_path=str(tmp_path), curr_iter=0, **kwargs)
    assert loaded == [(str(tmp_path), str(tmp_path), subdir or "traj_data")]


@pytest.mark.parametrize("args, subdir", [([], "traj_data"), (["--traj_data_subdir=other_traj_data"], "other_traj_data")])
def test_train_rm_traj_data_subdir_option(tmp_path, monkeypatch, args, subdir):
    from src import train_rm
    received = {}
    monkeypatch.setattr(train_rm, "set_random_seed", lambda *a, **k: None)
    monkeypatch.setattr(train_rm, "train", lambda config: received.update(subdir=config.traj_data_subdir))
    result = CliRunner().invoke(train_rm.main, [f"--log_dir={tmp_path}", "--write_local_logs=0"] + args)
    assert result.exit_code == 0, result.output
    assert received == {"subdir": subdir}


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


def test_reward_model_loss_ignores_padding(reward_trainer):
    # Episodes are padded to the longest episode of the pairs: the loss of a pair must not depend on the padding
    policy = reward_trainer.policy
    policy.eval()
    device = reward_trainer.device
    rng = np.random.default_rng(0)
    lengths = (3, 5)
    obs = [th.as_tensor(rng.integers(0, 10, (n, 3, 7, 7)), dtype=th.float32) for n in lengths]
    acts = [th.as_tensor(rng.integers(0, 3, n), dtype=th.int64) for n in lengths]
    mems = [th.as_tensor(rng.normal(size=(n, 1, FEATURES_DIM)), dtype=th.float32) for n in lengths]
    labels = th.ones(1, device=device)

    def padded(x, max_len):
        out = th.zeros((max_len,) + tuple(x.shape[1:]), dtype=x.dtype)
        out[:len(x)] = x
        return out[None].to(device)

    def loss(max_len1, max_len2):
        # Each side of the pairs is padded to its own longest episode
        masks = [(th.arange(m) < n)[None].to(device) for m, n in zip((max_len1, max_len2), lengths)]
        with th.no_grad():
            return policy._get_training_losses(
                padded(obs[0], max_len1), padded(obs[1], max_len2),
                padded(acts[0], max_len1).flatten(), padded(acts[1], max_len2).flatten(), labels,
                padded(mems[0], max_len1), padded(mems[1], max_len2), masks[0], masks[1])[0]

    # The loss of the episode returns, computed without any padding
    with th.no_grad():
        returns = [policy.r_hat_members(o.to(device), a.to(device), m.to(device)).mean(dim=0).sum()
                   for o, a, m in zip(obs, acts, mems)]
    # Label 1: the second trajectory is preferred
    expected = th.nn.functional.binary_cross_entropy_with_logits((returns[1] - returns[0]).reshape(1), labels)
    for max_lens in [(3, 5), (12, 12), (4, 9)]:
        th.testing.assert_close(loss(*max_lens), expected)


def test_reward_model_learns_the_labelled_preferences(reward_trainer):
    # Preferences as stored by both teachers: 'Left' = 0 and 'Right' = 1 for humans, 1*(return1 < return2) for the
    # synthetic teacher. After training, the RM must rank the preferred episode of each pair higher.
    trainer = reward_trainer
    add_episodes(trainer.preference_buffer, [4] * 8)
    trainer.preference_buffer.separate_episodes()
    rng = np.random.default_rng(0)
    obs = trainer.preference_buffer.observations
    # Episode k has observations filled with k, so the episodes are told apart by their content
    for k, (start, end) in enumerate(trainer.preference_buffer.episode_index):
        obs[start:end] = k
    pairs = np.array([[i, j] for i in range(8) for j in range(8) if i != j])
    rng.shuffle(pairs)
    labels = (pairs[:, 0] < pairs[:, 1]).astype(np.float32)  # Episodes with higher ids are preferred
    trainer.preference_buffer.prepare_pair_data(pairs, pair_labels=labels, pair_mask=np.ones(len(pairs), dtype=bool))
    trainer.val_buffer = trainer.preference_buffer
    trainer.train(timestep_log=0)

    policy = trainer.policy
    with th.no_grad():
        returns = []
        for start, end in trainer.preference_buffer.episode_index:
            o = th.as_tensor(obs[start:end, 0], dtype=th.float32, device=trainer.device)
            a = th.as_tensor(trainer.preference_buffer.actions[start:end, 0], dtype=th.int64, device=trainer.device).flatten()
            m = th.as_tensor(trainer.preference_buffer.last_policy_mems[start:end, 0], dtype=th.float32, device=trainer.device)
            returns.append(policy.r_hat_members(o, a, m).mean(dim=0).sum().item())
    preferred = [returns[j] > returns[i] for (i, j), label in zip(pairs, labels) if label == 1.0] + \
                [returns[i] > returns[j] for (i, j), label in zip(pairs, labels) if label == 0.0]
    assert np.mean(preferred) > 0.9


def test_reward_model_training_options_and_per_epoch_loss(tmp_path):
    # --reward_epochs and --reward_learning_rate are applied (the epochs were hardcoded to 100, and the RM optimizer
    # ran at model_learning_rate), and train/loss in rm_train.csv is each epoch's mean over its pairs, not a running
    # mean (with 4 pairs in batches of 3, the last batch of 1 pair weighs a quarter, not a half)
    trainer = make_reward_trainer(reward_epochs=3, learning_rate=1e-3, reward_batch_size=3)
    try:
        assert [group['lr'] for group in trainer.policy.model_optimizer.param_groups] == [1e-3]
        trainer.local_logger = LocalLogger(str(tmp_path))
        add_episodes(trainer.preference_buffer, [4] * 4)
        trainer.preference_buffer.separate_episodes()
        # Distinct episodes with distinct steps, so that the batches' losses differ (with equal ones every mean would
        # agree). With identical steps, a batch of one pair is normalised over identical rows and both its episodes get
        # almost the same return: both losses came out as ln 2 in 9 of 40 seeds
        rng = np.random.default_rng(0)
        obs = trainer.preference_buffer.observations
        for start, end in trainer.preference_buffer.episode_index:
            obs[start:end] = rng.integers(0, 11, size=obs[start:end].shape)
        pairs = np.array([[0, 1], [2, 3], [1, 2], [3, 0]])
        trainer.preference_buffer.prepare_pair_data(pairs, pair_labels=np.array([1, 0, 1, 0], dtype=np.float32),
                                                    pair_mask=np.ones(4, dtype=bool))
        trainer.val_buffer = trainer.preference_buffer
        epochs, _ = trainer.train(timestep_log=0)
        assert epochs == 3
        log = pd.read_csv(tmp_path / "rm_train.csv")
        assert list(log['time/epochs']) == [1, 2, 3]
        last_epoch_losses = [float(x) for x in trainer.training_stats.data['rew_model_loss']]
        assert len(last_epoch_losses) == 2 and last_epoch_losses[0] != pytest.approx(last_epoch_losses[1])
        expected = (3 * last_epoch_losses[0] + last_epoch_losses[1]) / 4
        assert log['train/loss'].iloc[-1] == pytest.approx(expected)
    finally:
        trainer.env.close()


def prepare_validation_pairs(trainer, n_episodes=6, n_pairs=7):
    """Pairs of episodes of different lengths and contents in the trainer's buffer, also used as validation buffer."""
    add_episodes(trainer.preference_buffer, [3 + k % 4 for k in range(n_episodes)])
    trainer.preference_buffer.separate_episodes()
    obs = trainer.preference_buffer.observations
    for k, (start, end) in enumerate(trainer.preference_buffer.episode_index):
        obs[start:end] = k
    rng = np.random.default_rng(0)
    pairs = np.array([rng.choice(n_episodes, 2, replace=False) for _ in range(n_pairs)])
    labels = rng.integers(0, 2, n_pairs).astype(np.float32)
    trainer.preference_buffer.prepare_pair_data(pairs, pair_labels=labels, pair_mask=np.ones(n_pairs, dtype=bool))
    trainer.val_buffer = trainer.preference_buffer


def test_reward_model_validation_loss_is_the_mean_over_the_pairs(reward_trainer):
    # The validation loss is the mean of the pairs' losses whatever the batch size (the short last batch does not weigh
    # more), it is the same at every call with the same model, and it draws no random number (no shuffling)
    trainer = reward_trainer
    prepare_validation_pairs(trainer)
    trainer.policy.eval()
    pair_losses = []
    for one_pair in trainer.val_buffer.get(1, shuffle=False):
        pair_losses.append(trainer.policy.evaluate(one_pair)[0].item())
    assert len(pair_losses) == 7 and np.std(pair_losses) > 0
    expected = float(np.mean(pair_losses))
    for batch_size in (3, 7, 32):
        trainer.reward_batch_size = batch_size
        state = np.random.get_state()
        first, second = trainer.validation_loss(), trainer.validation_loss()
        after = np.random.get_state()
        assert first == pytest.approx(expected, rel=1e-5)
        assert second == first
        assert after[0] == state[0] and np.array_equal(after[1], state[1]) and after[2:] == state[2:]
    # The mean of the batch means differs: with batches of 3, 3 and 1 pairs the last pair weighs more
    batch_means = [float(np.mean(pair_losses[i:i + 3])) for i in range(0, 7, 3)]
    assert float(np.mean(batch_means)) != pytest.approx(expected, rel=1e-5)


def test_preference_buffer_get_without_shuffle_keeps_the_stored_order(reward_trainer):
    trainer = reward_trainer
    prepare_validation_pairs(trainer)
    buffer = trainer.preference_buffer
    labels = th.cat([batch.labels for batch in buffer.get(3, shuffle=False)]).cpu().numpy()
    assert np.array_equal(labels, buffer.labels_array.astype(np.float32))
    # Training batches are still shuffled
    np.random.seed(0)
    shuffled = [batch.labels.shape[0] for batch in buffer.get(3)]
    assert shuffled == [3, 3, 1]


def test_reward_model_keeps_the_epoch_with_the_lowest_validation_loss(monkeypatch):
    trainer = make_reward_trainer(reward_epochs=6, learning_rate=1e-2, reward_batch_size=3)
    try:
        prepare_validation_pairs(trainer)
        validation_loss = trainer.validation_loss
        epochs = []

        def recorded_validation_loss():
            loss = validation_loss()
            epochs.append((loss, {k: v.detach().clone() for k, v in trainer.policy.state_dict().items()}))
            return loss

        monkeypatch.setattr(trainer, "validation_loss", recorded_validation_loss)
        _, best_val_loss = trainer.train(timestep_log=0)
        losses = [loss for loss, _ in epochs]
        assert len(losses) == 6 and len(set(losses)) > 1
        best = int(np.argmin(losses))
        assert best_val_loss == losses[best]
        state = trainer.policy.state_dict()
        assert all(th.equal(state[k].cpu(), v.cpu()) for k, v in epochs[best][1].items())
        # The kept model has that validation loss
        assert validation_loss() == pytest.approx(best_val_loss, rel=1e-6)
    finally:
        trainer.env.close()


def test_reward_model_reward_is_the_unsquashed_mean_of_the_members(reward_trainer):
    # The reward of a step is what the preference loss sums over an episode: the members' mean output, no sigmoid
    policy = reward_trainer.policy
    policy.eval()
    obs, mems, acts = rm_inputs(reward_trainer, n=6)
    with th.no_grad():
        th.testing.assert_close(policy.r_hat(obs, acts, mems), policy.r_hat_members(obs, acts, mems).mean(dim=0).reshape(-1))


@pytest.mark.parametrize("own_memories", [False, True])
def test_reward_model_trains_its_encoder_unless_copied_from_the_rl_agent(own_memories):
    trainer = make_reward_trainer(own_memories=own_memories)
    try:
        assert not trainer.policy.encoder_frozen
        encoder = {k: v.clone() for k, v in trainer.policy.state_dict().items()
                   if k.startswith(('model_cnn_extractor.', 'model_rnn_layer_')) and v.is_floating_point()}
        add_episodes(trainer.preference_buffer, [3, 4, 5, 6])
        trainer.preference_buffer.separate_episodes()
        trainer.preference_buffer.prepare_pair_data(np.array([[0, 1], [2, 3]]), pair_labels=np.array([1.0, 0.0], dtype=np.float32),
                                                    pair_mask=np.array([True, True]))
        trainer.val_buffer = trainer.preference_buffer
        trainer.train(timestep_log=0)
        state = trainer.policy.state_dict()
        changed = {k for k, v in encoder.items() if 'running' not in k and 'num_batches' not in k and not th.equal(state[k], v)}
        assert any(k.startswith('model_cnn_extractor.') for k in changed)
        assert any(k.startswith('model_rnn_layer_') for k in changed)
    finally:
        trainer.env.close()


def test_reward_model_training_modes(reward_trainer, monkeypatch):
    # Gradient steps in train mode; validation, and the trained model, in eval mode
    trainer = reward_trainer
    add_episodes(trainer.preference_buffer, [3, 4, 5, 6])
    trainer.preference_buffer.separate_episodes()
    trainer.preference_buffer.prepare_pair_data(np.array([[0, 1], [2, 3]]), pair_labels=np.array([1.0, 0.0], dtype=np.float32),
                                                pair_mask=np.array([True, True]))
    trainer.val_buffer = trainer.preference_buffer
    modes = {'optimize': set(), 'evaluate': set()}
    optimize, evaluate = trainer.policy.optimize, trainer.policy.evaluate
    monkeypatch.setattr(trainer.policy, "optimize", lambda *a, **k: modes['optimize'].add(trainer.policy.training) or optimize(*a, **k))
    monkeypatch.setattr(trainer.policy, "evaluate", lambda *a, **k: modes['evaluate'].add(trainer.policy.training) or evaluate(*a, **k))
    trainer.policy.eval()
    trainer.train(timestep_log=0)
    assert modes == {'optimize': {True}, 'evaluate': {False}}
    assert not trainer.policy.training


def randomize_(module):
    # Trained-like weights (PPO starts its output layers at zero)
    with th.no_grad():
        for param in module.parameters():
            param.normal_(0.0, 0.3)


def rm_inputs(trainer, n=6, seed=0):
    rng = np.random.default_rng(seed)
    obs = th.as_tensor(rng.integers(0, 10, (n, 3, 7, 7)), dtype=th.float32, device=trainer.device)
    mems = th.as_tensor(rng.normal(size=(n, 1, FEATURES_DIM)), dtype=th.float32, device=trainer.device)
    acts = th.as_tensor(rng.integers(0, trainer.action_space.n, n), dtype=th.int64, device=trainer.device)
    return obs, mems, acts


def assert_same_encoder(rm_policy, rl_policy):
    for (name, p_rm), p_rl in zip(rm_policy.model_cnn_extractor.state_dict().items(),
                                  rl_policy.features_extractor.state_dict().values()):
        th.testing.assert_close(p_rm, p_rl, msg=name)
    for rm_rnn, rl_rnn in zip(rm_policy.model_rnns, rl_policy.policy_rnns):
        for (name, p_rm), p_rl in zip(rm_rnn.state_dict().items(), rl_rnn.state_dict().values()):
            th.testing.assert_close(p_rm, p_rl, msg=name)
    assert not any(p.requires_grad for p in rm_policy.model_cnn_extractor.parameters())
    assert not any(p.requires_grad for rnn in rm_policy.model_rnns for p in rnn.parameters())


def test_reward_model_starts_from_rl_value_network():
    trainer = make_reward_trainer(rm_init_from_rl='value')
    try:
        rl_policy = trainer.rl_policy
        randomize_(rl_policy.mlp_extractor.value_latent_nn)
        randomize_(rl_policy.value_net)
        trainer._setup_model()  # Rebuilt as in `learn_from_human`: the RM still starts from the RL agent
        rm_policy = trainer.policy
        assert_same_encoder(rm_policy, rl_policy)

        obs, mems, acts = rm_inputs(trainer)
        rl_policy.eval(); rm_policy.eval()
        with th.no_grad():
            _, values, _, _ = rl_policy.forward(obs, mems)
            rewards = rm_policy.r_hat_members(obs, acts, mems).squeeze(-1)  # [ensemble_size, n]
            # The members differ only in the action term of their first layer, which keeps its own initialisation
            assert not th.allclose(rewards[0], rewards[1])
            n_features = rl_policy.mlp_extractor.value_latent_nn[0].in_features
            for member in rm_policy.ensemble_nn:
                member.nn[0].weight[:, n_features:] = 0.0
            rewards = rm_policy.r_hat_members(obs, acts, mems).squeeze(-1)
        # Without the action term, each member is the agent's value function
        for member_rewards in rewards:
            th.testing.assert_close(member_rewards, values.flatten())
    finally:
        trainer.env.close()


def test_reward_model_starts_from_rl_policy_network():
    trainer = make_reward_trainer(rm_init_from_rl='policy')
    try:
        rl_policy = trainer.rl_policy
        randomize_(rl_policy.mlp_extractor.policy_latent_nn)
        trainer._setup_model()
        rm_policy = trainer.policy
        assert_same_encoder(rm_policy, rl_policy)
        rl_hidden = rl_policy.mlp_extractor.policy_latent_nn
        n_features = rl_hidden[0].in_features
        for member in rm_policy.ensemble_nn:
            th.testing.assert_close(member.nn[0].weight[:, :n_features], rl_hidden[0].weight)
            th.testing.assert_close(member.nn[0].bias, rl_hidden[0].bias)
            for (name, p_rm), p_rl in zip(member.nn[1:-1].state_dict().items(), rl_hidden[1:].state_dict().values()):
                th.testing.assert_close(p_rm, p_rl, msg=name)
        # The output layers (one reward per member) keep their own initialisation
        assert not th.allclose(rm_policy.ensemble_nn[0].nn[-1].weight, rm_policy.ensemble_nn[1].nn[-1].weight)
    finally:
        trainer.env.close()


def test_reward_model_starts_from_rl_by_default_only_when_asked():
    trainer = make_reward_trainer()
    try:
        rm_cnn = trainer.policy.model_cnn_extractor.state_dict()
        rl_cnn = trainer.rl_policy.features_extractor.state_dict()
        assert any(not th.allclose(rm_cnn[k], rl_cnn[k]) for k in rm_cnn if rm_cnn[k].is_floating_point())
        with pytest.raises(ValueError, match="rm_init_from_rl"):
            make_reward_trainer(rm_init_from_rl='critic')
    finally:
        trainer.env.close()


def test_reward_model_from_rl_model_rejects_different_networks():
    trainer = make_reward_trainer()
    try:
        rm_policy = MLPEnsemble(
            trainer.observation_space, trainer.action_space, optimizer_kwargs=dict(eps=1e-5),
            model_cnn_features_extractor_class=BatchNormCnnFeaturesExtractor,
            model_cnn_features_extractor_kwargs=dict(features_dim=FEATURES_DIM, activation_fn=nn.ReLU, model_type=0),
            model_features_dim=FEATURES_DIM, model_latents_dim=16, use_model_rnn=1, ensemble_size=2,
        ).to(trainer.device)
        with pytest.raises(ValueError, match="first layer"):
            rm_policy.init_from_rl_model(trainer.rl_policy, 'value')
    finally:
        trainer.env.close()


def test_reward_model_starts_from_sac_networks():
    env = VecTransposeImage(make_minigrid_env(n_envs=1))
    try:
        sac = SACTrainer(policy=SACModel, env=env, run_id=0, seed=0, n_steps=16, batch_size=16, learning_starts=16,
                         buffer_size=100, policy_kwargs=make_policy_kwargs(n_envs=1))
        randomize_(sac.policy.actor.latent_pi)
        randomize_(sac.policy.critic)
        trainer = make_reward_trainer()
        trainer.rl_policy = sac.policy.to(trainer.device)
        for source, rl_hidden in [('policy', sac.policy.actor.latent_pi), ('value', sac.policy.critic.q_networks[0][:-1])]:
            trainer.rm_init_from_rl = source
            trainer._setup_model()
            assert_same_encoder(trainer.policy, sac.policy)
            n_features = rl_hidden[0].in_features
            for member in trainer.policy.ensemble_nn:
                th.testing.assert_close(member.nn[0].weight[:, :n_features], rl_hidden[0].weight)
        trainer.env.close()
    finally:
        env.close()


def test_reward_model_from_rl_model_keeps_the_encoder_during_training():
    # The copied encoder is frozen: neither its weights nor the statistics of its normalisation layers change
    trainer = make_reward_trainer(rm_init_from_rl='value')
    try:
        encoder = {k: v.clone() for k, v in trainer.policy.model_cnn_extractor.state_dict().items()}
        add_episodes(trainer.preference_buffer, [3, 4, 5, 6])
        trainer.preference_buffer.separate_episodes()
        trainer.preference_buffer.prepare_pair_data(np.array([[0, 1], [2, 3]]), pair_labels=np.array([1.0, 0.0], dtype=np.float32),
                                                    pair_mask=np.array([True, True]))
        trainer.val_buffer = trainer.preference_buffer
        trainer.policy.train()
        assert not trainer.policy.model_cnn_extractor.training and trainer.policy.ensemble_nn.training
        trainer.train(timestep_log=0)
        for k, v in trainer.policy.model_cnn_extractor.state_dict().items():
            th.testing.assert_close(v, encoder[k], msg=k)
        assert_same_encoder(trainer.policy, trainer.rl_policy)
    finally:
        trainer.env.close()


def test_reward_model_from_rl_model_needs_the_rm_gru():
    trainer = make_reward_trainer()
    try:
        rm_policy = MLPEnsemble(
            trainer.observation_space, trainer.action_space, optimizer_kwargs=dict(eps=1e-5),
            model_cnn_features_extractor_class=BatchNormCnnFeaturesExtractor,
            model_cnn_features_extractor_kwargs=dict(features_dim=FEATURES_DIM, activation_fn=nn.ReLU, model_type=0),
            model_features_dim=FEATURES_DIM, model_latents_dim=32, use_model_rnn=0, ensemble_size=2,
        ).to(trainer.device)
        with pytest.raises(ValueError, match="use_model_rnn"):
            rm_policy.init_from_rl_model(trainer.rl_policy, 'value')
    finally:
        trainer.env.close()


def test_logger_truncate_can_replace_the_target_step(tmp_path):
    from src.utils.loggers import LocalLogger
    rows = "time/total_timesteps,loss\n10,0.1\n20,0.2\n20,0.3\n30,0.4\n"
    for keep_target, expected in [(True, "time/total_timesteps,loss\n10,0.1\n20,0.2\n"),
                                  (False, "time/total_timesteps,loss\n10,0.1\n")]:
        (tmp_path / "rm_train.csv").write_text(rows)
        LocalLogger(str(tmp_path)).truncate(target_value=20, prefix='rm', keep_target=keep_target)
        assert (tmp_path / "rm_train.csv").read_text() == expected


def test_logger_rows_follow_the_file_columns(tmp_path):
    # e.g. a training run continuing the pretraining logs, with a metric of the training phase only
    from src.utils.loggers import LocalLogger
    LocalLogger(str(tmp_path)).write({'time/total_timesteps': 1, 'train/loss': 0.1}, 'train')
    logger = LocalLogger(str(tmp_path))
    logger.write({'train/loss': 0.2, 'time/total_timesteps': 2}, 'train')
    logger.write({'time/total_timesteps': 3, 'train/loss': 0.3, 'train/kl_ref': 0.5}, 'train')
    assert (tmp_path / "train.csv").read_text() == \
        "time/total_timesteps,train/loss,train/kl_ref\n1,0.1,\n2,0.2,\n3,0.3,0.5\n"


def test_reward_model_from_rl_model_saves_and_loads(tmp_path):
    trainer = make_reward_trainer(rm_init_from_rl='value')
    try:
        randomize_(trainer.policy.ensemble_nn)  # As after training
        trainer.save(str(tmp_path / "reward_model"))
        loaded = RewardModelTrainer.load(str(tmp_path / "reward_model"), env=trainer.env, rl_policy=trainer.rl_policy)
        assert loaded.rm_init_from_rl == 'value'
        for (name, p1), p2 in zip(trainer.policy.state_dict().items(), loaded.policy.state_dict().values()):
            th.testing.assert_close(p1, p2, msg=name)
    finally:
        trainer.env.close()


def test_reward_model_own_memories_are_the_same_in_training_and_rl():
    trainer = make_reward_trainer(own_memories=True)
    try:
        policy = trainer.policy
        policy.eval()
        obs, _, acts = rm_inputs(trainer, n=7)
        with th.no_grad():
            # Training: the RM's GRU over the whole trajectory, from zero memories
            mems = policy.rm_memories_of_trajectories(obs[None], th.ones(1, len(obs), dtype=th.bool, device=trainer.device))[0]
            training_rewards = policy.r_hat_members(obs, acts, mems).mean(dim=0).reshape(-1)
            # RL: one step at a time, carrying the memories
            rl_mems, rl_rewards = policy.init_memories(1, trainer.device), []
            for t in range(len(obs)):
                reward, rl_mems = policy.r_hat_and_memories(obs[t:t + 1], acts[t:t + 1], rl_mems)
                rl_rewards.append(reward)
        th.testing.assert_close(training_rewards, th.cat(rl_rewards))
    finally:
        trainer.env.close()


def test_reward_model_own_memories_ignore_the_stored_memories_and_padding():
    trainer = make_reward_trainer(own_memories=True)
    try:
        policy = trainer.policy
        policy.eval()
        device = trainer.device
        lengths = (3, 5)
        obs = [rm_inputs(trainer, n=n, seed=n)[0] for n in lengths]
        acts = [rm_inputs(trainer, n=n, seed=n)[2] for n in lengths]
        labels = th.ones(1, device=device)

        def loss(max_lens, mems_scale):
            def padded(x, m):
                out = th.zeros((m,) + tuple(x.shape[1:]), dtype=x.dtype, device=device)
                out[:len(x)] = x
                return out[None]
            masks = [(th.arange(m, device=device) < n)[None] for m, n in zip(max_lens, lengths)]
            # Memories of the agents that produced the trajectories: not used by an RM with its own memories
            mems = [mems_scale * th.randn(1, m, 1, FEATURES_DIM, device=device) for m in max_lens]
            with th.no_grad():
                return policy._get_training_losses(
                    padded(obs[0], max_lens[0]), padded(obs[1], max_lens[1]),
                    padded(acts[0], max_lens[0]).flatten(), padded(acts[1], max_lens[1]).flatten(), labels,
                    mems[0], mems[1], masks[0], masks[1])[0]

        reference = loss((3, 5), 0.0)
        for max_lens, scale in [((3, 5), 1.0), ((9, 6), 3.0), ((12, 12), 1.0)]:
            th.testing.assert_close(loss(max_lens, scale), reference)
    finally:
        trainer.env.close()


def test_reward_model_own_memories_save_and_load(tmp_path):
    trainer = make_reward_trainer(own_memories=True)
    try:
        trainer.save(str(tmp_path / "reward_model"))
        loaded = RewardModelTrainer.load(str(tmp_path / "reward_model"), env=trainer.env, rl_policy=trainer.rl_policy)
        assert loaded.policy.own_memories
    finally:
        trainer.env.close()


def test_reward_model_save_excludes_buffers(reward_trainer, tmp_path):
    import zipfile, json
    reward_trainer.val_buffer = reward_trainer.preference_buffer
    reward_trainer.save(str(tmp_path / "reward_model"))
    with zipfile.ZipFile(tmp_path / "reward_model.zip") as archive:
        saved_attributes = json.loads(archive.read("data"))
    assert "preference_buffer" not in saved_attributes and "val_buffer" not in saved_attributes
    assert "rl_policy" not in saved_attributes
    assert "max_episode_steps" not in saved_attributes  # Off: such zips are as they were before the option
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


def test_max_episode_steps_is_saved_and_the_cached_length_is_not(tmp_path):
    import zipfile, json
    trainer = make_reward_trainer(max_episode_steps=9)
    try:
        assert trainer.max_episode_length == 9 and trainer.preference_buffer.buffer_size == 20 * 9
        trainer.save(tmp_path / "reward_model")
        with zipfile.ZipFile(tmp_path / "reward_model.zip") as archive:
            saved_attributes = json.loads(archive.read("data"))
        assert saved_attributes["max_episode_steps"] == 9 and "_max_episode_length" not in saved_attributes
        loaded = RewardModelTrainer.load(str(tmp_path / "reward_model"), env=trainer.env, rl_policy=trainer.rl_policy)
        assert loaded.max_episode_length == 9
    finally:
        trainer.env.close()


def test_older_reward_models_load_with_the_env_limit(tmp_path):
    trainer = make_reward_trainer()
    try:
        env_limit = trainer.env.get_attr('max_steps')[0]
        assert trainer.max_episode_steps == 0 and trainer.max_episode_length == env_limit
        del trainer.max_episode_steps  # As a reward model saved before the option
        trainer.save(tmp_path / "reward_model")
        loaded = RewardModelTrainer.load(str(tmp_path / "reward_model"), env=trainer.env, rl_policy=trainer.rl_policy)
        assert loaded.max_episode_length == env_limit and loaded.preference_buffer.buffer_size == 20 * env_limit
        # A saved reward model can go with a limit set later, as train.py passes it to `load`
        loaded = RewardModelTrainer.load(str(tmp_path / "reward_model"), env=trainer.env, rl_policy=trainer.rl_policy,
                                         max_episode_steps=9)
        assert loaded.max_episode_length == 9 and loaded.preference_buffer.buffer_size == 20 * 9
    finally:
        trainer.env.close()


@pytest.mark.parametrize("use_status_predictor", [0, 1])
def test_preference_buffer_bytes_are_those_of_the_arrays(use_status_predictor):
    env = make_minigrid_env(n_envs=2)
    try:
        spaces = VecTransposeImage(env).observation_space, env.action_space
        buffer = PreferenceBuffer(50, *spaces, n_envs=2, dim_policy_traj=8, gru_layers=2,
                                  use_status_predictor=use_status_predictor)
        names = ["observations", "new_observations", "last_policy_mems", "actions", "rewards", "intrinsic_rewards",
                 "episode_starts", "episode_dones", "next_valid"]
        if use_status_predictor:
            names += ["curr_key_status", "curr_door_status", "curr_target_dists"]
        assert preference_buffer_bytes(50, *spaces, n_envs=2, dim_policy_traj=8, gru_layers=2,
                                       use_status_predictor=use_status_predictor) \
            == sum(getattr(buffer, name).nbytes for name in names)
    finally:
        env.close()


def test_the_preference_buffer_memory_is_printed_before_the_allocation(capsys, monkeypatch):
    from src.algo.reward_models import rm_trainer
    printed = []

    def allocation(*args, **kwargs):
        printed.append(capsys.readouterr().out)
        raise MemoryError

    monkeypatch.setattr(rm_trainer, "PreferenceBuffer", allocation)
    with pytest.raises(MemoryError):
        make_reward_trainer(max_episode_steps=9)
    assert "Preference buffer: 20 episodes x 9 steps x 1 envs, about " in printed[0]


@pytest.mark.parametrize("int_rew_source", [ModelType.AEGIS, ModelType.DEIR])
def test_synthetic_reward_learning_ignores_int_rew_model(int_rew_source, monkeypatch):
    # Reward learning does not use intrinsic rewards: collecting preference data must neither query the RL agent's
    # intrinsic reward model nor add to its novelty memory (shared with RL training)
    trainer = make_reward_trainer(int_rew_source)
    try:
        int_rew_model = trainer.rl_policy.int_rew_model
        int_rew_model.init_obs_queue(np.zeros((3,) + trainer.observation_space.shape))  # As filled by RL training
        queue_before = (int_rew_model.obs_queue_filled, int_rew_model.obs_queue_pos, int_rew_model.obs_queue.copy())

        def fail(*args, **kwargs):
            raise AssertionError("The intrinsic reward model was used during reward learning")
        for method in ["get_intrinsic_rewards", "update_obs_queue", "init_obs_queue", "optimize"]:
            monkeypatch.setattr(int_rew_model, method, fail)
        monkeypatch.setattr(trainer, "train", lambda timestep_log: (1, 0.0))

        trainer.synthetic_teacher = True
        trainer._setup_model()
        trainer.add_rl_policy_models(rl_policy=trainer.rl_policy)
        trainer.learn_from_synthetic(episode_num=8, pair_num=16)

        assert int_rew_model.obs_queue_filled == queue_before[0] and int_rew_model.obs_queue_pos == queue_before[1]
        np.testing.assert_array_equal(int_rew_model.obs_queue, queue_before[2])
        assert np.all(trainer.preference_buffer.intrinsic_rewards == 0)
    finally:
        trainer.env.close()


def add_episodes(buffer, lengths, reward_offset=0.0):
    """Adds one episode per length to a single-env preference buffer; each episode's rewards identify it."""
    for k, length in enumerate(lengths):
        starts = np.zeros(length, dtype=bool)
        starts[0] = True
        dones = np.zeros(length, dtype=bool)
        dones[-1] = True
        buffer.add_traj(
            traj_obs=np.zeros((length, 3, 7, 7), dtype=np.uint8), traj_new_obs=np.zeros((length, 3, 7, 7), dtype=np.uint8),
            traj_last_policy_mems=np.zeros((length, 1, FEATURES_DIM), dtype=np.float32),
            traj_actions=np.zeros(length, dtype=np.int64),
            traj_rewards=np.full(length, reward_offset + k, dtype=np.float32),
            traj_episode_starts=starts, traj_episode_dones=dones,
        )


def test_a_full_preference_buffer_names_the_options_to_change():
    trainer = make_reward_trainer(max_episode_steps=2)
    try:
        add_episodes(trainer.preference_buffer, [trainer.preference_buffer.buffer_size])  # It fits exactly
        with pytest.raises(ValueError, match="--preference_buffer_capacity.*--max_episode_steps"):
            add_episodes(trainer.preference_buffer, [1])
    finally:
        trainer.env.close()


def test_preference_buffer_episode_index_is_per_round(reward_trainer):
    # The synthetic teacher reuses one preference buffer across reward-learning rounds (reset in between)
    buffer = reward_trainer.preference_buffer
    add_episodes(buffer, [3, 4])
    assert buffer.separate_episodes() == [0, 1]
    np.testing.assert_array_equal(buffer.episode_index, [[0, 3], [3, 7]])

    buffer.reset()
    add_episodes(buffer, [5, 2, 6], reward_offset=10.0)
    assert buffer.separate_episodes() == [0, 1, 2]
    np.testing.assert_array_equal(buffer.episode_ids, [0, 1, 2])
    np.testing.assert_array_equal(buffer.episode_index, [[0, 5], [5, 7], [7, 13]])
    # Each pair reads the episodes collected in this round
    for idx in range(3):
        start, end = buffer.episode_index[idx]
        np.testing.assert_array_equal(buffer.rewards[start:end, 0], 10.0 + idx)
    buffer.prepare_pair_data(np.array([[0, 1], [2, 0]]), pair_labels=np.array([1.0, 0.0], dtype=np.float32),
                             pair_mask=np.array([True, True]))


def test_preference_buffer_separates_episodes_per_env(reward_trainer):
    trainer = reward_trainer
    buffer = PreferenceBuffer(10, trainer.observation_space, trainer.action_space, trainer.device, n_envs=3,
                              features_dim=trainer.rl_policy.features_dim,
                              dim_policy_traj=trainer.rl_policy.dim_policy_features,
                              dim_model_traj=trainer.rl_policy.dim_model_features)
    # env 0: an episode still running when collection ended (start without done)
    # env 1: an episode inherited from earlier collection (done without start), then episodes of 1 and 3 steps
    # env 2: episodes of 2 and 4 steps
    buffer.episode_starts[[2], 0] = 1
    buffer.episode_dones[[0, 1, 4], 1] = 1
    buffer.episode_starts[[1, 2], 1] = 1
    buffer.episode_starts[[0, 2], 2] = 1
    buffer.episode_dones[[1, 5], 2] = 1
    buffer.pos = 6
    buffer.separate_episodes()
    episodes = sorted(zip(buffer.episode_envs.tolist(), map(tuple, buffer.episode_index.tolist())))
    assert episodes == [(1, (1, 2)), (1, (2, 5)), (2, (0, 2)), (2, (2, 6))]


def test_preference_buffer_rejects_invalid_episode_slices(reward_trainer):
    buffer = reward_trainer.preference_buffer
    add_episodes(buffer, [3, 4])
    buffer.separate_episodes()
    buffer.episode_index = np.array([[0, 3], [2, 7]], dtype=np.int32)  # Second slice does not start an episode
    with pytest.raises(ValueError, match="complete collected episode"):
        buffer.prepare_pair_data(np.array([[0, 1]]), pair_labels=np.array([1.0], dtype=np.float32),
                                 pair_mask=np.array([True]))


# ----------------------------------------------------------------------------------------------------
# Transition-aware reward model
# ----------------------------------------------------------------------------------------------------

def make_rm(trainer, **kwargs):
    return MLPEnsemble(
        trainer.observation_space, trainer.action_space, optimizer_kwargs=dict(eps=1e-5),
        model_cnn_features_extractor_class=BatchNormCnnFeaturesExtractor,
        model_cnn_features_extractor_kwargs=dict(features_dim=FEATURES_DIM, activation_fn=nn.ReLU, model_type=0),
        model_features_dim=FEATURES_DIM, model_latents_dim=32, use_model_rnn=1, ensemble_size=2, **kwargs,
    ).to(trainer.device)


def randomize_transition_(rm):
    # Transition weights as after training (they start at zero)
    for member in rm.ensemble_nn:
        randomize_(member.transition_nn)


def test_recorded_next_valid():
    # The recorders keep the reset observation after a success (the env ended the episode); a clip they cut keeps
    # its true next observation
    dones = np.array([False, False, True])
    assert recorded_next_valid(np.array([0.0, 0.0, 0.8]), dones).tolist() == [True, True, False]
    assert recorded_next_valid(np.zeros(3), dones).tolist() == [True, True, True]


def test_rl_next_inputs():
    # VecEnvs return the next episode's reset observation where an episode ended: at a time-limit truncation the
    # step's outcome is the episode's last observation (infos), where the env ended the episode there is none
    new_obs = np.stack([np.full((3, 7, 7), k, dtype=np.uint8) for k in range(3)])
    infos = [{}, {"terminal_observation": np.full((3, 7, 7), 9, dtype=np.uint8), "TimeLimit.truncated": True},
             {"terminal_observation": np.full((3, 7, 7), 8, dtype=np.uint8), "TimeLimit.truncated": False}]
    next_obs, next_valid = rl_next_inputs(new_obs, np.array([False, True, True]), infos)
    assert next_valid.tolist() == [True, True, False]
    assert (next_obs[0] == 0).all() and (next_obs[1] == 9).all() and (next_obs[2] == 2).all()
    assert (new_obs[1] == 1).all()  # (not changed in place)


def test_online_preference_data_carries_the_steps_outcomes(monkeypatch):
    # The synthetic teacher's episodes (collected online) carry the next observations as RL passes them to the RM
    trainer = make_reward_trainer(transition=True)
    try:
        env_step, steps = trainer.env.step, []

        def step(actions):
            result = env_step(actions)
            steps.append((result[0].copy(), np.asarray(result[2], dtype=bool).copy(), [dict(i) for i in result[3]]))
            return result
        trainer.env.step = step
        monkeypatch.setattr(trainer, "train", lambda timestep_log: (1, 0.0))
        trainer.synthetic_teacher = True
        trainer._setup_model()
        trainer.add_rl_policy_models(rl_policy=trainer.rl_policy)
        trainer.learn_from_synthetic(episode_num=8, pair_num=16)
        buffer = trainer.preference_buffer
        assert buffer.with_next_obs and buffer.pos <= len(steps)
        for t, (new_obs, done, infos) in enumerate(steps[:buffer.pos]):
            next_obs, next_valid = rl_next_inputs(new_obs, done, infos)
            np.testing.assert_array_equal(buffer.next_valid[t], next_valid)
            np.testing.assert_array_equal(buffer.new_observations[t], next_obs)
        assert any(done.any() for _, done, _ in steps[:buffer.pos])
        assert hasattr(buffer, "next_obs1_array") and buffer.next_valid1_array.shape == buffer.mask1_array.shape
    finally:
        trainer.env.close()


@pytest.mark.parametrize("rm_init_from_rl", ['none', 'policy', 'value'])
def test_transition_reward_model_starts_as_the_reward_model_without_it(rm_init_from_rl):
    # The transition weights start at zero and the other weights as without them: before training, the rewards are
    # those of the reward model without them, whatever the next observations
    trainer = make_reward_trainer()
    try:
        randomize_(trainer.rl_policy.mlp_extractor.policy_latent_nn)
        randomize_(trainer.rl_policy.mlp_extractor.value_latent_nn)
        randomize_(trainer.rl_policy.value_net)
        rms = []
        for transition in (False, True):
            th.manual_seed(0)
            rm = make_rm(trainer, transition=transition)
            if rm_init_from_rl != 'none':
                rm.init_from_rl_model(trainer.rl_policy, rm_init_from_rl)
            rms.append(rm.eval())
        plain, transition_rm = rms
        assert not plain.transition and transition_rm.transition
        assert all(not member.transition_nn.weight.any() for member in transition_rm.ensemble_nn)
        transition_weights = transition_rm.state_dict()
        assert set(transition_weights) - set(plain.state_dict()) == {f"ensemble_nn.{i}.transition_nn.weight" for i in range(2)}
        for name, p1 in plain.state_dict().items():
            th.testing.assert_close(p1, transition_weights[name], msg=name)
        obs, mems, acts = rm_inputs(trainer)
        next_obs = rm_inputs(trainer, seed=1)[0]
        with th.no_grad():
            th.testing.assert_close(transition_rm.r_hat(obs, acts, mems, next_obs=next_obs), plain.r_hat(obs, acts, mems))
    finally:
        trainer.env.close()


def test_transition_reward_model_reads_the_change_of_the_observation():
    trainer = make_reward_trainer(transition=True)
    try:
        rm = trainer.policy.eval()
        randomize_transition_(rm)
        obs, mems, acts = rm_inputs(trainer)
        next_obs = rm_inputs(trainer, seed=1)[0]
        invalid = th.tensor([True, False, True, False, False, True], device=trainer.device)
        with th.no_grad():
            unchanged = rm.r_hat(obs, acts, mems, next_obs=obs)
            moved = rm.r_hat(obs, acts, mems, next_obs=next_obs)
            assert not th.allclose(moved, unchanged)
            # Where the next observation is not the step's outcome (after an episode's end), the step reads no change
            masked = rm.r_hat(obs, acts, mems, next_obs=next_obs, next_valid=~invalid)
            th.testing.assert_close(masked[invalid], unchanged[invalid])
            th.testing.assert_close(masked[~invalid], moved[~invalid])
            th.testing.assert_close(rm.r_hat_members(obs, acts, mems, next_obs, ~invalid).mean(dim=0).reshape(-1), masked)
            # Without transition weights, the change is not read
            for member in rm.ensemble_nn:
                member.zero_transition_weights()
            th.testing.assert_close(rm.r_hat(obs, acts, mems, next_obs=next_obs), unchanged)
        with pytest.raises(ValueError, match="next_obs"):
            rm.r_hat(obs, acts, mems)
    finally:
        trainer.env.close()


def test_transition_reward_model_with_a_trained_encoder_reads_no_change_of_an_unchanged_observation():
    # In train mode, the current and the next observations are normalised with the same batch statistics: an unchanged
    # observation is no change, whatever the other observations of the batch
    trainer = make_reward_trainer(transition=True)
    try:
        rm = trainer.policy.train()
        assert not rm.encoder_frozen
        obs, mems, acts = rm_inputs(trainer)
        with th.no_grad():
            cnn_embs, deltas = rm._get_cnn_embeddings_and_deltas(obs, obs, None)
        th.testing.assert_close(deltas, th.zeros_like(deltas))
    finally:
        trainer.env.close()


def write_clip(traj_dir, name, obs, rewards, **extra):
    """A recorded clip of len(obs) - 1 steps (next_obs[t] = obs[t + 1]), its last done set as the recorders do."""
    length = len(obs) - 1
    starts, dones = np.zeros(length, dtype=bool), np.zeros(length, dtype=bool)
    starts[0] = dones[-1] = True
    np.savez_compressed(traj_dir / f"{name}.npz", last_obs=obs[:-1], next_obs=obs[1:],
                        last_policy_mems=np.zeros((length, 1, FEATURES_DIM), dtype=np.float32),
                        actions=np.arange(length, dtype=np.int64) % 3, rewards=np.asarray(rewards, dtype=np.float32),
                        episode_starts=starts, dones=dones, **extra)


def test_clips_with_their_own_next_valid_keep_it(tmp_path):
    trainer = make_reward_trainer(transition=True)
    try:
        traj_dir = tmp_path / "traj_data"
        traj_dir.mkdir()
        obs = np.zeros((4, 3, 7, 7), dtype=np.uint8)
        # A game the env ended with a loss, which rewards alone would read as valid, a truncation with a reward, which
        # they would read as invalid, and a clip without the array (as older ones: rewards decide)
        write_clip(traj_dir, "traj00_00_00", obs, [0, 0, -1], next_valid=np.array([True, True, False]))
        write_clip(traj_dir, "traj00_00_01", obs, [0, 0, 1], next_valid=np.array([True, True, True]))
        write_clip(traj_dir, "traj00_00_02", obs, [0, 0, 1])
        write_labels(tmp_path, [("traj00_00_00__traj00_00_01.mp4", "Left", 0, 0),
                                ("traj00_00_02__traj00_00_01.mp4", "Right", 0, 0)])
        trainer.load_preference_data(str(tmp_path), str(tmp_path))
        expected = {"traj00_00_00": [True, True, False], "traj00_00_01": [True, True, True],
                    "traj00_00_02": [True, True, False]}
        assert trainer.preference_buffer.next_valid[:9, 0].tolist() == sum(expected.values(), [])
    finally:
        trainer.env.close()


@pytest.mark.parametrize("transition", [False, True])
def test_preference_pairs_carry_the_next_observations(tmp_path, transition):
    trainer = make_reward_trainer(transition=transition)
    try:
        rng = np.random.default_rng(0)
        traj_dir = tmp_path / "traj_data"
        traj_dir.mkdir()
        # A success, and two clips cut by the recorder
        clips = {"traj00_00_00": (4, [0, 0, 0, 0.9]), "traj00_00_01": (6, [0] * 6), "traj00_00_02": (2, [0] * 2)}
        observations = {}
        for name, (length, rewards) in clips.items():
            observations[name] = rng.integers(0, 10, (length + 1, 3, 7, 7)).astype(np.uint8)
            write_clip(traj_dir, name, observations[name], rewards)
        write_labels(tmp_path, [("traj00_00_00__traj00_00_01.mp4", "Left", 0, 0),
                                ("traj00_00_02__traj00_00_01.mp4", "Right", 0, 0)])
        train_data, val_data, _, _ = trainer.load_preference_data(str(tmp_path), str(tmp_path))
        assert len(val_data['pair_indices']) == 0  # (too few pairs to validate any)
        buffer = trainer.preference_buffer
        assert buffer.with_next_obs == transition
        buffer.prepare_pair_data(train_data['pair_indices'], pair_mask=train_data['pair_mask'],
                                 pair_labels=train_data['pair_labels'])
        sample = buffer._get_samples(np.array([0, 1]))
        if not transition:
            assert sample.data1.next_obs is None and sample.data1.next_valid is None
            return
        # Each side is padded to its longest episode (4 and 6 steps): the padding is no valid next observation either
        for data, row, name, valid in [(sample.data1, 0, "traj00_00_00", [True, True, True, False]),
                                       (sample.data1, 1, "traj00_00_02", [True, True, False, False]),
                                       (sample.data2, 0, "traj00_00_01", [True] * 6),
                                       (sample.data2, 1, "traj00_00_01", [True] * 6)]:
            length = clips[name][0]
            assert data.next_valid.cpu().numpy()[row].tolist() == valid, name
            np.testing.assert_array_equal(data.next_obs.cpu().numpy()[row, :length], observations[name][1:])
            np.testing.assert_array_equal(data.curr_obs.cpu().numpy()[row, :length], observations[name][:-1])
    finally:
        trainer.env.close()


@pytest.mark.parametrize("own_memories", [False, True])
def test_transition_reward_model_loss_ignores_padding_and_matches_rl(own_memories):
    # The loss of a pair does not depend on the padding, and its returns are those RL's step-by-step queries give
    trainer = make_reward_trainer(own_memories=own_memories, transition=True)
    try:
        policy = trainer.policy.eval()
        randomize_transition_(policy)
        device = trainer.device
        lengths = (3, 5)
        obs = [rm_inputs(trainer, n=n + 1, seed=n)[0] for n in lengths]  # The steps' observations, then the last next
        mems = [rm_inputs(trainer, n=n, seed=n)[1] for n in lengths]
        acts = [rm_inputs(trainer, n=n, seed=n)[2] for n in lengths]
        valid = [th.ones(n, dtype=th.bool, device=device) for n in lengths]
        valid[1][-1] = False  # The second episode ends with a success: its last next observation is a reset's
        labels = th.ones(1, device=device)

        def padded(x, max_len):
            out = th.zeros((max_len,) + tuple(x.shape[1:]), dtype=x.dtype, device=device)
            out[:len(x)] = x
            return out[None]

        def loss(max_len1, max_len2):
            masks = [(th.arange(m, device=device) < n)[None] for m, n in zip((max_len1, max_len2), lengths)]
            with th.no_grad():
                return policy._get_training_losses(
                    padded(obs[0][:-1], max_len1), padded(obs[1][:-1], max_len2),
                    padded(acts[0], max_len1).flatten(), padded(acts[1], max_len2).flatten(), labels,
                    padded(mems[0], max_len1), padded(mems[1], max_len2), masks[0], masks[1],
                    padded(obs[0][1:], max_len1), padded(obs[1][1:], max_len2),
                    padded(valid[0], max_len1), padded(valid[1], max_len2))[0]

        with th.no_grad():
            returns = []
            for o, m, a, v in zip(obs, mems, acts, valid):
                if own_memories:
                    rm_mems, total = policy.init_memories(1, device), 0.0
                    for t in range(len(a)):
                        r, rm_mems = policy.r_hat_and_memories(o[t:t + 1], a[t:t + 1], rm_mems, next_obs=o[t + 1:t + 2],
                                                               next_valid=v[t:t + 1])
                        total = total + r.sum()
                else:
                    total = policy.r_hat(o[:-1], a, m, next_obs=o[1:], next_valid=v).sum()
                returns.append(total)
        expected = th.nn.functional.binary_cross_entropy_with_logits((returns[1] - returns[0]).reshape(1), labels)
        for max_lens in [(3, 5), (12, 12), (4, 9)]:
            th.testing.assert_close(loss(*max_lens), expected)
    finally:
        trainer.env.close()


def test_transition_reward_model_learns_its_transition_weights():
    # The transition weights learn; the encoder copied from the RL agent stays frozen
    trainer = make_reward_trainer(rm_init_from_rl='policy', transition=True, reward_epochs=5)
    try:
        encoder = {k: v.clone() for k, v in trainer.policy.model_cnn_extractor.state_dict().items()}
        rng = np.random.default_rng(0)
        buffer = trainer.preference_buffer
        for length in (3, 4, 5, 6):
            obs = rng.integers(0, 10, (length + 1, 3, 7, 7)).astype(np.uint8)
            starts, dones = np.zeros(length, dtype=bool), np.zeros(length, dtype=bool)
            starts[0] = dones[-1] = True
            buffer.add_traj(traj_obs=obs[:-1], traj_new_obs=obs[1:],
                            traj_last_policy_mems=np.zeros((length, 1, FEATURES_DIM), dtype=np.float32),
                            traj_actions=rng.integers(0, 3, length), traj_rewards=np.zeros(length, dtype=np.float32),
                            traj_episode_starts=starts, traj_episode_dones=dones)
        buffer.separate_episodes()
        buffer.prepare_pair_data(np.array([[0, 1], [2, 3], [1, 2]]), pair_labels=np.array([1.0, 0.0, 1.0], dtype=np.float32),
                                 pair_mask=np.ones(3, dtype=bool))
        trainer.val_buffer = buffer
        trainer.train(timestep_log=0)
        assert all(member.transition_nn.weight.any() for member in trainer.policy.ensemble_nn)
        for k, v in trainer.policy.model_cnn_extractor.state_dict().items():
            th.testing.assert_close(v, encoder[k], msg=k)
        assert_same_encoder(trainer.policy, trainer.rl_policy)
    finally:
        trainer.env.close()


def test_transition_reward_model_saves_and_loads(tmp_path):
    trainer = make_reward_trainer(rm_init_from_rl='policy', transition=True)
    try:
        randomize_(trainer.policy.ensemble_nn)  # As after training
        trainer.save(str(tmp_path / "reward_model"))
        loaded = RewardModelTrainer.load(str(tmp_path / "reward_model"), env=trainer.env, rl_policy=trainer.rl_policy)
        assert loaded.policy.transition and loaded.preference_buffer.with_next_obs
        for (name, p1), p2 in zip(trainer.policy.state_dict().items(), loaded.policy.state_dict().values()):
            th.testing.assert_close(p1, p2, msg=name)
        # As train.py loads it: without --rm_transition=1, the policy kwargs differ from the stored ones
        policy_kwargs = {k: v for k, v in trainer.policy_kwargs.items() if k != 'transition'}
        with pytest.raises(ValueError, match="policy kwargs"):
            RewardModelTrainer.load(str(tmp_path / "reward_model"), env=trainer.env, rl_policy=trainer.rl_policy,
                                    policy_kwargs=policy_kwargs)
    finally:
        trainer.env.close()


def test_redraw_changes_only_the_global_seed_and_defaults_to_the_runs_own_draw():
    # --redraw K: another draw of a run's network initialisation and exploration (the environments keep the run_id's
    # seeds); 0, the default of both entry points, is the run's own draw, so every existing run is reproduced
    from src.utils.common_func import REDRAW_SEED_OFFSET, run_seed
    import src.train, src.train_rm
    assert run_seed(7) == run_seed(7, 0) == 7
    assert run_seed(7, 1) == 7 + REDRAW_SEED_OFFSET != run_seed(7, 2)
    assert len({run_seed(r, k) for r in range(10) for k in range(3)}) == 30  # no draw reuses another run's seed
    for main in (src.train.main, src.train_rm.main):
        assert {p.name: p.default for p in main.params}["redraw"] == 0
