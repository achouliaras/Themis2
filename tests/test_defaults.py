"""Runs at the scripts' default sizes, and options that used to parse without doing what they say."""
import glob
import os
import warnings

import pytest
from click.testing import CliRunner
from stable_baselines3.common.save_util import load_from_zip_file
from torch import nn

from src import train
from src.algo.ppo_model import check_int_rew_model_sizes
from src.utils.configs import TrainingConfig
from src.utils.enum_types import ModelType

# Small runs that keep every network size at its default
DEFAULT_SIZES = ['--env_source=minigrid', '--game_name=Empty-5x5', '--run_id=0', '--num_processes=2', '--n_steps=16',
                 '--batch_size=16', '--total_steps=64', '--dsc_obs_queue_len=1000']
RM_LOOP = ['--total_steps=128', '--pretrain_percentage=0.5', '--reward_learning_frequency=64', '--episode_num=8',
           '--pair_num=4', '--reward_epochs=2', '--rm_rew_coef=1.0', '--preference_buffer_capacity=20']


def invoke(*args):
    result = CliRunner().invoke(train.main, list(args))
    assert result.exit_code == 0, (result.output, result.exception)
    return result


@pytest.mark.parametrize("algo", ["ppo", "sac"])
@pytest.mark.parametrize("int_rew_source", ["RND", "NGU", "NovelD"])
def test_the_rnd_family_runs_at_the_default_sizes(tmp_path, algo, int_rew_source):
    extra = ['--buffer_size=64', '--learning_starts=8'] if algo == 'sac' else []
    invoke(f'--log_dir={tmp_path}', f'--algo={algo}', f'--int_rew_source={int_rew_source}', *DEFAULT_SIZES, *extra)


@pytest.mark.parametrize("source, use_policy_emb, ngu_use_rnd, refused", [
    (ModelType.RND, 1, 1, True), (ModelType.NovelD, 1, 1, True), (ModelType.NGU, 1, 1, True),
    (ModelType.RND, 0, 1, False), (ModelType.NGU, 1, 0, False), (ModelType.DEIR, 1, 1, False),
    (ModelType.AEGIS, 1, 1, False),
])
def test_models_reading_the_agents_embeddings_need_its_size(source, use_policy_emb, ngu_use_rnd, refused):
    check_int_rew_model_sizes(source, use_policy_emb, ngu_use_rnd, 64, 64)
    if refused:
        with pytest.raises(ValueError, match=r"--features_dim \(64\) and --model_features_dim \(128\) must match"):
            check_int_rew_model_sizes(source, use_policy_emb, ngu_use_rnd, 64, 128)
    else:
        check_int_rew_model_sizes(source, use_policy_emb, ngu_use_rnd, 64, 128)


def test_a_mismatch_stops_before_training(tmp_path):
    result = CliRunner().invoke(train.main, [f'--log_dir={tmp_path}', '--int_rew_source=RND', '--model_features_dim=128',
                                             *DEFAULT_SIZES])
    assert isinstance(result.exception, ValueError) and 'must match' in str(result.exception)


def test_the_synthetic_loop_uses_its_reward_model_at_the_default_sizes(tmp_path):
    # The reward model reads the agent's memories (--rm_own_memories=0, the default)
    invoke(f'--log_dir={tmp_path}', *DEFAULT_SIZES, *RM_LOOP)


def test_a_reward_model_memory_mismatch_stops_before_pretraining(tmp_path):
    result = CliRunner().invoke(train.main, [f'--log_dir={tmp_path}', *DEFAULT_SIZES, *RM_LOOP,
                                             '--model_features_dim=128'])
    assert isinstance(result.exception, ValueError) and 'must match' in str(result.exception)
    assert not glob.glob(os.path.join(tmp_path, '**', '*.zip'), recursive=True)


@pytest.mark.parametrize("source", ["RDN", "icm2"])
def test_an_unknown_intrinsic_source_warns(source):
    with pytest.warns(UserWarning, match=f"Unknown --int_rew_source '{source.lower()}'"):
        assert ModelType.get_enum_model_type(source) == ModelType.NoModel


@pytest.mark.parametrize("label", ["NoModel", "NoModel_pretrain", "AEGIS_C_group"])
def test_known_sources_and_labels_do_not_warn(label):
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        ModelType.get_enum_model_type(label)


def activation_config(activation_fn, reward_activation_fn):
    config = TrainingConfig()
    config.activation_fn, config.cnn_activation_fn, config.reward_activation_fn = \
        activation_fn, 'relu', reward_activation_fn
    return config


@pytest.mark.parametrize("activation_fn, reward_activation_fn, expected", [
    ('relu', None, nn.ReLU), ('elu', None, nn.ELU), ('relu', 'gelu', nn.GELU), ('elu', 'relu', nn.ReLU),
])
def test_the_reward_activation_follows_the_agents_unless_set(activation_fn, reward_activation_fn, expected):
    assert activation_config(activation_fn, reward_activation_fn).get_activation_fn()[2] is expected


def test_the_reward_model_is_built_with_the_reward_activation(tmp_path):
    invoke(f'--log_dir={tmp_path}', *DEFAULT_SIZES, *RM_LOOP, '--reward_activation_fn=gelu')
    zips = glob.glob(os.path.join(tmp_path, '**', 'reward_models', '**', '*.zip'), recursive=True)
    assert zips
    data, _, _ = load_from_zip_file(zips[0], device='cpu')
    assert data['policy_kwargs']['activation_fn'] is nn.GELU


RM_OFF = [option for option in RM_LOOP if not option.startswith('--rm_rew_coef')]
RM_OFF_WARNING = "A reward model was trained or loaded, but --rm_rew_coef is 0"


@pytest.mark.parametrize("algo", ["ppo", "sac"])
def test_a_reward_model_left_off_warns(tmp_path, algo):
    extra = ['--buffer_size=64', '--learning_starts=8'] if algo == 'sac' else []
    with pytest.warns(UserWarning, match=RM_OFF_WARNING):
        invoke(f'--log_dir={tmp_path}', f'--algo={algo}', *DEFAULT_SIZES, *RM_OFF, *extra)


def test_plain_rl_and_a_reward_model_in_use_do_not_warn(tmp_path):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        invoke(f'--log_dir={tmp_path / "rl"}', *DEFAULT_SIZES)
        invoke(f'--log_dir={tmp_path / "rm"}', *DEFAULT_SIZES, *RM_LOOP)
    assert not [warning for warning in caught if RM_OFF_WARNING in str(warning.message)]
