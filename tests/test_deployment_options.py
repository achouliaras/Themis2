"""Options for what used to be fixed to this lab's setup: wandb team, Label Studio's data directory, bridge URLs."""
import glob
import os
import shutil
import types

import pytest
from click.testing import CliRunner

from src import generate_trajectories, generate_trajectories_pixel, train, train_rm, video_pipeline
from src.utils import configs, label_studio_io, notifications
from src.utils.configs import LABEL_STUDIO_DATA_DIR, TrainingConfig, WANDB_ENTITY


def defaults(command):
    return {param.name: param.default for param in command.params}


@pytest.mark.parametrize("command", [train.main, train_rm.main, generate_trajectories.main,
                                     generate_trajectories_pixel.main, video_pipeline.main])
def test_every_logging_script_takes_the_wandb_team_with_todays_default(command):
    assert defaults(command)['wandb_entity'] == WANDB_ENTITY == 'dais-lab-university-college-dublin'


def test_the_label_studio_options_keep_todays_defaults():
    assert defaults(train_rm.main)['preference_dir'] == LABEL_STUDIO_DATA_DIR
    pipeline = defaults(video_pipeline.main)
    assert pipeline['preference_dir'] == LABEL_STUDIO_DATA_DIR
    assert pipeline['bridge_url'] == 'http://localhost:6009'
    assert pipeline['notify_url'] == 'http://daisthree.ucd.ie:6009/send_emails'


@pytest.mark.parametrize("entity", [None, 'someone-else'])
def test_the_logger_uses_the_wandb_team(tmp_path, monkeypatch, entity):
    calls = []
    monkeypatch.setattr(configs.wandb, 'init', lambda **kwargs: calls.append(kwargs) or types.SimpleNamespace())
    config = TrainingConfig()
    options = dict(log_dir=str(tmp_path), env_source='minigrid', group_name='grp', run_id=0, int_rew_source='RND',
                   write_local_logs=0)
    if entity:
        options['wandb_entity'] = entity
    for key, value in options.items():
        setattr(config, key, value)
    config.init_env_name('DoorKey-8x8', None)
    config.init_logger()
    assert calls[0]['entity'] == (entity or WANDB_ENTITY)


def test_the_pipeline_writes_under_the_preference_dir(tmp_path, monkeypatch):
    run = tmp_path / 'run'
    (run / 'traj_videos').mkdir(parents=True)
    monkeypatch.setattr(video_pipeline.VideoFramework, '_init_sampler_and_processor', lambda self: None)
    config = types.SimpleNamespace(add_xai_videos=False, log_dir=str(run), preference_dir=str(tmp_path / 'ls'),
                                   exp_group_name='agroup', sampling_strategy='uniform',
                                   video_processing_mode='SideBySide', curr_iter=0)
    framework = video_pipeline.VideoFramework(config)
    assert framework.video_output_dir == tmp_path / 'ls' / 'agroup' / 'videos' and framework.video_output_dir.is_dir()
    assert framework.preferences_csv == tmp_path / 'ls' / 'agroup' / 'labels' / 'preferences_raw.csv'


def test_the_bridge_calls_use_the_urls_set(monkeypatch):
    posted = []
    response = types.SimpleNamespace(status_code=200, json=lambda: {})
    monkeypatch.setattr(label_studio_io.requests, 'post', lambda url, **kwargs: posted.append(url) or response)
    monkeypatch.setattr(notifications.requests, 'post', lambda url, **kwargs: posted.append(url) or response)
    monkeypatch.setattr(label_studio_io, 'BRIDGE_URL', label_studio_io.BRIDGE_URL)
    monkeypatch.setattr(notifications, 'BRIDGE_URL', notifications.BRIDGE_URL)
    label_studio_io.set_bridge_url('http://bridge.example:7000/')
    notifications.set_notify_url('http://mail.example:7000/send_emails')
    label_studio_io.upload_new_batch('agroup')
    notifications.notify_new_round('agroup')
    assert posted == ['http://bridge.example:7000/upload', 'http://mail.example:7000/send_emails']


def test_a_new_label_folder_has_no_earlier_labels_only_at_iteration_0(tmp_path):
    csv = tmp_path / 'labels' / 'preferences_raw.csv'
    assert video_pipeline.get_unique_trajectories_from_csv(csv, 0) == (set(), set())
    with pytest.raises(FileNotFoundError, match="iteration 1 needs"):
        video_pipeline.get_unique_trajectories_from_csv(csv, 1)


# ----------------------------------------------------------------------------------------------------
# Clips of later iterations keep names that the earlier labels do not refer to
# ----------------------------------------------------------------------------------------------------

TINY_RUN = ['--env_source=minigrid', '--game_name=Empty-5x5', '--features_dim=16', '--model_features_dim=16',
            '--latents_dim=16', '--model_latents_dim=16', '--run_id=0', '--num_processes=2', '--n_steps=16',
            '--batch_size=16', '--total_steps=64', '--use_policy_rnn=0', '--reward_learning_frequency=-1']
TINY_CLIPS = ['--episode_num=2', '--tries_per_episode=2', '--chunk_size=2', '--video_length=10', '--fps=5']


def clip_names(log_dir):
    return sorted(os.path.basename(path) for path in
                  glob.glob(os.path.join(log_dir, '**', 'traj_data', '*.npz'), recursive=True))


@pytest.mark.parametrize("command", [generate_trajectories.main, generate_trajectories_pixel.main])
def test_overwriting_the_clips_after_the_first_iteration_is_refused(tmp_path, command):
    result = CliRunner().invoke(command, [f'--log_dir={tmp_path}', *TINY_RUN, *TINY_CLIPS, '--curr_iter=1',
                                          '--traj_overwrite=True'])
    assert isinstance(result.exception, ValueError) and '--traj_overwrite=False' in str(result.exception)
    assert not os.listdir(tmp_path)


def test_later_iterations_add_clips_under_new_names(tmp_path):
    options = [f'--log_dir={tmp_path}', *TINY_RUN]
    for command, extra in [(train.main, ['--curr_iter=0', '--pretrain_percentage=0.5', '--rm_encoder=none']),
                           (generate_trajectories.main, [*TINY_CLIPS, '--curr_iter=0']),
                           (generate_trajectories.main, [*TINY_CLIPS, '--curr_iter=1', '--traj_overwrite=False'])]:
        if '--curr_iter=1' in extra:
            # Iteration 1 plays the agent trained at iteration 0: here, the pretrained one stands in for it
            pretrained = glob.glob(os.path.join(tmp_path, '**', 'pretrain_model_*.zip'), recursive=True)[0]
            os.makedirs(os.path.join(os.path.dirname(pretrained), 'train_models'), exist_ok=True)
            shutil.copy(pretrained, os.path.join(os.path.dirname(pretrained), 'train_models', 'train_model_64.zip'))
        result = CliRunner().invoke(command, options + extra)
        assert result.exit_code == 0, (result.output, result.exception)
    first = ['traj00_00_00.npz', 'traj00_00_01.npz', 'traj00_01_00.npz', 'traj00_01_01.npz']
    second = ['traj00_02_00.npz', 'traj00_02_01.npz', 'traj00_03_00.npz', 'traj00_03_01.npz']
    assert clip_names(tmp_path) == first + second
