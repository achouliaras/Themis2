"""Tests of generate_trajectories_pixel.py: the attribution overlay on processed observations, the XAI panels, the
refusals of non-pixel environments, and that the rest of its output is the one of generate_trajectories.py."""
import glob
import importlib.util
import os

import gymnasium as gym
import imageio
import numpy as np
import pytest
import torch as th
import yaml
from click.testing import CliRunner
from minigrid.wrappers import ImgObsWrapper

from src import generate_trajectories as base
from src import generate_trajectories_pixel as pixel
from src import train, train_rm
from src.utils.enum_types import XplainMethod
from src.video_pipeline import video_concat

requires_ale = pytest.mark.skipif(importlib.util.find_spec("ale_py") is None, reason="ale-py is not installed")
requires_box2d = pytest.mark.skipif(importlib.util.find_spec("Box2D") is None, reason="Box2D is not installed")

GRAY = 100


class FixedAttribution:
    """Stands for a Captum explainer, with a given attribution."""
    def __init__(self, attribution):
        self.attribution = attribution

    def attribute(self, inputs, **kwargs):
        assert inputs.shape == self.attribution.shape and inputs.requires_grad
        return self.attribution.clone()


def attribution_panels(observations, attribution, frames):
    return pixel.generate_pixel_attribution_map(observations, th.zeros(len(observations), 1, 8),
                                                np.zeros(len(observations)), None, 'cpu',
                                                FixedAttribution(attribution), frames, XplainMethod.Saliency)


# ----------------------------------------------------------------------------------------------------
# Options
# ----------------------------------------------------------------------------------------------------

def test_options_are_the_ones_of_generate_trajectories():
    assert pixel.main.params == base.main.params


def test_run_config_has_its_own_name(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(pixel, 'check_pixel_observations', lambda config: seen.append(config.env_name))
    monkeypatch.setattr(pixel, 'generate_pixel_trajectories', lambda config: seen.append(config.log_dir))
    result = CliRunner().invoke(pixel.main, [f'--log_dir={tmp_path}', '--env_source=atari', '--game_name=Pong',
                                             '--algo=sac', '--sac_actor_lr=0.001', '--curr_iter=2',
                                             '--traj_overwrite=False'])
    assert result.exit_code == 0, result.output
    env_name, log_dir = seen
    assert env_name == 'ALE/Pong-v5'
    # generate_trajectories.py's own file stays apart when both scripts run in a log dir
    path = os.path.join(log_dir, 'run_config_generate_trajectories_pixel_iter2.yaml')
    with open(path) as file:
        options = yaml.safe_load(file)
    assert set(options) == {p.name for p in pixel.main.params}
    assert options['sac_actor_lr'] == 0.001 and options['curr_iter'] == 2


# ----------------------------------------------------------------------------------------------------
# Refusals
# ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("args", [[], ['--env_source=minigrid', '--game_name=DoorKey-8x8'],
                                  ['--env_source=minigrid', '--game_name=BabyAI-GoToRedBall-v0']])
def test_minigrid_is_sent_to_generate_trajectories(tmp_path, args):
    result = CliRunner().invoke(pixel.main, [f'--log_dir={tmp_path}', *args])
    assert isinstance(result.exception, ValueError)
    assert 'src/generate_trajectories.py' in str(result.exception)
    # It stops before the log dir is made, and well before existing trajectories are removed
    assert os.listdir(tmp_path) == []


@pytest.mark.parametrize("args", [
    pytest.param(['--env_source=box2d', '--game_name=LunarLander'], marks=requires_box2d),
    ['--env_source=classiccontrol', '--game_name=CartPole'],
])
def test_vector_observations_are_refused(tmp_path, args):
    result = CliRunner().invoke(pixel.main, [f'--log_dir={tmp_path}', *args])
    assert isinstance(result.exception, ValueError)
    assert 'does not have image observations' in str(result.exception)
    assert os.listdir(tmp_path) == []


@pytest.mark.parametrize("args", [pytest.param(['--env_source=atari', '--game_name=Pong'], marks=requires_ale),
                                  ['--env_source=classic_control', '--game_name=CartPole']])
def test_generate_trajectories_sends_the_xai_videos_of_other_sources_here(tmp_path, args):
    result = CliRunner().invoke(base.main, [f'--log_dir={tmp_path}', '--gen_xai_videos=True', *args])
    assert isinstance(result.exception, ValueError)
    assert 'src/generate_trajectories_pixel.py' in str(result.exception)
    assert os.listdir(tmp_path) == []


# ----------------------------------------------------------------------------------------------------
# Overlay
# ----------------------------------------------------------------------------------------------------

def test_processed_observation_is_the_newest_stacked_frame():
    observation = np.stack([np.full((6, 8), value, dtype=np.uint8) for value in (10, 20, 30, 40)])
    image = pixel.processed_observation(observation)
    assert image.shape == (6, 8, 3) and image.dtype == np.uint8
    assert (image == 40).all()


def test_processed_observation_keeps_rgb():
    observation = np.stack([np.full((6, 8), value, dtype=np.uint8) for value in (10, 20, 30)])
    image = pixel.processed_observation(observation)
    assert image.shape == (6, 8, 3)
    assert image[0, 0].tolist() == [10, 20, 30]


def test_normalisation_is_symmetric_and_keeps_zero():
    normalised = pixel.normalise_attribution(np.array([[-4.0, 2.0, 0.0]]))
    assert normalised.tolist() == [[-1.0, 0.5, 0.0]]
    # The strongest sign sets the scale for both
    assert pixel.normalise_attribution(np.array([[1.0, -0.25]])).tolist() == [[1.0, -0.25]]


def test_normalisation_does_not_scale_up_numerical_noise():
    noise = np.array([[1e-10, -1e-9]])
    assert np.array_equal(pixel.normalise_attribution(noise), noise)
    assert np.array_equal(pixel.normalise_attribution(np.zeros((2, 2))), np.zeros((2, 2)))


def test_overlay_is_red_for_positive_and_blue_for_negative():
    image = np.full((1, 4, 3), GRAY, dtype=np.uint8)
    overlay = pixel.overlay_attribution(image, np.array([[1.0, -1.0, 0.0, 0.5]]))
    assert overlay.dtype == np.uint8
    red, blue, untouched, weaker = overlay[0].astype(int)
    assert abs(red[0] - (GRAY * (1 - pixel.OVERLAY_ALPHA) + 255 * pixel.OVERLAY_ALPHA)) <= 1
    assert abs(red[2] - GRAY * (1 - pixel.OVERLAY_ALPHA)) <= 1 and red[1] == red[2]
    # Both signs are as strong
    assert blue[2] == red[0] and blue[0] == red[2]
    assert (untouched == GRAY).all()
    assert GRAY < weaker[0] < red[0]


def test_overlay_of_a_blank_attribution_is_the_image():
    image = np.arange(36, dtype=np.uint8).reshape(3, 4, 3)
    assert np.array_equal(pixel.overlay_attribution(image, np.zeros((3, 4))), image)


def test_panel_has_the_rendered_frame_above_the_resized_overlay():
    frame = np.random.default_rng(0).integers(0, 255, (210, 160, 3), dtype=np.uint8)
    overlay = np.zeros((84, 84, 3), dtype=np.uint8)
    overlay[::2] = [255, 0, 0]
    panel = pixel.stack_panel(frame, overlay)
    # Equal widths, with the observation's aspect ratio
    assert panel.shape == (210 + 160, 160, 3)
    assert np.array_equal(panel[:210], frame)
    # Nearest neighbour: no colours in between
    assert set(map(tuple, panel[210:].reshape(-1, 3))) == {(255, 0, 0), (0, 0, 0)}


def test_panel_of_a_wide_frame_and_a_square_observation():
    # As in CarRacing: 600x400 frames, 96x96 observations
    panel = pixel.stack_panel(np.zeros((400, 600, 3), dtype=np.uint8), np.zeros((96, 96, 3), dtype=np.uint8))
    assert panel.shape == (1000, 600, 3)


def test_attribution_map_sums_channels_and_normalises_each_env():
    observations = np.full((2, 4, 84, 84), GRAY, dtype=np.uint8)
    attribution = th.zeros(2, 4, 84, 84)
    attribution[0, 0, 0, 0] = attribution[0, 1, 0, 0] = 2.0
    attribution[0, 2, 0, 42] = 3.0  # Cancelled by the next stacked frame
    attribution[0, 3, 0, 42] = -3.0
    attribution[1, 3, 0, 0] = -0.5
    frames = [np.full((210, 160, 3), 7, dtype=np.uint8) for _ in range(2)]
    panels = attribution_panels(observations, attribution, frames)
    assert len(panels) == 2 and panels[0].shape == panels[1].shape == (370, 160, 3)
    assert (panels[0][:210] == 7).all()
    positive, cancelled = panels[0][210, 0].astype(int), panels[0][210, 80]
    negative = panels[1][210, 0].astype(int)
    assert positive[0] > GRAY > positive[2]
    assert (cancelled == GRAY).all()
    # Each env has its own scale: different peaks, the same strength
    assert negative[2] == positive[0] and negative[0] == positive[2]


def test_blank_attributions_are_reported():
    observations = np.full((1, 4, 84, 84), GRAY, dtype=np.uint8)
    frames = [np.zeros((210, 160, 3), dtype=np.uint8)]
    with pytest.warns(UserWarning, match="attributions are blank"):
        panels = attribution_panels(observations, th.zeros(1, 4, 84, 84), frames)
    assert (panels[0][210:] == GRAY).all()


# ----------------------------------------------------------------------------------------------------
# Flow of generate_trajectories.py
# ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("error", [None, RuntimeError])
def test_only_this_run_uses_the_pixel_attribution(monkeypatch, error):
    minigrid_attribution_map = base.generate_attribution_map
    seen = []

    def generate_trajectories(config, record_outcomes):
        assert record_outcomes
        seen.append((config, base.generate_attribution_map))
        if error is not None:
            raise error

    monkeypatch.setattr(base, 'generate_trajectories', generate_trajectories)
    if error is None:
        pixel.generate_pixel_trajectories('config')
    else:
        with pytest.raises(error):
            pixel.generate_pixel_trajectories('config')
    assert seen == [('config', pixel.generate_pixel_attribution_map)]
    assert base.generate_attribution_map is minigrid_attribution_map


PONG = ['--env_source=atari', '--game_name=Pong', '--policy_cnn_type=1', '--model_cnn_type=1',
        '--max_episode_steps=40']  # (ALE frames: 10 agent steps)
CAR_RACING = ['--env_source=box2d', '--game_name=CarRacingDiscrete', '--max_episode_steps=6']
SMALL_RUN = ['--features_dim=8', '--model_features_dim=8', '--latents_dim=8', '--model_latents_dim=8', '--run_id=0',
             '--num_processes=2', '--n_steps=8', '--batch_size=8', '--total_steps=64', '--int_rew_source=RND',
             '--curr_iter=0', '--reward_learning_frequency=-1']
SAC_RUN = ['--buffer_size=64', '--learning_starts=8']
CLIPS = ['--episode_num=2', '--tries_per_episode=1', '--chunk_size=2', '--video_length=12', '--fps=5']


def invoke(command, *args):
    result = CliRunner().invoke(command, list(args))
    assert result.exit_code == 0, (result.output, result.exception)


def clip_data(log_dir):
    data = {}
    for path in glob.glob(os.path.join(log_dir, 'traj_data', '*.npz')):
        with np.load(path) as loaded:
            data[os.path.basename(path)] = {key: loaded[key] for key in loaded.files}
    return data


def video_names(log_dir, subdir):
    return sorted(os.path.basename(path) for path in glob.glob(os.path.join(log_dir, subdir, '*.mp4')))


def video_size(path):
    with imageio.get_reader(path) as reader:
        return reader.get_meta_data()['size']


@pytest.mark.parametrize("env_args, algo, method, network", [
    pytest.param(PONG, 'ppo', 'integrated_gradients', 'policy', marks=requires_ale),
    pytest.param(PONG, 'sac', 'saliency', 'value', marks=requires_ale),
    pytest.param(CAR_RACING, 'ppo', 'saliency', 'policy', marks=requires_box2d),
    pytest.param(CAR_RACING, 'sac', 'integrated_gradients', 'value', marks=requires_box2d),
])
def test_clips_of_a_pretrained_agent(tmp_path, recwarn, env_args, algo, method, network):
    # PPO's heads start at zero, so it needs a reward to give any attribution: RND's here
    options = [f'--log_dir={tmp_path}', f'--algo={algo}', *env_args, *SMALL_RUN, *(SAC_RUN if algo == 'sac' else [])]
    invoke(train.main, *options, '--pretrain_percentage=0.5')
    invoke(pixel.main, *options, *CLIPS, '--gen_xai_videos=True', f'--xai_method={method}', f'--xai_network={network}')
    log_dir = os.path.dirname(glob.glob(os.path.join(tmp_path, '*', '*', '*', '*', '*', 'traj_data'))[0])
    assert not [warning for warning in recwarn if 'attributions are blank' in str(warning.message)]

    names = ['traj00_00_00.mp4', 'traj00_01_00.mp4']
    assert video_names(log_dir, 'traj_videos') == names == video_names(log_dir, 'traj_xai_videos')

    # traj_videos has the raw clips, and traj_xai_videos the raw clips above their saliency, up to the codec's rounding
    raw_w, raw_h = video_size(os.path.join(log_dir, 'traj_videos', names[0]))
    xai_path = os.path.join(log_dir, 'traj_xai_videos', names[0])
    xai_w, xai_h = video_size(xai_path)
    assert xai_w == raw_w and xai_h > raw_h + 0.8 * xai_w
    with imageio.get_reader(xai_path) as reader:
        frames = [frame for frame in reader]
    # The episode ended inside --video_length: the clip closes with a black frame
    assert frames[-1].mean() < 5 < frames[0].mean()

    # Two clips make the four-clip layout of the pipeline
    output_dir = tmp_path / 'pairs'
    output_dir.mkdir()
    pair = [name.removesuffix('.mp4') for name in names]
    assert video_concat(pair, os.path.dirname(xai_path), str(output_dir)).startswith('Generated')
    assert video_size(str(output_dir / f'{pair[0]}__{pair[1]}.mp4')) == (2 * xai_w + xai_w // 10, xai_h + 100)

    # Apart from the XAI videos, the same output as generate_trajectories.py, with the same seeds
    pixel_data = clip_data(log_dir)
    for clip in pixel_data.values():
        # Cut by --max_episode_steps: the last next observation is the step's outcome, not a new episode's first
        assert clip['next_valid'].all()
        if clip['last_obs'].shape[1] == 4:  # Atari's stacked frames: a reset would have zeroed them
            assert np.array_equal(clip['next_obs'][-1][:3], clip['last_obs'][-1][1:])
    invoke(base.main, *options, *CLIPS)
    base_data = clip_data(log_dir)
    assert len(pixel_data) == 2 and pixel_data.keys() == base_data.keys()
    for name in pixel_data:
        assert pixel_data[name].keys() == base_data[name].keys()
        for key, value in pixel_data[name].items():
            assert value.dtype == base_data[name][key].dtype
            assert np.array_equal(value, base_data[name][key])


@requires_ale
def test_reward_models_of_capped_atari_runs_count_agent_steps(tmp_path, monkeypatch):
    class Reached(Exception):
        pass

    def reward_model_kwargs(script, *args):
        def trainer(**kwargs):
            seen.update(kwargs)
            raise Reached
        seen = {}
        monkeypatch.setattr(script, 'RewardModelTrainer', trainer)
        result = CliRunner().invoke(script.main, [*options, '--pretrain_percentage=0.5', *args])
        assert isinstance(result.exception, Reached), (result.output, result.exception)
        return seen

    options = [f'--log_dir={tmp_path}', *PONG, *SMALL_RUN]
    invoke(train.main, *options, '--pretrain_percentage=0.5')
    assert reward_model_kwargs(train, '--reward_learning_frequency=32')['max_episode_steps'] == 10  # 40 frames
    assert reward_model_kwargs(train_rm)['max_episode_steps'] == 10


EMPTY_ROOM = ['--env_source=minigrid', '--game_name=Empty-5x5', *SMALL_RUN]


def pretrained_options(tmp_path, *args):
    options = [f'--log_dir={tmp_path}', *EMPTY_ROOM, *args]
    invoke(train.main, *options, '--pretrain_percentage=0.5')
    return options, str(next(tmp_path.rglob('pretrain_model_*')).parent)


def test_default_minigrid_clips_keep_their_arrays(tmp_path):
    options, log_dir = pretrained_options(tmp_path)
    invoke(base.main, *options, *CLIPS)
    for clip in clip_data(log_dir).values():
        assert set(clip) == {'last_obs', 'next_obs', 'last_policy_mems', 'actions', 'rewards', 'episode_starts', 'dones'}


def test_clips_cut_by_the_time_limit_keep_the_outcome_of_their_last_step(tmp_path):
    options, log_dir = pretrained_options(tmp_path, '--max_episode_steps=3')  # (too short to reach the goal)
    invoke(base.main, *options, *CLIPS)
    clip = clip_data(log_dir)['traj00_00_00.npz']
    assert len(clip['rewards']) == 3 and clip['dones'].tolist() == [False, False, True]
    assert clip['next_valid'].all()
    assert np.array_equal(clip['next_obs'][:-1], clip['last_obs'][1:])
    # The room is the same at every reset, so the last action's outcome can be replayed
    env = ImgObsWrapper(gym.make('MiniGrid-Empty-5x5-v0'))
    env.reset(seed=0)
    for action in clip['actions']:
        observation, *_ = env.step(int(action))
    assert np.array_equal(clip['next_obs'][-1], observation.transpose(2, 0, 1))


def test_existing_clips_stay_until_the_checkpoint_has_loaded(tmp_path):
    options, log_dir = pretrained_options(tmp_path)
    invoke(base.main, *options, *CLIPS)
    trajectories = [os.path.join(log_dir, name) for name in ('traj_data', 'traj_videos')]
    clips = [sorted(os.listdir(path)) for path in trajectories]
    assert all(clips)

    # Options that do not match the checkpoint
    result = CliRunner().invoke(base.main, [*options, *CLIPS, '--latents_dim=16'])
    assert 'policy_kwargs' in str(result.exception) or 'policy kwargs' in str(result.exception)
    assert [sorted(os.listdir(path)) for path in trajectories] == clips

    # Once it loads they are replaced, and stray files go with them
    open(os.path.join(log_dir, 'traj_data', 'stray.npz'), 'w').close()
    invoke(base.main, *options, *CLIPS)
    assert [sorted(os.listdir(path)) for path in trajectories] == clips

    # Nothing to generate: still removed, as before
    invoke(base.main, *options, '--episode_num=0')
    assert not any(os.listdir(path) for path in trajectories)


def test_the_pixel_script_describes_itself():
    assert 'pixel' in pixel.main.help
