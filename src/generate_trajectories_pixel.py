"""
Trajectories of pixel environments (Atari, CarRacing), for the reward model and the human teacher.

This runs the flow of generate_trajectories.py with its options, so the checkpoint lookup, the seeds and the files are
the same and train_rm.py reads them unchanged. The clips always save their steps' next_valid, as
generate_trajectories.py does with --max_episode_steps, since an episode here can end without a success. Otherwise only
the XAI videos differ: MiniGrid's attribution is projected onto the rendered grid through the agent's position, which
pixel environments do not have. Here it is overlaid on the processed observation that the network sees (the rendered
frame has another pixel density), under the rendered frame, so that video_concat on two of these clips shows the
four-clip layout: raw clips on top, their saliency below.
"""
import warnings

from src import generate_trajectories as base

import click
import cv2
import numpy as np
import torch as th

from src.algo.algo_utils import check_policy_rnn
from src.utils.configs import TrainingConfig
from src.utils.enum_types import EnvSrc
from src.utils.run_config import write_run_config
from src.utils.xai_utils import fetch_attribution
from stable_baselines3.common.preprocessing import is_image_space
from stable_baselines3.common.utils import obs_as_tensor, set_random_seed

OVERLAY_ALPHA = 0.8  # Opacity of the strongest attribution: the observation stays visible under it
POSITIVE_COLOUR = np.array([255, 0, 0], dtype=np.float32)
NEGATIVE_COLOUR = np.array([0, 0, 255], dtype=np.float32)
BLANK_ATTRIBUTION = 1e-8  # Below this, an attribution is numerical noise: it is not scaled up (as in xai_utils)


def check_pixel_observations(config):
    """Stops with a clear error before any existing trajectory is removed."""
    if config.env_source == EnvSrc.MiniGrid:
        raise ValueError("MiniGrid is not supported here: use src/generate_trajectories.py, which projects the "
                         "attribution of the agent's view onto the grid")
    env = config.get_env(config.get_wrapper_class(), chunk=[(0, 0)])
    observation_space = env.observation_space
    env.close()
    if not is_image_space(observation_space):
        raise ValueError(f"{config.env_name} does not have image observations (shape {observation_space.shape}): "
                         "src/generate_trajectories_pixel.py overlays the attribution on the observation's pixels")


def processed_observation(observation):
    """The (H, W, 3) image of a (C, H, W) observation: RGB as it is, and the newest of stacked grayscale frames."""
    image = observation if observation.shape[0] == 3 else np.repeat(observation[-1:], 3, axis=0)
    return image.transpose(1, 2, 0)


def normalise_attribution(attribution):
    """Symmetric normalisation into [-1, 1], which keeps 0 at 0."""
    max_abs_val = np.max(np.abs(attribution))
    return attribution / max_abs_val if max_abs_val > BLANK_ATTRIBUTION else attribution


def overlay_attribution(image, attribution):
    """Blends a (H, W) attribution over an image of the same size: positive in red, negative in blue."""
    attribution = normalise_attribution(attribution)[..., np.newaxis]
    alpha = np.abs(attribution) * OVERLAY_ALPHA
    colour = np.where(attribution > 0, POSITIVE_COLOUR, NEGATIVE_COLOUR)
    return (image * (1.0 - alpha) + colour * alpha).astype(np.uint8)


def stack_panel(frame, overlay):
    """The rendered frame above the overlay, whose nearest-neighbour resize gives it the frame's width."""
    render_w = frame.shape[1]
    overlay_h = round(overlay.shape[0] * render_w / overlay.shape[1])
    resized = cv2.resize(overlay, (render_w, overlay_h), interpolation=cv2.INTER_NEAREST)
    return np.vstack([frame, resized])


def generate_pixel_attribution_map(observations, policy_mems, actions, env, device, xplainer, frames, xai_method):
    """`generate_attribution_map` of xai_utils for pixel observations: returns one frame of each XAI video."""
    obs_tensor = obs_as_tensor(observations, device=device).float().clone().detach()
    obs_tensor.requires_grad_()
    actions_tensor = th.as_tensor(actions, device=device)
    grads = fetch_attribution(xai_method, xplainer, obs_tensor, policy_mems, actions_tensor)
    # (Batch, Channels, Height, Width) -> (Batch, Height, Width)
    saliency_batch = grads.sum(dim=1).detach().cpu().numpy()
    if np.max(np.abs(saliency_batch)) <= BLANK_ATTRIBUTION:
        # E.g. a PPO agent pretrained without any reward: its policy and value heads are still at their zero start
        warnings.warn("The attributions are blank: the XAI videos show the bare observations")
    return [stack_panel(frame, overlay_attribution(processed_observation(observation), saliency))
            for observation, saliency, frame in zip(observations, saliency_batch, frames)]


def generate_pixel_trajectories(config):
    # generate_trajectories.py looks this name up at every step, so its whole flow stays and only the XAI frames change
    minigrid_attribution_map = base.generate_attribution_map
    base.generate_attribution_map = generate_pixel_attribution_map
    try:
        base.generate_trajectories(config, record_outcomes=True)
    finally:
        base.generate_attribution_map = minigrid_attribution_map


@click.command(params=list(base.main.params))
def main(**options):
    """Trajectories and XAI videos of pixel environments (Atari, CarRacing), not MiniGrid."""
    set_random_seed(options['run_id'], using_cuda=True)
    config = TrainingConfig()
    for key, value in options.items():
        setattr(config, key, value)
    check_policy_rnn(config)
    base.check_traj_overwrite(config)

    config.init_env_name(config.game_name, config.project_name)
    check_pixel_observations(config)
    config.init_meta_info()
    config.init_logger()
    config.init_values()

    write_run_config(config, options, 'generate_trajectories_pixel')

    generate_pixel_trajectories(config)

    config.close()


if __name__ == '__main__':
    main()
