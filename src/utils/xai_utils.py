import numpy as np
import torch as th
import torch.nn as nn
import cv2
from stable_baselines3.common.utils import obs_as_tensor
from src.utils.enum_types import XplainMethod
from captum.attr import (
    Saliency, InputXGradient, GuidedBackprop, Deconvolution,
    IntegratedGradients, DeepLift, GradientShap, DeepLiftShap,
    LayerGradCam, NoiseTunnel, LayerAttribution
)

class PPONetworkWrapper(nn.Module):
    def __init__(self, sb3_model, explain_model='value'):
        super(PPONetworkWrapper, self).__init__()
        self.sb3_model = sb3_model
        # The SB3 model is not an nn.Module, so its policy is registered here: Guided Backprop, Deconvolution,
        # DeepLIFT and DeepLIFT SHAP find the layers whose gradients they change among the wrapper's submodules,
        # and without it they silently return the plain gradient or InputXGradient
        self.policy = sb3_model.policy
        self.explain_model = explain_model
        
    def forward(self, obs_in, policy_mems_in, actions_in=None):
        # 1. Pass the observation through the feature extractor
        latent_pi, latent_vf, _ = self.sb3_model.policy.extract_features(obs_in, policy_mems_in)
        # 2. Predict the Value of the current state and action distribution (logits/probs)
        if self.explain_model == 'value':
            values = self.sb3_model.policy.value_net(latent_vf)
            return values.squeeze(-1)
        elif self.explain_model == 'policy':
            distribution = self.sb3_model.policy._get_action_dist_from_latent(latent_pi)
            log_probs = distribution.log_prob(actions_in)
            return log_probs
        else:
            raise ValueError(f"Unsupported explanation model: {self.explain_model}")

class SACNetworkWrapper(PPONetworkWrapper):
    """`PPONetworkWrapper` counterpart for SAC policies (same inputs and outputs)."""
    def forward(self, obs_in, policy_mems_in, actions_in=None):
        policy = self.sb3_model.policy
        features, _ = policy.extract_features(obs_in, policy_mems_in)
        if self.explain_model == 'value':
            # Expected Q-value of the current state under the (deterministic, if continuous) policy
            if policy.is_discrete:
                probs, _ = policy.action_probs(features)
                return (probs * policy.min_q_values(features)).sum(dim=-1)
            mean_actions, _ = policy.actor(features)
            return policy.min_q_values(features, th.tanh(mean_actions)).squeeze(-1)
        elif self.explain_model == 'policy':
            if policy.is_discrete:
                _, log_probs = policy.action_probs(features)
                return log_probs.gather(1, actions_in.long().view(-1, 1)).squeeze(-1)
            mean_actions, log_std = policy.actor(features)
            return policy.action_dist.proba_distribution(mean_actions, log_std).log_prob(actions_in.float())
        else:
            raise ValueError(f"Unsupported explanation model: {self.explain_model}")

def gradcam_layer(model, target_layer=-2):
    """
    The layer GradCAM explains: `target_layer` of the encoder's `cnn` (by default the activation after its last
    convolution), or else the encoder's last convolution (IMPALA).
    """
    extractor = model.policy.features_extractor
    cnn = getattr(extractor, 'cnn', None)
    if isinstance(cnn, nn.Sequential):
        return cnn[target_layer]
    convs = [module for module in extractor.modules() if isinstance(module, nn.Conv2d)]
    if not convs:
        raise ValueError(f"GradCAM needs a convolutional encoder, and {type(extractor).__name__} has no convolution")
    return convs[-1]


def fetch_captum_explainer(enum_method, wrapper, model=None, kwargs=None):
    kwargs = kwargs or {}
    if enum_method == XplainMethod.Saliency:
        return Saliency(wrapper)
    elif enum_method == XplainMethod.SmoothSaliency:
        return NoiseTunnel(Saliency(wrapper))
    elif enum_method == XplainMethod.InputXGradient:
        return InputXGradient(wrapper)
    elif enum_method == XplainMethod.GuidedBackprop:
        return GuidedBackprop(wrapper)
    elif enum_method == XplainMethod.Deconvolution:
        return Deconvolution(wrapper)
    elif enum_method == XplainMethod.LRP:
        # Captum's LRP needs a rule for every layer it meets, and Captum has none for the flatten, norm and GRU
        # layers of these networks
        raise ValueError("LRP is not supported: Captum has no LRP rules for some layers of Themis2's networks "
                         "(flatten, norm and GRU layers)")
    elif enum_method == XplainMethod.IntegratedGradients:
        return IntegratedGradients(wrapper)
    elif enum_method == XplainMethod.SmoothIntegratedGradients:
        return NoiseTunnel(IntegratedGradients(wrapper))
    elif enum_method == XplainMethod.DeepLift:
        return DeepLift(wrapper)
    elif enum_method == XplainMethod.GradientSHAP:
        return GradientShap(wrapper)
    elif enum_method == XplainMethod.DeepLiftShap:
        return DeepLiftShap(wrapper)
    elif enum_method == XplainMethod.GradCAM:
        return LayerGradCam(wrapper, gradcam_layer(model, kwargs.get('target_layer', -2)))
    else:
        raise ValueError(f"Unsupported explanation method: {enum_method}")

def fetch_attribution(xai_method: XplainMethod, xplainer, obs_tensor, policy_mems, actions_tensor, target=None):
    baseline = th.zeros_like(obs_tensor)
    baseline_dist = th.zeros(5, *obs_tensor.shape[1:], device=obs_tensor.device)
    if xai_method in [XplainMethod.Saliency, XplainMethod.InputXGradient, XplainMethod.GuidedBackprop, XplainMethod.Deconvolution, XplainMethod.LRP]:
        return xplainer.attribute(obs_tensor, additional_forward_args=(policy_mems, actions_tensor), target=target)
    elif xai_method in [XplainMethod.SmoothSaliency]:
        return xplainer.attribute(obs_tensor, additional_forward_args=(policy_mems, actions_tensor), target=target, nt_samples=5, nt_type='smoothgrad')
    elif xai_method == XplainMethod.IntegratedGradients:
        return xplainer.attribute(obs_tensor, additional_forward_args=(policy_mems, actions_tensor), baselines=baseline, target=target, n_steps=15)
    elif xai_method == XplainMethod.SmoothIntegratedGradients:
        return xplainer.attribute(obs_tensor, additional_forward_args=(policy_mems, actions_tensor), baselines=baseline, target=target, n_steps=15, nt_samples=5, nt_type='smoothgrad')
    elif xai_method in [XplainMethod.DeepLift]:
        return xplainer.attribute(obs_tensor, additional_forward_args=(policy_mems, actions_tensor), baselines=baseline, target=target)
    elif xai_method in [XplainMethod.GradientSHAP, XplainMethod.DeepLiftShap]:
        return xplainer.attribute(obs_tensor, additional_forward_args=(policy_mems, actions_tensor), baselines=baseline_dist, target=target)
    elif xai_method == XplainMethod.GradCAM:
        layer_grads = xplainer.attribute(obs_tensor, additional_forward_args=(policy_mems, actions_tensor), relu_attributions=False, target=target)
        # Upsample back to (Batch, C, H, W)
        return LayerAttribution.interpolate(layer_grads, obs_tensor.shape[2:])
    else:
        raise ValueError(f"Unsupported explanation method: {xai_method}")

def project_attribution_to_global_fast(attribution_map, agent_pos, agent_dir, env_width, env_height, tile_size=8):
    """
    Fast, vectorized projection of a local attribution map of arbitrary size onto the global environment coordinate space.
    It rotates the entire array and doing block-wise assignment.
    Dynamically handles non-square environments and custom agent view sizes.
    It is used in Minigrid.
    """
    view_h_pixels, view_w_pixels = attribution_map.shape
    view_h = view_h_pixels // tile_size
    view_w = view_w_pixels // tile_size
    ax, ay = agent_pos

    # 1. Rotate the entire attribution map at once and determine the new top-left tile anchor
    if agent_dir == 3: # Facing Up (-y)
        rot_k = 0
        start_x = ax - (view_w // 2)
        start_y = ay - (view_h - 1)
    elif agent_dir == 0: # Facing Right (+x)
        rot_k = -1
        start_x = ax
        start_y = ay - (view_w // 2)
    elif agent_dir == 1: # Facing Down (+y)
        rot_k = -2
        start_x = ax - (view_w // 2)
        start_y = ay
    elif agent_dir == 2: # Facing Left (-x)
        rot_k = 1
        start_x = ax - (view_h - 1)
        start_y = ay - (view_w // 2)
    else:
        raise ValueError(f"Invalid agent_dir: {agent_dir}. Must be in [0, 3].")
        
    rot_patch = np.rot90(attribution_map, k=rot_k)
    rot_h_pixels, rot_w_pixels = rot_patch.shape
    
    # 2. Convert top-left tile coordinates to pixel coordinates
    px_start_x = start_x * tile_size
    px_start_y = start_y * tile_size
    px_end_x = px_start_x + rot_w_pixels
    px_end_y = px_start_y + rot_h_pixels

    # 3. Calculate bounding box intersections (clipping)
    # Determine where the patch lands on the global canvas
    g_x1 = max(0, px_start_x)
    g_y1 = max(0, px_start_y)
    g_x2 = min(env_width * tile_size, px_end_x)
    g_y2 = min(env_height * tile_size, px_end_y)

    # Determine which part of the local patch to slice (crop if out of global bounds)
    p_x1 = max(0, -px_start_x)
    p_y1 = max(0, -px_start_y)
    p_x2 = rot_w_pixels - max(0, px_end_x - env_width * tile_size)
    p_y2 = rot_h_pixels - max(0, px_end_y - env_height * tile_size)

    # 4. Initialize canvas and paste the block in one shot
    global_saliency = np.zeros((env_height * tile_size, env_width * tile_size), dtype=np.float32)
    
    # Only paste if the view is actually within the environment bounds
    if g_x1 < g_x2 and g_y1 < g_y2:
        global_saliency[g_y1:g_y2, g_x1:g_x2] = rot_patch[p_y1:p_y2, p_x1:p_x2]

    return global_saliency

def generate_attribution_map(observations, policy_mems, actions, env, device, xplainer, frames, xai_method):
    obs_tensor = obs_as_tensor(observations, device=device).float().clone().detach()
    obs_tensor.requires_grad_()
    
    # Convert the rollout actions to a tensor so we can evaluate them
    actions_tensor = th.as_tensor(actions, device=device)

    # Because our wrapper returns a 1D tensor of log_probs (one specific scalar per batch item),
    # Captum knows exactly what to differentiate. We no longer need to pass 'target'.
    grads = fetch_attribution(xai_method, xplainer, obs_tensor, policy_mems, actions_tensor)

    # Convert to numpy (Batch, Channels, Height, Width)
    # grads_np = np.abs(grads.cpu().detach().numpy())
    grads_np = grads.cpu().detach().numpy()
    
    # Collapse channels by taking the max gradient per pixel -> (Batch, Height, Width)
    # saliency_batch = np.max(grads_np, axis=1)
    saliency_batch = np.sum(grads_np, axis=1)
    
    # 4. Fetch vectorized environment attributes
    # Standard way to get variables from a stable-baselines3 or gym3 VecEnv
    try:
        agent_positions = env.get_attr('agent_pos')
        agent_dirs = env.get_attr('agent_dir')
        grid_widths = env.get_attr('width')
        grid_heights = env.get_attr('height')
        agent_view_sizes = env.get_attr('agent_view_size')
    except AttributeError:
        # Fallback if you are using a custom VecEnv
        agent_positions = [e.unwrapped.agent_pos for e in env.envs]
        agent_dirs = [e.unwrapped.agent_dir for e in env.envs]
        grid_widths = [e.unwrapped.width for e in env.envs]
        grid_heights = [e.unwrapped.height for e in env.envs]
        agent_view_sizes = [e.unwrapped.agent_view_size for e in env.envs]

    blended_frames = []

    # 5. Process each environment in the batch
    for i in range(len(observations)):
        UNSEEN_IDX = 0  # Assuming the first channel indicates unseen tiles with a specific index
        visible_masks = observations[i, 0, :, :] != UNSEEN_IDX
        local_saliency = saliency_batch[i] * visible_masks
        frame = frames[i]
        render_h, render_w, _ = frame.shape
        
        # The height of the local attribution array divided by the agent's view distance
        obs_pixels_h = local_saliency.shape[0]
        view_tiles_h = agent_view_sizes[i]

        # Use integer division. (Fallback to 1 if using non-image, purely symbolic 7x7 grids)
        tile_size = max(1, obs_pixels_h // view_tiles_h)

        # Project local 7x7 (or VxV) attribution to the global coordinate space
        global_saliency = project_attribution_to_global_fast(
            attribution_map=local_saliency.T, 
            agent_pos=agent_positions[i], 
            agent_dir=agent_dirs[i], 
            env_width=grid_widths[i], 
            env_height=grid_heights[i], 
            tile_size=tile_size # Fallback to 8 if not in config
        )
        
        # SYMMETRIC NORMALIZATION (Keeps 0 at 0)
        # Find the absolute maximum so we can scale everything between -1.0 and 1.0
        max_abs_val = np.max(np.abs(global_saliency))
        if max_abs_val > 1e-8:
            global_saliency = global_saliency / max_abs_val
        else:
            global_saliency = global_saliency

        # --- SIMPLY CHANGE THESE LINES TO ALTER THE PATTERN WORKFLOW ---
        POS_PATTERN_STYLE = "circles"   # Options: 'circles', 'rhomboids', 'horizontal', 'vertical', 'diagonal', 'x_lines', 'none'
        POS_PATTERN_SPACING = 16       # Pixels between repeating pattern lines/dots
        POS_PATTERN_THICKNESS = 4     # Width of lines or radius of circles
        
        NEG_PATTERN_STYLE = "circles"   # Options: 'circles', 'rhomboids', 'horizontal', 'vertical', 'diagonal', 'x_lines', 'none'
        NEG_PATTERN_SPACING = 16       # Pixels between repeating pattern lines/dots
        NEG_PATTERN_THICKNESS = 4     # Width of lines or radius of circles
        
        # ---------------------------------------------------------------
        
        # Scale up to the high-res render dimensions
        saliency_resized = cv2.resize(global_saliency, (render_w, render_h), interpolation=cv2.INTER_NEAREST)
        
        # 1. Fetch your patterned overlay choice via the factory function
        pos_pattern_mask = get_pattern_mask(
            pattern_type=POS_PATTERN_STYLE, 
            h=render_h, 
            w=render_w, 
            spacing=POS_PATTERN_SPACING, 
            thickness=POS_PATTERN_THICKNESS
        )
        neg_pattern_mask = get_pattern_mask(
            pattern_type=NEG_PATTERN_STYLE, 
            h=render_h, 
            w=render_w, 
            spacing=NEG_PATTERN_SPACING, 
            thickness=NEG_PATTERN_THICKNESS
        )
        
        # 2. Compute normal continuous alpha magnitude
        alpha_pos = np.abs(saliency_resized)[..., np.newaxis] * 0.6
        alpha_neg = np.abs(saliency_resized)[..., np.newaxis] * 0.8
        
        # Create boolean masks for positive and negative regions
        pos_mask = (saliency_resized > 0)[..., np.newaxis] # Keep positive values mask negatives
        neg_mask = (saliency_resized < 0)[..., np.newaxis] # Keep negative values mask positives
        
        # 3. Apply the pattern modifier mask to the alpha matrix
        alpha_green = alpha_pos * pos_pattern_mask * pos_mask
        alpha_red = alpha_neg * neg_pattern_mask * neg_mask
        total_alpha = alpha_green + alpha_red
        
        # Create solid BGR canvases
        red_canvas = np.zeros_like(frame)
        red_canvas[:] = [255, 0, 0]   
        
        green_canvas = np.zeros_like(frame)
        green_canvas[:] = [0, 255, 0]  
        
        # 4. Blend mathematically using the patterned alpha matrix
        blended = frame * (1.0 - total_alpha)                           
        blended += green_canvas * alpha_green          
        blended += red_canvas * alpha_red

        # Convert back to RGB for video writers like imageio or wandb
        blended_frames.append(blended.astype(np.uint8))
    return blended_frames

def _pattern_squares(h, w, spacing, thickness):
    y = np.arange(h)[:, None] % spacing - (spacing / 2)
    x = np.arange(w)[None, :] % spacing - (spacing / 2)
    mask = (np.abs(y) <= thickness) & (np.abs(x) <= thickness)
    return mask.astype(np.float32)[..., np.newaxis]

def _pattern_circles(h, w, spacing, thickness):
    y = np.arange(h)[:, None] % spacing - (spacing / 2)
    x = np.arange(w)[None, :] % spacing - (spacing / 2)
    mask = (y**2 + x**2) <= thickness**2
    return mask.astype(np.float32)[..., np.newaxis]

def _pattern_rhomboids(h, w, spacing, thickness):
    # Center the coordinates inside each logical 'spacing' box
    y = np.arange(h)[:, None] % spacing - (spacing / 2)
    x = np.arange(w)[None, :] % spacing - (spacing / 2)
    
    # Manhattan distance (|x| + |y| <= thickness) creates a sharp diamond/rhombus
    mask = (np.abs(y) + np.abs(x)) <= thickness
    return mask.astype(np.float32)[..., np.newaxis]

def _pattern_horizontal_lines(h, w, spacing, thickness):
    y_match = np.arange(h) % spacing < thickness
    mask = np.zeros((h, w), dtype=np.float32)
    mask[y_match, :] = 1.0
    return mask[..., np.newaxis]

def _pattern_vertical_lines(h, w, spacing, thickness):
    x_match = np.arange(w) % spacing < thickness
    mask = np.zeros((h, w), dtype=np.float32)
    mask[:, x_match] = 1.0
    return mask[..., np.newaxis]

def _pattern_diagonal_lines(h, w, spacing, thickness):
    y = np.arange(h)[:, None]
    x = np.arange(w)[None, :]
    mask = (y + x) % spacing < thickness
    return mask.astype(np.float32)[..., np.newaxis]

def _pattern_x_lines(h, w, spacing, thickness):
    y = np.arange(h)[:, None]
    x = np.arange(w)[None, :]
    
    # Forward diagonal lines (/)
    diag1 = (y + x) % spacing < thickness
    
    # Backward diagonal lines (\)
    # NumPy handles negative modulo beautifully, so this tiles perfectly
    diag2 = (y - x) % spacing < thickness
    
    # Combine them with a bitwise OR so pixels matching EITHER pattern are kept
    mask = diag1 | diag2
    
    return mask.astype(np.float32)[..., np.newaxis]

def get_pattern_mask(pattern_type, h, w, spacing=16, thickness=3):
    """
    Returns a float32 binary pattern mask of shape (H, W, 1).
    Available styles: 'squares', 'circles', 'rhomboids', 'horizontal', 'vertical', 'diagonal', 'none'
    """
    patterns = {
        "squares": _pattern_squares,
        "circles": _pattern_circles,
        "rhomboids": _pattern_rhomboids,
        "horizontal": _pattern_horizontal_lines,
        "vertical": _pattern_vertical_lines,
        "diagonal": _pattern_diagonal_lines,
        "x_lines": _pattern_x_lines,
        "none": lambda h, w, spacing, thickness: np.ones((h, w, 1), dtype=np.float32)  # No pattern, full alpha
    }
    
    if pattern_type not in patterns:
        raise ValueError(f"Unknown pattern style '{pattern_type}'. Choose from {list(patterns.keys())}")
        
    return patterns[pattern_type](h, w, spacing, thickness)