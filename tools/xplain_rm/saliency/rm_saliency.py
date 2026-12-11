import numpy as np
import torch as th
import torch.nn as nn
from stable_baselines3.common.preprocessing import preprocess_obs
from stable_baselines3.common.utils import obs_as_tensor

from src.utils.enum_types import XplainMethod
from src.utils.xai_utils import fetch_captum_explainer, generate_attribution_map
from tools.xplain_rm.common.env_utils import obs_img_to_model_input, reset_to_seed


def rm_forward_with_grad(policy, obs, last_mems, actions):
    """Reimplements `MLPEnsemble.r_hat()`'s forward pass (same submodules, same weights) without
    the `torch.no_grad()` it wraps its CNN+GRU embedding in — that no_grad is fine for frozen-encoder
    inference, but it kills the gradient path Captum needs to backprop into the input pixels."""
    x = preprocess_obs(obs, policy.observation_space, normalize_images=policy.normalize_images)
    cnn_embs = policy.model_cnn_extractor(x)
    if policy.use_model_rnn:
        mems = policy._get_rnn_embeddings(last_mems, cnn_embs, policy.model_rnns)
        embs = mems[:, -1, :]
    else:
        embs = cnn_embs
    r_hat_all = th.stack([m(embs, actions) for m in policy.ensemble_nn])
    return r_hat_all.mean(dim=0).squeeze(-1)


class RMNetworkWrapper(nn.Module):
    """Matches the `forward(obs, policy_mems, actions)` signature `xai_utils`'s Captum plumbing
    expects, so `fetch_captum_explainer`/`fetch_attribution`/`generate_attribution_map` work
    unmodified for the reward model, not just the policy/value nets they were written for."""

    def __init__(self, r_model):
        super().__init__()
        self.r_model = r_model

    def forward(self, obs_in, policy_mems_in, actions_in):
        return rm_forward_with_grad(self.r_model.policy, obs_in, policy_mems_in, actions_in)


def run_saliency_probe(env, model, r_model, action_source, xai_method_name='saliency',
                        seed=0, max_steps=40):
    """Rolls out `action_source` from a seeded reset, computing a Captum attribution map of the
    RM's reward w.r.t. the input pixels at every step. GradCAM isn't supported here since
    `xai_utils`'s GradCAM helper hardcodes the *policy's* CNN layer path; every other Captum
    method (Saliency, IntegratedGradients, InputXGradient, DeepLift, ...) works directly."""
    single_env, base_env, img = reset_to_seed(env, seed)
    device = model.device
    policy_mems = th.zeros((1, model.policy.gru_layers, model.policy.dim_policy_features), device=device)
    # A reward model with its own memories carries them over the episode; otherwise it reads the policy's
    own_memories = getattr(r_model.policy, 'own_memories', False)
    rm_mems = r_model.policy.init_memories(1, device) if own_memories else None

    wrapper = RMNetworkWrapper(r_model)
    xai_method = XplainMethod.get_enum_xplain_method(xai_method_name)
    xplainer = fetch_captum_explainer(xai_method, wrapper)

    attribution_frames = []
    for t in range(max_steps):
        action = action_source(base_env) if callable(action_source) else int(action_source[t])
        obs_batch = obs_img_to_model_input(img)
        frame = base_env.render()

        attribution = generate_attribution_map(
            obs_batch, rm_mems if own_memories else policy_mems, np.array([action]), env, device, xplainer,
            [frame], xai_method,
        )
        attribution_frames.append(attribution[0])

        with th.no_grad():
            obs_tensor = obs_as_tensor(obs_batch, device)
            _, _, _, next_mems = model.policy.forward(obs_tensor, policy_mems)
            if own_memories:
                rm_mems = r_model.policy.next_memories(obs_tensor, rm_mems)

        img, ext_rew, terminated, truncated, info = single_env.step(action)
        policy_mems = next_mems.detach().clone()
        if terminated or truncated:
            break

    return attribution_frames
