"""MLP feature extractors, used in place of the CNN extractors for vector observations."""
import gymnasium as gym
import numpy as np

from typing import Any, Dict, List, Optional, Tuple, Type
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from src.algo.common_models.cnns import CustomCnnFeaturesExtractor, BatchNormCnnFeaturesExtractor, \
    LayerNormCnnFeaturesExtractor
from src.algo.common_models.mlps import *
from src.utils.enum_types import NormType


def build_latent_mlp(
    inputs_dim: int,
    latents_dim: int,
    activation_fn: Type[nn.Module],
    mlp_norm: NormType,
    mlp_layers: int,
) -> List[nn.Module]:
    # Same layer structure as the latent networks of `PolicyValueOutputHeads`
    modules = [
        nn.Linear(inputs_dim, latents_dim),
        NormType.get_norm_layer_1d(mlp_norm, latents_dim),
        activation_fn(),
    ]
    for _ in range(1, mlp_layers):
        modules += [
            nn.Linear(latents_dim, latents_dim),
            NormType.get_norm_layer_1d(mlp_norm, latents_dim),
            activation_fn(),
        ]
    return modules


class MlpFeaturesExtractor(BaseFeaturesExtractor):
    """
    Counterpart of `CustomCnnFeaturesExtractor` for vector observations
    (e.g. MuJoCo, Box2D and classic control tasks).
    """
    def __init__(self,
                 observation_space: gym.spaces.Box,
                 features_dim: int = 256,
                 activation_fn: Type[nn.Module] = nn.ReLU,
                 model_type: int = 0,
                 norm_type: NormType = NormType.NoNorm,
    ):
        super(MlpFeaturesExtractor, self).__init__(observation_space, features_dim)
        # `model_type` is accepted for compatibility with the CNN kwargs, but unused
        self.model_type = model_type
        self.norm_type = norm_type
        n_inputs = int(np.prod(observation_space.shape))
        self.mlp = nn.Sequential(
            nn.Flatten(),
            *build_latent_mlp(n_inputs, features_dim, activation_fn, norm_type, mlp_layers=2),
        )

    def forward(self, observations: Tensor) -> Tensor:
        return self.mlp(observations)


def get_features_extractor_for_obs(
    observation_space: gym.spaces.Space,
    features_extractor_class: Type[BaseFeaturesExtractor],
    features_extractor_kwargs: Optional[Dict[str, Any]],
) -> Tuple[Type[BaseFeaturesExtractor], Dict[str, Any]]:
    """
    The custom CNN extractors require image observations. For vector observations,
    replace them with an `MlpFeaturesExtractor` using the same normalization type.
    """
    is_cnn_class = isinstance(features_extractor_class, type) and \
        issubclass(features_extractor_class, CustomCnnFeaturesExtractor)
    if len(observation_space.shape) != 1 or not is_cnn_class:
        # Unchanged (same objects) for image observations
        return features_extractor_class, features_extractor_kwargs
    features_extractor_kwargs = dict(features_extractor_kwargs or {})

    if issubclass(features_extractor_class, BatchNormCnnFeaturesExtractor):
        norm_type = NormType.BatchNorm
    elif issubclass(features_extractor_class, LayerNormCnnFeaturesExtractor):
        norm_type = NormType.LayerNorm
    else:
        norm_type = NormType.NoNorm
    features_extractor_kwargs.update(dict(norm_type=norm_type))
    return MlpFeaturesExtractor, features_extractor_kwargs
