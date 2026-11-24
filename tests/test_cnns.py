"""The CNN encoders (src/algo/common_models/cnns.py), here IMPALA (model_type=2)."""
import gymnasium as gym
import numpy as np
import pytest
import torch as th
from torch import nn

from src.algo.common_models.cnns import (BatchNormCnnFeaturesExtractor, CnnFeaturesExtractor,
                                         LayerNormCnnFeaturesExtractor)
from tests.common import FEATURES_DIM, make_minigrid_env, make_policy_kwargs
from tests.test_ppo import make_trainer as make_ppo_trainer

EXTRACTORS = [BatchNormCnnFeaturesExtractor, LayerNormCnnFeaturesExtractor, CnnFeaturesExtractor]


def impala(extractor_class, size, channels=3):
    space = gym.spaces.Box(0, 255, (channels, size, size), np.uint8)
    return extractor_class(space, features_dim=FEATURES_DIM, model_type=2)


@pytest.mark.parametrize("extractor_class", EXTRACTORS, ids=lambda cls: cls.__name__)
@pytest.mark.parametrize("size", [7, 64, 84, 96])
def test_impala_builds_and_runs_at_any_size_with_any_norm(extractor_class, size):
    extractor = impala(extractor_class, size)
    obs = th.randint(0, 256, (4, 3, size, size)).float()
    assert extractor(obs).shape == (4, FEATURES_DIM)
    extractor.eval()
    assert extractor(obs[:1]).shape == (1, FEATURES_DIM)


@pytest.mark.parametrize("size, sides", [(7, [7, 4, 2, 1]), (64, [64, 32, 16, 8]), (84, [84, 42, 21, 11])])
def test_impala_layer_norms_have_the_side_of_each_block(size, sides):
    # 7 and 64 keep the sizes they had when hard-coded, so their checkpoints still load
    extractor = impala(LayerNormCnnFeaturesExtractor, size)
    prep_sides = [block[0].normalized_shape[-1] for block in extractor.impala_conv_sequences[::3]]
    res_sides = [block[0].normalized_shape[-1] for block in extractor.impala_conv_sequences[1::3]]
    assert prep_sides == sides[:3] and res_sides == sides[1:]
    assert extractor.impala_flattern[1].normalized_shape[0] == 32 * sides[-1] ** 2


def test_ppo_trains_an_impala_agent_with_batch_norm_on_minigrid():
    env = make_minigrid_env()
    policy_kwargs = make_policy_kwargs()
    policy_kwargs['features_extractor_kwargs'] = dict(features_dim=FEATURES_DIM, activation_fn=nn.ReLU, model_type=2)
    try:
        model = make_ppo_trainer(env, policy_kwargs=policy_kwargs)
        assert isinstance(model.policy.features_extractor, BatchNormCnnFeaturesExtractor)
        model.learn(total_timesteps=64)
        assert model.num_timesteps >= 64
    finally:
        env.close()
