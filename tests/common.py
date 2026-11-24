"""Helpers shared by the test modules."""
import warnings

from torch import nn
from minigrid.wrappers import ImgObsWrapper
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv

from src.algo.common_models.cnns import BatchNormCnnFeaturesExtractor, CnnFeaturesExtractor
from src.utils.enum_types import ModelType, NormType

warnings.filterwarnings("ignore")

FEATURES_DIM = 32
MINIGRID_ENV = "MiniGrid-Empty-5x5-v0"
ALL_INT_REW_SOURCES = [
    ModelType.NoModel, ModelType.DEIR, ModelType.AEGIS, ModelType.ICM, ModelType.RND,
    ModelType.NGU, ModelType.NovelD, ModelType.PlainForward, ModelType.PlainInverse, ModelType.StateEntropy,
]


def make_policy_kwargs(int_rew_source=ModelType.NoModel, norm=NormType.BatchNorm, n_envs=2):
    fe_cls = BatchNormCnnFeaturesExtractor if norm == NormType.BatchNorm else CnnFeaturesExtractor
    return dict(
        run_id=0, n_envs=n_envs, activation_fn=nn.ReLU, learning_rate=3e-4, model_learning_rate=3e-4,
        features_extractor_class=fe_cls,
        features_extractor_kwargs=dict(features_dim=FEATURES_DIM, activation_fn=nn.ReLU, model_type=0),
        model_cnn_features_extractor_class=fe_cls,
        model_cnn_features_extractor_kwargs=dict(features_dim=FEATURES_DIM, activation_fn=nn.ReLU, model_type=0),
        optimizer_kwargs=dict(eps=1e-5), model_features_dim=FEATURES_DIM, latents_dim=32, model_latents_dim=32,
        policy_mlp_norm=norm, model_mlp_norm=norm, model_cnn_norm=norm,
        use_model_rnn=1, int_rew_source=int_rew_source, dsc_obs_queue_len=1000, aegis_nov_exp_mem_capacity=100,
    )


def make_minigrid_env(n_envs=2, vec_env_cls=DummyVecEnv):
    return make_vec_env(MINIGRID_ENV, wrapper_class=ImgObsWrapper, vec_env_cls=vec_env_cls, n_envs=n_envs, seed=0)
