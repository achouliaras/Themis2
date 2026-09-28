import copy
import gymnasium as gym
import numpy as np

from gymnasium import spaces

from src.algo.intrinsic_rewards.deir import DiscriminatorModel
from src.algo.intrinsic_rewards.icm import ICMModel
from src.algo.intrinsic_rewards.ngu import NGUModel
from src.algo.intrinsic_rewards.noveld import NovelDModel
from src.algo.intrinsic_rewards.plain_forward import PlainForwardModel
from src.algo.intrinsic_rewards.plain_inverse import PlainInverseModel
from src.algo.intrinsic_rewards.aegis import AEGIS
from src.algo.intrinsic_rewards.rnd import RNDModel
from src.algo.common_models.cnns import CustomCnnFeaturesExtractor, BatchNormCnnFeaturesExtractor, \
    LayerNormCnnFeaturesExtractor
from src.algo.common_models.gru_cell import CustomGRUCell
from src.algo.common_models.mlps import *
from src.algo.ppo_model import PPOModel
from src.utils.common_func import init_module_with_name
from src.utils.enum_types import ModelType, NormType

from stable_baselines3.common.distributions import SquashedDiagGaussianDistribution
from stable_baselines3.common.policies import BasePolicy
from stable_baselines3.common.preprocessing import preprocess_obs
from stable_baselines3.common.torch_layers import NatureCNN, BaseFeaturesExtractor
from stable_baselines3.common.type_aliases import Schedule
from stable_baselines3.common.utils import get_parameters_by_name, polyak_update

from torch.nn import GRUCell

from typing import Dict, Any, List, Union

# Bounds of the log standard deviation of the Gaussian policy (same as SB3's SAC)
LOG_STD_MAX = 2
LOG_STD_MIN = -20

# Intrinsic reward models that do not condition on actions,
# and hence also support continuous action spaces
ACTION_FREE_INT_REW_MODELS = [ModelType.NoModel, ModelType.RND, ModelType.NovelD]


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
    features_extractor_kwargs = dict(features_extractor_kwargs or {})
    is_cnn_class = isinstance(features_extractor_class, type) and \
        issubclass(features_extractor_class, CustomCnnFeaturesExtractor)
    if len(observation_space.shape) != 1 or not is_cnn_class:
        return features_extractor_class, features_extractor_kwargs

    if issubclass(features_extractor_class, BatchNormCnnFeaturesExtractor):
        norm_type = NormType.BatchNorm
    elif issubclass(features_extractor_class, LayerNormCnnFeaturesExtractor):
        norm_type = NormType.LayerNorm
    else:
        norm_type = NormType.NoNorm
    features_extractor_kwargs.update(dict(norm_type=norm_type))
    return MlpFeaturesExtractor, features_extractor_kwargs


class SACActorHead(nn.Module):
    """
    Policy head of SAC: a categorical distribution for discrete action spaces,
    or a tanh-squashed diagonal Gaussian for continuous action spaces.
    """
    def __init__(
        self,
        inputs_dim: int,
        action_space: gym.spaces.Space,
        latents_dim: int = 128,
        activation_fn: Type[nn.Module] = nn.ReLU,
        mlp_norm: NormType = NormType.NoNorm,
        mlp_layers: int = 1,
    ):
        super(SACActorHead, self).__init__()
        self.is_discrete = isinstance(action_space, spaces.Discrete)
        self.latent_pi = nn.Sequential(
            *build_latent_mlp(inputs_dim, latents_dim, activation_fn, mlp_norm, mlp_layers)
        )
        if self.is_discrete:
            self.action_net = nn.Linear(latents_dim, int(action_space.n))
        else:
            action_dim = int(np.prod(action_space.shape))
            self.mu = nn.Linear(latents_dim, action_dim)
            self.log_std = nn.Linear(latents_dim, action_dim)

    def reset_output_layers(self) -> None:
        # Uniform initial policy (discrete) or N(0, 1) before squashing (continuous)
        output_layers = [self.action_net] if self.is_discrete else [self.mu, self.log_std]
        for layer in output_layers:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, features: Tensor) -> Union[Tensor, Tuple[Tensor, Tensor]]:
        latent_pi = self.latent_pi(features)
        if self.is_discrete:
            return self.action_net(latent_pi)
        mean_actions = self.mu(latent_pi)
        log_std = th.clamp(self.log_std(latent_pi), LOG_STD_MIN, LOG_STD_MAX)
        return mean_actions, log_std


class SACCriticHeads(nn.Module):
    """
    Ensemble of Q-networks. For discrete action spaces, each network outputs
    Q(s, .) for all actions; for continuous ones, it takes (s, a) and outputs Q(s, a).
    """
    def __init__(
        self,
        inputs_dim: int,
        action_space: gym.spaces.Space,
        latents_dim: int = 128,
        activation_fn: Type[nn.Module] = nn.ReLU,
        mlp_norm: NormType = NormType.NoNorm,
        mlp_layers: int = 1,
        n_critics: int = 2,
    ):
        super(SACCriticHeads, self).__init__()
        self.is_discrete = isinstance(action_space, spaces.Discrete)
        if self.is_discrete:
            q_inputs_dim = inputs_dim
            q_outputs_dim = int(action_space.n)
        else:
            q_inputs_dim = inputs_dim + int(np.prod(action_space.shape))
            q_outputs_dim = 1
        self.q_networks = nn.ModuleList([
            nn.Sequential(
                *build_latent_mlp(q_inputs_dim, latents_dim, activation_fn, mlp_norm, mlp_layers),
                nn.Linear(latents_dim, q_outputs_dim),
            )
            for _ in range(n_critics)
        ])

    def forward(self, features: Tensor, actions: Optional[Tensor] = None) -> Tuple[Tensor, ...]:
        inputs = features if self.is_discrete else th.cat([features, actions], dim=1)
        return tuple(q_net(inputs) for q_net in self.q_networks)


class SACModel(BasePolicy):
    """
    Soft Actor-Critic policy for both discrete and continuous action spaces.

    The CNN + GRU encoder is the same as `PPOModel`'s and is shared by the actor and
    the critics. It is trained by the critic loss only; the actor receives detached
    features. The target critic keeps its own copy of the encoder.
    """
    def __init__(
        self,
        observation_space: gym.spaces.Space,
        action_space: gym.spaces.Space,
        lr_schedule: Schedule,
        activation_fn: Type[nn.Module] = nn.ReLU,
        learning_rate: float = 3e-4,
        model_learning_rate: float = 3e-4,
        run_id: int = 0,
        n_envs: int = 0,
        use_sde: bool = False,
        n_critics: int = 2,
        features_extractor_class: Type[BaseFeaturesExtractor] = NatureCNN,
        features_extractor_kwargs: Optional[Dict[str, Any]] = None,
        model_cnn_features_extractor_class: Type[BaseFeaturesExtractor] = NatureCNN,
        model_cnn_features_extractor_kwargs: Optional[Dict[str, Any]] = None,
        normalize_images: bool = True,
        optimizer_class: Type[th.optim.Optimizer] = th.optim.Adam,
        optimizer_kwargs: Optional[Dict[str, Any]] = None,
        max_grad_norm: float = 0.5,
        model_features_dim: int = 128,
        latents_dim: int = 128,
        model_latents_dim: int = 128,
        policy_mlp_norm: NormType = NormType.BatchNorm,
        model_mlp_norm: NormType = NormType.BatchNorm,
        model_cnn_norm: NormType = NormType.BatchNorm,
        policy_gru_norm: NormType = NormType.NoNorm,
        model_gru_norm: NormType = NormType.NoNorm,
        use_model_rnn: int = 0,
        model_mlp_layers: int = 1,
        use_status_predictor: int = 0,
        gru_layers: int = 1,
        policy_mlp_layers: int = 1,
        total_timesteps: int = 0,
        pretrain: bool = False,
        n_steps: int = 0,
        int_rew_source: ModelType = ModelType.AEGIS,
        icm_forward_loss_coef: float = 0.2,
        ngu_knn_k: int = 10,
        ngu_dst_momentum: float = -1,
        ngu_use_rnd: int = 0,
        rnd_err_norm: int = 0,
        rnd_err_momentum: float = -1,
        rnd_use_policy_emb: int = 0,
        dsc_obs_queue_len: int = 0,
        log_dsc_verbose: int = 0,
        aegis_nov_exp_mem_capacity: int = 0,
        aegis_knn_k: int = 5,
        aegis_dst_momentum: float = -1,
    ):
        assert not use_sde, "gSDE is not supported by SACModel"
        assert isinstance(action_space, (spaces.Discrete, spaces.Box)), \
            f"SACModel supports Discrete and Box action spaces, got {action_space}"
        if isinstance(observation_space, gym.spaces.Dict):
            observation_space = observation_space["rgb"]

        self.run_id = run_id
        self.n_envs = n_envs
        self.latents_dim = latents_dim
        self.activation_fn = activation_fn
        self.max_grad_norm = max_grad_norm
        self.model_features_dim = model_features_dim
        self.model_latents_dim = model_latents_dim
        self.is_discrete = isinstance(action_space, spaces.Discrete)
        self.action_num = int(action_space.n) if self.is_discrete else int(np.prod(action_space.shape))
        self.n_critics = n_critics
        self.learning_rate = learning_rate
        self.model_learning_rate = model_learning_rate
        self.int_rew_source = int_rew_source
        self.policy_mlp_norm = policy_mlp_norm
        self.model_mlp_norm = model_mlp_norm
        self.model_cnn_norm = model_cnn_norm
        self.policy_gru_norm = policy_gru_norm
        self.model_gru_norm = model_gru_norm
        self.model_mlp_layers = model_mlp_layers
        self.gru_layers = gru_layers
        self.use_status_predictor = use_status_predictor
        self.policy_mlp_layers = policy_mlp_layers
        self.total_timesteps = total_timesteps
        self.pretrain = pretrain
        self.n_steps = n_steps
        self.policy_gru_cell = GRUCell if self.policy_gru_norm == NormType.NoNorm else CustomGRUCell
        self.model_gru_cell = GRUCell if self.model_gru_norm == NormType.NoNorm else CustomGRUCell
        self.use_model_rnn = use_model_rnn
        self.icm_forward_loss_coef = icm_forward_loss_coef
        self.ngu_knn_k = ngu_knn_k
        self.ngu_dst_momentum = ngu_dst_momentum
        self.ngu_use_rnd = ngu_use_rnd
        self.rnd_err_norm = rnd_err_norm
        self.rnd_err_momentum = rnd_err_momentum
        self.rnd_use_policy_emb = rnd_use_policy_emb
        self.dsc_obs_queue_len = dsc_obs_queue_len
        self.log_dsc_verbose = log_dsc_verbose
        self.aegis_nov_exp_mem_capacity = aegis_nov_exp_mem_capacity

        features_extractor_class, features_extractor_kwargs = get_features_extractor_for_obs(
            observation_space, features_extractor_class, features_extractor_kwargs)
        model_cnn_features_extractor_class, model_cnn_features_extractor_kwargs = get_features_extractor_for_obs(
            observation_space, model_cnn_features_extractor_class, model_cnn_features_extractor_kwargs)
        self.model_cnn_features_extractor_class = model_cnn_features_extractor_class
        self.model_cnn_features_extractor_kwargs = model_cnn_features_extractor_kwargs

        self.dim_policy_features = features_extractor_kwargs['features_dim']
        self.dim_model_features = self.model_features_dim

        self.policy_mlp_common_kwargs = dict(
            inputs_dim = self.dim_policy_features,
            action_space = action_space,
            latents_dim = self.latents_dim,
            activation_fn = self.activation_fn,
            mlp_norm = self.policy_mlp_norm,
            mlp_layers = self.policy_mlp_layers,
        )
        self.policy_rnn_kwargs = dict(
            input_size=self.dim_policy_features,
            hidden_size=self.dim_policy_features,
        )
        if self.policy_gru_norm != NormType.NoNorm:
            self.policy_rnn_kwargs.update(dict(
                norm_type=self.policy_gru_norm,
            ))

        super(SACModel, self).__init__(
            observation_space=observation_space,
            action_space=action_space,
            features_extractor_class=features_extractor_class,
            features_extractor_kwargs=features_extractor_kwargs,
            normalize_images=normalize_images,
            optimizer_class=optimizer_class,
            optimizer_kwargs=optimizer_kwargs,
            squash_output=not self.is_discrete,
        )
        self._build(lr_schedule)
        self._init_modules()
        self._build_target_networks()
        self._init_optimizers()
        self._build_int_rew_model(aegis_knn_k, aegis_dst_momentum)

    def _build(self, lr_schedule: Schedule) -> None:
        self.features_extractor = self.make_features_extractor()
        self.features_dim = self.features_extractor.features_dim

        # Build RNNs
        self.policy_rnns = []
        for l in range(self.gru_layers):
            name = f'policy_rnn_layer_{l}'
            setattr(self, name, self.policy_gru_cell(**self.policy_rnn_kwargs))
            self.policy_rnns.append(getattr(self, name))

        # Build actor and critic heads
        self.actor = SACActorHead(**self.policy_mlp_common_kwargs)
        self.critic = SACCriticHeads(**self.policy_mlp_common_kwargs, n_critics=self.n_critics)
        if not self.is_discrete:
            self.action_dist = SquashedDiagGaussianDistribution(self.action_num)

    def _init_modules(self) -> None:
        module_names = {
            self.features_extractor: 'features_extractor',
            self.actor: 'actor',
            self.critic: 'critic',
        }
        for l in range(self.gru_layers):
            name = f'policy_rnn_layer_{l}'
            module = getattr(self, name)
            module_names.update({module: name})

        for module, name in module_names.items():
            init_module_with_name(name, module)

        self.actor.reset_output_layers()

    def _build_target_networks(self) -> None:
        # Target copies of the encoder and critic heads
        self.features_extractor_target = copy.deepcopy(self.features_extractor)
        self.policy_rnns_target = []
        for l in range(self.gru_layers):
            name = f'policy_rnn_target_layer_{l}'
            setattr(self, name, copy.deepcopy(self.policy_rnns[l]))
            self.policy_rnns_target.append(getattr(self, name))
        self.critic_target = copy.deepcopy(self.critic)

        for module in self.critic_target_modules():
            module.train(False)
            for param in module.parameters():
                param.requires_grad = False

    def _init_optimizers(self) -> None:
        self.actor_optimizer = self.optimizer_class(
            self.actor.parameters(),
            lr=self.learning_rate,
            **self.optimizer_kwargs
        )
        self.critic_optimizer = self.optimizer_class(
            self.critic_parameters(),
            lr=self.learning_rate,
            **self.optimizer_kwargs
        )

    def _build_int_rew_model(self, aegis_knn_k: int, aegis_dst_momentum: float) -> None:
        # Build Intrinsic Reward Models (same as in `PPOModel`)
        int_rew_action_space = self.action_space
        if not self.is_discrete:
            if self.int_rew_source not in ACTION_FREE_INT_REW_MODELS:
                raise NotImplementedError(
                    f"{self.int_rew_source} conditions on discrete actions. For continuous action spaces, "
                    f"use one of {[m.name for m in ACTION_FREE_INT_REW_MODELS]}."
                )
            # Action-free models only read `action_space.n` when being constructed
            int_rew_action_space = spaces.Discrete(1)

        int_rew_model_kwargs = dict(
            observation_space=self.observation_space,
            action_space=int_rew_action_space,
            activation_fn=self.activation_fn,
            optimizer_class=self.optimizer_class,
            optimizer_kwargs=self.optimizer_kwargs,
            max_grad_norm=self.max_grad_norm,
            model_learning_rate=self.model_learning_rate,
            model_cnn_features_extractor_class=self.model_cnn_features_extractor_class,
            model_cnn_features_extractor_kwargs=self.model_cnn_features_extractor_kwargs,
            model_features_dim=self.model_features_dim,
            model_latents_dim=self.model_latents_dim,
            model_mlp_norm=self.model_mlp_norm,
            model_cnn_norm=self.model_cnn_norm,
            model_gru_norm=self.model_gru_norm,
            use_model_rnn=self.use_model_rnn,
            model_mlp_layers=self.model_mlp_layers,
            gru_layers=self.gru_layers,
            use_status_predictor=self.use_status_predictor,
        )

        if self.int_rew_source in [ModelType.AEGIS, ModelType.AEGIS_alt, ModelType.AEGIS_global_only, ModelType.AEGIS_local_only]:
            self.int_rew_model = AEGIS(
                aegis_nem_capacity=self.aegis_nov_exp_mem_capacity,
                **int_rew_model_kwargs,
                obs_rng=np.random.default_rng(seed=self.run_id + 131),
                lmdp_obs_queue_len=self.dsc_obs_queue_len,
                log_lmdp_verbose=self.log_dsc_verbose,
                aegis_knn_k=aegis_knn_k,
                aegis_dst_momentum= aegis_dst_momentum,
            )
        if self.int_rew_source in [ModelType.DEIR, ModelType.PlainDiscriminator]:
            self.int_rew_model = DiscriminatorModel(
                **int_rew_model_kwargs,
                obs_rng=np.random.default_rng(seed=self.run_id + 131),
                dsc_obs_queue_len=self.dsc_obs_queue_len,
                log_dsc_verbose=self.log_dsc_verbose,
            )
        if self.int_rew_source == ModelType.ICM:
            self.int_rew_model = ICMModel(
                icm_forward_loss_coef=self.icm_forward_loss_coef,
                **int_rew_model_kwargs,
            )
        if self.int_rew_source == ModelType.PlainForward:
            self.int_rew_model = PlainForwardModel(
                **int_rew_model_kwargs,
            )
        if self.int_rew_source == ModelType.PlainInverse:
            self.int_rew_model = PlainInverseModel(
                **int_rew_model_kwargs,
            )
        if self.int_rew_source == ModelType.RND:
            self.int_rew_model = RNDModel(
                **int_rew_model_kwargs,
                rnd_err_norm=self.rnd_err_norm,
                rnd_err_momentum=self.rnd_err_momentum,
                rnd_use_policy_emb=self.rnd_use_policy_emb,
                policy_cnn=self.features_extractor,
                policy_rnns=self.policy_rnns,
            )
        if self.int_rew_source == ModelType.NGU:
            self.int_rew_model = NGUModel(
                **int_rew_model_kwargs,
                ngu_knn_k=self.ngu_knn_k,
                ngu_dst_momentum=self.ngu_dst_momentum,
                ngu_use_rnd=self.ngu_use_rnd,
                rnd_err_norm=self.rnd_err_norm,
                rnd_err_momentum=self.rnd_err_momentum,
                rnd_use_policy_emb=self.rnd_use_policy_emb,
                policy_cnn=self.features_extractor,
                policy_rnns=self.policy_rnns,
            )
        if self.int_rew_source == ModelType.NovelD:
            self.int_rew_model = NovelDModel(
                **int_rew_model_kwargs,
                rnd_err_norm=self.rnd_err_norm,
                rnd_err_momentum=self.rnd_err_momentum,
                rnd_use_policy_emb=self.rnd_use_policy_emb,
                policy_cnn=self.features_extractor,
                policy_rnns=self.policy_rnns,
            )

    def critic_modules(self) -> List[nn.Module]:
        return [self.features_extractor, *self.policy_rnns, self.critic]

    def critic_target_modules(self) -> List[nn.Module]:
        return [self.features_extractor_target, *self.policy_rnns_target, self.critic_target]

    def critic_parameters(self) -> List[nn.Parameter]:
        return [param for module in self.critic_modules() for param in module.parameters()]

    def train(self, mode: bool = True) -> "SACModel":
        super(SACModel, self).train(mode)
        # Target networks are only used for inference
        if hasattr(self, 'critic_target'):
            for module in self.critic_target_modules():
                module.train(False)
        return self

    def update_target_networks(self, tau: float) -> None:
        with th.no_grad():
            for online, target in zip(self.critic_modules(), self.critic_target_modules()):
                polyak_update(online.parameters(), target.parameters(), tau)
                # Copy running stats of normalization layers (as in SB3's SAC)
                polyak_update(
                    get_parameters_by_name(online, ["running_"]),
                    get_parameters_by_name(target, ["running_"]),
                    1.0,
                )

    # Same GRU unrolling as the PPO policy
    _get_rnn_embeddings = PPOModel._get_rnn_embeddings

    def extract_features(self, obs: Tensor, mem: Tensor, target: bool = False) -> Tuple[Tensor, Tensor]:
        obs = preprocess_obs(obs, self.observation_space, normalize_images=self.normalize_images)
        if target:
            features_extractor, policy_rnns = self.features_extractor_target, self.policy_rnns_target
        else:
            features_extractor, policy_rnns = self.features_extractor, self.policy_rnns
        curr_features = features_extractor(obs)
        memories = self._get_rnn_embeddings(mem, curr_features, policy_rnns)
        features = memories[:, -1, :]
        return features, memories

    def action_probs(self, features: Tensor) -> Tuple[Tensor, Tensor]:
        # Discrete action spaces: probabilities and log-probabilities of all actions
        log_probs = F.log_softmax(self.actor(features), dim=-1)
        return log_probs.exp(), log_probs

    def action_log_prob(self, features: Tensor) -> Tuple[Tensor, Tensor]:
        # Continuous action spaces: reparameterized actions in [-1, 1] and their log-probabilities
        mean_actions, log_std = self.actor(features)
        return self.action_dist.log_prob_from_params(mean_actions, log_std)

    def q_values(self, features: Tensor, actions: Optional[Tensor] = None, target: bool = False) -> Tuple[Tensor, ...]:
        critic = self.critic_target if target else self.critic
        return critic(features, actions)

    def min_q_values(self, features: Tensor, actions: Optional[Tensor] = None, target: bool = False) -> Tensor:
        return th.min(th.stack(self.q_values(features, actions, target), dim=0), dim=0)[0]

    def forward(self, obs: Tensor, mem: Tensor, deterministic: bool = False) \
            -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """
        Same interface as `PPOModel.forward`. The returned values are the expected
        Q-values under the current policy (without the entropy bonus).
        Continuous actions are returned in [-1, 1], see `unscale_action`.
        """
        features, memories = self.extract_features(obs, mem)
        if self.is_discrete:
            probs, log_probs = self.action_probs(features)
            if deterministic:
                actions = th.argmax(probs, dim=-1)
            else:
                actions = th.distributions.Categorical(probs=probs).sample()
            log_prob = log_probs.gather(1, actions.view(-1, 1)).flatten()
            values = (probs * self.min_q_values(features)).sum(dim=-1, keepdim=True)
        else:
            mean_actions, log_std = self.actor(features)
            if deterministic:
                actions = self.action_dist.actions_from_params(mean_actions, log_std, deterministic=True)
                log_prob = self.action_dist.log_prob(actions)
            else:
                actions, log_prob = self.action_dist.log_prob_from_params(mean_actions, log_std)
            values = self.min_q_values(features, actions)
        return actions, values, log_prob, memories

    def _predict(self, observation: Tensor, deterministic: bool = False) -> Tensor:
        # Stateless prediction (used by SB3's `predict`): starts from empty GRU memories
        mem = th.zeros(observation.shape[0], self.gru_layers, self.dim_policy_features, device=observation.device)
        actions, _, _, _ = self.forward(observation, mem, deterministic=deterministic)
        return actions
