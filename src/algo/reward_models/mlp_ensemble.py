import contextlib
from typing import Type, Tuple, Optional, Dict, Any, List
from src.algo.reward_models.base_reward_model import BaseRewardModel
from gymnasium import spaces

import numpy as np
import torch as th
from torch import Tensor, nn
import torch.nn.functional as F
from stable_baselines3.common.preprocessing import get_flattened_obs_dim, preprocess_obs
from stable_baselines3.common.torch_layers import NatureCNN, BaseFeaturesExtractor
from stable_baselines3.common.utils import obs_as_tensor
from src.utils.common_func import init_module_with_name
from src.utils.enum_types import NormType
from src.algo.reward_models.mlps import MemberEncoder, RewardMemberModel

# The design of the ensemble (the first of each is the default, every reward model before them):
#   encoder        one CNN + GRU for all the members, one per member, or none (an MLP per member on the flattened
#                  observation and the action, as B-Pref)
#   member data    one batch for all the members, or each member's own: all the pairs in its own order (B-Pref's
#                  permutations) or |D| pairs drawn with replacement once per training call (the data sampling of
#                  Christiano et al.; they also normalise each predictor before averaging, while `_mean_reward` does not)
#   loss           one BCE on the members' mean return, or the mean or (as B-Pref) the sum of the members' BCEs
#   member update  one optimizer step after all the members' losses, or one after each member's, in a fixed order or
#                  in a new random order at every batch
RM_ENCODERS = ("shared", "separate", "none")
RM_MEMBER_DATA = ("same", "shuffled", "bootstrap")
RM_LOSSES = ("mean_return", "member_mean", "member_sum")
RM_UPDATES = ("joint", "sequential", "sequential_random")
# The adaptive L2 coefficient (--rm_l2_adapt): the band of validation / training loss that Christiano et al. (2017)
# keep it in, and the factor of one change (after each epoch)
L2_RATIO_LOW, L2_RATIO_HIGH = 1.1, 1.5
L2_ADAPT_FACTOR = 1.5
# How far the adapted coefficient can go from its starting value, either way (times or divided by)
L2_ADAPT_RANGE = 100.0


def check_regularisation(dropout: float = 0.0, l2: float = 0.0, l2_adapt: bool = False) -> None:
    """Raises for a regularisation of the reward model that cannot work."""
    if not 0 <= dropout < 1:
        raise ValueError(f"--rm_dropout must be in [0, 1), not {dropout}")
    if l2 < 0:
        raise ValueError(f"--rm_l2 must be at least 0, not {l2}")
    if l2_adapt and l2 <= 0:
        raise ValueError("--rm_l2_adapt=1 adapts the L2 coefficient by factors, from --rm_l2: give it a starting "
                         "value above 0 (e.g. 1e-4)")


def check_ensemble_design(encoder: str = "shared", member_data: str = "same", loss: str = "mean_return",
                          update: str = "joint", own_memories: bool = False, transition: bool = False) -> None:
    """Raises for a design of the ensemble that it does not have or that does not go together."""
    for name, value, choices in (("encoder", encoder, RM_ENCODERS), ("member data", member_data, RM_MEMBER_DATA),
                                 ("loss", loss, RM_LOSSES), ("update", update, RM_UPDATES)):
        if value not in choices:
            raise ValueError(f"Unknown reward model {name} '{value}': one of {', '.join(choices)}")
    if loss == "mean_return" and member_data != "same":
        raise ValueError(f"--rm_member_data={member_data} gives each member its own batches, but --rm_loss=mean_return "
                         f"is one loss on the members' mean return: use --rm_loss=member_mean or member_sum")
    if loss == "mean_return" and update != "joint":
        raise ValueError(f"--rm_update={update} updates after each member's loss, but --rm_loss=mean_return is one loss "
                         f"on the members' mean return: use --rm_loss=member_mean or member_sum")
    if encoder == "none" and (own_memories or transition):
        raise ValueError("--rm_encoder=none has no GRU to carry --rm_own_memories=1 and no CNN features for "
                         "--rm_transition=1: it reads each step's raw observation and action. Drop them, or use "
                         "another --rm_encoder")


class MLPEnsemble(BaseRewardModel):
    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Space,
        activation_fn: Type[nn.Module] = nn.ReLU,
        normalize_images: bool = True,
        optimizer_class: Type[th.optim.Optimizer] = th.optim.Adam,
        optimizer_kwargs: Optional[Dict[str, Any]] = None,
        max_grad_norm: float = 0.5,
        model_learning_rate: float = 3e-4,
        model_cnn_features_extractor_class: Type[BaseFeaturesExtractor] = NatureCNN,
        model_cnn_features_extractor_kwargs: Optional[Dict[str, Any]] = None,
        model_features_dim: int = 256,
        model_latents_dim: int = 256,
        model_mlp_norm: NormType = NormType.BatchNorm,
        model_cnn_norm: NormType = NormType.BatchNorm,
        model_gru_norm: NormType = NormType.NoNorm,
        use_model_rnn: int = 0,
        model_mlp_layers: int = 1,
        gru_layers: int = 1,
        # Method-specific params
        ensemble_size: int = 3,
        own_memories: bool = False,
        transition: bool = False,
        member_loss: bool = False,
        member_sum: bool = False,
        encoder: str = "shared",
        member_data: str = "same",
        member_update: str = "joint",
        blank_rows: Optional[List[int]] = None,
        dropout: float = 0.0,
        l2: float = 0.0,
        l2_adapt: bool = False,
    ):
        super().__init__(observation_space, action_space, activation_fn, normalize_images,
            optimizer_class, optimizer_kwargs, max_grad_norm, model_learning_rate,
            model_cnn_features_extractor_class, model_cnn_features_extractor_kwargs,
            model_features_dim, model_latents_dim, model_mlp_norm, model_cnn_norm,
            model_gru_norm, use_model_rnn, model_mlp_layers, gru_layers)
        self.ensemble_size = ensemble_size
        # The rows of the frame (first, row after the last) that the model does not see: the score area of an Atari
        # game (--rm_blank_score), set to zero in every input (`_preprocess_obs`)
        if blank_rows is not None:
            shape = self.observation_space.shape
            if len(shape) != 3 or not 0 <= blank_rows[0] < blank_rows[1] <= shape[1]:
                raise ValueError(f"The blank rows {list(blank_rows)} need image observations (channels, rows, "
                                 f"columns) with those rows, not observations of shape {shape}")
        self.blank_rows = None if blank_rows is None else [int(row) for row in blank_rows]
        # Regularisation against learning the labelled pairs by heart (Christiano et al., 2017): dropout on the
        # features that each member reads, in training only (`r_hat_members`), and an L2 penalty l2 * ||w||^2 on the
        # weights (not the biases nor the normalisation layers' parameters), added to the gradients of every step
        # (`_gradient_step`). With l2_adapt, the trainer adapts the coefficient after each epoch so that the
        # validation loss stays between 1.1 and 1.5 times the training loss (`adapt_l2`), within L2_ADAPT_RANGE of
        # `l2`; it starts from `l2` again whenever the model is built or loaded
        check_regularisation(dropout, l2, l2_adapt)
        self.dropout = float(dropout)
        self.l2 = float(l2)
        self.l2_start = float(l2)
        self.l2_adapt = bool(l2_adapt)
        member_sum = bool(member_sum)
        design_loss = "member_sum" if member_sum else "member_mean" if member_loss else "mean_return"
        check_ensemble_design(encoder, member_data, design_loss, member_update, own_memories, transition)
        self.encoder = encoder
        self.member_data = member_data
        self.member_update = member_update
        if encoder == "none":
            # No GRU, whatever --use_model_rnn says (its default is on): the agent's memories are not read
            self.use_model_rnn = 0
        # With its own memories, the reward model's GRU runs over each trajectory from zero memories at the episode
        # start (`rm_memories_of_trajectories`, `r_hat_and_memories`), instead of taking the RL agent's memories
        if own_memories and not use_model_rnn:
            raise ValueError("A reward model with its own memories needs use_model_rnn=1")
        self.own_memories = bool(own_memories)
        # A transition-aware reward model also reads how each step changed the observation: the change of the CNN
        # features, delta = cnn(next_obs) - cnn(curr_obs), through extra first-layer columns U of each member that
        # start at zero (r = f(W z + V a + U delta), z the embedding of `curr_obs`), see `RewardMemberModel`
        self.transition = bool(transition)
        # With member_loss, each member is trained on its own preference loss (as B-Pref's ensemble; the loss is the
        # mean of the members'), instead of one loss on the members' mean return, which fits only their mean
        # (member_loss stays set with member_sum, so that all that reads it treats both alike)
        self.member_loss = bool(member_loss) or member_sum
        # With member_sum, the loss is the sum of the members' (as B-Pref's ensemble), not their mean
        self.member_sum = member_sum

        self._build()
        self._init_modules()
        # After `_init_modules`, which draws every layer's weights
        self._zero_transition_weights()
        self._init_optimizers()


    def _build(self) -> None:
        # Build CNN and RNN
        if self.encoder == "shared":
            super()._build()
        elif self.encoder == "separate":
            self.member_encoders = nn.ModuleList()
            for _ in range(self.ensemble_size):
                rnns = [self.model_gru_cell(**self.model_rnn_kwargs) for _ in range(self.gru_layers)] \
                    if self.use_model_rnn else []
                self.member_encoders.append(MemberEncoder(self._new_cnn(), rnns))
        # Without an encoder, each member reads the flattened observation in place of the embedding
        member_inputs = get_flattened_obs_dim(self.observation_space) if self.encoder == "none" \
            else self.model_features_dim

        self.ensemble_nn = nn.ModuleList()
        for i in range(self.ensemble_size):
            member = RewardMemberModel(
                model_features_dim=member_inputs,
                model_latents_dim=self.model_latents_dim,
                activation_fn=self.activation_fn,
                action_num=self.action_num,
                model_mlp_norm=self.model_mlp_norm,
                model_mlp_layers=self.model_mlp_layers,
                transition_dim=self.model_features_dim if self.transition else 0,
                action_space=self.action_space,
            )
            self.ensemble_nn.append(member)

    def _init_modules(self) -> None:
        if self.encoder == "shared":
            return super()._init_modules()
        # The name seeds a module's weights (`init_module_with_name`): each encoder has its own
        encoders = self.member_encoders if self.encoder == "separate" else []
        module_names = {encoder.cnn: f'model_cnn_extractor_{k}' for k, encoder in enumerate(encoders)}
        module_names.update({member: f'model_mlp_{i}' for i, member in enumerate(self.ensemble_nn)})
        for k, encoder in enumerate(encoders):
            module_names.update({rnn: f'model_rnn_layer_{l}_{k}' for l, rnn in enumerate(encoder.rnns)})
        for module, name in module_names.items():
            init_module_with_name(name, module)

    def _encoders(self) -> List[Tuple[nn.Module, List[nn.Module]]]:
        # The CNN and GRU layers of each encoder: one shared, one per member, or none
        if self.encoder == "shared":
            return [(self.model_cnn_extractor, self.model_rnns)]
        if self.encoder == "separate":
            return [(encoder.cnn, encoder.rnns) for encoder in self.member_encoders]
        return []

    def _encoder_of(self, member: Optional[int]) -> Tuple[nn.Module, List[nn.Module]]:
        # The CNN and GRU layers that a member reads (any member, with a shared encoder)
        if self.encoder == "separate":
            return self._encoders()[member]
        return self._encoders()[0]

    def _zero_transition_weights(self) -> None:
        for member in self.ensemble_nn:
            if member.transition_dim:
                member.zero_transition_weights()

    def init_encoder_from_rl_policy(self, rl_policy) -> None:
        for cnn, rnns in self._encoders():
            cnn.load_state_dict(rl_policy.features_extractor.state_dict())
            if self.use_model_rnn:
                for i, module in enumerate(rnns):
                    rnns[i].load_state_dict(rl_policy.policy_rnns[i].state_dict())

    @staticmethod
    def _rl_heads(rl_policy, source: str) -> Tuple[nn.Sequential, Optional[nn.Linear]]:
        # Hidden layers of the RL agent's policy or value network, and its output layer when it has a single output
        if hasattr(rl_policy, 'mlp_extractor'):  # PPO
            if source == 'policy':
                return rl_policy.mlp_extractor.policy_latent_nn, None
            return rl_policy.mlp_extractor.value_latent_nn, rl_policy.value_net
        # SAC: the policy is the actor, and the value network is the first critic
        if source == 'policy':
            return rl_policy.actor.latent_pi, None
        q_network = rl_policy.critic.q_networks[0]
        output_layer = q_network[-1] if q_network[-1].out_features == 1 else None  # Q(s, .) of discrete actions: no
        return q_network[:-1], output_layer

    def init_from_rl_model(self, rl_policy, source: str) -> None:
        """
        Starts the reward model from a trained RL agent ('jump-starting' the RM, as RMs for LLMs start from the
        policy model): the encoder (CNN and GRU, or the CNN when neither has a GRU) of the agent, and the hidden layers
        of its policy or value network (`source`) in every ensemble member. With 'value', the output layer is the
        value head too where it has a single output (PPO's V(s); SAC's Q(s, a) of continuous actions), so that each
        member starts from that value plus the action term of its first layer, which keeps its own random
        initialisation (otherwise identical members would get identical gradients and stay identical). The
        encoder is frozen (with separate encoders, all of them, each a copy of the agent's). The transition columns of a
        transition-aware model stay at zero, so that its members start as without them.
        """
        if source not in ('policy', 'value'):
            raise ValueError(f"Unknown RL model to start the reward model from: '{source}' (expected 'policy' or 'value')")
        if self.encoder == "none":
            raise ValueError("--rm_encoder=none has no encoder to start from the RL agent: the agent's layers take the "
                             "outputs of its GRU, not raw observations")
        if not self.use_model_rnn and getattr(rl_policy, 'use_policy_rnn', 1):
            raise ValueError("Starting the reward model from the RL agent needs use_model_rnn=1: the agent's policy and "
                             "value layers take the outputs of its GRU, not its CNN features")
        self.init_encoder_from_rl_policy(rl_policy)
        self.freeze_encoders()
        rl_hidden, rl_output = self._rl_heads(rl_policy, source)
        for member in self.ensemble_nn:
            member_hidden, member_output = member.nn[:-1], member.nn[-1]
            if len(member_hidden) != len(rl_hidden):
                raise ValueError(f"The reward model's members have {len(member_hidden)} hidden modules and the RL "
                                 f"agent's {source} network {len(rl_hidden)} (they need the same mlp layers and norm)")
            for i, (rm_module, rl_module) in enumerate(zip(member_hidden, rl_hidden)):
                if type(rm_module) is not type(rl_module):
                    raise ValueError(f"Module {i} of the reward model's members is a {type(rm_module).__name__}, "
                                     f"but a {type(rl_module).__name__} in the RL agent's {source} network")
                with th.no_grad():
                    if i == 0:
                        # The first layer also takes the action (one-hot, or the vector of continuous ones) after the
                        # features. So does the Q-network of SAC with continuous actions: only its feature columns
                        # are copied, as the members' action columns keep their own initialisation
                        n_features = rm_module.in_features - self.action_num
                        if rm_module.out_features != rl_module.out_features \
                                or rl_module.in_features not in (n_features, rm_module.in_features):
                            raise ValueError(f"The first layer of the reward model's members has shape "
                                             f"{tuple(rm_module.weight.shape)}, which does not match the RL agent's "
                                             f"{tuple(rl_module.weight.shape)} plus {self.action_num} actions")
                        rm_module.weight[:, :n_features].copy_(rl_module.weight[:, :n_features])
                        rm_module.bias.copy_(rl_module.bias)
                    else:
                        rm_module.load_state_dict(rl_module.state_dict())
            if rl_output is not None:
                member_output.load_state_dict(rl_output.state_dict())
        self._zero_transition_weights()
    
    def train(self, mode: bool = True) -> "MLPEnsemble":
        super().train(mode)
        if getattr(self, '_encoders_frozen', False):
            # A frozen encoder also keeps the statistics of its normalisation layers (in train mode, BatchNorm would
            # normalise with each batch's statistics and overwrite the running ones)
            for cnn, rnns in self._encoders():
                cnn.eval()
                if self.use_model_rnn:
                    for rnn in rnns:
                        rnn.eval()
        return self

    def freeze_encoders(self) -> None:
        self._encoders_frozen = True
        self.train(self.training)
        for cnn, rnns in self._encoders():
            # Freeze the CNN encoder weights
            for param in cnn.parameters():
                param.requires_grad = False

            # Freeze the RNN weights (if applicable)
            if self.use_model_rnn:
                for rnn in rnns:
                    for param in rnn.parameters():
                        param.requires_grad = False
            
    
    @property
    def encoder_frozen(self) -> bool:
        # Frozen when copied from the RL agent (`init_from_rl_model`); otherwise trained with the reward model
        return getattr(self, '_encoders_frozen', False)

    def _encoder_grad_context(self):
        return th.no_grad() if self.encoder_frozen else contextlib.nullcontext()

    def _get_embedding(self, 
        curr_obs: Tensor, 
        last_mems: Optional[Tensor] = None, 
        device: Optional[th.device] = None
    ) -> Tensor:
        return self._embed(curr_obs, last_mems, device)[:3]

    def _embed(self,
        curr_obs: Tensor,
        last_mems: Optional[Tensor] = None,
        device: Optional[th.device] = None,
        next_obs: Optional[Tensor] = None,
        next_valid: Optional[Tensor] = None,
        with_deltas: bool = False,
        member: Optional[int] = None,
    ):
        """
        The CNN embeddings of `curr_obs`, the GRU's output after them and the memories after the step (both None
        without RNN), and with `with_deltas` the change of the CNN features over each step (else None), see
        `_get_cnn_embeddings_and_deltas`. With separate encoders, those of `member`. Without an encoder, the
        flattened observations take the place of the CNN embeddings.
        """
        if not isinstance(curr_obs, Tensor):
            curr_obs = obs_as_tensor(curr_obs, device)
        if self.encoder == "none":
            obs = self._preprocess_obs(curr_obs)
            return obs.flatten(start_dim=1), None, None, None

        cnn, rnns = self._encoder_of(member)
        deltas = None
        with self._encoder_grad_context():
            # Get CNN embeddings
            if with_deltas:
                curr_cnn_embs, deltas = self._get_cnn_embeddings_and_deltas(curr_obs, next_obs, next_valid, cnn)
            else:
                curr_cnn_embs = self._get_cnn_embeddings(curr_obs, cnn)

        # If RNN enabled
        if self.use_model_rnn:
            with self._encoder_grad_context():
                curr_mems = self._get_rnn_embeddings(self._memories_of(last_mems, member), curr_cnn_embs, rnns)
                # curr_rnn_embs = th.squeeze(curr_mems[:, -1, :]) # Worked for training, but not for evaluation with batch size 1
                curr_rnn_embs = curr_mems[:, -1, :]
            return curr_cnn_embs, curr_rnn_embs, curr_mems, deltas

        # If RNN disabled
        return curr_cnn_embs, None, None, deltas

    @staticmethod
    def _memories_of(last_mems: Optional[Tensor], member: Optional[int]) -> Optional[Tensor]:
        # Separate encoders with their own memories carry them per member, [n, members, layers, dim]; the agent's
        # memories, [n, layers, dim], go to every member
        return last_mems[:, member] if last_mems is not None and last_mems.dim() == 4 else last_mems

    def _get_cnn_embeddings_and_deltas(self, curr_obs: Tensor, next_obs: Optional[Tensor],
                                       next_valid: Optional[Tensor],
                                       cnn: Optional[nn.Module] = None) -> Tuple[Tensor, Tensor]:
        """
        The CNN embeddings of `curr_obs`, and the change of the CNN features over each step, cnn(next_obs) -
        cnn(curr_obs), which is 0 where `next_valid` is False: where the next observation is not the step's outcome
        but the reset observation of the next episode (VecEnvs reset an episode the env ended, and the recorded clips
        keep that observation after a success). The observations go through the CNN together, so that in train mode
        they are normalised with the same batch statistics (and an unchanged observation changes nothing).
        """
        if next_obs is None:
            raise ValueError("A transition-aware reward model needs the next observation of each step (next_obs)")
        n_steps = curr_obs.shape[0]
        if not isinstance(next_obs, Tensor):
            next_obs = obs_as_tensor(next_obs, curr_obs.device)
        next_obs = next_obs.to(curr_obs.device)
        if next_valid is None:
            next_valid = th.ones(n_steps, dtype=th.bool, device=curr_obs.device)
        else:
            next_valid = th.as_tensor(next_valid, device=curr_obs.device).to(th.bool).reshape(n_steps)
        # (in float: preprocess_obs gives a float CNN input whatever the observations' dtype)
        cnn_embs = self._get_cnn_embeddings(th.cat([curr_obs.float(), next_obs[next_valid].float()], dim=0), cnn)
        curr_cnn_embs = cnn_embs[:n_steps]
        deltas = th.zeros_like(curr_cnn_embs)
        deltas[next_valid] = cnn_embs[n_steps:] - curr_cnn_embs[next_valid]
        return curr_cnn_embs, deltas


    def r_hat(self, curr_obs: Tensor, curr_act: Tensor, last_mems: Optional[Tensor] = None, get_disagreement: bool = False,
              next_obs: Optional[Tensor] = None, next_valid: Optional[Tensor] = None) -> Tensor:
        # Return the average rewards from all ensemble members for a single (obs, act) pair. 
        # If get_disagreement is True, also return the variance across members as an uncertainty measure.
        # `last_mems`: the memories before this step (the RL agent's, or the RM's own with `own_memories`)
        # `next_obs`, `next_valid`: the observation after the step, and whether it is the step's outcome (False where
        # an episode ended and the VecEnv returned the next episode's reset observation); a transition-aware reward
        # model needs them, others ignore them
        return self._mean_reward(self.r_hat_members(curr_obs, curr_act, last_mems, next_obs, next_valid),
                                 get_disagreement)

    def r_hat_and_memories(self, curr_obs: Tensor, curr_act: Tensor, last_rm_mems: Tensor,
                           next_obs: Optional[Tensor] = None,
                           next_valid: Optional[Tensor] = None, get_disagreement: bool = False) -> Tuple[Tensor, Tensor]:
        """Rewards of one step of a reward model with its own memories, and its memories after the step (with
        `get_disagreement`, the rewards are (r_hat, disagreement) as in `r_hat`). With separate encoders, each member
        has its own memories: [n, members, layers, dim]."""
        if self.encoder == "separate":
            embedded = [self._embed(curr_obs, last_rm_mems, next_obs=next_obs, next_valid=next_valid,
                                    with_deltas=self.transition, member=k) for k in range(self.ensemble_size)]
            r_hat_all = th.stack([m(embs[1], curr_act, embs[3]) for m, embs in zip(self.ensemble_nn, embedded)])
            return self._mean_reward(r_hat_all, get_disagreement), th.stack([embs[2] for embs in embedded], dim=1)
        _, curr_rnn_embs, curr_mems, deltas = self._embed(curr_obs, last_rm_mems, next_obs=next_obs,
                                                          next_valid=next_valid, with_deltas=self.transition)
        r_hat_all = th.stack([m(curr_rnn_embs, curr_act, deltas) for m in self.ensemble_nn])
        return self._mean_reward(r_hat_all, get_disagreement), curr_mems

    def next_memories(self, curr_obs: Tensor, last_mems: Tensor) -> Tensor:
        """The reward model's own memories after a step (from those before it)."""
        if self.encoder == "separate":
            return th.stack([self._embed(curr_obs, last_mems, member=k)[2] for k in range(self.ensemble_size)], dim=1)
        return self._get_embedding(curr_obs, last_mems)[2]

    def init_memories(self, n: int, device: th.device, member: Optional[int] = None) -> Tensor:
        # The reward model's own memories at the start of an episode (with separate encoders, one set per member,
        # unless they are those of `member`)
        members = (self.ensemble_size,) if self.encoder == "separate" and member is None else ()
        return th.zeros((n, *members, self.gru_layers, self.model_features_dim), dtype=th.float32, device=device)

    def rm_memories_of_trajectories(self, curr_obs: Tensor, valid: Tensor, member: Optional[int] = None) -> Tensor:
        """
        Memories of the reward model's own GRU before each step of padded trajectories [batch, steps, ...] that start
        at the beginning of an episode (`valid`: [batch, steps], False for the padding at the end): [batch, steps,
        gru_layers, model_features_dim]. Unless the encoder is frozen, gradients flow through the whole unroll.
        With separate encoders: those of `member`, otherwise [batch, steps, members, gru_layers, model_features_dim].
        """
        if self.encoder == "separate" and member is None:
            return th.stack([self.rm_memories_of_trajectories(curr_obs, valid, k)
                             for k in range(self.ensemble_size)], dim=2)
        cnn, rnns = self._encoder_of(member)
        batch_size, n_steps = curr_obs.shape[:2]
        flat_valid = valid.reshape(batch_size * n_steps)
        with self._encoder_grad_context():
            flat_obs = curr_obs.reshape(batch_size * n_steps, *curr_obs.shape[2:])
            # Only the steps of the episodes go through the CNN (padding stays out of its batch statistics)
            cnn_embs_valid = self._get_cnn_embeddings(flat_obs[flat_valid], cnn)
            cnn_embs = cnn_embs_valid.new_zeros((batch_size * n_steps, cnn_embs_valid.shape[-1]))
            cnn_embs[flat_valid] = cnn_embs_valid
            cnn_embs = cnn_embs.view(batch_size, n_steps, -1)
            mems = self.init_memories(batch_size, cnn_embs.device, member)
            all_mems = []
            for t in range(n_steps):
                all_mems.append(mems)
                mems = self._get_rnn_embeddings(mems, cnn_embs[:, t], rnns)
        return th.stack(all_mems, dim=1)

    def _mean_reward(self, r_hat_all: Tensor, get_disagreement: bool = False):
        # The reward of a step is the members' mean output, unsquashed: it is what the preference loss sums over an
        # episode (`_get_training_losses`). A sigmoid per step would make every step's reward positive, so that
        # longer episodes would earn more, reversing a learned per-step cost.
        r_hat = r_hat_all.mean(dim=0).squeeze(-1) # [batch_size]
        if get_disagreement:
            disagreement = r_hat_all.var(dim=0)
            return r_hat, disagreement
        return r_hat  # mean over ensemble members


    def r_hat_members(self, curr_obs: Tensor, curr_act: Tensor, last_mems: Optional[Tensor] = None,
                      next_obs: Optional[Tensor] = None, next_valid: Optional[Tensor] = None,
                      member: Optional[int] = None) -> Tensor:
        # The rewards of all the members, or of `member` alone (the others stay out of the forward pass)
        if self.encoder == "separate" and member is None:
            return th.cat([self.r_hat_members(curr_obs, curr_act, last_mems, next_obs, next_valid, k)
                           for k in range(self.ensemble_size)])
        curr_cnn_embs, curr_rnn_embs, _, deltas = self._embed(curr_obs, last_mems, next_obs=next_obs,
                                                              next_valid=next_valid, with_deltas=self.transition,
                                                              member=member)
        curr_embs = curr_rnn_embs if self.use_model_rnn else curr_cnn_embs
        members = self.ensemble_nn if member is None else [self.ensemble_nn[member]]
        if self.dropout > 0 and self.training:
            # (each member its own dropout mask)
            return th.stack([m(F.dropout(curr_embs, self.dropout, training=True), curr_act, deltas) for m in members])
        return th.stack([m(curr_embs, curr_act, deltas) for m in members])

    def _r_hat_members_of_steps(self, curr_obs: Tensor, curr_act: Tensor, last_mems: Optional[Tensor],
                                valid: Optional[Tensor], next_obs: Optional[Tensor] = None,
                                next_valid: Optional[Tensor] = None, member: Optional[int] = None) -> Tensor:
        # Rewards of the episode steps only: padding steps get 0 and do not pass through the network
        # (so they neither add to the episode returns nor enter the batch statistics of the normalisation layers)
        if valid is None:
            return self.r_hat_members(curr_obs, curr_act, last_mems, next_obs, next_valid, member)
        def steps(x):
            return x[valid] if x is not None else None
        r_hat_valid = self.r_hat_members(curr_obs[valid], curr_act[valid], steps(last_mems), steps(next_obs),
                                         steps(next_valid), member)
        r_hat = r_hat_valid.new_zeros((r_hat_valid.shape[0], valid.shape[0]) + r_hat_valid.shape[2:])
        r_hat[:, valid] = r_hat_valid
        return r_hat
    
    def _flatten_steps(self, curr_obs: Tensor, curr_act: Tensor, last_mems: Optional[Tensor], mask: Optional[Tensor],
                       next_obs: Optional[Tensor], next_valid: Optional[Tensor], device: th.device) -> dict:
        # The steps of padded trajectories [batch, steps, ...] flattened for the network forward, and the mask of the
        # episodes' steps (the rest is padding up to the longest episode)
        batch_size, ep_len = curr_obs.shape[:2]
        n = batch_size * ep_len
        return dict(
            batch_size=batch_size, ep_len=ep_len,
            obs=curr_obs.reshape(n, *curr_obs.shape[2:]).to(device),
            act=curr_act.reshape(n, *curr_act.shape[2:]).to(device),
            mems=last_mems.reshape(n, *last_mems.shape[2:]).to(device) if last_mems is not None else None,
            # The next observations and whether they are the steps' outcomes (transition-aware reward models)
            next_obs=next_obs.reshape(n, *next_obs.shape[2:]).to(device) if next_obs is not None else None,
            next_valid=next_valid.reshape(n).to(device) if next_valid is not None else None,
            valid=mask.reshape(n).to(device) if mask is not None else None,
            mask=mask,
        )

    def _own_memories_of(self, steps: dict, member: Optional[int] = None) -> Tensor:
        # The reward model's own memories over each trajectory, instead of those of the agent that produced it
        if steps["mask"] is None:
            raise ValueError("A reward model with its own memories needs the padding masks of the trajectories")
        batch_size, ep_len = steps["batch_size"], steps["ep_len"]
        obs = steps["obs"].view(batch_size, ep_len, *steps["obs"].shape[1:])
        mems = self.rm_memories_of_trajectories(obs, steps["mask"].to(steps["obs"].device), member)
        return mems.reshape(batch_size * ep_len, *mems.shape[2:])

    def _member_step_rewards(self, steps: dict, member: Optional[int] = None) -> Tensor:
        # Each member's reward of every step: [ensemble_size, batch_size, ep_len] (0 at the padding); of `member`
        # alone, the first dimension is 1
        r_hat = self._r_hat_members_of_steps(steps["obs"], steps["act"], steps["mems"], steps["valid"],
                                             steps["next_obs"], steps["next_valid"], member)
        return r_hat.view(self.ensemble_size if member is None else 1, steps["batch_size"], steps["ep_len"])

    def _steps_of(self, data) -> dict:
        # The flattened steps of padded trajectories (a TrajectoryData, as one side of the pairs)
        actions = data.actions.long().flatten() if isinstance(self.action_space, spaces.Discrete) else data.actions
        return self._flatten_steps(data.curr_obs, actions, data.last_mems, data.mask, data.next_obs, data.next_valid,
                                   data.curr_obs.device)

    def member_returns(self, data) -> Tensor:
        """
        Each member's return of padded trajectories (a TrajectoryData of [batch, steps, ...], as one side of the
        pairs): [ensemble_size, batch], the sums the preference loss compares (e.g. to score queries).
        """
        steps = self._steps_of(data)
        if self.own_memories:
            steps["mems"] = self._own_memories_of(steps)
        return self._member_step_rewards(steps).sum(dim=2)

    def _get_training_losses(self, 
        curr_obs1: Tensor, curr_obs2: Tensor,
        curr_act1: Tensor, curr_act2: Tensor,
        labels: Tensor,
        last_mems1: Optional[Tensor] = None, last_mems2: Optional[Tensor] = None,
        mask1: Optional[Tensor] = None, mask2: Optional[Tensor] = None,
        next_obs1: Optional[Tensor] = None, next_obs2: Optional[Tensor] = None,
        next_valid1: Optional[Tensor] = None, next_valid2: Optional[Tensor] = None,
    ) -> Tensor:
        # The episodes of each side are padded to the longest one of that side
        steps1 = self._flatten_steps(curr_obs1, curr_act1, last_mems1, mask1, next_obs1, next_valid1, labels.device)
        steps2 = self._flatten_steps(curr_obs2, curr_act2, last_mems2, mask2, next_obs2, next_valid2, labels.device)
        valid1, valid2 = steps1["valid"], steps2["valid"]

        if self.own_memories:
            # (both sides' memories first, then both sides' rewards: the order of the forward passes, which update the
            # normalisation layers' running statistics in train mode)
            steps1["mems"] = self._own_memories_of(steps1)
            steps2["mems"] = self._own_memories_of(steps2)

        # Forward through reward model
        r_hat1 = self._member_step_rewards(steps1) # [ensemble_size, batch_size, ep_len1]
        r_hat2 = self._member_step_rewards(steps2) # [ensemble_size, batch_size, ep_len2]
        r_hat1_mean = r_hat1.mean(dim=0) # [batch_size, ep_len1]
        r_hat2_mean = r_hat2.mean(dim=0) # [batch_size, ep_len2]
        
        r_hat1_traj = r_hat1_mean.sum(dim=1) # [batch]
        r_hat2_traj = r_hat2_mean.sum(dim=1) # [batch]

        # Compute difference and loss
        # Labels are the probability that the second trajectory is preferred (human 'Right' = 1, synthetic teacher
        # 1*(return1 < return2)), so the logit is the return of the second trajectory minus that of the first
        r_diff = r_hat2_traj - r_hat1_traj  # [batch_size]
        main_loss = F.binary_cross_entropy_with_logits(
            r_diff,
            labels,
            reduction='mean'
        )
        
        # === Per-member BCEs (diagnostics, and the loss with member_loss) ===
        loss_per_member = []
        for i in range(self.ensemble_size):
            r_diff_i = r_hat2[i].sum(dim=(1)) - r_hat1[i].sum(dim=(1))  # [batch_size]
            l_i = F.binary_cross_entropy_with_logits(r_diff_i, labels, reduction="mean")
            loss_per_member.append(l_i)
        loss_per_member = th.stack(loss_per_member)  # [ensemble_size]

        # === Ensemble diversity metric (variance of per-member predictions, over the episode steps) ===
        def mean_over_steps(values, valid):
            return values.mean() if valid is None else values.reshape(-1)[valid].mean()
        diversity_penalty = (
            mean_over_steps(r_hat1.var(dim=0), valid1) + mean_over_steps(r_hat2.var(dim=0), valid2)
        )

        # You can optionally regularize with it:
        # loss = main_loss + alpha * diversity_penalty
        loss = self._member_objective(loss_per_member) if getattr(self, 'member_loss', False) else main_loss
        return loss, loss_per_member, diversity_penalty

    def _member_objective(self, loss_per_member: Tensor) -> Tensor:
        return loss_per_member.sum() if getattr(self, 'member_sum', False) else loss_per_member.mean()

    def _member_loss(self, member: int, traj_data) -> Tensor:
        # One member's preference loss on a batch. The other members stay out of the forward pass, and a shared
        # encoder goes forward again for each member, on its current weights and on the member's batch
        steps1, steps2 = self._steps_of(traj_data.data1), self._steps_of(traj_data.data2)
        if self.own_memories:
            # (both sides' memories first, then both sides' rewards, as `_get_training_losses`)
            steps1["mems"] = self._own_memories_of(steps1, member)
            steps2["mems"] = self._own_memories_of(steps2, member)
        returns1 = self._member_step_rewards(steps1, member).sum(dim=2)[0]  # [batch_size]
        returns2 = self._member_step_rewards(steps2, member).sum(dim=2)[0]  # [batch_size]
        return F.binary_cross_entropy_with_logits(returns2 - returns1, traj_data.labels, reduction='mean')

    def _gradient_step(self, loss: Tensor) -> None:
        # With gradients set to None, a parameter out of this loss's graph is left alone by the optimizer (Adam would
        # move it on its momentum), and the norm clipped is that of this loss's gradients: of one member and the
        # shared encoder in a sequential step, of all the members together otherwise
        self.model_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if self.l2 > 0:
            # The gradient of l2 * ||w||^2, on the weights in this loss's graph only (a sequential step leaves the
            # other members alone, as above), before the clipping
            with th.no_grad():
                for param in self.parameters():
                    if param.grad is not None and param.dim() > 1:
                        param.grad.add_(param, alpha=2 * self.l2)
        th.nn.utils.clip_grad_norm_(self.parameters(), self.max_grad_norm)
        self.model_optimizer.step()

    def adapt_l2(self, train_loss: float, val_loss: float) -> None:
        """
        Christiano et al.'s (2017) rule for the L2 coefficient, after an epoch: higher when the validation loss is
        above 1.5 times the training loss (the model learns its pairs by heart), lower when it is below 1.1 times,
        and kept within L2_ADAPT_RANGE of its starting value either way. The two losses must be measured alike: in
        eval mode, without dropout (`RewardModelTrainer.train`); a training loss with dropout is higher, which held
        the ratio below 1.1 and divided the coefficient at every epoch. Nothing without l2_adapt, or without a
        validation loss.
        """
        if not self.l2_adapt or not np.isfinite(val_loss) or not np.isfinite(train_loss) or train_loss <= 0:
            return
        ratio = val_loss / train_loss
        if ratio > L2_RATIO_HIGH:
            self.l2 = min(self.l2 * L2_ADAPT_FACTOR, self.l2_start * L2_ADAPT_RANGE)
        elif ratio < L2_RATIO_LOW:
            self.l2 = max(self.l2 / L2_ADAPT_FACTOR, self.l2_start / L2_ADAPT_RANGE)

    def _update_order(self) -> List[int]:
        # The order of the members' sequential updates (the random one is only drawn when selected)
        if self.member_update == "sequential_random":
            return np.random.permutation(self.ensemble_size).tolist()
        return list(range(self.ensemble_size))

    def _optimize_members(self, traj_data, stats_logger) -> None:
        """
        One batch of training with member-wise forward passes. `traj_data` is one batch for all the members, or a list
        with each member's own (--rm_member_data). Joint: one optimizer step on all the members' losses (as B-Pref).
        Sequential: for each member, a forward pass, its own loss (scaled as in the joint objective: 1 / K for the mean,
        1 for the sum) and an optimizer step, so that the next member's forward reads the encoder this step moved.
        The diversity is that of the updated members in eval mode on the first batch: the members do not share the
        training forward passes (and in eval mode this pass leaves the normalisation layers' statistics alone).
        """
        batches = traj_data if isinstance(traj_data, list) else [traj_data] * self.ensemble_size
        if self.member_update == "joint":
            loss_per_member = th.stack([self._member_loss(k, batches[k]) for k in range(self.ensemble_size)])
            self._gradient_step(self._member_objective(loss_per_member))
        else:
            scale = 1.0 if self.member_sum else 1.0 / self.ensemble_size
            losses = {}
            for k in self._update_order():
                loss = self._member_loss(k, batches[k])
                self._gradient_step(loss * scale)
                losses[k] = loss.detach()  # (the member's graph goes before the next member's forward)
            loss_per_member = th.stack([losses[k] for k in range(self.ensemble_size)])

        was_training = self.training
        self.eval()
        _, _, rew_model_diversity = self.evaluate(batches[0])
        self.train(was_training)
        self._log_training_stats(self._member_objective(loss_per_member), loss_per_member, rew_model_diversity,
                                 stats_logger)

    def _log_training_stats(self, rew_model_loss: Tensor, loss_per_member: Tensor, rew_model_diversity: Tensor,
                            stats_logger) -> None:
        stats_logger.add(rew_model_loss=rew_model_loss.item())
        for i, member in enumerate(self.ensemble_nn):
            stats_logger.add(
                **{f'rew_model_loss_member_{i}': loss_per_member[i].item()}
            )
        stats_logger.add(rew_model_diversity=rew_model_diversity.item())

    def optimize(self, traj_data, stats_logger):
        # Member-wise training: each member's own batches, or sequential updates
        if isinstance(traj_data, list) or self.member_update != "joint":
            return self._optimize_members(traj_data, stats_logger)

        traj_data1 = traj_data.data1
        traj_data2 = traj_data.data2

        actions1, actions2 = traj_data1.actions, traj_data2.actions
        if isinstance(self.action_space, spaces.Discrete):
            actions1 = traj_data1.actions.long().flatten()
            actions2 = traj_data2.actions.long().flatten()

        rew_model_loss, loss_per_member, rew_model_diversity = self._get_training_losses(
                traj_data1.curr_obs, traj_data2.curr_obs,
                actions1, actions2,
                traj_data.labels,
                traj_data1.last_mems, traj_data2.last_mems,
                traj_data1.mask, traj_data2.mask,
                traj_data1.next_obs, traj_data2.next_obs,
                traj_data1.next_valid, traj_data2.next_valid,
            )
        
        self._gradient_step(rew_model_loss)
        self._log_training_stats(rew_model_loss, loss_per_member, rew_model_diversity, stats_logger)


    def evaluate(self, traj_data) -> Tensor:
        traj_data1 = traj_data.data1
        traj_data2 = traj_data.data2

        actions1, actions2 = traj_data1.actions, traj_data2.actions
        if isinstance(self.action_space, spaces.Discrete):
            actions1 = traj_data1.actions.long().flatten()
            actions2 = traj_data2.actions.long().flatten()

        with th.no_grad():
            rew_model_loss, loss_per_member, rew_model_diversity = self._get_training_losses(
                traj_data1.curr_obs, traj_data2.curr_obs,
                actions1, actions2,
                traj_data.labels,
                traj_data1.last_mems, traj_data2.last_mems,
                traj_data1.mask, traj_data2.mask,
                traj_data1.next_obs, traj_data2.next_obs,
                traj_data1.next_valid, traj_data2.next_valid,
            )
        return rew_model_loss, loss_per_member, rew_model_diversity


    def save(self, path: str) -> None:
        super().save(path, additional_data={"ensemble_size": self.ensemble_size})

    @classmethod
    def load(cls, path: str, device=None, ensemble_size=None) -> None:
        return super(MLPEnsemble, cls).load(path, device=device, additional_data={"ensemble_size": ensemble_size})
    