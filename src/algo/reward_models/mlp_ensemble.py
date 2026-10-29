import contextlib
from typing import Type, Tuple, Optional, Dict, Any, List
from src.algo.reward_models.base_reward_model import BaseRewardModel
from gymnasium import spaces

import torch as th
from torch import Tensor, nn
from torch.nn import GRUCell
import torch.nn.functional as F
from stable_baselines3.common.preprocessing import preprocess_obs
from stable_baselines3.common.torch_layers import NatureCNN, BaseFeaturesExtractor
from stable_baselines3.common.utils import obs_as_tensor
from src.utils.enum_types import NormType
from src.algo.reward_models.mlps import RewardMemberModel
from src.utils.common_func import init_module_with_name
from src.utils.enum_types import NormType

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
    ):
        super().__init__(observation_space, action_space, activation_fn, normalize_images,
            optimizer_class, optimizer_kwargs, max_grad_norm, model_learning_rate,
            model_cnn_features_extractor_class, model_cnn_features_extractor_kwargs,
            model_features_dim, model_latents_dim, model_mlp_norm, model_cnn_norm,
            model_gru_norm, use_model_rnn, model_mlp_layers, gru_layers)
        self.ensemble_size = ensemble_size
        # With its own memories, the reward model's GRU runs over each trajectory from zero memories at the episode
        # start (`rm_memories_of_trajectories`, `r_hat_and_memories`), instead of taking the RL agent's memories
        if own_memories and not use_model_rnn:
            raise ValueError("A reward model with its own memories needs use_model_rnn=1")
        self.own_memories = bool(own_memories)
        # A transition-aware reward model also reads how each step changed the observation: the change of the CNN
        # features, delta = cnn(next_obs) - cnn(curr_obs), through extra first-layer columns U of each member that
        # start at zero (r = f(W z + V a + U delta), z the embedding of `curr_obs`), see `RewardMemberModel`
        self.transition = bool(transition)

        self._build()
        self._init_modules()
        # After `_init_modules`, which draws every layer's weights
        self._zero_transition_weights()
        self._init_optimizers()


    def _build(self) -> None:
        # Build CNN and RNN
        super()._build()

        self.ensemble_nn = nn.ModuleList()
        for i in range(self.ensemble_size):
            member = RewardMemberModel(
                model_features_dim=self.model_features_dim,
                model_latents_dim=self.model_latents_dim,
                activation_fn=self.activation_fn,
                action_num=self.action_num,
                model_mlp_norm=self.model_mlp_norm,
                model_mlp_layers=self.model_mlp_layers,
                transition_dim=self.model_features_dim if self.transition else 0,
            )
            self.ensemble_nn.append(member)

    def _zero_transition_weights(self) -> None:
        for member in self.ensemble_nn:
            if member.transition_dim:
                member.zero_transition_weights()

    def init_encoder_from_rl_policy(self, rl_policy) -> None:
        self.model_cnn_extractor.load_state_dict(rl_policy.features_extractor.state_dict())
        if self.use_model_rnn:
            for i, module in enumerate(self.model_rnns):
                self.model_rnns[i].load_state_dict(rl_policy.policy_rnns[i].state_dict())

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
        policy model): the encoder (CNN and GRU) of the agent, and the hidden layers of its policy or value network
        (`source`) in every ensemble member. With 'value' (PPO), the output layer is the value head too, so that each
        member starts from V(s) plus the action term of its first layer, which keeps its own random initialisation
        (otherwise identical members would get identical gradients and stay identical). The encoder is frozen. The
        transition columns of a transition-aware model stay at zero, so that its members start as without them.
        """
        if source not in ('policy', 'value'):
            raise ValueError(f"Unknown RL model to start the reward model from: '{source}' (expected 'policy' or 'value')")
        if not self.use_model_rnn:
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
                        # The first layer also takes the action (one-hot) after the features
                        n_features = rl_module.in_features
                        if rm_module.weight.shape != (rl_module.out_features, n_features + self.action_num):
                            raise ValueError(f"The first layer of the reward model's members has shape "
                                             f"{tuple(rm_module.weight.shape)}, which does not match the RL agent's "
                                             f"{tuple(rl_module.weight.shape)} plus {self.action_num} actions")
                        rm_module.weight[:, :n_features].copy_(rl_module.weight)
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
            self.model_cnn_extractor.eval()
            if self.use_model_rnn:
                for rnn in self.model_rnns:
                    rnn.eval()
        return self

    def freeze_encoders(self) -> None:
        self._encoders_frozen = True
        self.train(self.training)
        # Freeze the CNN encoder weights
        for param in self.model_cnn_extractor.parameters():
            param.requires_grad = False

        # Freeze the RNN weights (if applicable)
        if self.use_model_rnn:
            for rnn in self.model_rnns:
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
    ):
        """
        The CNN embeddings of `curr_obs`, the GRU's output after them and the memories after the step (both None
        without RNN), and with `with_deltas` the change of the CNN features over each step (else None), see
        `_get_cnn_embeddings_and_deltas`.
        """
        if not isinstance(curr_obs, Tensor):
            curr_obs = obs_as_tensor(curr_obs, device)

        deltas = None
        with self._encoder_grad_context():
            # Get CNN embeddings
            if with_deltas:
                curr_cnn_embs, deltas = self._get_cnn_embeddings_and_deltas(curr_obs, next_obs, next_valid)
            else:
                curr_cnn_embs = self._get_cnn_embeddings(curr_obs)

        # If RNN enabled
        if self.use_model_rnn:
            with self._encoder_grad_context():
                curr_mems = self._get_rnn_embeddings(last_mems, curr_cnn_embs, self.model_rnns)
                # curr_rnn_embs = th.squeeze(curr_mems[:, -1, :]) # Worked for training, but not for evaluation with batch size 1
                curr_rnn_embs = curr_mems[:, -1, :]
            return curr_cnn_embs, curr_rnn_embs, curr_mems, deltas

        # If RNN disabled
        return curr_cnn_embs, None, None, deltas

    def _get_cnn_embeddings_and_deltas(self, curr_obs: Tensor, next_obs: Optional[Tensor],
                                       next_valid: Optional[Tensor]) -> Tuple[Tensor, Tensor]:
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
        cnn_embs = self._get_cnn_embeddings(th.cat([curr_obs.float(), next_obs[next_valid].float()], dim=0))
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
        curr_cnn_embs, curr_rnn_embs, _, deltas = self._embed(curr_obs, last_mems, next_obs=next_obs,
                                                              next_valid=next_valid, with_deltas=self.transition)
        curr_embs = curr_rnn_embs if self.use_model_rnn else curr_cnn_embs
        return self._r_hat_of_embeddings(curr_embs, curr_act, get_disagreement, deltas)

    def r_hat_and_memories(self, curr_obs: Tensor, curr_act: Tensor, last_rm_mems: Tensor,
                           next_obs: Optional[Tensor] = None,
                           next_valid: Optional[Tensor] = None, get_disagreement: bool = False) -> Tuple[Tensor, Tensor]:
        """Rewards of one step of a reward model with its own memories, and its memories after the step (with
        `get_disagreement`, the rewards are (r_hat, disagreement) as in `r_hat`)."""
        _, curr_rnn_embs, curr_mems, deltas = self._embed(curr_obs, last_rm_mems, next_obs=next_obs,
                                                          next_valid=next_valid, with_deltas=self.transition)
        return self._r_hat_of_embeddings(curr_rnn_embs, curr_act, get_disagreement, deltas), curr_mems

    def next_memories(self, curr_obs: Tensor, last_mems: Tensor) -> Tensor:
        """The reward model's own memories after a step (from those before it)."""
        return self._get_embedding(curr_obs, last_mems)[2]

    def init_memories(self, n: int, device: th.device) -> Tensor:
        # The reward model's own memories at the start of an episode
        return th.zeros((n, self.gru_layers, self.model_features_dim), dtype=th.float32, device=device)

    def rm_memories_of_trajectories(self, curr_obs: Tensor, valid: Tensor) -> Tensor:
        """
        Memories of the reward model's own GRU before each step of padded trajectories [batch, steps, ...] that start
        at the beginning of an episode (`valid`: [batch, steps], False for the padding at the end): [batch, steps,
        gru_layers, model_features_dim]. Unless the encoder is frozen, gradients flow through the whole unroll.
        """
        batch_size, n_steps = curr_obs.shape[:2]
        flat_valid = valid.reshape(batch_size * n_steps)
        with self._encoder_grad_context():
            flat_obs = curr_obs.reshape(batch_size * n_steps, *curr_obs.shape[2:])
            # Only the steps of the episodes go through the CNN (padding stays out of its batch statistics)
            cnn_embs_valid = self._get_cnn_embeddings(flat_obs[flat_valid])
            cnn_embs = cnn_embs_valid.new_zeros((batch_size * n_steps, cnn_embs_valid.shape[-1]))
            cnn_embs[flat_valid] = cnn_embs_valid
            cnn_embs = cnn_embs.view(batch_size, n_steps, -1)
            mems = self.init_memories(batch_size, cnn_embs.device)
            all_mems = []
            for t in range(n_steps):
                all_mems.append(mems)
                mems = self._get_rnn_embeddings(mems, cnn_embs[:, t], self.model_rnns)
        return th.stack(all_mems, dim=1)

    def _r_hat_of_embeddings(self, curr_embs: Tensor, curr_act: Tensor, get_disagreement: bool = False,
                             deltas: Optional[Tensor] = None):
        r_hat_all = th.stack([m(curr_embs, curr_act, deltas) for m in self.ensemble_nn])
        # The reward of a step is the members' mean output, unsquashed: it is what the preference loss sums over an
        # episode (`_get_training_losses`). A sigmoid per step would make every step's reward positive, so that
        # longer episodes would earn more, reversing a learned per-step cost.
        r_hat = r_hat_all.mean(dim=0).squeeze(-1) # [batch_size]
        if get_disagreement:
            disagreement = r_hat_all.var(dim=0)
            return r_hat, disagreement
        return r_hat  # mean over ensemble members


    def r_hat_members(self, curr_obs: Tensor, curr_act: Tensor, last_mems: Optional[Tensor] = None,
                      next_obs: Optional[Tensor] = None, next_valid: Optional[Tensor] = None) -> Tensor:
        curr_cnn_embs, curr_rnn_embs, _, deltas = self._embed(curr_obs, last_mems, next_obs=next_obs,
                                                              next_valid=next_valid, with_deltas=self.transition)
        curr_embs = curr_rnn_embs if self.use_model_rnn else curr_cnn_embs
        return th.stack([m(curr_embs, curr_act, deltas) for m in self.ensemble_nn])

    def _r_hat_members_of_steps(self, curr_obs: Tensor, curr_act: Tensor, last_mems: Optional[Tensor],
                                valid: Optional[Tensor], next_obs: Optional[Tensor] = None,
                                next_valid: Optional[Tensor] = None) -> Tensor:
        # Rewards of the episode steps only: padding steps get 0 and do not pass through the network
        # (so they neither add to the episode returns nor enter the batch statistics of the normalisation layers)
        if valid is None:
            return self.r_hat_members(curr_obs, curr_act, last_mems, next_obs, next_valid)
        def steps(x):
            return x[valid] if x is not None else None
        r_hat_valid = self.r_hat_members(curr_obs[valid], curr_act[valid], steps(last_mems), steps(next_obs),
                                         steps(next_valid))
        r_hat = r_hat_valid.new_zeros((r_hat_valid.shape[0], valid.shape[0]) + r_hat_valid.shape[2:])
        r_hat[:, valid] = r_hat_valid
        return r_hat
    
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
        batch_size, ep_len1 = curr_obs1.shape[:2]
        ep_len2 = curr_obs2.shape[1]
                
        # Flatten for network forward
        batch_obs1 = curr_obs1.reshape(batch_size * ep_len1, *curr_obs1.shape[2:]).to(labels.device)
        batch_act1 = curr_act1.reshape(batch_size * ep_len1, *curr_act1.shape[2:]).to(labels.device)
        batch_obs2 = curr_obs2.reshape(batch_size * ep_len2, *curr_obs2.shape[2:]).to(labels.device)
        batch_act2 = curr_act2.reshape(batch_size * ep_len2, *curr_act2.shape[2:]).to(labels.device)
        batch_mems1 = last_mems1.reshape(batch_size * ep_len1, *last_mems1.shape[2:]).to(labels.device) if last_mems1 is not None else None
        batch_mems2 = last_mems2.reshape(batch_size * ep_len2, *last_mems2.shape[2:]).to(labels.device) if last_mems2 is not None else None
        # The next observations and whether they are the steps' outcomes (transition-aware reward models)
        batch_next_obs1 = next_obs1.reshape(batch_size * ep_len1, *next_obs1.shape[2:]).to(labels.device) if next_obs1 is not None else None
        batch_next_obs2 = next_obs2.reshape(batch_size * ep_len2, *next_obs2.shape[2:]).to(labels.device) if next_obs2 is not None else None
        batch_next_valid1 = next_valid1.reshape(batch_size * ep_len1).to(labels.device) if next_valid1 is not None else None
        batch_next_valid2 = next_valid2.reshape(batch_size * ep_len2).to(labels.device) if next_valid2 is not None else None

        # print(f"Batch Curr Obs: {batch_obs1.shape}, {batch_obs2.shape}")
        # print(f"Batch Actions: {batch_act1.shape}, {batch_act2.shape}")
        # print(f"Batch Last Mems: {batch_mems1.shape}, {batch_mems2.shape}")
        # print(f"Labels: {labels.shape}")

        # Steps of the episodes; the rest is padding up to the longest episode of the pairs
        valid1 = mask1.reshape(batch_size * ep_len1).to(labels.device) if mask1 is not None else None
        valid2 = mask2.reshape(batch_size * ep_len2).to(labels.device) if mask2 is not None else None

        if self.own_memories:
            # The reward model's own memories over each trajectory, instead of those of the agent that produced it
            if mask1 is None or mask2 is None:
                raise ValueError("A reward model with its own memories needs the padding masks of the trajectories")
            obs_shape = curr_obs1.shape[2:]
            batch_mems1 = self.rm_memories_of_trajectories(
                batch_obs1.view(batch_size, ep_len1, *obs_shape), mask1.to(labels.device)).reshape(batch_size * ep_len1, self.gru_layers, -1)
            batch_mems2 = self.rm_memories_of_trajectories(
                batch_obs2.view(batch_size, ep_len2, *obs_shape), mask2.to(labels.device)).reshape(batch_size * ep_len2, self.gru_layers, -1)

        # Forward through reward model
        r_hat1 = self._r_hat_members_of_steps(batch_obs1, batch_act1, batch_mems1, valid1,
                                              batch_next_obs1, batch_next_valid1) # [ensemble_size, batch_size * ep_len1]
        r_hat2 = self._r_hat_members_of_steps(batch_obs2, batch_act2, batch_mems2, valid2,
                                              batch_next_obs2, batch_next_valid2) # [ensemble_size, batch_size * ep_len2]
        r_hat1 = r_hat1.view(self.ensemble_size, batch_size, ep_len1) # [ensemble_size, batch_size, ep_len1]
        r_hat2 = r_hat2.view(self.ensemble_size, batch_size, ep_len2) # [ensemble_size, batch_size, ep_len2]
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
        
        # === Diagnostics: per-member BCEs ===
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
        loss = main_loss
        return loss, loss_per_member, diversity_penalty


    def optimize(self, traj_data, stats_logger):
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
        
        self.model_optimizer.zero_grad()
        rew_model_loss.backward()
        th.nn.utils.clip_grad_norm_(self.parameters(), self.max_grad_norm)
        self.model_optimizer.step()

        stats_logger.add(rew_model_loss=rew_model_loss.item())
        for i, member in enumerate(self.ensemble_nn):
            stats_logger.add(
                **{f'rew_model_loss_member_{i}': loss_per_member[i].item()}
            )
        stats_logger.add(rew_model_diversity=rew_model_diversity.item())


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
    