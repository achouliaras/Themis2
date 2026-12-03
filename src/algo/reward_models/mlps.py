import numpy as np
import torch as th

from gymnasium import spaces
from torch import Tensor, nn
import torch.nn.functional as F
from typing import List, Optional, Type
from src.utils.enum_types import NormType
import torch

class MemberEncoder(nn.Module):
    # The CNN and GRU layers of one ensemble member, when the members do not share them (encoder 'separate')
    def __init__(self, cnn: nn.Module, rnns: List[nn.Module]):
        super().__init__()
        self.cnn = cnn
        self.rnns = nn.ModuleList(rnns)


class RewardMemberModel(nn.Module):
    def __init__(self,
                model_features_dim: int,
                model_latents_dim: int = 128,
                activation_fn: Type[nn.Module] = nn.ReLU,
                action_num: int = 0,
                model_mlp_norm: NormType = NormType.NoNorm,
                model_mlp_layers: int = 1,
                transition_dim: int = 0,
                action_space: Optional[spaces.Space] = None,
    ):
        super().__init__()
        self.model_features_dim = model_features_dim
        self.model_latents_dim = model_latents_dim
        self.activation_fn = activation_fn
        self.action_num = action_num
        self.model_mlp_norm = model_mlp_norm
        self.model_mlp_layers = model_mlp_layers
        self.transition_dim = transition_dim
        # Discrete actions enter as one-hot codes. Continuous ones (a Box `action_space`) enter as the vector that the
        # env took, scaled to [-1, 1] by the space's bounds (where both are finite). The bounds are not saved with the
        # weights: they are the action space's
        self.continuous_actions = isinstance(action_space, spaces.Box)
        if self.continuous_actions:
            low = np.asarray(action_space.low, dtype=np.float64).reshape(-1)
            high = np.asarray(action_space.high, dtype=np.float64).reshape(-1)
            bounded = np.isfinite(low) & np.isfinite(high) & (high > low)
            # (a dimension without both bounds is read as it is: scaled as one in [-1, 1])
            low, high = np.where(bounded, low, -1.0), np.where(bounded, high, 1.0)
            self.register_buffer('action_centre', th.as_tensor((high + low) / 2, dtype=th.float32), persistent=False)
            self.register_buffer('action_half_range', th.as_tensor((high - low) / 2, dtype=th.float32),
                                 persistent=False)

        # action_num = 0 # for copying rm to PPOs value function
        modules = [
            nn.Linear(model_features_dim + action_num, model_latents_dim),
            NormType.get_norm_layer_1d(model_mlp_norm, model_latents_dim),
            activation_fn(),
        ]
        for _ in range(1, model_mlp_layers):
            modules += [
                nn.Linear(model_latents_dim, model_latents_dim),
                NormType.get_norm_layer_1d(model_mlp_norm, model_latents_dim),
                activation_fn(),
            ]
        modules.append(nn.Linear(model_latents_dim, 1))
        self.nn = nn.Sequential(*modules)
        if transition_dim:
            # A transition-aware member also reads the change of the observation features over the step (`delta`),
            # through extra first-layer columns U: W z + V a + U delta, before the normalisation. U is a layer of its
            # own (without bias), so that `nn` is the same as without it; it starts at zero (`zero_transition_weights`),
            # so that the member starts as the one without it
            self.transition_nn = nn.Linear(transition_dim, model_latents_dim, bias=False)
            self.zero_transition_weights()

    def zero_transition_weights(self) -> None:
        with th.no_grad():
            self.transition_nn.weight.zero_()

    def action_inputs(self, curr_act: Tensor) -> Tensor:
        if not self.continuous_actions:
            return F.one_hot(curr_act, num_classes=self.action_num)
        return (curr_act.float().flatten(start_dim=1) - self.action_centre) / self.action_half_range

    def forward(self, curr_emb: Tensor, curr_act: Tensor, delta: Optional[Tensor] = None) -> Tensor:
        # inputs = curr_emb # for copying rm to PPOs value function
        inputs = th.cat([curr_emb, self.action_inputs(curr_act)], dim=1)
        if not self.transition_dim:
            return self.nn(inputs)
        if delta is None:
            raise ValueError("A transition-aware reward model member needs the change of the observation features "
                             "over each step (delta)")
        return self.nn[1:](self.nn[0](inputs) + self.transition_nn(delta))