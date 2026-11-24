import torch as th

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
    ):
        super().__init__()
        self.model_features_dim = model_features_dim
        self.model_latents_dim = model_latents_dim
        self.activation_fn = activation_fn
        self.action_num = action_num
        self.model_mlp_norm = model_mlp_norm
        self.model_mlp_layers = model_mlp_layers
        self.transition_dim = transition_dim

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

    def forward(self, curr_emb: Tensor, curr_act: Tensor, delta: Optional[Tensor] = None) -> Tensor:
        one_hot_actions = F.one_hot(curr_act, num_classes=self.action_num)
        # inputs = curr_emb # for copying rm to PPOs value function
        inputs = th.cat([curr_emb, one_hot_actions], dim=1)
        if not self.transition_dim:
            return self.nn(inputs)
        if delta is None:
            raise ValueError("A transition-aware reward model member needs the change of the observation features "
                             "over each step (delta)")
        return self.nn[1:](self.nn[0](inputs) + self.transition_nn(delta))