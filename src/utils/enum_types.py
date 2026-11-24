import warnings
from enum import Enum

from torch import nn

class ModelType(Enum):
    NoModel = 0
    ICM = 1  # Forward + Inverse
    RND = 2
    NGU = 3
    NovelD = 4  # Inverse
    DEIR = 5
    PlainForward = 6
    PlainInverse = 7
    PlainDiscriminator = 8
    AEGIS = 9 #
    AEGIS_global_only = 11 # only global intrinsic reward
    AEGIS_local_only = 12 # only local intrinsic reward
    StateEntropy = 13 # k-th nearest neighbour distance of the raw observations (PEBBLE)

    @staticmethod
    def get_enum_model_type(model_type):
        if isinstance(model_type, ModelType):
            return model_type
        if isinstance(model_type, str):
            model_type = model_type.strip().lower()
            if model_type == "icm":
                return ModelType.ICM
            elif model_type == "rnd":
                return ModelType.RND
            elif model_type == "ngu":
                return ModelType.NGU
            elif model_type == "noveld":
                return ModelType.NovelD
            elif model_type == "deir":
                return ModelType.DEIR
            elif model_type == "plainforward":
                return ModelType.PlainForward
            elif model_type == "plaininverse":
                return ModelType.PlainInverse
            elif model_type == "plaindiscriminator":
                return ModelType.PlainDiscriminator
            elif "stateentropy" in model_type or "state_entropy" in model_type:
                return ModelType.StateEntropy
            elif "global_only" in model_type:
                return ModelType.AEGIS_global_only
            elif "local_only" in model_type:
                return ModelType.AEGIS_local_only
            elif "aegis" in model_type:
                return ModelType.AEGIS
            else:
                # Not an error: run labels such as NoModel_pretrain also land here
                if not model_type.startswith('nomodel'):
                    warnings.warn(f"Unknown --int_rew_source '{model_type}': the agent gets no intrinsic reward. "
                                  f"Known sources: {', '.join(m.name for m in ModelType)}")
                return ModelType.NoModel
        raise ValueError


class NormType(Enum):
    NoNorm = 0
    BatchNorm = 1
    LayerNorm = 2

    @staticmethod
    def get_enum_norm_type(norm_type):
        if isinstance(norm_type, NormType):
            return norm_type
        if isinstance(norm_type, str):
            norm_type = norm_type.strip().lower()
            if norm_type == 'batchnorm':
                return NormType.BatchNorm
            if norm_type == 'layernorm':
                return NormType.LayerNorm
            if norm_type == 'nonorm':
                return NormType.NoNorm
        raise ValueError

    @staticmethod
    def get_norm_layer_1d(norm_type, fetures_dim, momentum=0.1):
        norm_type = NormType.get_enum_norm_type(norm_type)
        if norm_type == NormType.BatchNorm:
            return nn.BatchNorm1d(fetures_dim, momentum=momentum)
        if norm_type == NormType.LayerNorm:
            return nn.LayerNorm(fetures_dim)
        if norm_type == NormType.NoNorm:
            return nn.Identity()
        raise NotImplementedError

    @staticmethod
    def get_norm_layer_2d(norm_type, n_channels, n_size, momentum=0.1):
        norm_type = NormType.get_enum_norm_type(norm_type)
        if norm_type == NormType.BatchNorm:
            return nn.BatchNorm2d(n_channels, momentum=momentum)
        if norm_type == NormType.LayerNorm:
            return nn.LayerNorm([n_channels, n_size, n_size])
        if norm_type == NormType.NoNorm:
            return nn.Identity()
        raise NotImplementedError


class EnvSrc(Enum):
    MiniGrid = 0
    ProcGen = 1
    MuJoCo = 2
    Atari = 3
    ClassicControl = 4
    Box2D = 5

    @staticmethod
    def get_enum_env_src(env_src):
        if isinstance(env_src, EnvSrc):
            return env_src
        if isinstance(env_src, str):
            env_src = env_src.strip().lower()
            if env_src == 'minigrid':
                return EnvSrc.MiniGrid
            if env_src == 'procgen':
                return EnvSrc.ProcGen
            if env_src == 'mujoco':
                return EnvSrc.MuJoCo
            if env_src == 'atari':
                return EnvSrc.Atari
            if env_src in ['classiccontrol', 'classic_control']:
                return EnvSrc.ClassicControl
            if env_src == 'box2d':
                return EnvSrc.Box2D
        raise ValueError

class SamplingStrategy(Enum):
    Uniform = 0
    SwissTournament = 1
    SwissInfoGain = 2
    BordaCopeland = 3 # Round-Robin
    TrueSkill = 4
    Custom = 5 # For custom sampling strategies implemented outside of this codebase
    # B-Pref's six query strategies (`BPrefSampling`), as the synthetic teacher's: BPrefUniform is B-Pref's Uniform
    # (pair_num distinct pairs drawn uniformly), apart from the Uniform above, which pairs every new clip
    BPrefUniform = 6
    Entropy = 7
    Disagreement = 8
    KCenter = 9
    KCenterEntropy = 10
    KCenterDisagreement = 11

    @staticmethod
    def get_enum_sampling_strategy(sampling_strategy):
        if isinstance(sampling_strategy, SamplingStrategy):
            return sampling_strategy
        if isinstance(sampling_strategy, str):
            sampling_strategy = sampling_strategy.strip().lower()
            if sampling_strategy == 'uniform':
                return SamplingStrategy.Uniform
            if sampling_strategy == 'swiss_tournament':
                return SamplingStrategy.SwissTournament
            if sampling_strategy in ['swiss_info_gain', 'swiss_infogain', 'swissinfogain']:
                return SamplingStrategy.SwissInfoGain
            if sampling_strategy == 'borda_copeland':
                return SamplingStrategy.BordaCopeland
            if sampling_strategy in ['trueskill', 'true_skill']:
                return SamplingStrategy.TrueSkill
            if sampling_strategy == 'custom':
                return SamplingStrategy.Custom
            if sampling_strategy in ['bpref_uniform', 'bprefuniform']:
                return SamplingStrategy.BPrefUniform
            if sampling_strategy == 'entropy':
                return SamplingStrategy.Entropy
            if sampling_strategy == 'disagreement':
                return SamplingStrategy.Disagreement
            if sampling_strategy == 'kcenter':
                return SamplingStrategy.KCenter
            if sampling_strategy in ['kcenter_entropy', 'kcenterentropy']:
                return SamplingStrategy.KCenterEntropy
            if sampling_strategy in ['kcenter_disagreement', 'kcenterdisagreement']:
                return SamplingStrategy.KCenterDisagreement
        raise ValueError

class VideoProcessingMode(Enum):
    SideBySide = 0
    SideBySideExtended = 1

    @staticmethod
    def get_enum_video_processing_mode(mode):
        if isinstance(mode, VideoProcessingMode):
            return mode
        if isinstance(mode, str):
            mode = mode.strip().lower()
            if mode == 'sidebyside':
                return VideoProcessingMode.SideBySide
            if mode in ['sidebysideextended', 'sidebyside_extended', 'side_by_side_extended']:
                return VideoProcessingMode.SideBySideExtended
        raise ValueError
    
class XplainMethod(Enum):
    Saliency = 0
    SmoothSaliency = 1
    InputXGradient = 2
    GuidedBackprop = 3
    Deconvolution = 4
    LRP = 5
    IntegratedGradients = 6
    SmoothIntegratedGradients = 7
    GradientSHAP = 8
    DeepLift = 9
    DeepLiftShap = 10
    GradCAM = 11

    @staticmethod
    def get_enum_xplain_method(method):
        if isinstance(method, XplainMethod):
            return method
        if isinstance(method, str):
            method = method.strip().lower()
            if method == 'saliency':
                return XplainMethod.Saliency
            if method in ['inputxgradient', 'input_x_gradient', 'inputxgrad']:
                return XplainMethod.InputXGradient
            if method in ['guidedbackprop', 'guided_backprop', 'guidedbp']:
                return XplainMethod.GuidedBackprop
            if method in ['deconvolution', 'deconv']:
                return XplainMethod.Deconvolution
            if method in ['integratedgradients', 'integrated_gradients', 'intgradients']:
                return XplainMethod.IntegratedGradients
            if method in ['lrp', 'layerwise_relevance_propagation', 'layerwise_relevance_prop', 'layerwise_relevance', 'layer_relevance_propagation', 'layer_relevance_prop', 'layer_relevance']:
                return XplainMethod.LRP
            if method in ['deeplift', 'deep_lift']:
                return XplainMethod.DeepLift
            if method in ['gradientshap', 'gradient_shap']:
                return XplainMethod.GradientSHAP
            if method in ['deepliftshap', 'deeplift_shap']:
                return XplainMethod.DeepLiftShap
            if method in ['gradcam', 'grad_cam']:
                return XplainMethod.GradCAM
            if method in ['smoothsaliency', 'smooth_saliency']:
                return XplainMethod.SmoothSaliency
            if method in ['smoothintegratedgradients', 'smooth_integrated_gradients', 'smoothintgradients', 'smooth_ig', 'smoothintegratedgrads', 'smooth_integrated_grads', 'smoothig']:
                return XplainMethod.SmoothIntegratedGradients
        raise ValueError
