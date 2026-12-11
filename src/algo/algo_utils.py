"""
Helpers shared by the entry-point scripts (train.py, train_rm.py,
generate_trajectories.py, video_pipeline.py) to build and switch between
the supported RL algorithms (PPO and SAC).
"""
import os
import click
import warnings
from gymnasium import spaces


from src.algo.ppo_model import PPOModel
from src.algo.ppo_trainer import PPOTrainer
from src.algo.reward_models.mlp_ensemble import RM_ENCODERS, RM_LOSSES, RM_MEMBER_DATA, RM_UPDATES, check_regularisation
from src.algo.reward_models.rm_trainer import check_rm_design
from src.algo.sac_model import SACModel
from src.algo.sac_trainer import SACTrainer, SAC_TRAINER_DEFAULTS
from src.env.atari_envs import score_rows
from src.utils.enum_types import EnvSrc, ModelType, NormType

ALGOS = {
    'ppo': (PPOModel, PPOTrainer),
    'sac': (SACModel, SACTrainer),
}

# Reward settings that only some scripts define. They are passed to the trainers only when defined,
# so that the trainer defaults (or the values saved in a loaded checkpoint) apply otherwise.
OPTIONAL_TRAINER_KWARGS = ['rm_rew_coef', 'rm_rew_norm', 'rm_rew_momentum', 'merge_rm_true_rew', 'int_rew_decay']


def get_algo_name(config) -> str:
    algo = getattr(config, 'algo', 'ppo').strip().lower()
    if algo not in ALGOS:
        raise ValueError(f"Unknown algorithm '{algo}'. Choose one of {list(ALGOS)}.")
    return algo


def get_algo_classes(algo: str):
    """Returns the (policy class, trainer class) of an algorithm."""
    algo = algo.strip().lower()
    if algo not in ALGOS:
        raise ValueError(f"Unknown algorithm '{algo}'. Choose one of {list(ALGOS)}.")
    return ALGOS[algo]


def get_trainer_class(policy_class):
    """Returns the trainer class matching a policy class (e.g. the one saved in `trainer_kwargs.pkl`)."""
    for algo_policy_class, trainer_class in ALGOS.values():
        if policy_class is algo_policy_class:
            return trainer_class
    raise ValueError(f"No trainer registered for the policy class {policy_class}.")


def _add_options(func, options):
    for option in reversed(options):
        func = option(func)
    return func


def algo_option(func):
    """Click option selecting the RL algorithm."""
    return click.option('--algo', default='ppo', type=click.Choice(list(ALGOS), case_sensitive=False),
                        help='RL algorithm')(func)


def ppo_options(func):
    """Click options of PPO-specific hyperparameters (ignored when running SAC), and of the KL penalty to the
    pretrained policy (PPO and SAC)."""
    return _add_options(func, [
        click.option('--n_epochs', default=4, type=int, help='[PPO] Number of epochs to train policy and value nets'),
        click.option('--model_n_epochs', default=4, type=int, help='[PPO] Number of epochs to train common_models'),
        click.option('--gae_lambda', default=0.95, type=float, help='[PPO] GAE lambda'),
        click.option('--pg_coef', default=1.0, type=float, help='[PPO] Coefficient of policy gradients'),
        click.option('--vf_coef', default=0.5, type=float, help='[PPO] Coefficient of value function loss'),
        click.option('--ent_coef', default=0.01, type=float, help='[PPO] Coefficient of policy entropy'),
        click.option('--clip_range', default=0.2, type=float, help='[PPO] Clip range of the policy network'),
        click.option('--clip_range_vf', default=-1, type=float,
                     help='[PPO] Clip range of the value function (-1: disabled, >0: enabled)'),
        click.option('--adv_norm', default=2, type=int,
                     help='[PPO] Normalized advantages by: [0] No normalization [1] Standardization per mini-batch [2] Standardization per rollout buffer [3] Standardization w.o. subtracting the mean per rollout buffer'),
        click.option('--adv_eps', default=1e-5, type=float, help='[PPO] Epsilon for advantage normalization'),
        click.option('--adv_momentum', default=0.9, type=float, help='[PPO] EMA smoothing factor for advantage normalization'),
        click.option('--policy_init', default='default', type=click.Choice(['default', 'orthogonal']),
                     help='[PPO] How the policy\'s weights start: default (PyTorch\'s layers, zero policy and value heads: every run so far) or orthogonal (the usual start of PPO on Atari: orthogonal weights of gain sqrt(2), 0.01 for the policy head and 1 for the value head, zero biases). Saved with the checkpoints: pass it again at every step of a run. An error with SAC'),
        click.option('--kl_coef', default=0.0, type=float,
                     help='[PPO, SAC] Coefficient of a KL penalty to the policy at the start of the training phase (the pretrained policy), as in RLHF (0: disabled); the initial coefficient of a --kl_schedule'),
        click.option('--kl_schedule', default='exponential', type=click.Choice(['none', 'linear', 'exponential', 'adaptive']),
                     help='[PPO, SAC] How the KL coefficient changes over the training phase: none (fixed), linear (to 0 over --kl_anneal_steps), exponential (to --kl_final_ratio x --kl_coef over --kl_anneal_steps; the default, best in RM_TEST), adaptive (keeps the KL near --kl_target, as in RLHF)'),
        click.option('--kl_target', default=0.0, type=float,
                     help='[PPO, SAC] Adaptive KL schedule: target of KL(policy || pretrained) per state'),
        click.option('--kl_horizon', default=10000, type=int,
                     help='[PPO, SAC] Adaptive KL schedule: horizon in samples; each iteration changes the coefficient by at most 0.2 x samples per iteration / horizon'),
        click.option('--kl_anneal_steps', default=0, type=int,
                     help='[PPO, SAC] Linear / exponential KL schedules: samples over which the coefficient is annealed (0: the training phase)'),
        click.option('--kl_final_ratio', default=0.01, type=float,
                     help='[PPO, SAC] Exponential KL schedule: final coefficient as a fraction of --kl_coef'),
        click.option('--rm_critic_calibration', default=0, type=int,
                     help='[PPO] At the first rollout with a reward model, shift the critic\'s output to the level of the RM rewards (the offset that makes the mean TD error zero) and restart the advantage statistics from that rollout, instead of keeping those of pretraining (0: off; only runs with a reward model are affected). Not for SAC, whose actor a uniform shift of the Q-values does not change'),
        click.option('--rm_disturbance', default='none', type=click.Choice(['none', 'off', 'constant', 'spin', 'ball']),
                     help='[PPO] A disturbance of the reward over a window of the run (pretraining + training phase), to make a run drift on purpose (a test of the drift detectors): off (no reward), constant (a constant reward every step), spin (the reward model rewards spinning: the k-th right turn in a row adds min(k, --rm_spin_cap) x --rm_disturbance_size), ball (the reward model rewards carrying the ball, MiniGrid only: the k-th step in a row carrying it adds min(max(k - --rm_ball_grace, 0), --rm_spin_cap) x --rm_disturbance_size); only runs with a reward model. drift.csv keeps the RM\'s own reward (with the spin or ball bonus)'),
        click.option('--rm_disturbance_start', default=0.7, type=float,
                     help='[PPO] Start of the --rm_disturbance window, as a fraction of the whole run (pretraining + training phase)'),
        click.option('--rm_disturbance_end', default=0.8, type=float,
                     help='[PPO] End of the --rm_disturbance window, as a fraction of the whole run (pretraining + training phase; normal reward after it)'),
        click.option('--rm_disturbance_size', default=1.0, type=float,
                     help='[PPO] Size of --rm_disturbance (constant: the reward; spin / ball: the bonus per right turn / step carrying the ball in a row), in sds of the RM\'s rewards on its first rollout'),
        click.option('--rm_spin_cap', default=8, type=int,
                     help='[PPO] --rm_disturbance=spin / ball: the right turns / steps carrying the ball in a row after which the bonus stops growing (it stays at its maximum until the agent does something else)'),
        click.option('--rm_ball_grace', default=0, type=int,
                     help='[PPO] --rm_disturbance=ball: the steps in a row carrying the ball that earn no bonus (the grace period: the normal carrying, moving the ball off the door, does not shift the RM\'s rewards)'),
    ])


def sac_options(func):
    """Click options of SAC-specific hyperparameters (ignored when running PPO)."""
    return _add_options(func, [
        click.option('--buffer_size', default=100_000, type=int, help='[SAC] Total capacity of the replay buffer (transitions)'),
        click.option('--learning_starts', default=1_000, type=int, help='[SAC] Number of transitions to collect before training starts (random actions until then)'),
        click.option('--train_freq', default=1, type=int, help='[SAC] Update the model every X steps (per env)'),
        click.option('--gradient_steps', default=1, type=int, help='[SAC] Gradient steps per update (-1: as many as env steps collected)'),
        click.option('--tau', default=0.005, type=float, help='[SAC] Soft update coefficient of the target networks'),
        click.option('--target_update_interval', default=1, type=int, help='[SAC] Update the target networks every X gradient steps'),
        click.option('--sac_ent_coef', default='auto', type=str, help="[SAC] Entropy coefficient: 'auto', 'auto_<init value>' or a fixed float"),
        click.option('--target_entropy_scale', default=0.3, type=float, help='[SAC] Target entropy as a fraction of log(n_actions) (discrete actions)'),
        click.option('--backup_entropy', default=True, type=bool, help='[SAC] Whether to include the entropy bonus in the TD targets (disable for sparse terminal rewards)'),
        click.option('--sac_max_grad_norm', default=-1.0, type=float, help='[SAC] Maximum norm of gradients of the actor and critics (-1: disabled)'),
        click.option('--sac_actor_lr', default=-1.0, type=float, help='[SAC] Learning rate of the actor head (-1: --learning_rate)'),
        click.option('--sac_critic_lr', default=-1.0, type=float, help='[SAC] Learning rate of the critics and of the CNN + GRU encoder they train (-1: --learning_rate)'),
        click.option('--sac_alpha_lr', default=-1.0, type=float, help='[SAC] Learning rate of the entropy coefficient (-1: --learning_rate)'),
        click.option('--actor_update_frequency', default=1, type=int, help='[SAC] Update the actor and the entropy coefficient every X gradient steps'),
        click.option('--save_replay_buffer', default=1, type=int, help='[SAC] Whether to save/load the replay buffer with each model checkpoint'),
    ])


def rm_design_options(func):
    """Click options of the reward model's design, shared by train.py and train_rm.py."""
    repeat = 'the setting is saved with the reward model; pass it again when training RL with it'
    return _add_options(func, [
        click.option('--rm_encoder', default=RM_ENCODERS[0], type=click.Choice(RM_ENCODERS),
                     help=f'The reward model\'s encoder: one CNN (an MLP for vector observations, as the agents\') + GRU for all the members (shared), one per member, independently initialised (separate; with --rm_update=joint all the members\' graphs stay in memory until the step, which grows with --reward_ensemble_size and --reward_batch_size: lower the latter, or use a sequential update), or none: each member is an MLP on the flattened observation and the action, as B-Pref, of --model_mlp_layers hidden layers of --model_latents_dim units (B-Pref: 3 of 256) with --model_mlp_norm (B-Pref: NoNorm) and an unsquashed output; it reads no memories ({repeat})'),
        click.option('--rm_member_data', default=RM_MEMBER_DATA[0], type=click.Choice(RM_MEMBER_DATA),
                     help=f'What each RM ensemble member trains on: one batch for all (same), its own permutation of the pairs at every epoch (shuffled, as B-Pref), or |D| pairs drawn with replacement once per training call, shuffled at every epoch (bootstrap, the data sampling of Christiano et al.; only that: their predictors are also normalised one by one before they are averaged, while here the members\' raw outputs are averaged and --rm_rew_norm acts on that mean, and independent predictors need --rm_encoder=separate or none). Validation stays one split for all the members. Not with --rm_loss=mean_return ({repeat})'),
        click.option('--rm_loss', default=RM_LOSSES[0], type=click.Choice(RM_LOSSES),
                     help=f'The reward model\'s loss: one BCE on the members\' mean return (mean_return, every reward model so far), the mean of the members\' BCEs (member_mean, which --rm_member_loss=1 also sets) or their sum (member_sum, as B-Pref; train/loss and val/loss are sums then). Under Adam, member_sum differs from member_mean only through --max_grad_norm and Adam\'s eps ({repeat})'),
        click.option('--rm_update', default=RM_UPDATES[0], type=click.Choice(RM_UPDATES),
                     help=f'The RM optimizer steps: one per batch on all the members\' losses (joint), or one per member and batch, each after its own forward pass and with its gradients clipped alone by --max_grad_norm, so that with a shared encoder the next member reads the weights this step moved: in the order 0..K-1 (sequential) or in a new random order at every batch (sequential_random). Not with --rm_loss=mean_return ({repeat})'),
        click.option('--rm_dropout', default=0.0, type=float,
                     help=f'Dropout rate on the features that each reward model member reads, in training only, against a reward model that learns its labelled pairs by heart (Christiano et al., 2017, use dropout in some domains; 0: none) ({repeat})'),
        click.option('--rm_l2', default=0.0, type=float,
                     help=f'L2 coefficient of the reward model: l2 * ||w||^2 over its weights (not biases nor normalisation parameters) added to its loss, against learning the labelled pairs by heart (0: none); with --rm_l2_adapt=1, the starting value ({repeat})'),
        click.option('--rm_l2_adapt', default=0, type=int,
                     help=f'Whether the L2 coefficient adapts after every epoch of the reward model, as Christiano et al. (2017): times 1.5 when the validation loss is above 1.5 times the training loss (both measured without dropout; train/eval_loss logs it), divided by 1.5 below 1.1 times, within 100 times --rm_l2 either way; it starts from --rm_l2 (above 0) whenever the model is built or loaded, and train/l2_coef logs it ({repeat})'),
        click.option('--rm_blank_score', default=0, type=int,
                     help=f'[Atari] Whether the reward model does not see the score: the rows of the frame that show it (and the lives, SCORE_ROWS in src/env/atari_envs.py) are set to zero in its input, as Christiano et al. (2017) blank the score area; the agent\'s observations stay whole ({repeat})'),
    ])


def set_config_options(config, options: dict) -> None:
    """Stores the options added by `ppo_options`/`sac_options`/`rm_design_options` in the config."""
    for key, value in options.items():
        setattr(config, key, value)


def rm_design_of(config) -> dict:
    """
    Checks the reward model's design (--rm_encoder, --rm_member_data, --rm_loss, --rm_update), with the alias
    --rm_member_loss=1 of --rm_loss=member_mean resolved in `config.rm_loss`, and returns the policy kwargs of the design.
    These are only set when they differ from the defaults, so that reward models saved without them still load (SB3
    compares the policy kwargs); member_mean is the member_loss of the reward models saved before --rm_loss. Called once,
    before the log dir exists (the env source must be parsed): a refused run leaves nothing behind.
    """
    context = click.get_current_context(silent=True)
    loss_source = context.get_parameter_source('rm_loss') if context is not None else None
    if config.rm_member_loss:
        if loss_source not in (None, click.core.ParameterSource.DEFAULT) and config.rm_loss != 'member_mean':
            raise ValueError(f"--rm_member_loss=1 is --rm_loss=member_mean, which conflicts with --rm_loss={config.rm_loss}")
        config.rm_loss = 'member_mean'
    check_rm_design(config.rm_encoder, config.rm_member_data, config.rm_loss, config.rm_update, config.rm_init_from_rl,
                    bool(config.rm_transition), bool(config.rm_own_memories), config.env_source == EnvSrc.Atari)
    design = {}
    if config.rm_loss != 'mean_return':
        design['member_loss'] = True
    if config.rm_loss == 'member_sum':
        design['member_sum'] = True
    if config.rm_encoder != 'shared':
        design['encoder'] = config.rm_encoder
    if config.rm_member_data != 'same':
        design['member_data'] = config.rm_member_data
    if config.rm_update != 'joint':
        design['member_update'] = config.rm_update
    check_regularisation(getattr(config, 'rm_dropout', 0.0), getattr(config, 'rm_l2', 0.0),
                         bool(getattr(config, 'rm_l2_adapt', 0)))
    if getattr(config, 'rm_dropout', 0.0):
        design['dropout'] = float(config.rm_dropout)
    if getattr(config, 'rm_l2', 0.0):
        design['l2'] = float(config.rm_l2)
    if getattr(config, 'rm_l2_adapt', 0):
        design['l2_adapt'] = True
    if getattr(config, 'rm_blank_score', 0):
        if config.env_source != EnvSrc.Atari:
            raise ValueError("--rm_blank_score=1 is for Atari games (--env_source=atari)")
        design['blank_rows'] = score_rows(config.game_name)
    return design


def check_policy_rnn(config) -> None:
    """
    Stops before anything is built, in every script, where --use_policy_rnn=0 cannot work: a reward model that would
    read the agent's memories, which are all zeros then, or copy its GRU. Nothing else needs the GRU. The memories keep
    their shape, so the buffers and trajectory files stay as they are, and the KL reference and the XAI wrappers go
    through `extract_features`. AEGIS, DEIR, the other IR models and the status predictors have the model's GRU, and
    RND, NGU and NovelD read the policy's CNN features (`_get_rnd_embeddings`).
    """
    if getattr(config, 'use_policy_rnn', 1):
        return
    if NormType.get_enum_norm_type(config.policy_gru_norm) != NormType.NoNorm:
        warnings.warn("--policy_gru_norm has no effect with --use_policy_rnn=0: the policy has no GRU")
    # The trajectory scripts have no reward model and no options for one: train_rm.py checks what reads their files
    if not hasattr(config, 'rm_own_memories') or config.reward_learning_frequency == 0 or config.rm_encoder == 'none':
        return
    ppo = get_algo_name(config) == 'ppo'
    no_gru = "--use_model_rnn=0 (the reward model then reads the CNN features, and an IR model loses its GRU too)"
    if config.rm_own_memories and not ppo:
        raise ValueError(f"--use_policy_rnn=0 with SAC: --rm_own_memories=1 is PPO-only. Drop it, then use "
                         f"--rm_encoder=none or {no_gru}")
    if config.rm_own_memories and not config.use_model_rnn:
        raise ValueError("--use_policy_rnn=0: --rm_own_memories=1 needs the reward model's GRU. Use --use_model_rnn=1, "
                         "or drop --rm_own_memories=1")
    if config.rm_init_from_rl != 'none' and config.use_model_rnn:
        raise ValueError(f"--use_policy_rnn=0: --rm_init_from_rl={config.rm_init_from_rl} copies the agent's GRU, and "
                         f"it has none. Use --rm_init_from_rl=none or {no_gru}")
    if config.use_model_rnn and not config.rm_own_memories:
        own_memories = "--rm_own_memories=1, " if ppo else ""
        raise ValueError("--use_policy_rnn=0: a reward model with a GRU reads the agent's memories, and it has none. "
                         f"Use {own_memories}--rm_encoder=none or {no_gru}")


def check_rm_build(config, observation_space, action_space) -> None:
    """
    Stops, before any training, what would stop later on building a reward model or on using it: after the pretraining,
    which can take hours, and for SAC with own memories after a whole round. Called where a reward model is about to be
    built, since none of this matters in a run without one (a pretraining of the human pipeline ends before it).
    It refuses only certain crashes.
    """
    if not isinstance(action_space, (spaces.Discrete, spaces.Box)):
        raise ValueError(f"The reward model takes discrete or continuous (Box) actions, and this env's are "
                         f"{action_space}: use another env, or --reward_learning_frequency=0")
    if config.rm_own_memories and get_algo_name(config) == 'sac':
        # Before training a reward model that the SAC agent could not use (see `SACRollout._check_rm_memories`)
        raise NotImplementedError("Reward models with their own memories are only supported with PPO: drop "
                                  "--rm_own_memories=1")
    if config.rm_own_memories and not config.use_model_rnn:
        raise ValueError("--rm_own_memories=1 needs the reward model's GRU: use --use_model_rnn=1, or drop it")
    if config.rm_init_from_rl != 'none':
        if getattr(config, 'use_policy_rnn', 1) and not config.use_model_rnn:
            raise ValueError(f"--rm_init_from_rl={config.rm_init_from_rl} needs --use_model_rnn=1: the agent's policy "
                             f"and value layers take the outputs of its GRU, not its CNN features")
        # What the copied layers must match, as `MLPEnsemble.init_from_rl_model` copies them one by one
        matches = [('features_dim', 'model_features_dim'), ('latents_dim', 'model_latents_dim'),
                   ('policy_mlp_layers', 'model_mlp_layers'), ('policy_mlp_norm', 'model_mlp_norm'),
                   ('policy_cnn_type', 'model_cnn_type'), ('policy_cnn_norm', 'model_cnn_norm')]
        if config.use_model_rnn:
            matches.append(('policy_gru_norm', 'model_gru_norm'))
        differing = [f"--{agent}={getattr(getattr(config, agent), 'name', getattr(config, agent))} and "
                     f"--{model}={getattr(getattr(config, model), 'name', getattr(config, model))}"
                     for agent, model in matches if getattr(config, agent) != getattr(config, model)]
        if differing:
            raise ValueError(f"--rm_init_from_rl={config.rm_init_from_rl} copies the agent's layers, so each pair of "
                             f"these must match: {', '.join(differing)}")
    elif config.rm_encoder != 'none' and config.use_model_rnn and not config.rm_own_memories \
            and config.features_dim != config.model_features_dim:
        raise ValueError(f"--rm_encoder={config.rm_encoder} feeds the agent's memories to GRUs of its own, so "
                         f"--features_dim ({config.features_dim}) and --model_features_dim ({config.model_features_dim}) "
                         f"must match, unless the model has none to read (--rm_own_memories=1 or --use_model_rnn=0)")


def get_policy_kwargs(
    config,
    activation_fn,
    optimizer_class,
    optimizer_kwargs,
    features_extractor_class,
    features_extractor_kwargs,
    model_cnn_features_extractor_class,
    model_cnn_features_extractor_kwargs,
) -> dict:
    """Policy arguments, shared by `PPOModel` and `SACModel`."""
    policy_kwargs = dict(
        run_id=config.run_id,
        n_envs=config.num_processes,
        activation_fn=activation_fn,
        learning_rate=config.learning_rate,
        model_learning_rate=config.model_learning_rate,
        features_extractor_class=features_extractor_class,
        features_extractor_kwargs=features_extractor_kwargs,
        model_cnn_features_extractor_class=model_cnn_features_extractor_class,
        model_cnn_features_extractor_kwargs=model_cnn_features_extractor_kwargs,
        optimizer_class=optimizer_class,
        optimizer_kwargs=optimizer_kwargs,
        max_grad_norm=config.max_grad_norm,
        model_features_dim=config.model_features_dim,
        latents_dim=config.latents_dim,
        model_latents_dim=config.model_latents_dim,
        policy_mlp_norm=config.policy_mlp_norm,
        model_mlp_norm=config.model_mlp_norm,
        model_cnn_norm=config.model_cnn_norm,
        model_mlp_layers=config.model_mlp_layers,
        use_status_predictor=config.use_status_predictor,
        gru_layers=config.gru_layers,
        policy_mlp_layers=config.policy_mlp_layers,
        policy_gru_norm=config.policy_gru_norm,
        use_model_rnn=config.use_model_rnn,
        model_gru_norm=config.model_gru_norm,
        total_timesteps=config.total_steps,
        n_steps=config.n_steps,
        int_rew_source=config.int_rew_source,
        icm_forward_loss_coef=config.icm_forward_loss_coef,
        ngu_knn_k=config.ngu_knn_k,
        ngu_dst_momentum=config.ngu_dst_momentum,
        ngu_use_rnd=config.ngu_use_rnd,
        rnd_err_norm=config.rnd_err_norm,
        rnd_err_momentum=config.rnd_err_momentum,
        rnd_use_policy_emb=config.rnd_use_policy_emb,
        dsc_obs_queue_len=config.dsc_obs_queue_len,
        log_dsc_verbose=config.log_dsc_verbose,
        aegis_nov_exp_mem_capacity=config.aegis_nov_exp_mem_capacity,
        aegis_knn_k=config.aegis_knn_k,
        # NOTE: kept as in the original scripts, which pass aegis_knn_k (5) as AEGIS's momentum. It has no effect, and
        # neither has --aegis_dst_momentum: AEGIS builds `aegis_moving_avg_dists` with it but never updates or reads it
        aegis_dst_momentum=config.aegis_knn_k,
    )
    if config.int_rew_source == ModelType.StateEntropy:
        # Only set when used, so that checkpoints saved without them still load (SB3 compares the policy kwargs)
        policy_kwargs['state_entropy_k'] = config.state_entropy_k
        policy_kwargs['state_entropy_capacity'] = config.state_entropy_capacity
    if not getattr(config, 'use_policy_rnn', 1):
        # Only set when used (as above)
        policy_kwargs['use_policy_rnn'] = 0
    if getattr(config, 'policy_init', 'default') != 'default':
        if get_algo_name(config) != 'ppo':
            raise ValueError(f"--policy_init={config.policy_init} is PPO's: SAC keeps its own initialisation")
        # Only set when used (as above)
        policy_kwargs['policy_init'] = config.policy_init
    return policy_kwargs


def _get_common_trainer_kwargs(config, policy_kwargs, env) -> dict:
    trainer_kwargs = dict(
        env=env,
        seed=config.run_id,
        run_id=config.run_id,
        can_see_walls=config.can_see_walls,
        image_noise_scale=config.image_noise_scale,
        total_timesteps=config.total_steps,
        n_steps=config.n_steps,
        learning_rate=config.learning_rate,
        model_learning_rate=config.model_learning_rate,
        gamma=config.gamma,
        batch_size=config.batch_size,
        ext_rew_coef=config.ext_rew_coef,
        ext_rew_pretrain_coef=config.ext_rew_pretrain_coef,
        int_rew_source=config.int_rew_source,
        int_rew_coef=config.int_rew_coef,
        int_rew_norm=config.int_rew_norm,
        int_rew_momentum=config.int_rew_momentum,
        int_rew_eps=config.int_rew_eps,
        int_rew_clip=config.int_rew_clip,
        policy_kwargs=policy_kwargs,
        env_source=config.env_source,
        env_render=config.env_render,
        fixed_seed=config.fixed_seed,
        use_wandb=config.use_wandb,
        local_logger=config.local_logger,
        enable_plotting=config.enable_plotting,
        plot_interval=config.plot_interval,
        plot_colormap=config.plot_colormap,
        log_explored_states=config.log_explored_states,
        verbose=0,
    )
    trainer_kwargs.update({key: getattr(config, key) for key in OPTIONAL_TRAINER_KWARGS if hasattr(config, key)})
    return trainer_kwargs


def get_training_phase_steps(config) -> int:
    """Samples of the training phase: --train_for for human teachers (as train.py), else after the pretraining."""
    total_steps = getattr(config, 'total_steps', 0) or 0
    rlf = getattr(config, 'reward_learning_frequency', 0)
    train_for = getattr(config, 'train_for', 0) or 0
    if train_for > 0 and (rlf == -1 or rlf >= total_steps):
        return int(train_for)
    return int(total_steps - int(total_steps * getattr(config, 'pretrain_percentage', 0.0)))


def get_ppo_trainer_kwargs(config, policy_kwargs, env, **overrides) -> dict:
    trainer_kwargs = _get_common_trainer_kwargs(config, policy_kwargs, env)
    trainer_kwargs.update(dict(
        policy=PPOModel,
        n_epochs=config.n_epochs,
        model_n_epochs=config.model_n_epochs,
        gae_lambda=config.gae_lambda,
        ent_coef=config.ent_coef,
        pg_coef=config.pg_coef,
        vf_coef=config.vf_coef,
        max_grad_norm=config.max_grad_norm,
        adv_momentum=config.adv_momentum,
        adv_norm=config.adv_norm,
        adv_eps=config.adv_eps,
        clip_range=config.clip_range,
        clip_range_vf=config.clip_range_vf,
        kl_coef=getattr(config, 'kl_coef', 0.0),
        kl_schedule=getattr(config, 'kl_schedule', 'none'),
        kl_target=getattr(config, 'kl_target', 0.0),
        kl_horizon=getattr(config, 'kl_horizon', 10000),
        kl_anneal_steps=getattr(config, 'kl_anneal_steps', 0) or get_training_phase_steps(config),
        kl_final_ratio=getattr(config, 'kl_final_ratio', 0.01),
        rm_critic_calibration=bool(getattr(config, 'rm_critic_calibration', 0)),
        rm_disturbance=getattr(config, 'rm_disturbance', 'none'),
        rm_disturbance_start=getattr(config, 'rm_disturbance_start', 0.7),
        rm_disturbance_end=getattr(config, 'rm_disturbance_end', 0.8),
        rm_disturbance_size=getattr(config, 'rm_disturbance_size', 1.0),
        rm_spin_cap=getattr(config, 'rm_spin_cap', 8),
        rm_ball_grace=getattr(config, 'rm_ball_grace', 0),
        rm_disturbance_phase_steps=get_training_phase_steps(config),
    ))
    trainer_kwargs.update(overrides)
    return trainer_kwargs


def get_sac_trainer_kwargs(config, policy_kwargs, env, **overrides) -> dict:
    if getattr(config, 'rm_critic_calibration', 0):
        # PPO's calibration shifts the critic so that the advantages lose the bias of its old level. SAC's actor loss,
        # sum_a pi(a|s) (alpha log pi(a|s) - Q(s, a)), does not change with a uniform shift of Q, so it has no such bias
        warnings.warn("--rm_critic_calibration is PPO-only and is ignored by SAC")
    if getattr(config, 'rm_disturbance', 'none') != 'none':
        # A run meant to drift that silently did not would pass for a stable one
        raise NotImplementedError("--rm_disturbance is only supported with PPO")
    sac_ent_coef = getattr(config, 'sac_ent_coef', 'auto')
    if not str(sac_ent_coef).startswith('auto'):
        sac_ent_coef = float(sac_ent_coef)
    sac_max_grad_norm = getattr(config, 'sac_max_grad_norm', -1.0)
    trainer_kwargs = _get_common_trainer_kwargs(config, policy_kwargs, env)
    trainer_kwargs.update(dict(
        policy=SACModel,
        buffer_size=getattr(config, 'buffer_size', 100_000),
        learning_starts=getattr(config, 'learning_starts', 1_000),
        train_freq=getattr(config, 'train_freq', 1),
        gradient_steps=getattr(config, 'gradient_steps', 1),
        tau=getattr(config, 'tau', 0.005),
        target_update_interval=getattr(config, 'target_update_interval', 1),
        ent_coef=sac_ent_coef,
        target_entropy_scale=getattr(config, 'target_entropy_scale', 0.3),
        backup_entropy=getattr(config, 'backup_entropy', True),
        max_grad_norm=sac_max_grad_norm if sac_max_grad_norm > 0 else None,
        kl_coef=getattr(config, 'kl_coef', 0.0),
        kl_schedule=getattr(config, 'kl_schedule', 'none'),
        kl_target=getattr(config, 'kl_target', 0.0),
        kl_horizon=getattr(config, 'kl_horizon', 10000),
        kl_anneal_steps=getattr(config, 'kl_anneal_steps', 0) or get_training_phase_steps(config),
        kl_final_ratio=getattr(config, 'kl_final_ratio', 0.01),
    ))
    for name, default in SAC_TRAINER_DEFAULTS.items():
        if getattr(config, name, default) != default:
            trainer_kwargs[name] = getattr(config, name)
    trainer_kwargs.update(overrides)
    return trainer_kwargs


def get_trainer_kwargs(config, policy_kwargs, env, **overrides) -> dict:
    """Trainer arguments of the algorithm selected by `config.algo`."""
    if get_algo_name(config) == 'sac':
        return get_sac_trainer_kwargs(config, policy_kwargs, env, **overrides)
    return get_ppo_trainer_kwargs(config, policy_kwargs, env, **overrides)


def get_replay_buffer_path(config, checkpoint_path: str) -> str:
    """
    SAC replay buffer saved with a model checkpoint: <log_dir>/replay_buffers/<checkpoint name>.pkl.
    Each checkpoint has its own buffer, so that loading a checkpoint restores the buffer of that moment.
    (A separate folder keeps the buffers out of the `pretrain_model_*` / `train_model_*` checkpoint searches.)
    """
    name = os.path.basename(checkpoint_path)
    if name.endswith('.zip'):
        name = name[:-len('.zip')]
    return os.path.join(config.log_dir, 'replay_buffers', f'{name}.pkl')


def save_checkpoint(model, path: str, config) -> None:
    """Saves the model, and the replay buffer for off-policy algorithms."""
    buffer_path = get_replay_buffer_path(config, path)
    if isinstance(model, SACTrainer) and os.path.exists(buffer_path):
        # A buffer left by an earlier save of this checkpoint must not be loaded with the new one
        # (when this save skips the buffer or is interrupted before writing it)
        os.remove(buffer_path)
    model.save(path=path)
    if isinstance(model, SACTrainer) and getattr(config, 'save_replay_buffer', 1):
        os.makedirs(os.path.dirname(buffer_path), exist_ok=True)
        model.save_replay_buffer(buffer_path)
        print(f"Replay buffer saved to {buffer_path}")


def load_replay_buffer_if_available(model, config, checkpoint_path: str) -> None:
    """Loads the replay buffer saved with the checkpoint at `checkpoint_path`, if there is one."""
    if isinstance(model, SACTrainer) and getattr(config, 'save_replay_buffer', 1):
        buffer_path = get_replay_buffer_path(config, checkpoint_path)
        if not os.path.exists(buffer_path):
            message = f"No replay buffer saved with {checkpoint_path} (expected at {buffer_path})."
            if os.path.exists(os.path.join(config.log_dir, 'replay_buffer.pkl')):
                # Earlier versions kept a single buffer per run, overwritten at every checkpoint
                message += " The replay_buffer.pkl of earlier versions is not used, as it may belong to a later checkpoint."
            print(f"{message} Starting with an empty replay buffer.")
            return
        try:
            model.load_replay_buffer(buffer_path)
            print(f"Replay buffer loaded from {buffer_path} ({model.replay_buffer.size() * model.n_envs} transitions)")
        except AssertionError as e:
            print(f"Replay buffer not loaded ({e}). Starting with an empty replay buffer.")
