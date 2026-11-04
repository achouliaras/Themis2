"""
Helpers shared by the entry-point scripts (train.py, train_rm.py,
generate_trajectories.py, video_pipeline.py) to build and switch between
the supported RL algorithms (PPO and SAC).
"""
import os
import click
import warnings

from src.algo.ppo_model import PPOModel
from src.algo.ppo_trainer import PPOTrainer
from src.algo.sac_model import SACModel
from src.algo.sac_trainer import SACTrainer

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
        click.option('--save_replay_buffer', default=1, type=int, help='[SAC] Whether to save/load the replay buffer with each model checkpoint'),
    ])


def set_config_options(config, options: dict) -> None:
    """Stores the options added by `ppo_options`/`sac_options` in the config."""
    for key, value in options.items():
        setattr(config, key, value)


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
    return dict(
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
