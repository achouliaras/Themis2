import json
import types
import zipfile

import gymnasium as gym
import numpy as np
import pytest
import torch as th
from stable_baselines3.common.utils import set_random_seed
from torch import nn

from src.algo.buffers.sac_buffer import SACReplayBuffer
from src.algo.common_models.cnns import BatchNormCnnFeaturesExtractor, CnnFeaturesExtractor, \
    LayerNormCnnFeaturesExtractor
from src.algo.reward_models.mlp_ensemble import MLPEnsemble
from src.algo.sac_model import SACModel, MlpFeaturesExtractor, get_features_extractor_for_obs
from src.algo.sac_trainer import SACTrainer, SAC_TRAINER_DEFAULTS
from src.env.subproc_vec_env import CustomSubprocVecEnv
from src.utils.enum_types import ModelType, NormType, EnvSrc
from src.utils.loggers import StatisticsLogger
from tests.common import FEATURES_DIM, ALL_INT_REW_SOURCES, make_policy_kwargs, make_minigrid_env


def make_trainer(env, env_source, int_rew_source=ModelType.NoModel, **kwargs):
    trainer_kwargs = dict(
        policy=SACModel, env=env, run_id=0, n_steps=32, learning_starts=16, batch_size=16, buffer_size=1000,
        policy_kwargs=make_policy_kwargs(int_rew_source, n_envs=env.num_envs), int_rew_source=int_rew_source,
        int_rew_coef=1e-2, int_rew_norm=1, int_rew_momentum=0.9, env_source=env_source, seed=0,
    )
    trainer_kwargs.update(kwargs)
    return SACTrainer(**trainer_kwargs)


# ----------------------------------------------------------------------------------------------------
# Replay buffer
# ----------------------------------------------------------------------------------------------------

def make_buffer(capacity=8, n_envs=2, action_space=gym.spaces.Discrete(3), **kwargs):
    obs_space = gym.spaces.Box(0, 255, (3, 5, 5), dtype=np.uint8)
    return SACReplayBuffer(
        capacity, obs_space, action_space, "cpu", n_envs=n_envs,
        dim_policy_traj=4, dim_model_traj=6, gru_layers=1, obs_dtype=np.uint8, **kwargs
    )


def add_steps(buffer, n_steps, true_reward=1.0, rm_reward=0.0, int_reward=0.0, dones=None, timeouts=None):
    n_envs = buffer.n_envs
    for step in range(n_steps):
        buffer.add(
            obs=np.full((n_envs, 3, 5, 5), step, dtype=np.float64),
            new_obs=np.full((n_envs, 3, 5, 5), step + 1, dtype=np.float64),
            last_policy_mem=th.zeros(n_envs, 1, 4),
            next_policy_mem=th.ones(n_envs, 1, 4),
            last_model_mem=th.zeros(n_envs, 1, 6),
            action=np.full((n_envs, 1), step % 3),
            true_reward=np.full(n_envs, true_reward),
            rm_reward=np.full(n_envs, rm_reward),
            intrinsic_reward=np.full(n_envs, int_reward) if np.isscalar(int_reward) else int_reward[step],
            episode_start=np.zeros(n_envs),
            episode_done=np.zeros(n_envs) if dones is None else dones,
            timeout=np.zeros(n_envs) if timeouts is None else timeouts,
            curr_key_status=None, curr_door_status=None, curr_target_dist=None,
        )


def test_buffer_capacity_split_and_wrap_around():
    buffer = make_buffer(capacity=8, n_envs=2)
    assert buffer.buffer_size == 4
    add_steps(buffer, 3)
    assert buffer.size() == 3 and not buffer.full
    np.testing.assert_array_equal(buffer._last_positions(2), [1, 2])
    add_steps(buffer, 3)
    assert buffer.full and buffer.pos == 2 and buffer.size() == 4
    # Last 3 insertions wrap around the end of the buffer
    np.testing.assert_array_equal(buffer._last_positions(3), [3, 0, 1])
    assert buffer.observations.dtype == np.uint8


def test_buffer_sample_fields_and_shapes():
    buffer = make_buffer()
    add_steps(buffer, 4)
    batch = buffer.sample(5)
    assert batch.observations.shape == (5, 3, 5, 5) and batch.observations.dtype == th.float32
    assert batch.new_observations.shape == (5, 3, 5, 5)
    assert batch.last_policy_mems.shape == (5, 1, 4)
    assert batch.next_policy_mems.shape == (5, 1, 4)
    assert batch.last_model_mems.shape == (5, 1, 6)
    assert batch.actions.shape == (5, 1)
    for field in ["episode_starts", "episode_dones", "rewards", "dones", "true_rewards", "intrinsic_rewards"]:
        assert getattr(batch, field).shape == (5, 1), field
    # next observation is stored with the transition
    th.testing.assert_close(batch.new_observations, batch.observations + 1)
    assert batch.curr_key_status is None


def test_buffer_timeouts_keep_bootstrapping():
    buffer = make_buffer(capacity=2, n_envs=2)
    add_steps(buffer, 1, dones=np.array([1.0, 1.0]), timeouts=np.array([0.0, 1.0]))
    batch = buffer._get_samples(np.array([0, 0]), np.array([0, 1]))
    np.testing.assert_array_equal(batch.episode_dones.flatten().numpy(), [1.0, 1.0])
    # Truncated episodes are not treated as terminal for the TD target
    np.testing.assert_array_equal(batch.dones.flatten().numpy(), [1.0, 0.0])

    buffer.handle_timeout_termination = False
    batch = buffer._get_samples(np.array([0, 0]), np.array([0, 1]))
    np.testing.assert_array_equal(batch.dones.flatten().numpy(), [1.0, 1.0])


def test_buffer_extrinsic_reward_phases():
    buffer = make_buffer(ext_rew_coef=2.0, ext_rew_pretrain_coef=0.5)
    add_steps(buffer, 2, true_reward=1.0)
    buffer.pretrain
    np.testing.assert_allclose(buffer.sample(4).rewards.numpy(), 0.5)
    buffer.train
    np.testing.assert_allclose(buffer.sample(4).rewards.numpy(), 2.0)


def test_buffer_intrinsic_reward_normalization_and_decay():
    int_rews = np.array([[1.0, 3.0], [5.0, 7.0]])
    buffer = make_buffer(capacity=4, int_rew_coef=0.1, int_rew_norm=1, int_rew_momentum=None,
                         ext_rew_coef=0.0, total_timesteps=100)
    add_steps(buffer, 2, int_reward=int_rews)
    buffer.update_reward_stats(2)
    mean, std = int_rews.mean(), int_rews.std()
    assert buffer.int_rew_mean == pytest.approx(mean, rel=1e-3)
    assert buffer.int_rew_std == pytest.approx(std, rel=1e-3)

    batch = buffer._get_samples(np.array([0, 1]), np.array([1, 0]))
    expected = (np.array([3.0, 5.0]) - buffer.int_rew_mean) / (buffer.int_rew_std + buffer.int_rew_eps) * 0.1
    np.testing.assert_allclose(batch.intrinsic_rewards.flatten().numpy(), expected, rtol=1e-5)
    np.testing.assert_allclose(batch.rewards.flatten().numpy(), expected, rtol=1e-5)

    # Decay of intrinsic rewards outside of pretraining
    buffer.int_rew_decay = True
    buffer.update_curr_timesteps(50)
    assert buffer.get_curr_int_rew_coef() == pytest.approx(0.05)
    buffer.pretrain
    assert buffer.get_curr_int_rew_coef() == pytest.approx(0.1)


class FakeRewardModel(nn.Module):
    """Reward = action index + 10 * mean of the observation"""
    def __init__(self):
        super().__init__()
        self.dummy = nn.Parameter(th.zeros(1))
        self.calls = 0

    def r_hat(self, obs, act, mems):
        self.calls += 1
        assert not self.training
        return act.float() + 10 * obs.mean(dim=(1, 2, 3)) + self.dummy


class FakeTransitionRewardModel(FakeRewardModel):
    """FakeRewardModel's reward + 100 * mean of the next observation where it is the step's outcome"""
    transition = True

    def r_hat(self, obs, act, mems, next_obs=None, next_valid=None):
        return super().r_hat(obs, act, mems) + 100 * next_valid * next_obs.mean(dim=(1, 2, 3))


@pytest.mark.parametrize("timeouts", [np.array([0.0, 0.0]), np.array([0.0, 1.0])])
def test_buffer_relabel_rm_rewards_of_a_transition_reward_model(timeouts):
    # As in the rollouts: no next observation where the env ended the episode, the stored one (the episode's last) where
    # it was truncated or did not end. Env 0's episodes end every step, env 1's end too where `timeouts` is set
    buffer = make_buffer(capacity=6, n_envs=2, rm_rew_coef=1.0, rm_rew_norm=0, ext_rew_coef=1.0)
    add_steps(buffer, 3, true_reward=100.0, dones=np.array([1.0, timeouts[1]]), timeouts=timeouts)
    buffer.relabel_rm_rewards(FakeTransitionRewardModel().train(), batch_size=4)
    expected = np.array([(step % 3) + 10 * step for step in range(3)], dtype=np.float32)
    np.testing.assert_allclose(buffer.rm_rewards[:3], np.stack([expected, expected + 100 * np.arange(1, 4)], axis=1))


def test_buffer_relabel_rm_rewards():
    buffer = make_buffer(capacity=6, n_envs=2, rm_rew_coef=1.0, rm_rew_norm=0, ext_rew_coef=1.0)
    add_steps(buffer, 3, true_reward=100.0)
    reward_model = FakeRewardModel().train()
    buffer.relabel_rm_rewards(reward_model, batch_size=4)
    assert reward_model.training  # Mode is restored
    assert buffer.use_rm_rewards
    expected = np.array([(step % 3) + 10 * step for step in range(3)], dtype=np.float32)
    np.testing.assert_allclose(buffer.rm_rewards[:3], np.stack([expected, expected], axis=1))
    assert buffer.rm_rew_mean == pytest.approx(expected.mean())

    # Sampled rewards now come from the reward model instead of the environment
    batch = buffer._get_samples(np.array([0, 1, 2]), np.array([0, 1, 0]))
    np.testing.assert_allclose(batch.rewards.flatten().numpy(), expected)
    np.testing.assert_allclose(batch.true_rewards.flatten().numpy(), 100.0)

    # True rewards are only merged when requested
    buffer.include_true_rewards
    batch = buffer._get_samples(np.array([0, 1, 2]), np.array([0, 1, 0]))
    np.testing.assert_allclose(batch.rewards.flatten().numpy(), expected + 100.0)


# ----------------------------------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------------------------------

def make_model(obs_space, action_space, int_rew_source=ModelType.NoModel, norm=NormType.BatchNorm):
    return SACModel(obs_space, action_space, lambda _: 3e-4, **make_policy_kwargs(int_rew_source, norm))


def test_vector_observations_use_mlp_extractor():
    obs_space = gym.spaces.Box(-1, 1, (5,), dtype=np.float32)
    for cnn_cls, norm in [(BatchNormCnnFeaturesExtractor, NormType.BatchNorm),
                          (LayerNormCnnFeaturesExtractor, NormType.LayerNorm),
                          (CnnFeaturesExtractor, NormType.NoNorm)]:
        cls, kwargs = get_features_extractor_for_obs(obs_space, cnn_cls, dict(features_dim=8, model_type=0))
        assert cls is MlpFeaturesExtractor and kwargs["norm_type"] == norm
    # Image observations keep the CNN extractor
    img_space = gym.spaces.Box(0, 255, (3, 7, 7), dtype=np.uint8)
    cls, _ = get_features_extractor_for_obs(img_space, BatchNormCnnFeaturesExtractor, dict(features_dim=8))
    assert cls is BatchNormCnnFeaturesExtractor


@pytest.mark.parametrize("action_space", [gym.spaces.Discrete(4), gym.spaces.Box(-2.0, 3.0, (2,), dtype=np.float32)])
def test_model_forward(action_space):
    obs_space = gym.spaces.Box(0, 255, (3, 7, 7), dtype=np.uint8)
    model = make_model(obs_space, action_space).eval()
    obs = th.randint(0, 10, (5, 3, 7, 7)).float()
    mem = th.zeros(5, 1, FEATURES_DIM)
    with th.no_grad():
        actions, values, log_prob, memories = model.forward(obs, mem)
    assert values.shape == (5, 1) and log_prob.shape == (5,) and memories.shape == (5, 1, FEATURES_DIM)
    if isinstance(action_space, gym.spaces.Discrete):
        assert actions.shape == (5,) and actions.dtype == th.int64
        # Zero-initialized actor output layer: uniform policy
        th.testing.assert_close(log_prob, th.full((5,), -np.log(4.0)))
    else:
        assert actions.shape == (5, 2) and actions.abs().max() <= 1.0
        unscaled = model.unscale_action(actions.numpy())
        assert np.all(unscaled >= -2.0) and np.all(unscaled <= 3.0)
    with th.no_grad():
        det_actions, _, _, _ = model.forward(obs, mem, deterministic=True)
        det_actions_2, _, _, _ = model.forward(obs, mem, deterministic=True)
    th.testing.assert_close(det_actions, det_actions_2)
    # SB3's stateless predict
    predicted, _ = model.predict(obs.numpy().astype(np.uint8), deterministic=True)
    assert predicted.shape[0] == 5


def test_model_target_networks():
    obs_space = gym.spaces.Box(0, 255, (3, 7, 7), dtype=np.uint8)
    model = make_model(obs_space, gym.spaces.Discrete(3))
    model.train()
    for module in model.critic_target_modules():
        assert not module.training
        assert all(not p.requires_grad for p in module.parameters())

    # Encoder is optimized with the critics only
    encoder_params = {id(p) for p in model.features_extractor.parameters()}
    encoder_params |= {id(p) for rnn in model.policy_rnns for p in rnn.parameters()}
    actor_opt_params = {id(p) for group in model.actor_optimizer.param_groups for p in group["params"]}
    critic_opt_params = {id(p) for group in model.critic_optimizer.param_groups for p in group["params"]}
    assert not (encoder_params & actor_opt_params)
    assert encoder_params <= critic_opt_params
    assert {id(p) for p in model.critic.parameters()} <= critic_opt_params

    # Soft and hard updates
    with th.no_grad():
        for p in model.critic_parameters():
            p.add_(1.0)
    target_before = [p.clone() for m in model.critic_target_modules() for p in m.parameters()]
    model.update_target_networks(tau=0.1)
    online = model.critic_parameters()
    target_after = [p for m in model.critic_target_modules() for p in m.parameters()]
    for t0, t1, o in zip(target_before, target_after, online):
        th.testing.assert_close(t1, 0.9 * t0 + 0.1 * o)
    model.update_target_networks(tau=1.0)
    for t, o in zip([p for m in model.critic_target_modules() for p in m.parameters()], model.critic_parameters()):
        th.testing.assert_close(t, o)


def test_continuous_actions_reject_action_dependent_int_rew_models():
    obs_space = gym.spaces.Box(0, 255, (3, 7, 7), dtype=np.uint8)
    action_space = gym.spaces.Box(-1, 1, (2,), dtype=np.float32)
    with pytest.raises(NotImplementedError):
        make_model(obs_space, action_space, int_rew_source=ModelType.ICM)
    model = make_model(obs_space, action_space, int_rew_source=ModelType.RND)
    assert model.int_rew_model is not None


# ----------------------------------------------------------------------------------------------------
# Trainer
# ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("int_rew_source", ALL_INT_REW_SOURCES)
def test_learn_discrete_minigrid(minigrid_env, int_rew_source):
    model = make_trainer(minigrid_env, EnvSrc.MiniGrid, int_rew_source, log_explored_states=1)
    model.learn(total_timesteps=2 * 32 * 2)
    assert model.num_timesteps == 128 and model.iteration == 2
    # Updates start once more than `learning_starts` transitions are stored
    assert model._n_updates == 64 - 8
    assert model.replay_buffer.size() == 64
    assert np.isfinite(model.get_ent_coef().item())
    if int_rew_source != ModelType.NoModel:
        assert np.any(model.replay_buffer.intrinsic_rewards[:64] != 0)


def test_learn_with_subproc_vec_env():
    # Same vec env as in `train.py` (float64 observations)
    env = make_minigrid_env(vec_env_cls=CustomSubprocVecEnv)
    try:
        model = make_trainer(env, EnvSrc.MiniGrid, ModelType.DEIR)
        model.learn(total_timesteps=64)
        assert model._n_updates > 0
    finally:
        env.close()


def test_noisy_observations_in_the_replay_buffer():
    # With --image_noise_scale>0 the images are stored as float32, not uint8
    env = make_minigrid_env(vec_env_cls=CustomSubprocVecEnv)
    try:
        model = make_trainer(env, EnvSrc.MiniGrid, image_noise_scale=0.5)
        model.learn(total_timesteps=64)
        assert env.image_noise_scale == 0.5
        size = model.replay_buffer.size()
        for obs in [model.replay_buffer.observations[:size], model.replay_buffer.new_observations[:size]]:
            assert obs.dtype == np.float32 and (obs != np.round(obs)).all()
    finally:
        env.close()


def test_obs_options_need_minigrid(pendulum_env):
    model = make_trainer(pendulum_env, EnvSrc.ClassicControl, image_noise_scale=0.5)
    with pytest.raises(ValueError, match="only supported for MiniGrid"):
        model.learn(total_timesteps=64)


@pytest.mark.parametrize("int_rew_source", [ModelType.NoModel, ModelType.RND, ModelType.NovelD])
def test_learn_continuous_pendulum(pendulum_env, int_rew_source):
    model = make_trainer(pendulum_env, EnvSrc.ClassicControl, int_rew_source)
    assert isinstance(model.policy.features_extractor, MlpFeaturesExtractor)
    assert model.target_entropy == -1.0
    model.learn(total_timesteps=2 * 32 * 2)
    assert model._n_updates == 64 - 8
    actions = model.replay_buffer.actions[:64]
    assert actions.shape[-1] == 1 and np.abs(actions).max() <= 1.0


def test_gradient_steps_and_train_freq(minigrid_env):
    model = make_trainer(minigrid_env, EnvSrc.MiniGrid, learning_starts=0, train_freq=4, gradient_steps=-1)
    model.learn(total_timesteps=64)
    # 32 vec env steps, trained every 4 steps with as many gradient steps as env steps
    assert model._n_updates == 32
    model = make_trainer(minigrid_env, EnvSrc.MiniGrid, learning_starts=0, train_freq=4, gradient_steps=2)
    model.learn(total_timesteps=64)
    assert model._n_updates == 16


def test_fixed_entropy_coefficient(minigrid_env):
    model = make_trainer(minigrid_env, EnvSrc.MiniGrid, ent_coef=0.05)
    model.learn(total_timesteps=64)
    assert model.ent_coef_optimizer is None
    assert model.get_ent_coef().item() == pytest.approx(0.05)


@pytest.mark.parametrize("target_entropy_scale, increases", [(1.0, True), (0.0, False)])
def test_entropy_coefficient_tuning_direction(minigrid_env, target_entropy_scale, increases):
    # The entropy of a (near-)uniform policy is below log(n) and above 0
    model = make_trainer(minigrid_env, EnvSrc.MiniGrid, target_entropy_scale=target_entropy_scale,
                         ent_coef="auto_0.1", learning_starts=0)
    model.learn(total_timesteps=64)
    assert (model.get_ent_coef().item() > 0.1) == increases


def test_pretrain_and_train_modes(minigrid_env):
    model = make_trainer(minigrid_env, EnvSrc.MiniGrid, ext_rew_coef=1.0, ext_rew_pretrain_coef=0.0)
    model.pretrain_mode()
    assert model.replay_buffer.get_curr_ext_rew_coef() == 0.0
    model.train_mode()
    assert model.replay_buffer.get_curr_ext_rew_coef() == 1.0


def test_save_and_load(minigrid_env, tmp_path):
    model = make_trainer(minigrid_env, EnvSrc.MiniGrid, ModelType.DEIR)
    model.learn(total_timesteps=128)
    model.save(str(tmp_path / "sac_model"))
    model.save_replay_buffer(str(tmp_path / "sac_buffer"))

    loaded = SACTrainer.load(str(tmp_path / "sac_model"), env=minigrid_env)
    assert loaded.run_id == 0
    assert loaded.get_ent_coef().item() == pytest.approx(model.get_ent_coef().item())
    assert loaded.target_entropy == pytest.approx(model.target_entropy)
    for (name, p1), (_, p2) in zip(model.policy.state_dict().items(), loaded.policy.state_dict().items()):
        th.testing.assert_close(p1, p2, msg=name)
    # Optimizer states are restored
    assert len(loaded.policy.critic_optimizer.state) == len(model.policy.critic_optimizer.state) > 0
    assert len(loaded.ent_coef_optimizer.state) > 0

    obs = th.as_tensor(np.random.randint(0, 10, (4, 3, 7, 7)), dtype=th.float32, device=model.device)
    mem = th.zeros(4, 1, FEATURES_DIM, device=model.device)
    model.policy.eval(); loaded.policy.eval()
    with th.no_grad():
        a1, v1, _, _ = model.policy.forward(obs, mem, deterministic=True)
        a2, v2, _, _ = loaded.policy.forward(obs, mem, deterministic=True)
    th.testing.assert_close(a1, a2)
    th.testing.assert_close(v1, v2)

    # Resume training with the saved replay buffer
    loaded.load_replay_buffer(str(tmp_path / "sac_buffer"))
    assert loaded.replay_buffer.size() == model.replay_buffer.size()
    # The loaded buffer follows the current run's reward settings
    assert loaded.replay_buffer._merge_rm_true_rew is loaded.merge_rm_true_rew is False
    n_updates = loaded._n_updates
    loaded.learn(total_timesteps=64, num_timesteps_completed=loaded.num_timesteps)
    assert loaded._n_updates > n_updates


def test_learn_with_reward_model(minigrid_env):
    model = make_trainer(minigrid_env, EnvSrc.MiniGrid, rm_rew_coef=1.0, rm_rew_norm=1, rm_rew_momentum=0.9)
    model.learn(total_timesteps=64)
    assert not model.replay_buffer.use_rm_rewards

    ensemble = MLPEnsemble(
        model.observation_space, model.action_space,
        optimizer_kwargs=dict(eps=1e-5),
        model_cnn_features_extractor_class=BatchNormCnnFeaturesExtractor,
        model_cnn_features_extractor_kwargs=dict(features_dim=FEATURES_DIM, activation_fn=nn.ReLU, model_type=0),
        model_features_dim=FEATURES_DIM, model_latents_dim=32, use_model_rnn=1, ensemble_size=2,
    ).to(model.device)
    ensemble.init_encoder_from_rl_policy(model.policy)
    reward_model = types.SimpleNamespace(policy=ensemble)

    relabel_calls = []
    original_relabel = model.replay_buffer.relabel_rm_rewards
    model.replay_buffer.relabel_rm_rewards = lambda *a, **k: relabel_calls.append(1) or original_relabel(*a, **k)

    ensemble.train()  # As after training or loading
    bn_stats = {k: v.clone() for k, v in ensemble.state_dict().items() if 'running' in k}
    model.learn(total_timesteps=64, init=False, reset_num_timesteps=False, reward_model=reward_model)
    assert model.replay_buffer.use_rm_rewards and len(relabel_calls) == 1
    # The RM gives rewards in eval mode: its normalisation layers keep their learned statistics
    assert not ensemble.training
    for k, v in bn_stats.items():
        th.testing.assert_close(ensemble.state_dict()[k], v, msg=k)
    n_stored = model.replay_buffer.size()
    rm_rewards = model.replay_buffer.rm_rewards[:n_stored]
    # All transitions, including those collected before the reward model existed, carry the RM's (unsquashed) reward
    buffer = model.replay_buffer
    with th.no_grad():
        expected = ensemble.r_hat(
            th.as_tensor(buffer.observations[:n_stored].reshape(-1, *buffer.obs_shape), dtype=th.float32, device=model.device),
            th.as_tensor(buffer.actions[:n_stored].reshape(-1), dtype=th.int64, device=model.device),
            th.as_tensor(buffer.last_policy_mems[:n_stored].reshape(-1, buffer.gru_layers, buffer.dim_policy_traj), device=model.device),
        ).cpu().numpy()
    np.testing.assert_allclose(rm_rewards.reshape(-1), expected, rtol=1e-5, atol=1e-6)

    # Unchanged reward model: no relabelling
    model.learn(total_timesteps=64, init=False, reset_num_timesteps=False, reward_model=reward_model)
    assert len(relabel_calls) == 1
    # Updated reward model: relabelling
    with th.no_grad():
        next(ensemble.parameters()).add_(0.1)
    model.learn(total_timesteps=64, init=False, reset_num_timesteps=False, reward_model=reward_model)
    assert len(relabel_calls) == 2


def test_learn_with_transition_reward_model(minigrid_env):
    # The stored RM rewards read the next observations of the transitions (the episode's last one at a truncation),
    # except where the env ended the episode
    model = make_trainer(minigrid_env, EnvSrc.MiniGrid, rm_rew_coef=1.0, rm_rew_norm=1, rm_rew_momentum=0.9)
    model.learn(total_timesteps=64)
    ensemble = MLPEnsemble(
        model.observation_space, model.action_space,
        optimizer_kwargs=dict(eps=1e-5),
        model_cnn_features_extractor_class=BatchNormCnnFeaturesExtractor,
        model_cnn_features_extractor_kwargs=dict(features_dim=FEATURES_DIM, activation_fn=nn.ReLU, model_type=0),
        model_features_dim=FEATURES_DIM, model_latents_dim=32, use_model_rnn=1, ensemble_size=2, transition=True,
    ).to(model.device)
    ensemble.init_encoder_from_rl_policy(model.policy)
    with th.no_grad():  # Transition weights as after training
        for member in ensemble.ensemble_nn:
            member.transition_nn.weight.normal_(0.0, 0.3)
    model.learn(total_timesteps=256, init=False, reset_num_timesteps=False,
                reward_model=types.SimpleNamespace(policy=ensemble))
    buffer, n_stored = model.replay_buffer, model.replay_buffer.size()
    assert buffer.episode_dones[:n_stored].any()  # Episodes of MiniGrid-Empty-5x5 end after at most 100 steps

    def flat(x, *shape):
        return th.as_tensor(x[:n_stored].reshape(-1, *shape), device=model.device)
    with th.no_grad():
        expected = ensemble.r_hat(
            flat(buffer.observations, *buffer.obs_shape).float(), flat(buffer.actions).long().reshape(-1),
            flat(buffer.last_policy_mems, buffer.gru_layers, buffer.dim_policy_traj),
            next_obs=flat(buffer.new_observations, *buffer.obs_shape).float(),
            next_valid=(flat(buffer.episode_dones).reshape(-1) == 0) | (flat(buffer.timeouts).reshape(-1) > 0),
        ).cpu().numpy()
    # The online rewards come from batches of n_envs (their CNN batch also holds the valid next observations), the
    # expected ones from one batch: float32 differences of about 1e-5
    np.testing.assert_allclose(buffer.rm_rewards[:n_stored].reshape(-1), expected, rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize("backup_entropy", [True, False])
def test_backup_entropy(minigrid_env, backup_entropy):
    model = make_trainer(minigrid_env, EnvSrc.MiniGrid, backup_entropy=backup_entropy, ent_coef=0.5)
    ent_coefs = []
    original = model.compute_target_q_values
    model.compute_target_q_values = lambda data, ent_coef: ent_coefs.append(ent_coef.item()) or original(data, ent_coef)
    model.learn(total_timesteps=64)
    assert len(ent_coefs) == model._n_updates > 0
    assert set(ent_coefs) == ({0.5} if backup_entropy else {0.0})

    # Without entropy backup, the discrete target is r + gamma * (1 - d) * E_pi[min Q_target(s', .)]
    data = model.replay_buffer.sample(8)
    with th.no_grad():
        target = model.compute_target_q_values(data, th.zeros(1, device=model.device))
        next_features, _ = model.policy.extract_features(data.new_observations, data.next_policy_mems)
        next_target_features, _ = model.policy.extract_features(data.new_observations, data.next_policy_mems, target=True)
        probs, _ = model.policy.action_probs(next_features)
        q1, q2 = model.policy.q_values(next_target_features, target=True)
        expected = data.rewards + (1 - data.dones) * model.gamma * (probs * th.min(q1, q2)).sum(-1, keepdim=True)
    th.testing.assert_close(target, expected)


@pytest.mark.parametrize("merge", [False, True])
def test_trainer_passes_merge_rm_true_rew_to_the_buffer(minigrid_env, tmp_path, merge):
    model = make_trainer(minigrid_env, EnvSrc.MiniGrid, merge_rm_true_rew=merge)
    assert model.replay_buffer._merge_rm_true_rew is merge
    # Also for a replay buffer saved by a run with the other setting
    other = make_trainer(minigrid_env, EnvSrc.MiniGrid, merge_rm_true_rew=not merge)
    other.save_replay_buffer(str(tmp_path / "sac_buffer"))
    model.load_replay_buffer(str(tmp_path / "sac_buffer"))
    assert model.replay_buffer._merge_rm_true_rew is merge


# ----------------------------------------------------------------------------------------------------
# The locked RM configuration with SAC: KL penalty to the pretrained policy, drift logging
# ----------------------------------------------------------------------------------------------------

def make_reward_model(model, transition=False):
    ensemble = MLPEnsemble(
        model.observation_space, model.action_space,
        optimizer_kwargs=dict(eps=1e-5),
        model_cnn_features_extractor_class=BatchNormCnnFeaturesExtractor,
        model_cnn_features_extractor_kwargs=dict(features_dim=FEATURES_DIM, activation_fn=nn.ReLU, model_type=0),
        model_features_dim=FEATURES_DIM, model_latents_dim=32, use_model_rnn=1, ensemble_size=2, transition=transition,
    ).to(model.device)
    ensemble.init_encoder_from_rl_policy(model.policy)
    return types.SimpleNamespace(policy=ensemble)


def policy_state(policy):
    return {k: v.detach().clone() for k, v in policy.state_dict().items()}


def stored(buffer, name, *shape):
    n_stored = buffer.size()
    return th.as_tensor(getattr(buffer, name)[:n_stored].reshape(-1, *shape))


def test_kl_penalty_to_the_policy_at_the_start_of_training(minigrid_env):
    model = make_trainer(minigrid_env, EnvSrc.MiniGrid, ModelType.AEGIS, kl_coef=0.5)
    model.pretrain_mode()
    model.learn(total_timesteps=64)  # Pretraining: no reference, no penalty
    assert model._kl_ref_policy is None and 'kl_ref' not in model.training_stats.data
    assert model.replay_buffer.n_ref_actions == 0 and model.replay_buffer.sample(4).ref_log_probs is None

    model.train_mode()
    reference = policy_state(model._kl_ref_policy)
    for k, v in policy_state(model.policy).items():
        if not k.startswith('int_rew_model.'):
            th.testing.assert_close(reference[k], v, msg=k)
    assert not any(p.requires_grad for p in model._kl_ref_policy.parameters())
    # The pretraining transitions get the reference's log-probabilities, with the memories stored with them
    buffer, n_pretrain = model.replay_buffer, model.replay_buffer.size()
    assert buffer.n_ref_actions == minigrid_env.action_space.n
    with th.no_grad():
        features, _ = model._kl_ref_policy.extract_features(
            stored(buffer, 'observations', *buffer.obs_shape).float().to(model.device),
            stored(buffer, 'last_policy_mems', buffer.gru_layers, buffer.dim_policy_traj).to(model.device))
        _, expected = model._kl_ref_policy.action_probs(features)
    th.testing.assert_close(stored(buffer, 'ref_log_probs', buffer.n_ref_actions).to(model.device), expected)

    model.learn(total_timesteps=128, num_timesteps_completed=model.num_timesteps)
    assert 'kl_ref' in model.training_stats.data
    # The training-phase transitions carry the reference's distributions (from its own memories)
    new = buffer.ref_log_probs[n_pretrain:buffer.size()]
    np.testing.assert_allclose(np.exp(new).sum(axis=-1), 1.0, rtol=1e-5)
    # The reference stays the policy of the start of training, while the policy is trained
    for k, v in policy_state(model._kl_ref_policy).items():
        th.testing.assert_close(v, reference[k], msg=k)
    assert any(not th.allclose(v, reference[k]) for k, v in policy_state(model.policy).items() if k in reference)


def test_kl_penalty_also_trains_the_encoder(minigrid_env):
    # As in PPO, the penalty reaches the shared CNN + GRU encoder (trained by the critic loss in SAC) and the actor
    import copy
    model = make_trainer(minigrid_env, EnvSrc.MiniGrid, kl_coef=1.0, ent_coef=0.1)
    model.learn(total_timesteps=64)
    model.train_mode()
    with th.no_grad():  # A reference away from the policy, so that the penalty has gradients
        for p in model._kl_ref_policy.actor.parameters():
            p.add_(0.5)
    model.replay_buffer.n_ref_actions = 0  # Store the moved reference's log-probabilities
    model._enable_kl_reference_in_buffer()
    data = model.replay_buffer.sample(16)
    policy = copy.deepcopy(model.policy)  # With its optimizers

    def after_one_update(kl_coef_value):
        model.policy = copy.deepcopy(policy)
        model._kl_coef_value = kl_coef_value
        model.training_stats = StatisticsLogger(mode='train')
        model.sac_update(data)
        return [policy_state(m) for m in (model.policy.features_extractor, model.policy.actor, model.policy.critic)]

    (enc0, actor0, critic0), (enc1, actor1, critic1) = after_one_update(0.0), after_one_update(10.0)
    assert any(not th.allclose(enc0[k], enc1[k]) for k in enc0)
    assert any(not th.allclose(actor0[k], actor1[k]) for k in actor0)
    for k in critic0:  # The Q heads are not in the penalty
        th.testing.assert_close(critic0[k], critic1[k], msg=k)


def test_kl_reference_and_its_log_probs_are_saved_and_loaded(minigrid_env, tmp_path):
    model = make_trainer(minigrid_env, EnvSrc.MiniGrid, kl_coef=0.5)
    model.learn(total_timesteps=64)
    model.train_mode()
    reference = policy_state(model._kl_ref_policy)
    model.learn(total_timesteps=64, num_timesteps_completed=model.num_timesteps)
    model.save(str(tmp_path / "sac_model"))
    model.save_replay_buffer(str(tmp_path / "sac_buffer"))

    loaded = SACTrainer.load(str(tmp_path / "sac_model"), env=minigrid_env)
    assert loaded.kl_coef == 0.5 and loaded._kl_ref_policy is not None
    for k, v in policy_state(loaded._kl_ref_policy).items():
        th.testing.assert_close(v.cpu(), reference[k].cpu(), msg=k)
    loaded.load_replay_buffer(str(tmp_path / "sac_buffer"))
    np.testing.assert_array_equal(loaded.replay_buffer.ref_log_probs, model.replay_buffer.ref_log_probs)
    loaded.train_mode()  # Keeps the loaded reference and the stored log-probabilities
    for k, v in policy_state(loaded._kl_ref_policy).items():
        th.testing.assert_close(v.cpu(), reference[k].cpu(), msg=k)
    np.testing.assert_array_equal(loaded.replay_buffer.ref_log_probs, model.replay_buffer.ref_log_probs)
    loaded.learn(total_timesteps=64, num_timesteps_completed=loaded.num_timesteps)


@pytest.mark.parametrize("schedule", ["linear", "exponential"])
def test_kl_coefficient_annealing(minigrid_env, tmp_path, schedule):
    import pandas as pd
    from src.utils.loggers import LocalLogger
    samples = 32 * minigrid_env.num_envs
    model = make_trainer(minigrid_env, EnvSrc.MiniGrid, kl_coef=0.1, kl_schedule=schedule, kl_anneal_steps=4 * samples,
                         local_logger=LocalLogger(str(tmp_path)))
    model.learn(total_timesteps=64)
    model.train_mode()
    start = model.num_timesteps
    expected = (lambda p: 0.1 * (1 - p)) if schedule == "linear" else (lambda p: 0.1 * 0.01 ** p)
    model.learn(total_timesteps=3 * samples, num_timesteps_completed=start)
    # The coefficient of the last updates follows the samples collected since the start of the phase
    assert model._kl_coef_value == pytest.approx(expected(min((model.num_timesteps - start) / (4 * samples), 1.0)),
                                                 rel=0.02)
    train = pd.read_csv(tmp_path / "train.csv")
    coefs = train["train/kl_coef"].dropna().to_numpy()
    assert len(coefs) == 3 and (np.diff(coefs) < 0).all() and coefs[0] < 0.1


def test_adaptive_kl_coefficient_is_adapted_every_training_iteration(minigrid_env):
    model = make_trainer(minigrid_env, EnvSrc.MiniGrid, kl_coef=0.1, kl_schedule='adaptive', kl_target=0.05,
                         kl_horizon=1000)
    samples = 32 * minigrid_env.num_envs
    calls = []
    adapt = model._adapt_kl_coef

    def spy():
        kl_values = model.training_stats.data.get('kl_ref')
        before = model._kl_coef_value
        adapt()
        calls.append((kl_values, before, model._kl_coef_value))
    model._adapt_kl_coef = spy

    model.learn(total_timesteps=64)  # Pretraining: no reference, the coefficient does not change
    assert all(after == before == 0.1 for _, before, after in calls)
    calls.clear()
    model.train_mode()
    model.learn(total_timesteps=3 * samples, num_timesteps_completed=model.num_timesteps)
    assert len(calls) == 3  # Once per training iteration, from that iteration's measured KL
    for kl_values, before, after in calls:
        kl = np.mean([float(v) for v in kl_values])
        assert after == pytest.approx(before * (1 + np.clip(kl / 0.05 - 1, -0.2, 0.2) * samples / 1000))


def test_kl_options_are_checked(minigrid_env, pendulum_env):
    with pytest.raises(ValueError, match="kl_schedule must be one of"):
        make_trainer(minigrid_env, EnvSrc.MiniGrid, kl_coef=0.1, kl_schedule="cosine")
    with pytest.raises(ValueError, match="kl_anneal_steps"):
        make_trainer(minigrid_env, EnvSrc.MiniGrid, kl_coef=0.1, kl_schedule="linear")
    with pytest.raises(NotImplementedError, match="discrete actions"):
        make_trainer(pendulum_env, None, kl_coef=0.1)


def test_kl_options_given_to_load_are_checked(minigrid_env, tmp_path):
    # SB3's load sets them after the constructor has run (with the defaults)
    make_trainer(minigrid_env, EnvSrc.MiniGrid).save(str(tmp_path / "sac_model"))
    with pytest.raises(ValueError, match="kl_anneal_steps"):
        SACTrainer.load(str(tmp_path / "sac_model"), env=minigrid_env, kl_coef=0.1, kl_schedule="linear")


def test_trainer_kwargs_pass_the_kl_options_and_warn_about_critic_calibration(monkeypatch):
    from src.algo import algo_utils
    monkeypatch.setattr(algo_utils, "_get_common_trainer_kwargs", lambda config, policy_kwargs, env: {})
    config = types.SimpleNamespace(kl_coef=0.1, kl_schedule='exponential', kl_anneal_steps=0, train_for=1000,
                                   reward_learning_frequency=-1, total_steps=5000, rm_critic_calibration=1)
    with pytest.warns(UserWarning, match="rm_critic_calibration is PPO-only"):
        kwargs = algo_utils.get_sac_trainer_kwargs(config, {}, None)
    assert kwargs["kl_coef"] == 0.1 and kwargs["kl_schedule"] == 'exponential'
    assert kwargs["kl_anneal_steps"] == 1000  # The training phase, as for PPO
    assert "rm_critic_calibration" not in kwargs
    # A disturbance that SAC would silently skip would leave a run meant to drift undisturbed
    config.rm_critic_calibration, config.rm_disturbance = 0, 'spin'
    with pytest.raises(NotImplementedError, match="rm_disturbance is only supported with PPO"):
        algo_utils.get_sac_trainer_kwargs(config, {}, None)


DRIFT_COLUMNS = ["iterations", "time/total_timesteps", "drift/memory_rel", "drift/rm_reward_mem_error",
                 "drift/rm_reward_mean", "drift/rm_reward_std", "drift/rm_reward_pos_share", "drift/rm_reward_mean_z",
                 "drift/rm_disagreement"]


@pytest.mark.parametrize("kl_coef", [0.0, 0.1])
def test_drift_csv_with_a_reward_model(minigrid_env, tmp_path, kl_coef):
    import pandas as pd
    from src.utils.loggers import LocalLogger
    model = make_trainer(minigrid_env, EnvSrc.MiniGrid, rm_rew_coef=1.0, kl_coef=kl_coef,
                         local_logger=LocalLogger(str(tmp_path)))
    model.learn(total_timesteps=64)  # pretraining: no reward model, no drift.csv
    assert not (tmp_path / "drift.csv").exists()
    model.train_mode()
    samples = 32 * minigrid_env.num_envs
    model.learn(total_timesteps=3 * samples, num_timesteps_completed=model.num_timesteps,
                reward_model=make_reward_model(model, transition=True))
    drift = pd.read_csv(tmp_path / "drift.csv")
    rollout = pd.read_csv(tmp_path / "rollout.csv")
    assert set(DRIFT_COLUMNS) <= set(drift.columns) and len(drift) == 3
    assert "drift/critic_calibration_offset" not in drift.columns
    # One row per iteration (n_steps per env over the train_freq chunks), on the rollout rows' steps
    assert list(drift["time/total_timesteps"]) == list(rollout["time/total_timesteps"].iloc[-3:])
    assert drift["drift/rm_reward_mean_z"].iloc[0] == pytest.approx(0.0)
    quantiles = pd.read_csv(tmp_path / "drift_quantiles.csv")
    assert list(quantiles["time/total_timesteps"]) == list(drift["time/total_timesteps"])
    assert (drift["drift/rm_disagreement"] >= 0).all()
    if kl_coef > 0:
        # The memory drift against the reference policy's own memories (none at the first steps of training)
        assert (drift["drift/memory_rel"] >= 0).all() and drift["drift/rm_reward_mem_error"].notna().all()
    else:
        assert drift["drift/memory_rel"].isna().all() and drift["drift/rm_reward_mem_error"].isna().all()


def test_no_reward_model_rewards_as_without_one(minigrid_env):
    # A buffer that carries RM rewards (e.g. of an earlier run) is rewarded with the true rewards without an RM
    model = make_trainer(minigrid_env, EnvSrc.MiniGrid, rm_rew_coef=1.0, ext_rew_coef=1.0)
    model.learn(total_timesteps=64)
    reward_model = make_reward_model(model)
    model.learn(total_timesteps=64, init=False, reset_num_timesteps=False, reward_model=reward_model)
    assert model.replay_buffer.use_rm_rewards
    model.learn(total_timesteps=64, init=False, reset_num_timesteps=False)
    assert not model.replay_buffer.use_rm_rewards
    # The same reward model again: the whole buffer is relabelled (also the transitions stored without it)
    model.learn(total_timesteps=64, init=False, reset_num_timesteps=False, reward_model=reward_model)
    buffer, n_stored = model.replay_buffer, model.replay_buffer.size()
    assert buffer.use_rm_rewards
    with th.no_grad():
        expected = reward_model.policy.r_hat(
            stored(buffer, 'observations', *buffer.obs_shape).float().to(model.device),
            stored(buffer, 'actions').long().reshape(-1).to(model.device),
            stored(buffer, 'last_policy_mems', buffer.gru_layers, buffer.dim_policy_traj).to(model.device)).cpu().numpy()
    np.testing.assert_allclose(buffer.rm_rewards[:n_stored].reshape(-1), expected, rtol=1e-5, atol=1e-4)


def test_drift_rows_of_a_skipped_iteration_are_not_written_later(minigrid_env, tmp_path):
    import pandas as pd
    from src.utils.loggers import LocalLogger
    model = make_trainer(minigrid_env, EnvSrc.MiniGrid, rm_rew_coef=1.0, local_logger=LocalLogger(str(tmp_path)))
    samples = 32 * minigrid_env.num_envs
    model.learn(total_timesteps=2 * samples, log_interval=2)  # iterations 1-2, no RM
    model.learn(total_timesteps=samples, init=False, reset_num_timesteps=False, log_interval=2,
                reward_model=make_reward_model(model))  # iteration 3 with an RM: not logged
    model.learn(total_timesteps=samples, init=False, reset_num_timesteps=False, log_interval=2)  # 4, no RM: logged
    assert not (tmp_path / "drift.csv").exists() and not (tmp_path / "drift_quantiles.csv").exists()
    assert len(pd.read_csv(tmp_path / "rollout.csv")) == 2


def test_loaded_replay_buffer_follows_the_current_momentums(minigrid_env, tmp_path):
    other = make_trainer(minigrid_env, EnvSrc.MiniGrid, int_rew_momentum=0.9, rm_rew_momentum=0.9)
    other.save_replay_buffer(str(tmp_path / "sac_buffer"))
    model = make_trainer(minigrid_env, EnvSrc.MiniGrid, int_rew_momentum=0.5, rm_rew_momentum=None)
    model.load_replay_buffer(str(tmp_path / "sac_buffer"))
    buffer = model.replay_buffer
    assert buffer.int_rew_momentum == buffer.int_rew_stats.momentum == 0.5
    assert buffer.rm_rew_momentum is None and buffer.rm_rew_stats.momentum is None


# ----------------------------------------------------------------------------------------------------
# Learning rates per network and actor update frequency
# ----------------------------------------------------------------------------------------------------

def parameters_of(module):
    return [p.detach().clone() for p in module.parameters()]


def changed(before, module):
    return any(not th.equal(b, p) for b, p in zip(before, module.parameters()))


def optimizer_rate(optimizer):
    rates = {group['lr'] for group in optimizer.param_groups}
    assert len(rates) == 1
    return rates.pop()


def count_steps(model, optimizer):
    # Records `_n_updates` at every step of an optimizer
    steps, original = [], optimizer.step

    def step(*args, **kwargs):
        steps.append(model._n_updates)
        return original(*args, **kwargs)

    optimizer.step = step
    return steps


def test_network_learning_rates_survive_train_and_reach_each_optimizer(minigrid_env):
    model = make_trainer(minigrid_env, EnvSrc.MiniGrid, learning_starts=0, learning_rate=3e-4,
                         sac_actor_lr=1e-4, sac_critic_lr=2e-4, sac_alpha_lr=5e-4)
    model.learn(total_timesteps=64)
    assert model._n_updates > 0
    assert optimizer_rate(model.policy.actor_optimizer) == 1e-4
    assert optimizer_rate(model.policy.critic_optimizer) == 2e-4
    assert optimizer_rate(model.ent_coef_optimizer) == 5e-4
    # The encoder is trained by the critic loss, so it follows the critic's rate
    encoder_params = {id(p) for p in model.policy.features_extractor.parameters()}
    critic_params = {id(p) for group in model.policy.critic_optimizer.param_groups for p in group['params']}
    actor_params = {id(p) for group in model.policy.actor_optimizer.param_groups for p in group['params']}
    assert encoder_params <= critic_params and not encoder_params & actor_params


def test_networks_without_a_rate_stay_on_learning_rate(minigrid_env):
    model = make_trainer(minigrid_env, EnvSrc.MiniGrid, learning_starts=0, learning_rate=3e-4, sac_actor_lr=1e-4)
    model.learn(total_timesteps=64)
    assert optimizer_rate(model.policy.actor_optimizer) == 1e-4
    assert optimizer_rate(model.policy.critic_optimizer) == 3e-4
    assert optimizer_rate(model.ent_coef_optimizer) == 3e-4


def test_network_learning_rates_with_a_fixed_entropy_coefficient(minigrid_env):
    model = make_trainer(minigrid_env, EnvSrc.MiniGrid, learning_starts=0, ent_coef=0.05, sac_alpha_lr=5e-4)
    model.learn(total_timesteps=64)
    assert model.ent_coef_optimizer is None
    assert model.get_ent_coef().item() == pytest.approx(0.05)


@pytest.mark.parametrize("rate, frozen, trained", [
    ('sac_actor_lr', ['actor'], ['critic', 'features_extractor']),
    ('sac_critic_lr', ['critic', 'features_extractor'], ['actor']),
])
def test_a_network_learning_rate_reaches_the_updates(minigrid_env, rate, frozen, trained):
    # A rate of 0 stops exactly its network, also after `_update_learning_rate`
    model = make_trainer(minigrid_env, EnvSrc.MiniGrid, learning_starts=0, **{rate: 0.0})
    before = {name: parameters_of(getattr(model.policy, name)) for name in frozen + trained}
    model.learn(total_timesteps=64)
    for name in frozen:
        assert not changed(before[name], getattr(model.policy, name)), name
    for name in trained:
        assert changed(before[name], getattr(model.policy, name)), name


def test_the_alpha_learning_rate_reaches_the_updates(minigrid_env):
    model = make_trainer(minigrid_env, EnvSrc.MiniGrid, learning_starts=0, sac_alpha_lr=0.0, ent_coef="auto_0.1")
    start = model.log_ent_coef.detach().clone()
    model.learn(total_timesteps=64)
    assert th.equal(model.log_ent_coef.detach(), start)


def test_network_learning_rates_are_saved_and_given_to_load(minigrid_env, tmp_path):
    model = make_trainer(minigrid_env, EnvSrc.MiniGrid, learning_starts=0, sac_actor_lr=1e-4, actor_update_frequency=3)
    model.learn(total_timesteps=64)
    model.save(str(tmp_path / "sac_model"))
    loaded = SACTrainer.load(str(tmp_path / "sac_model"), env=minigrid_env)
    assert loaded.sac_actor_lr == 1e-4 and loaded.actor_update_frequency == 3
    loaded = SACTrainer.load(str(tmp_path / "sac_model"), env=minigrid_env, sac_critic_lr=2e-4)
    n_updates = loaded._n_updates
    loaded.learn(total_timesteps=64, reset_num_timesteps=False)
    assert loaded._n_updates > n_updates
    assert optimizer_rate(loaded.policy.actor_optimizer) == 1e-4
    assert optimizer_rate(loaded.policy.critic_optimizer) == 2e-4


def test_the_options_stay_out_of_checkpoints_at_their_defaults(minigrid_env, tmp_path):
    def saved_attributes(model):
        model.save(str(tmp_path / "sac_model"))
        with zipfile.ZipFile(tmp_path / "sac_model.zip") as archive:
            return json.loads(archive.read("data"))
    model = make_trainer(minigrid_env, EnvSrc.MiniGrid)
    assert not SAC_TRAINER_DEFAULTS.keys() & saved_attributes(model).keys()
    loaded = SACTrainer.load(str(tmp_path / "sac_model"), env=minigrid_env)
    assert {name: getattr(loaded, name) for name in SAC_TRAINER_DEFAULTS} == SAC_TRAINER_DEFAULTS
    # Only the ones set are saved
    model = make_trainer(minigrid_env, EnvSrc.MiniGrid, sac_actor_lr=1e-4)
    saved = saved_attributes(model)
    assert saved['sac_actor_lr'] == 1e-4 and not {'sac_critic_lr', 'sac_alpha_lr', 'actor_update_frequency'} & saved.keys()
    # Such a value goes on through later stages, which pass the options only when they set them
    assert SACTrainer.load(str(tmp_path / "sac_model"), env=minigrid_env).sac_actor_lr == 1e-4


def test_checkpoints_from_before_the_network_learning_rates_load_and_train(minigrid_env, tmp_path):
    model = make_trainer(minigrid_env, EnvSrc.MiniGrid, learning_starts=0, learning_rate=3e-4)
    model.learn(total_timesteps=64)
    for name in ('sac_actor_lr', 'sac_critic_lr', 'sac_alpha_lr', 'actor_update_frequency'):
        delattr(model, name)
    model.save(str(tmp_path / "sac_model"))
    loaded = SACTrainer.load(str(tmp_path / "sac_model"), env=minigrid_env)
    loaded.train_mode()
    # The attributes may be missing altogether from a trainer restored from an earlier version
    for name in ('sac_actor_lr', 'sac_critic_lr', 'sac_alpha_lr', 'actor_update_frequency'):
        loaded.__dict__.pop(name, None)
    n_updates = loaded._n_updates
    loaded.learn(total_timesteps=64, reset_num_timesteps=False)
    assert loaded._n_updates > n_updates
    assert optimizer_rate(loaded.policy.actor_optimizer) == 3e-4


def test_defaults_and_rates_equal_to_learning_rate_are_the_same_run():
    # Every update and every random draw of the defaults stays
    def run(**kwargs):
        set_random_seed(0, using_cuda=True)  # As the scripts do, before anything is built
        env = make_minigrid_env()
        try:
            model = make_trainer(env, EnvSrc.MiniGrid, learning_starts=0, learning_rate=3e-4, **kwargs)
            model.learn(total_timesteps=64)
            return policy_state(model.policy), model.log_ent_coef.detach().clone(), th.get_rng_state(), np.random.get_state()[1]
        finally:
            env.close()

    state, log_ent_coef, th_rng, np_rng = run()
    same_state, same_log_ent_coef, same_th_rng, same_np_rng = run(
        sac_actor_lr=3e-4, sac_critic_lr=3e-4, sac_alpha_lr=3e-4, actor_update_frequency=1)
    assert th.equal(log_ent_coef, same_log_ent_coef) and th.equal(th_rng, same_th_rng)
    np.testing.assert_array_equal(np_rng, same_np_rng)
    for key, value in state.items():
        assert th.equal(value, same_state[key]), key


@pytest.mark.parametrize("env_fixture, env_source", [("minigrid_env", EnvSrc.MiniGrid),
                                                     ("pendulum_env", EnvSrc.ClassicControl)])
def test_actor_update_frequency(request, env_fixture, env_source):
    model = make_trainer(request.getfixturevalue(env_fixture), env_source, learning_starts=0, actor_update_frequency=2)
    critic_steps = count_steps(model, model.policy.critic_optimizer)
    actor_steps = count_steps(model, model.policy.actor_optimizer)
    alpha_steps = count_steps(model, model.ent_coef_optimizer)
    model.learn(total_timesteps=64)
    assert model._n_updates == 32 and critic_steps == list(range(32))
    assert actor_steps == alpha_steps == list(range(0, 32, 2))
    stats = model.training_stats.data
    assert len(stats['critic_loss']) == 32
    assert len(stats['actor_loss']) == len(stats['entropy']) == len(stats['ent_coef_loss']) == 16


def test_actor_update_frequency_leaves_the_target_networks_alone(minigrid_env):
    model = make_trainer(minigrid_env, EnvSrc.MiniGrid, learning_starts=0, actor_update_frequency=4)
    updates, original = [], model.policy.update_target_networks

    def update_target_networks(tau):
        updates.append(model._n_updates)
        original(tau)

    model.policy.update_target_networks = update_target_networks
    model.learn(total_timesteps=64)
    assert updates == list(range(1, 33))


def test_actor_update_frequency_is_checked(minigrid_env, tmp_path):
    with pytest.raises(ValueError, match="actor_update_frequency"):
        make_trainer(minigrid_env, EnvSrc.MiniGrid, actor_update_frequency=0)
    make_trainer(minigrid_env, EnvSrc.MiniGrid).save(str(tmp_path / "sac_model"))
    with pytest.raises(ValueError, match="actor_update_frequency"):
        SACTrainer.load(str(tmp_path / "sac_model"), env=minigrid_env, actor_update_frequency=0)


def test_kl_penalty_between_actor_updates(minigrid_env):
    # The encoder is trained by the critic loss, so it keeps the penalty at every gradient step; the actor head gets it
    # only with its updates, and what the encoder's backward leaves on it must not reach them
    import copy
    model = make_trainer(minigrid_env, EnvSrc.MiniGrid, kl_coef=1.0, ent_coef=0.1, actor_update_frequency=2)
    model.learn(total_timesteps=64)
    model.train_mode()
    with th.no_grad():  # A reference away from the policy, so that the penalty has gradients
        for p in model._kl_ref_policy.actor.parameters():
            p.add_(0.5)
    model.replay_buffer.n_ref_actions = 0  # Store the moved reference's log-probabilities
    model._enable_kl_reference_in_buffer()
    data = model.replay_buffer.sample(16)
    model.training_stats = StatisticsLogger(mode='train')

    model._n_updates = 1  # A step without the actor
    actor, encoder = parameters_of(model.policy.actor), parameters_of(model.policy.features_extractor)
    model.sac_update(data)
    assert not changed(actor, model.policy.actor)
    assert changed(encoder, model.policy.features_extractor)
    assert 'kl_ref' in model.training_stats.data and 'actor_loss' not in model.training_stats.data
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.policy.actor.parameters())

    clean = copy.deepcopy(model.policy)
    clean.actor_optimizer.zero_grad(set_to_none=True)
    left_over = model.policy
    model._n_updates = 2  # The next update, with the gradients of the last step left on the actor head or not
    model.sac_update(data)
    model.policy = clean
    model.sac_update(data)
    assert not changed(parameters_of(left_over.actor), clean.actor)
    assert len(model.training_stats.data['kl_ref']) == 3


def test_adaptive_kl_coefficient_follows_the_iterations_without_an_actor_update(minigrid_env):
    model = make_trainer(minigrid_env, EnvSrc.MiniGrid, kl_coef=1.0, kl_schedule="adaptive", kl_target=1e-6,
                         n_steps=4, learning_starts=0, actor_update_frequency=1000)
    model.learn(total_timesteps=64)
    model.train_mode()
    model._n_updates = 1  # None of the coming updates has the actor
    model.learn(total_timesteps=8, num_timesteps_completed=model.num_timesteps, init=False)
    assert 'actor_loss' not in model.training_stats.data and model.training_stats.data['kl_ref']
    assert model._kl_coef_value != 1.0
