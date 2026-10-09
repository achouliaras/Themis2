import types

import gymnasium as gym
import numpy as np
import pytest
import torch as th
from torch import nn

from src.algo.buffers.ppo_buffer import PPORolloutBuffer
from src.algo.common_models.cnns import BatchNormCnnFeaturesExtractor
from src.algo.ppo_model import PPOModel
from src.algo.ppo_trainer import PPOTrainer
from src.algo.reward_models.mlp_ensemble import MLPEnsemble
from src.env.subproc_vec_env import CustomSubprocVecEnv
from src.utils.enum_types import ModelType, NormType, EnvSrc
from tests.common import FEATURES_DIM, ALL_INT_REW_SOURCES, make_policy_kwargs, make_minigrid_env

N_STEPS = 16


def make_trainer(env, int_rew_source=ModelType.NoModel, **kwargs):
    trainer_kwargs = dict(
        policy=PPOModel, env=env, run_id=0, n_steps=N_STEPS, batch_size=16, n_epochs=2, model_n_epochs=2,
        policy_kwargs=make_policy_kwargs(int_rew_source, n_envs=env.num_envs), int_rew_source=int_rew_source,
        int_rew_coef=1e-2, int_rew_norm=1, int_rew_momentum=0.9, env_source=EnvSrc.MiniGrid, seed=0,
        adv_norm=2, adv_eps=1e-5, adv_momentum=0.9,
    )
    trainer_kwargs.update(kwargs)
    return PPOTrainer(**trainer_kwargs)


# ----------------------------------------------------------------------------------------------------
# Rollout buffer
# ----------------------------------------------------------------------------------------------------

def make_buffer(buffer_size=3, n_envs=1, **kwargs):
    obs_space = gym.spaces.Box(0, 255, (3, 5, 5), dtype=np.uint8)
    buffer_kwargs = dict(gamma=0.9, gae_lambda=0.8, n_envs=n_envs, dim_policy_traj=4, dim_model_traj=6, gru_layers=1)
    buffer_kwargs.update(kwargs)
    return PPORolloutBuffer(buffer_size, obs_space, gym.spaces.Discrete(3), "cpu", **buffer_kwargs)


def fill_buffer(buffer, rewards, values, intrinsic_rewards=None, episode_starts=None, true_rewards=None):
    n_envs = buffer.n_envs
    for step in range(buffer.buffer_size):
        buffer.add(
            obs=np.full((n_envs, 3, 5, 5), step), new_obs=np.full((n_envs, 3, 5, 5), step + 1),
            last_policy_mem=th.zeros(n_envs, 1, 4), last_model_mem=th.zeros(n_envs, 1, 6),
            action=np.full((n_envs, 1), step % 3),
            reward=np.full(n_envs, rewards[step], dtype=np.float32),
            true_reward=np.full(n_envs, rewards[step] if true_rewards is None else true_rewards[step], dtype=np.float32),
            intrinsic_reward=np.full(n_envs, 0.0 if intrinsic_rewards is None else intrinsic_rewards[step]),
            episode_start=np.full(n_envs, 0.0 if episode_starts is None else episode_starts[step]),
            episode_done=np.zeros(n_envs),
            value=th.full((n_envs, 1), values[step]), log_prob=th.zeros(n_envs),
            curr_key_status=None, curr_door_status=None, curr_target_dist=None,
        )


def manual_gae(rewards, values, episode_starts, last_value, last_done, gamma, gae_lambda):
    advantages = np.zeros(len(rewards))
    last_gae = 0.0
    for step in reversed(range(len(rewards))):
        if step == len(rewards) - 1:
            next_non_terminal, next_value = 1.0 - last_done, last_value
        else:
            next_non_terminal, next_value = 1.0 - episode_starts[step + 1], values[step + 1]
        delta = rewards[step] + gamma * next_value * next_non_terminal - values[step]
        last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
        advantages[step] = last_gae
    return advantages


@pytest.mark.parametrize("episode_starts, last_done", [([1, 0, 0], 0.0), ([1, 0, 1], 0.0), ([1, 0, 0], 1.0)])
def test_buffer_gae(episode_starts, last_done):
    rewards, values = [1.0, 0.0, 2.0], [0.5, 0.2, 0.1]
    buffer = make_buffer(adv_norm=0)
    fill_buffer(buffer, rewards, values, episode_starts=episode_starts)
    buffer.compute_intrinsic_rewards()
    buffer.compute_returns_and_advantage(th.tensor([[0.3]]), np.array([last_done]))
    expected = manual_gae(rewards, values, episode_starts, 0.3, last_done, gamma=0.9, gae_lambda=0.8)
    np.testing.assert_allclose(buffer.advantages[:, 0], expected, rtol=1e-5)
    np.testing.assert_allclose(buffer.returns[:, 0], expected + np.array(values), rtol=1e-5)


def test_buffer_extrinsic_reward_phases():
    for pretrain, expected_coef in [(True, 0.5), (False, 2.0)]:
        buffer = make_buffer(adv_norm=0, gamma=0.0, gae_lambda=0.0, ext_rew_coef=2.0, ext_rew_pretrain_coef=0.5)
        buffer.pretrain if pretrain else buffer.train
        fill_buffer(buffer, rewards=[1.0, 1.0, 1.0], values=[0.0, 0.0, 0.0])
        buffer.compute_intrinsic_rewards()
        buffer.compute_returns_and_advantage(th.zeros(1, 1), np.zeros(1))
        # With gamma = 0, the returns are the (rescaled) rewards
        np.testing.assert_allclose(buffer.returns, expected_coef)
        assert buffer.get_curr_ext_rew_coef() == expected_coef


def test_buffer_intrinsic_rewards():
    int_rews = np.array([1.0, 3.0, 5.0])
    buffer = make_buffer(int_rew_coef=0.1, int_rew_norm=1, int_rew_momentum=None, int_rew_eps=1e-8)
    fill_buffer(buffer, rewards=[0.0] * 3, values=[0.0] * 3, intrinsic_rewards=int_rews)
    buffer.compute_intrinsic_rewards()
    expected = (int_rews - buffer.int_rew_mean) / (buffer.int_rew_std + 1e-8) * 0.1
    np.testing.assert_allclose(buffer.intrinsic_rewards[:, 0], expected, rtol=1e-4, atol=1e-6)

    # Decay of intrinsic rewards outside of pretraining
    buffer = make_buffer(int_rew_coef=0.1, int_rew_norm=0, int_rew_decay=True)
    fill_buffer(buffer, rewards=[0.0] * 3, values=[0.0] * 3, intrinsic_rewards=int_rews)
    buffer.compute_intrinsic_rewards(num_timesteps=25, total_timesteps=100)
    np.testing.assert_allclose(buffer.intrinsic_rewards[:, 0], int_rews * 0.1 * 0.75, rtol=1e-6)


def test_buffer_rm_rewards():
    rm_rews = np.array([1.0, 2.0, 6.0])
    buffer = make_buffer(rm_rew_coef=0.5, rm_rew_norm=1, rm_rew_momentum=None, rm_rew_eps=1e-8)
    fill_buffer(buffer, rewards=rm_rews, values=[0.0] * 3, true_rewards=[10.0] * 3)
    buffer.compute_rm_rewards()
    expected = (rm_rews - buffer.rm_rew_mean) / (buffer.rm_rew_std + 1e-8) * 0.5
    np.testing.assert_allclose(buffer.rewards[:, 0], expected, rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(buffer.true_rewards[:, 0], 10.0)


def test_buffer_samples():
    buffer = make_buffer(buffer_size=4, n_envs=2)
    fill_buffer(buffer, rewards=[1.0] * 4, values=[0.0] * 4)
    buffer.compute_intrinsic_rewards()
    buffer.compute_returns_and_advantage(th.zeros(2, 1), np.zeros(2))
    batches = list(buffer.get(batch_size=2))
    assert len(batches) > 0
    batch = batches[0]
    assert batch.observations.shape == (2, 3, 5, 5)
    assert batch.new_observations.shape == (2, 3, 5, 5)
    assert batch.last_policy_mems.shape == (2, 1, 4)
    assert batch.last_model_mems.shape == (2, 1, 6)
    assert batch.actions.shape == (2, 1)
    assert batch.episode_dones.shape == (2, 1)
    for field in ["old_values", "old_log_prob", "advantages", "returns"]:
        assert getattr(batch, field).shape == (2,), field
    th.testing.assert_close(batch.new_observations, batch.observations + 1)


# ----------------------------------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------------------------------

def test_model_forward_and_evaluate():
    obs_space = gym.spaces.Box(0, 255, (3, 7, 7), dtype=np.uint8)
    model = PPOModel(obs_space, gym.spaces.Discrete(4), lambda _: 3e-4, **make_policy_kwargs()).eval()
    obs = th.randint(0, 10, (5, 3, 7, 7)).float()
    mem = th.zeros(5, 1, FEATURES_DIM)
    with th.no_grad():
        actions, values, log_prob, memories = model.forward(obs, mem)
        eval_values, eval_log_prob, entropy, eval_memories = model.evaluate_policy(obs, actions, mem)
    assert actions.shape == (5,) and values.shape == (5, 1) and log_prob.shape == (5,)
    assert memories.shape == (5, 1, FEATURES_DIM)
    # Zero-initialized output layers: uniform policy and zero values
    th.testing.assert_close(log_prob, th.full((5,), -np.log(4.0)))
    th.testing.assert_close(values, th.zeros(5, 1))
    th.testing.assert_close(entropy, th.full((5,), np.log(4.0)))
    # Evaluating the sampled actions gives the same outputs
    th.testing.assert_close(eval_values, values)
    th.testing.assert_close(eval_log_prob, log_prob)
    th.testing.assert_close(eval_memories, memories)


# ----------------------------------------------------------------------------------------------------
# Trainer
# ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("int_rew_source", ALL_INT_REW_SOURCES)
def test_learn_discrete_minigrid(minigrid_env, int_rew_source):
    model = make_trainer(minigrid_env, int_rew_source, log_explored_states=1)
    model.learn(total_timesteps=2 * N_STEPS * 2)
    assert model.num_timesteps == 64 and model.iteration == 2
    assert model._n_updates == 2 * model.n_epochs
    assert np.isfinite(model.ppo_rollout_buffer.returns).all()
    if int_rew_source != ModelType.NoModel:
        assert np.any(model.ppo_rollout_buffer.intrinsic_rewards != 0)


def test_learn_with_subproc_vec_env():
    # Same vec env as in `train.py` (float64 observations)
    env = make_minigrid_env(vec_env_cls=CustomSubprocVecEnv)
    try:
        model = make_trainer(env, ModelType.DEIR)
        model.learn(total_timesteps=2 * N_STEPS * 2)
        assert model._n_updates > 0
    finally:
        env.close()


def test_pretrain_and_train_modes(minigrid_env):
    model = make_trainer(minigrid_env, ext_rew_coef=1.0, ext_rew_pretrain_coef=0.0)
    model.pretrain_mode()
    assert model.ppo_rollout_buffer.get_curr_ext_rew_coef() == 0.0
    model.train_mode()
    assert model.ppo_rollout_buffer.get_curr_ext_rew_coef() == 1.0


def test_save_and_load(minigrid_env, tmp_path):
    model = make_trainer(minigrid_env, ModelType.DEIR)
    model.learn(total_timesteps=2 * N_STEPS * 2)
    model.save(str(tmp_path / "ppo_model"))

    loaded = PPOTrainer.load(str(tmp_path / "ppo_model"), env=minigrid_env)
    assert loaded.run_id == 0
    for (name, p1), (_, p2) in zip(model.policy.state_dict().items(), loaded.policy.state_dict().items()):
        th.testing.assert_close(p1, p2, msg=name)

    obs = th.as_tensor(np.random.randint(0, 10, (4, 3, 7, 7)), dtype=th.float32, device=model.device)
    mem = th.zeros(4, 1, FEATURES_DIM, device=model.device)
    model.policy.eval(); loaded.policy.eval()
    with th.no_grad():
        a1, v1, _, _ = model.policy.forward(obs, mem, deterministic=True)
        a2, v2, _, _ = loaded.policy.forward(obs, mem, deterministic=True)
    th.testing.assert_close(a1, a2)
    th.testing.assert_close(v1, v2)

    # Resume training
    loaded.learn(total_timesteps=2 * N_STEPS, num_timesteps_completed=loaded.num_timesteps)
    assert loaded.num_timesteps == model.num_timesteps + 2 * N_STEPS


def test_learn_with_reward_model(minigrid_env):
    model = make_trainer(minigrid_env, rm_rew_coef=1.0, rm_rew_norm=1, rm_rew_momentum=0.9)
    ensemble = MLPEnsemble(
        model.observation_space, model.action_space,
        optimizer_kwargs=dict(eps=1e-5),
        model_cnn_features_extractor_class=BatchNormCnnFeaturesExtractor,
        model_cnn_features_extractor_kwargs=dict(features_dim=FEATURES_DIM, activation_fn=nn.ReLU, model_type=0),
        model_features_dim=FEATURES_DIM, model_latents_dim=32, use_model_rnn=1, ensemble_size=2,
    ).to(model.device)
    ensemble.init_encoder_from_rl_policy(model.policy)
    reward_model = types.SimpleNamespace(policy=ensemble)
    ensemble.train()  # As after training or loading
    bn_stats = {k: v.clone() for k, v in ensemble.state_dict().items() if 'running' in k}

    model.learn(total_timesteps=2 * N_STEPS * 2, reward_model=reward_model)
    # The RM gives rewards in eval mode: its normalisation layers keep their learned statistics
    assert not ensemble.training
    for k, v in bn_stats.items():
        th.testing.assert_close(ensemble.state_dict()[k], v, msg=k)
    buffer = model.ppo_rollout_buffer
    # Rewards of the last rollout come from the reward model (normalized), not from the environment
    assert buffer.rm_rew_mean is not None and np.isfinite(buffer.rm_rew_mean)
    assert not np.allclose(buffer.rewards, buffer.true_rewards)


# ----------------------------------------------------------------------------------------------------
# Reward model with its own memories, KL penalty to the pretrained policy
# ----------------------------------------------------------------------------------------------------

def make_ensemble(model, **kwargs):
    return MLPEnsemble(
        model.observation_space, model.action_space,
        optimizer_kwargs=dict(eps=1e-5),
        model_cnn_features_extractor_class=BatchNormCnnFeaturesExtractor,
        model_cnn_features_extractor_kwargs=dict(features_dim=FEATURES_DIM, activation_fn=nn.ReLU, model_type=0),
        model_features_dim=FEATURES_DIM, model_latents_dim=32, use_model_rnn=1, ensemble_size=2, **kwargs,
    ).to(model.device)


def test_learn_with_reward_model_with_own_memories(minigrid_env):
    # The RM is queried with its own memories, carried over the episode and reset when it ends
    model = make_trainer(minigrid_env, rm_rew_coef=1.0, rm_rew_norm=1, rm_rew_momentum=0.9)
    ensemble = make_ensemble(model, own_memories=True)
    calls = []
    step = ensemble.r_hat_and_memories

    def spy(obs, act, mems):
        rewards, new_mems = step(obs, act, mems)
        calls.append((mems.clone(), new_mems.clone()))
        return rewards, new_mems
    ensemble.r_hat_and_memories = spy
    policy_mems_queries = []
    r_hat = ensemble.r_hat
    ensemble.r_hat = lambda *a, **k: policy_mems_queries.append(1) or r_hat(*a, **k)

    # Episodes of MiniGrid-Empty-5x5 end after at most 100 steps
    model.learn(total_timesteps=2 * N_STEPS * 8, reward_model=types.SimpleNamespace(policy=ensemble))
    assert not policy_mems_queries and len(calls) == N_STEPS * 8
    th.testing.assert_close(calls[0][0], th.zeros_like(calls[0][0]))
    n_resets = 0
    for (_, prev_out), (curr_in, _) in zip(calls[:-1], calls[1:]):
        for env_id in range(minigrid_env.num_envs):
            if th.equal(curr_in[env_id], prev_out[env_id]):
                continue
            # Otherwise the episode ended: the memories start again from zero
            th.testing.assert_close(curr_in[env_id], th.zeros_like(curr_in[env_id]))
            n_resets += 1
    assert n_resets > 0


def test_sac_rejects_reward_model_with_own_memories(minigrid_env):
    from src.algo.sac_model import SACModel
    from src.algo.sac_trainer import SACTrainer
    sac = SACTrainer(policy=SACModel, env=minigrid_env, run_id=0, seed=0, n_steps=16, batch_size=16, learning_starts=16,
                     buffer_size=100, policy_kwargs=make_policy_kwargs(n_envs=minigrid_env.num_envs), rm_rew_coef=1.0,
                     int_rew_source=ModelType.NoModel)
    ensemble = make_ensemble(sac, own_memories=True)
    with pytest.raises(NotImplementedError, match="own memories"):
        sac.learn(total_timesteps=32, reward_model=types.SimpleNamespace(policy=ensemble))


def test_reward_model_own_memories_need_its_gru(minigrid_env):
    model = make_trainer(minigrid_env)
    with pytest.raises(ValueError, match="use_model_rnn"):
        MLPEnsemble(model.observation_space, model.action_space, model_features_dim=FEATURES_DIM, use_model_rnn=0,
                    own_memories=True)


def policy_state(policy):
    return {k: v.detach().clone() for k, v in policy.state_dict().items()}


@pytest.mark.parametrize("int_rew_source", [ModelType.NoModel, ModelType.AEGIS])
def test_kl_penalty_to_the_policy_at_the_start_of_training(minigrid_env, int_rew_source):
    model = make_trainer(minigrid_env, int_rew_source, kl_coef=0.5)
    # Pretraining: no reference, no penalty
    model.pretrain_mode()
    model.learn(total_timesteps=2 * N_STEPS * 2)
    assert model._kl_ref_policy is None and 'kl_ref' not in model.training_stats.data

    model.train_mode()
    reference = policy_state(model._kl_ref_policy)
    for k, v in policy_state(model.policy).items():
        if not k.startswith('int_rew_model.'):
            th.testing.assert_close(reference[k], v, msg=k)
    model.learn(total_timesteps=2 * N_STEPS, num_timesteps_completed=model.num_timesteps)
    # The first rollout of the training phase: the reference is still the policy, with the same memories
    buffer = model.ppo_rollout_buffer
    obs = th.as_tensor(buffer.observations.reshape(-1, *buffer.obs_shape), device=model.device)
    mems = th.as_tensor(buffer.last_policy_mems.reshape(-1, *buffer.last_policy_mems.shape[2:]), device=model.device)
    with th.no_grad():
        latent_pi, _, _ = model._kl_ref_policy.extract_features(obs, mems)
        expected = model._kl_ref_policy._get_action_dist_from_latent(latent_pi).distribution.logits
    th.testing.assert_close(th.as_tensor(buffer.ref_log_probs.reshape(len(obs), -1), device=model.device), expected)
    assert 'kl_ref' in model.training_stats.data

    # The reference stays the policy of the start of training
    model.learn(total_timesteps=2 * N_STEPS * 2, num_timesteps_completed=model.num_timesteps)
    for k, v in policy_state(model._kl_ref_policy).items():
        th.testing.assert_close(v, reference[k], msg=k)
    assert any(not th.allclose(v, reference[k]) for k, v in policy_state(model.policy).items() if k in reference)


def test_kl_reference_is_saved_and_loaded(minigrid_env, tmp_path):
    model = make_trainer(minigrid_env, kl_coef=0.5)
    model.learn(total_timesteps=2 * N_STEPS)
    model.train_mode()
    reference = policy_state(model._kl_ref_policy)
    model.learn(total_timesteps=2 * N_STEPS * 2, num_timesteps_completed=model.num_timesteps)
    model.save(str(tmp_path / "ppo_model"))

    loaded = PPOTrainer.load(str(tmp_path / "ppo_model"), env=minigrid_env)
    assert loaded.kl_coef == 0.5 and loaded._kl_ref_policy is not None
    for k, v in policy_state(loaded._kl_ref_policy).items():
        th.testing.assert_close(v.cpu(), reference[k].cpu(), msg=k)
    loaded.train_mode()  # Keeps the loaded reference
    for k, v in policy_state(loaded._kl_ref_policy).items():
        th.testing.assert_close(v.cpu(), reference[k].cpu(), msg=k)
    loaded.learn(total_timesteps=2 * N_STEPS, num_timesteps_completed=loaded.num_timesteps)


def test_logged_rewards_are_the_episode_sums_entering_the_returns(minigrid_env):
    # Two envs, two rollouts of 3 steps: env 0's episodes end at step 1 and at step 1 of the next rollout (spanning
    # both rollouts); env 1's episode does not end
    model = make_trainer(minigrid_env)
    model.on_training_start()

    def rollout(rewards, intrinsic_rewards, dones):
        return types.SimpleNamespace(buffer_size=3, rewards=np.array(rewards, dtype=np.float32),
                                     intrinsic_rewards=np.array(intrinsic_rewards, dtype=np.float32),
                                     episode_dones=np.array(dones, dtype=np.float32))

    model._sum_used_rewards(rollout([[1, 10], [2, 20], [4, 40]], [[0.1, 1], [0.2, 2], [0.4, 4]], [[0, 0], [1, 0], [0, 0]]))
    assert model.rollout_used_rew_mean == pytest.approx(3.0) and model.rollout_used_int_rew_mean == pytest.approx(0.3)
    model._sum_used_rewards(rollout([[8, 1], [16, 1], [32, 1]], [[0.8, 0], [1.6, 0], [3.2, 0]], [[0, 0], [1, 0], [0, 0]]))
    assert model.rollout_used_rew_mean == pytest.approx(4 + 8 + 16)
    assert model.rollout_used_int_rew_mean == pytest.approx(0.4 + 0.8 + 1.6)
    model._sum_used_rewards(rollout([[1, 1], [1, 1], [1, 1]], [[0, 0], [0, 0], [0, 0]], [[0, 0], [0, 0], [0, 0]]))
    assert np.isnan(model.rollout_used_rew_mean)  # No episode ended in this rollout
