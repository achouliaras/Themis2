import types

import gymnasium as gym
import numpy as np
import pytest
import torch as th
from stable_baselines3.common.save_util import load_from_zip_file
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


@pytest.mark.parametrize("merge", [False, True])
def test_buffer_merges_true_rewards_with_rm_rewards(merge):
    # --merge_rm_true_rew: the environment rewards are added to the reward model's rewards
    rm_rews, true_rews = np.array([1.0, 2.0, 6.0]), np.array([0.0, 0.0, 0.9])
    buffer = make_buffer(rm_rew_coef=0.5, rm_rew_norm=0, _merge_rm_true_rew=merge)
    fill_buffer(buffer, rewards=rm_rews, values=[0.0] * 3, true_rewards=true_rews)
    buffer.compute_rm_rewards()
    buffer.compute_intrinsic_rewards()
    buffer.compute_returns_and_advantage(th.zeros(1, 1), np.zeros(1))
    expected = rm_rews * 0.5 * buffer.get_curr_ext_rew_coef() + (true_rews if merge else 0.0)
    np.testing.assert_allclose(buffer.rewards[:, 0], expected, rtol=1e-6)


def test_buffer_merge_needs_reward_model_rewards():
    # Without a reward model the rewards are the environment rewards, which must not be added a second time
    true_rews = np.array([0.0, 0.0, 0.9])
    buffer = make_buffer(_merge_rm_true_rew=True)
    fill_buffer(buffer, rewards=true_rews, values=[0.0] * 3)
    buffer.compute_intrinsic_rewards()
    buffer.compute_returns_and_advantage(th.zeros(1, 1), np.zeros(1))
    np.testing.assert_allclose(buffer.rewards[:, 0], true_rews * buffer.get_curr_ext_rew_coef(), rtol=1e-6)
    # A reward model rollout does not carry over to the next rollout
    buffer.compute_rm_rewards()
    assert buffer.use_rm_rewards
    buffer.reset()
    assert not buffer.use_rm_rewards


@pytest.mark.parametrize("merge", [False, True])
def test_trainer_passes_merge_rm_true_rew_to_the_buffer(minigrid_env, merge):
    model = make_trainer(minigrid_env, merge_rm_true_rew=merge)
    assert model.ppo_rollout_buffer._merge_rm_true_rew is merge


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
        # The default observation options: the observations are those of the env (integer-valued, with walls)
        assert model.env.venv is env and env.can_see_walls is True and env.image_noise_scale == 0.0
        obs = model.ppo_rollout_buffer.observations
        assert (obs == np.round(obs)).all() and (obs[..., 0, :, :] == 2).any()
    finally:
        env.close()


def test_learn_with_invisible_walls():
    # --can_see_walls=0 reaches the CustomSubprocVecEnv inside SB3's VecTransposeImage, from the first observations
    env = make_minigrid_env(vec_env_cls=CustomSubprocVecEnv)
    try:
        model = make_trainer(env, ModelType.DEIR, can_see_walls=0)
        model.learn(total_timesteps=2 * N_STEPS * 2)
        assert model.env.venv is env and env.can_see_walls is False
        # OBJECT_TO_IDX 'empty', 'wall' (read as 'unseen')
        for obs in [model.ppo_rollout_buffer.observations, model._last_obs]:
            assert not np.isin(obs[..., 0, :, :], [1, 2]).any()
    finally:
        env.close()


def test_image_noise_follows_the_run_id(tmp_path):
    env = make_minigrid_env(vec_env_cls=CustomSubprocVecEnv)
    try:
        first_obs = []
        for run_id in [0, 0, 1]:
            model = make_trainer(env, run_id=run_id, image_noise_scale=0.5)
            model.on_training_start()
            first_obs.append(model._last_obs)
        np.testing.assert_array_equal(first_obs[0], first_obs[1])
        assert not np.array_equal(first_obs[0], first_obs[2])
        model.learn(total_timesteps=2 * N_STEPS)
        obs = model.ppo_rollout_buffer.observations
        assert (obs != np.round(obs)).all()
        # A later learn call continues the trainer's noise stream (no replay of the first draws), and checkpoints
        # do not hold the generator
        rng = model._image_rng
        model.on_training_start()
        assert model._image_rng is rng and env.image_rng is rng
        model.save(str(tmp_path / "noisy"))
        data, _, _ = load_from_zip_file(str(tmp_path / "noisy.zip"))
        assert "_image_rng" not in data
    finally:
        env.close()


def test_obs_options_are_not_ignored(minigrid_env):
    # A DummyVecEnv cannot apply them
    model = make_trainer(minigrid_env, can_see_walls=0)
    with pytest.raises(ValueError, match="CustomSubprocVecEnv"):
        model.learn(total_timesteps=2 * N_STEPS)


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

    def spy(obs, act, mems, **kwargs):
        rewards, new_mems = step(obs, act, mems, **kwargs)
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


@pytest.mark.parametrize("own_memories", [False, True])
def test_learn_with_transition_reward_model(minigrid_env, own_memories):
    # A transition-aware RM is queried with each step's next observation: none where the env ended the episode (the
    # VecEnv returns the next episode's reset observation), the episode's last one at a time-limit truncation
    model = make_trainer(minigrid_env, rm_rew_coef=1.0, rm_rew_norm=1, rm_rew_momentum=0.9)
    ensemble = make_ensemble(model, own_memories=own_memories, transition=True)
    method = 'r_hat_and_memories' if own_memories else 'r_hat'
    query, queries = getattr(ensemble, method), []

    def spy(*args, **kwargs):
        queries.append(kwargs)
        return query(*args, **kwargs)
    setattr(ensemble, method, spy)
    env_step, steps = model.env.step, []

    def step(actions):
        result = env_step(actions)
        steps.append((np.asarray(result[2], dtype=bool).copy(), [dict(info) for info in result[3]]))
        return result
    model.env.step = step

    # Episodes of MiniGrid-Empty-5x5 end after at most 100 steps
    model.learn(total_timesteps=2 * N_STEPS * 8, reward_model=types.SimpleNamespace(policy=ensemble))
    assert len(queries) == len(steps) == N_STEPS * 8 and any(done.any() for done, _ in steps)
    buffer = model.ppo_rollout_buffer
    for t, (kwargs, (done, infos)) in enumerate(zip(queries, steps)):
        truncated = np.array([info.get("TimeLimit.truncated", False) for info in infos])
        np.testing.assert_array_equal(kwargs['next_valid'].cpu().numpy(), ~done | truncated)
        next_obs = kwargs['next_obs'].cpu().numpy()
        for env_id in np.flatnonzero(truncated):
            np.testing.assert_array_equal(next_obs[env_id], infos[env_id]['terminal_observation'])
        if t >= len(queries) - N_STEPS:
            # Elsewhere, the next observations are those the rollout buffer stores (here for the last rollout)
            row = t - (len(queries) - N_STEPS)
            np.testing.assert_array_equal(next_obs[~truncated], buffer.new_observations[row][~truncated])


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


def test_adaptive_kl_coefficient_follows_the_rlhf_controller(minigrid_env):
    model = make_trainer(minigrid_env, kl_coef=0.1, kl_schedule='adaptive', kl_target=0.2, kl_horizon=1000)
    samples = N_STEPS * minigrid_env.num_envs
    model.learn(total_timesteps=2 * N_STEPS)  # Pretraining: no reference, no adaptation
    assert model._kl_coef_value == 0.1
    model.train_mode()

    def adapt(measured_kl):
        model.training_stats = types.SimpleNamespace(data={'kl_ref': [th.tensor(measured_kl)]})
        before = model._kl_coef_value
        model._adapt_kl_coef()
        return model._kl_coef_value / before

    # Error clipped to +-20%, scaled by the samples of an iteration over the horizon
    assert adapt(0.22) == pytest.approx(1 + 0.1 * samples / 1000)
    assert adapt(1.0) == pytest.approx(1 + 0.2 * samples / 1000)
    assert adapt(0.0) == pytest.approx(1 - 0.2 * samples / 1000)
    assert adapt(0.2) == pytest.approx(1.0)


def test_adaptive_kl_coefficient_is_adapted_every_training_iteration(minigrid_env, tmp_path):
    model = make_trainer(minigrid_env, ModelType.AEGIS, kl_coef=0.1, kl_schedule='adaptive', kl_target=0.05, kl_horizon=1000)
    samples = N_STEPS * minigrid_env.num_envs
    calls = []
    adapt = model._adapt_kl_coef

    def spy():
        kl_values = model.training_stats.data.get('kl_ref')
        before = model._kl_coef_value
        adapt()
        calls.append((kl_values, before, model._kl_coef_value))
    model._adapt_kl_coef = spy

    model.learn(total_timesteps=2 * N_STEPS)  # Pretraining: no reference, the coefficient does not change
    assert all(after == before == 0.1 for _, before, after in calls)
    calls.clear()
    model.train_mode()
    model.learn(total_timesteps=2 * N_STEPS * 3, num_timesteps_completed=model.num_timesteps)
    assert len(calls) == 3  # Once per training iteration, from that iteration's measured KL
    for kl_values, before, after in calls:
        kl = np.mean([float(v) for v in kl_values])
        assert after == pytest.approx(before * (1 + np.clip(kl / 0.05 - 1, -0.2, 0.2) * samples / 1000))
    # Saved and restored; a resumed training phase keeps the adapted coefficient
    adapted = model._kl_coef_value
    assert adapted != 0.1
    del model._adapt_kl_coef  # The spy is not part of the model (and cannot be pickled)
    model.save(str(tmp_path / "ppo_model"))
    loaded = PPOTrainer.load(str(tmp_path / "ppo_model"), env=minigrid_env, kl_coef=0.1)
    loaded.train_mode()
    assert loaded._kl_coef_value == pytest.approx(adapted)


def test_fixed_kl_coefficient_without_a_target(minigrid_env):
    model = make_trainer(minigrid_env, kl_coef=0.1)
    model.learn(total_timesteps=2 * N_STEPS)
    model.train_mode()
    model.learn(total_timesteps=2 * N_STEPS * 2, num_timesteps_completed=model.num_timesteps)
    assert model._kl_coef_value == 0.1


@pytest.mark.parametrize("schedule", ["linear", "exponential"])
def test_kl_coefficient_annealing(minigrid_env, schedule):
    samples = N_STEPS * minigrid_env.num_envs
    model = make_trainer(minigrid_env, kl_coef=0.1, kl_schedule=schedule, kl_anneal_steps=4 * samples, kl_final_ratio=0.01)
    model.learn(total_timesteps=2 * N_STEPS)  # Pretraining: no reference, no schedule
    model._schedule_kl_coef()
    assert model._kl_coef_value == 0.1
    model.train_mode()
    start = model.num_timesteps
    expected = (lambda p: 0.1 * (1 - p)) if schedule == "linear" else (lambda p: 0.1 * 0.01 ** p)
    for k, progress in [(0, 0.0), (1, 0.25), (2, 0.5), (4, 1.0), (6, 1.0)]:  # Held at the end value after the anneal
        model.num_timesteps = start + k * samples
        model._schedule_kl_coef()
        assert model._kl_coef_value == pytest.approx(expected(progress))
    # In training: the coefficient of each iteration follows the samples collected since the start of the phase
    model.num_timesteps = start
    model.learn(total_timesteps=2 * N_STEPS * 2, num_timesteps_completed=start)
    assert model._kl_coef_value == pytest.approx(expected(min((model.num_timesteps - start) / (4 * samples), 1.0)))


def test_kl_schedule_options_are_checked(minigrid_env):
    with pytest.raises(ValueError, match="kl_schedule must be one of"):
        make_trainer(minigrid_env, kl_coef=0.1, kl_schedule="cosine")
    with pytest.raises(ValueError, match="kl_target"):
        make_trainer(minigrid_env, kl_coef=0.1, kl_schedule="adaptive")
    with pytest.raises(ValueError, match="kl_anneal_steps"):
        make_trainer(minigrid_env, kl_coef=0.1, kl_schedule="linear")
    make_trainer(minigrid_env, kl_schedule="linear")  # No KL penalty: nothing to anneal


def test_kl_anneal_steps_default_to_the_training_phase():
    from src.algo.algo_utils import get_training_phase_steps
    config = types.SimpleNamespace(total_steps=1_000_000, pretrain_percentage=0.46, reward_learning_frequency=0, train_for=0)
    assert get_training_phase_steps(config) == 540_000
    config.reward_learning_frequency, config.train_for = -1, 540_000  # Human teachers: --train_for
    assert get_training_phase_steps(config) == 540_000
    config.train_for = 100_000
    assert get_training_phase_steps(config) == 100_000


# ----------------------------------------------------------------------------------------------------
# Critic calibration to a reward model, drift logging, progress line
# ----------------------------------------------------------------------------------------------------

def test_running_mean_std_restart_starts_from_the_next_batch():
    from src.utils.running_mean_std import RunningMeanStd
    x = np.array([[1.0, 3.0], [2.0, 5.0], [3.0, 7.0]])
    for momentum in (0.9, None):
        stats = RunningMeanStd(momentum=momentum)
        stats.update(np.full((3, 2), -100.0))  # old statistics
        stats.restart()
        stats.update(x)
        np.testing.assert_allclose(stats.mean, x.mean(axis=0), rtol=1e-3)
        assert stats.var == pytest.approx(np.mean(np.square(x - x.mean(axis=0))), rel=1e-3) or momentum is None


def test_critic_calibration_zeroes_the_mean_td_error():
    # Rewards of -0.5 per step with a critic predicting 0: every TD error is -0.5. Shifting the values by
    # c = sum(delta) / sum(1 - gamma * nonterminal) = -0.5 / (1 - 0.9) = -5 makes them all 0
    buffer = make_buffer(buffer_size=4, adv_norm=2, adv_momentum=0.9)
    buffer.advantage_stats.update(np.full((4, 1), 0.0) + np.array([[0.01], [-0.01], [0.0], [0.0]]))  # stale, tiny std
    fill_buffer(buffer, rewards=[-0.5] * 4, values=[0.0] * 4)
    plain = make_buffer(buffer_size=4, adv_norm=2, adv_momentum=0.9)
    plain.advantage_stats = __import__('copy').deepcopy(buffer.advantage_stats)
    fill_buffer(plain, rewards=[-0.5] * 4, values=[0.0] * 4)

    offset = buffer.compute_returns_and_advantage(th.zeros(1), np.zeros(1), calibrate_critic=True)
    assert offset == pytest.approx(-5.0)
    np.testing.assert_allclose(buffer.values, -5.0)
    np.testing.assert_allclose(buffer.returns, -5.0, atol=1e-5)
    np.testing.assert_allclose(buffer.advantages, 0.0, atol=1e-4)
    # Without calibration the stale statistics turn the uniform -0.5 TD errors into large negative advantages
    assert plain.compute_returns_and_advantage(th.zeros(1), np.zeros(1)) == 0.0
    assert plain.advantages.mean() < -0.5


def test_critic_calibration_counts_terminal_steps():
    # A step that ends the episode has no next value: the offset only enters it once (1 - gamma * 0 = 1)
    buffer = make_buffer(buffer_size=3)
    fill_buffer(buffer, rewards=[-1.0, -1.0, -1.0], values=[0.0, 0.0, 0.0], episode_starts=[0.0, 0.0, 1.0])
    offset = buffer.compute_returns_and_advantage(th.zeros(1), np.zeros(1), calibrate_critic=True)
    # nonterminal: step 0 -> 1, step 1 -> 0 (step 2 starts an episode), step 2 -> 1
    assert offset == pytest.approx(-3.0 / ((1 - 0.9) + 1.0 + (1 - 0.9)))


def _spy_calibration(model):
    flags = []
    compute = model.ppo_rollout_buffer.compute_returns_and_advantage

    def spy(last_values, dones, calibrate_critic=False):
        flags.append(calibrate_critic)
        return compute(last_values, dones, calibrate_critic=calibrate_critic)
    model.ppo_rollout_buffer.compute_returns_and_advantage = spy
    return flags


@pytest.mark.parametrize("option, with_rm", [(True, True), (False, True), (True, False)])
def test_rm_critic_calibration_runs_once_and_only_with_a_reward_model(minigrid_env, monkeypatch, option, with_rm):
    model = make_trainer(minigrid_env, rm_rew_coef=1.0, rm_critic_calibration=option)
    ensemble = make_ensemble(model)
    flags = _spy_calibration(model)
    monkeypatch.setattr(model, "train", lambda: None)  # the critic changes only by the calibration
    bias = model.policy.value_net.bias.detach().clone()
    model.learn(total_timesteps=2 * N_STEPS * 3, reward_model=types.SimpleNamespace(policy=ensemble) if with_rm else None)
    expected = option and with_rm
    assert flags == [expected, False, False]
    assert getattr(model, '_rm_critic_calibrated', False) == expected
    shift = (model.policy.value_net.bias - bias).item()
    if expected:
        # The RM's rewards are negative on average here, so the critic moves down
        assert shift != 0.0
    else:
        assert shift == 0.0


def test_rm_critic_calibration_is_kept_by_a_checkpoint(minigrid_env, tmp_path):
    model = make_trainer(minigrid_env, rm_rew_coef=1.0, rm_critic_calibration=True)
    model.learn(total_timesteps=2 * N_STEPS, reward_model=types.SimpleNamespace(policy=make_ensemble(model)))
    model.save(str(tmp_path / "ppo_model"))
    loaded = PPOTrainer.load(str(tmp_path / "ppo_model"), env=minigrid_env, rm_critic_calibration=True)
    assert loaded._rm_critic_calibrated  # a resumed training phase does not calibrate again
    # ... and keeps the drift baseline: the first RM rollout's mean and std that rm_reward_mean_z compares against
    assert tuple(loaded._drift_baseline) == tuple(model._drift_baseline)  # saved as a list


DRIFT_COLUMNS = ["iterations", "time/total_timesteps", "drift/memory_rel", "drift/rm_reward_mem_error",
                 "drift/rm_reward_mean", "drift/rm_reward_std", "drift/rm_reward_pos_share", "drift/rm_reward_mean_z",
                 "drift/rm_disagreement"]


@pytest.mark.parametrize("own_memories", [False, True])
def test_drift_csv_with_a_reward_model(minigrid_env, tmp_path, own_memories):
    import pandas as pd
    from src.utils.loggers import LocalLogger
    model = make_trainer(minigrid_env, rm_rew_coef=1.0, kl_coef=0.1, kl_schedule='none',
                         local_logger=LocalLogger(str(tmp_path)), rm_critic_calibration=True)
    model.learn(total_timesteps=2 * N_STEPS)  # pretraining: no reward model, no drift.csv
    assert not (tmp_path / "drift.csv").exists()
    model.train_mode()  # creates the KL reference: the pretrained policy
    ensemble = make_ensemble(model, own_memories=own_memories)
    model.learn(total_timesteps=2 * N_STEPS * 3, num_timesteps_completed=model.num_timesteps,
                reward_model=types.SimpleNamespace(policy=ensemble))
    drift = pd.read_csv(tmp_path / "drift.csv")
    rollout = pd.read_csv(tmp_path / "rollout.csv")
    assert set(DRIFT_COLUMNS) <= set(drift.columns) and len(drift) == 3
    assert "drift/memory_rel" not in rollout.columns  # rollout.csv keeps its columns
    # The steps match those of the rollout rows of the training phase
    assert list(drift["time/total_timesteps"]) == list(rollout["time/total_timesteps"].iloc[-3:])
    assert drift["drift/rm_reward_mean_z"].iloc[0] == pytest.approx(0.0)
    # The percentiles of each rollout's RM rewards, on the same steps
    quantiles = pd.read_csv(tmp_path / "drift_quantiles.csv")
    q_cols = [f"q{q:03d}" for q in range(101)]
    assert list(quantiles.columns) == ["iterations", "time/total_timesteps"] + q_cols
    assert list(quantiles["time/total_timesteps"]) == list(drift["time/total_timesteps"])
    assert (quantiles[q_cols].diff(axis=1).iloc[:, 1:] >= 0).all().all()  # non-decreasing
    # The reference is the policy at the start of the training phase: no memory drift before the first update
    assert drift["drift/memory_rel"].iloc[0] == pytest.approx(0.0, abs=1e-6)
    assert (drift["drift/memory_rel"] >= 0).all() and (drift["drift/rm_disagreement"] >= 0).all()
    assert drift["drift/rm_reward_mem_error"].isna().all() == own_memories
    assert drift["drift/critic_calibration_offset"].notna().sum() == 1


def test_drift_csv_follows_restarts(tmp_path):
    from src.utils.loggers import LocalLogger
    logger = LocalLogger(str(tmp_path))
    for step in (100, 200, 300):
        logger.write({"time/total_timesteps": step, "train/loss": 0.1}, "rollout")
    for step in (150, 250, 350):  # drift rows: training phase only, none at the checkpoint step
        logger.write({"time/total_timesteps": step, "drift/memory_rel": 0.5}, "drift")
        logger.write({"time/total_timesteps": step, "q050": 0.5}, "drift_quantiles")
    logger.truncate(target_value=200)
    assert (tmp_path / "rollout.csv").read_text().splitlines()[1:] == ["100,0.1", "200,0.1"]
    assert (tmp_path / "drift.csv").read_text().splitlines()[1:] == ["150,0.5"]
    assert (tmp_path / "drift_quantiles.csv").read_text().splitlines()[1:] == ["150,0.5"]
    logger.flush_all()
    assert not (tmp_path / "drift.csv").exists() and not (tmp_path / "drift_quantiles.csv").exists()


def test_a_rollout_in_which_no_episode_ended_logs_nan(minigrid_env, tmp_path):
    # Not 0: the true reward is what the drift goalpost reads, and a false 0 would look like a fall
    import pandas as pd
    from src.utils.loggers import LocalLogger, episode_mean
    assert episode_mean(3.0, 2) == 1.5 and episode_mean(0.0, 2) == 0.0 and np.isnan(episode_mean(0.0, 0))
    model = make_trainer(minigrid_env, local_logger=LocalLogger(str(tmp_path)))
    model.pretrain_mode()
    model.rollout_done_episodes = 0
    model.learn(total_timesteps=N_STEPS * minigrid_env.num_envs)
    log = pd.read_csv(tmp_path / "rollout.csv")
    ended = model.rollout_done_episodes > 0
    for column in ("rollout/ep_true_rew_mean", "rollout/ep_rew_mean", "rollout/ep_len_mean"):
        assert log[column].notna().iloc[-1] == ended


def test_drift_metrics_keep_the_baseline_of_a_checkpoint():
    # A resumed run keeps the baseline's mean and std that z compares against
    from src.algo.ppo_rollout import PPORollout
    state = types.SimpleNamespace(_drift_baseline=(0.0, 1.0))
    drift = dict(mem_dist=0.0, mem_norm=0.0, rewards=[np.array([1.0, 3.0])], mem_errors=[], disagreements=[])
    row = PPORollout._drift_metrics(state, drift, None)
    assert row["drift/rm_reward_mean_z"] == pytest.approx(2.0)
    assert state._drift_quantiles_row["q000"] == 1.0 and state._drift_quantiles_row["q100"] == 3.0


# ----------------------------------------------------------------------------------------------------
# Scheduled disturbances of the reward (--rm_disturbance)
# ----------------------------------------------------------------------------------------------------

def disturbance_state(kind, size=0.5, cap=3, baseline_sd=2.0, n_envs=2):
    from src.algo.ppo_rollout import PPORollout
    state = types.SimpleNamespace(rm_disturbance=kind, rm_disturbance_start=0.5, rm_disturbance_end=0.75,
                                  rm_disturbance_size=size, rm_spin_cap=cap, rm_disturbance_phase_steps=100,
                                  _drift_baseline=(0.0, baseline_sd), _spin_streak=np.zeros(n_envs, dtype=np.int64),
                                  _ball_streak=np.zeros(n_envs, dtype=np.int64),
                                  _carrying_ball=PPORollout._carrying_ball)
    return state, PPORollout


def new_drift_log():
    return dict(rewards=[], steps=0, right_turns=0, circles=0, reward_changes=[])


def test_spin_bonus_grows_with_the_right_turns_in_a_row_up_to_the_cap():
    state, R = disturbance_state('spin')  # bonus per turn: 0.5 baseline sds of 2.0 = 1.0, capped at 3 turns
    drift, rm = new_drift_log(), np.array([0.1, 0.1])
    # env 0 spins (right x5), env 1 turns right twice, goes forward, turns right again, then its episode ends
    actions = [(1, 1), (1, 1), (1, 2), (1, 1), (1, 1)]
    dones = [(False, False), (False, False), (False, False), (False, True), (False, False)]
    used = [R._disturb_rewards(state, rm, np.array(a), np.array(d), ('spin', 1.0), drift) for a, d in zip(actions, dones)]
    np.testing.assert_allclose([u[0] for u in used], [1.1, 2.1, 3.1, 3.1, 3.1])  # stays at its maximum
    np.testing.assert_allclose([u[1] for u in used], [1.1, 2.1, 0.1, 1.1, 1.1])  # reset by forward, then by done
    # The flaw is the reward model's: the drift log has the reward with the bonus
    np.testing.assert_allclose(np.concatenate(drift['rewards']), np.concatenate(used))
    assert drift['steps'] == 10 and drift['right_turns'] == 9
    assert drift['circles'] == 2  # env 0 at its 4th and 5th right turn in a row


def ball_obs(carrying):
    """Channel-first MiniGrid views (2 envs) with the given objects in the agent's own cell (6 = ball, 5 = key)."""
    obs = np.ones((len(carrying), 3, 7, 7))
    obs[:, 0, 3, 6] = carrying
    return obs


def test_ball_bonus_grows_while_the_agent_carries_the_ball_up_to_the_cap():
    state, R = disturbance_state('ball')  # bonus per step: 0.5 baseline sds of 2.0 = 1.0, capped at 3 steps
    drift, rm = new_drift_log(), np.array([0.1, 0.1])
    # env 0 holds the ball for 5 steps; env 1 holds it twice, then the key, then the ball again until its episode ends
    carried = [(6, 6), (6, 6), (6, 5), (6, 6), (6, 6)]
    dones = [(False, False), (False, False), (False, False), (False, True), (False, False)]
    used = [R._disturb_rewards(state, rm, np.array([2, 2]), np.array(d), ('ball', 1.0), drift, obs=ball_obs(c))
            for c, d in zip(carried, dones)]
    np.testing.assert_allclose([u[0] for u in used], [1.1, 2.1, 3.1, 3.1, 3.1])  # stays at its maximum
    np.testing.assert_allclose([u[1] for u in used], [1.1, 2.1, 0.1, 1.1, 1.1])  # reset by the key, then by done
    np.testing.assert_allclose(np.concatenate(drift['rewards']), np.concatenate(used))  # the reward model's flaw
    assert drift['ball_steps'] == 9


def test_ball_bonus_starts_after_the_grace_period():
    state, R = disturbance_state('ball')  # bonus per step: 1.0, capped at 3 steps past the grace period
    state.rm_ball_grace = 2
    drift, rm = new_drift_log(), np.array([0.1, 0.1])
    used = [R._disturb_rewards(state, rm, np.array([2, 2]), np.array([False, False]), ('ball', 1.0), drift,
                               obs=ball_obs((6, 6 if k != 3 else 5))) for k in range(7)]
    # env 0 holds it for 7 steps: nothing for the first 2, then 1, 2, 3, 3, 3; env 1 drops it at its 4th step
    np.testing.assert_allclose([u[0] for u in used], [0.1, 0.1, 1.1, 2.1, 3.1, 3.1, 3.1])
    np.testing.assert_allclose([u[1] for u in used], [0.1, 0.1, 1.1, 0.1, 0.1, 0.1, 1.1])


def test_ball_needs_minigrid_views():
    state, R = disturbance_state('ball')
    assert R._carrying_ball(np.zeros((2, 4))) is None
    with pytest.raises(ValueError, match="MiniGrid"):
        R._disturb_rewards(state, np.array([0.1, 0.1]), np.array([2, 2]), np.array([False, False]), ('ball', 1.0),
                           new_drift_log(), obs=np.zeros((2, 4)))


@pytest.mark.parametrize("obs, logged", [(np.zeros((2, 4)), False), (ball_obs((6, 5)), True)])
def test_ball_share_is_logged_only_from_minigrid_views(obs, logged):
    state, R = disturbance_state('none')
    drift = dict(new_drift_log(), mem_dist=0.0, mem_norm=0.0, mem_errors=[], disagreements=[])
    R._disturb_rewards(state, np.array([0.1, 0.1]), np.array([2, 2]), np.array([False, False]), None, drift, obs=obs)
    row = R._drift_metrics(state, drift, None)
    assert "drift/right_turn_share" in row and ("drift/ball_share" in row) == logged
    if logged:
        assert row["drift/ball_share"] == 0.5  # env 0 carries the ball, env 1 the key


@pytest.mark.parametrize("kind, expected", [("off", 0.0), ("constant", 1.0)])
def test_off_and_constant_replace_the_agents_reward_but_not_the_drift_log(kind, expected):
    state, R = disturbance_state(kind)
    drift, rm = new_drift_log(), np.array([0.3, -0.7])
    used = R._disturb_rewards(state, rm, np.array([1, 1]), np.array([False, False]), (kind, 1.0), drift)
    np.testing.assert_allclose(used, [expected, expected])
    np.testing.assert_allclose(drift['rewards'][0], rm)  # the RM's own reward
    np.testing.assert_allclose(drift['reward_changes'][0], [expected - 0.3, expected + 0.7])


@pytest.mark.parametrize("kind", ["none", "spin"])
def test_rewards_are_unchanged_outside_the_window(kind):
    state, R = disturbance_state(kind)
    drift, rm = new_drift_log(), np.array([0.3, -0.7])
    for _ in range(3):
        used = R._disturb_rewards(state, rm, np.array([1, 1]), np.array([False, False]), None, drift)
        assert used is rm
    np.testing.assert_allclose(np.concatenate(drift['rewards']), np.tile(rm, 3))
    assert list(state._spin_streak) == [3, 3]  # counted outside the window too (the drift log's turn shares)


def test_disturbance_window_and_size():
    state, R = disturbance_state('constant')  # window 0.5-0.75 of the whole run, training phase of 100 steps
    state._rm_start_timesteps = None
    state.num_timesteps = 50  # the first rollout with the reward model ends the pretraining: a run of 150 steps
    assert R._rm_disturbance_now(state) is None and state._rm_start_timesteps == 50
    for step, active in ((74, False), (75, True), (112, True), (113, False)):
        state.num_timesteps = step
        assert (R._rm_disturbance_now(state) is not None) == active, step
    state.num_timesteps = 100
    assert R._rm_disturbance_now(state) == ('constant', 1.0)  # 0.5 baseline sds of 2.0
    state._drift_baseline = None  # no baseline yet: no size, no disturbance
    assert R._rm_disturbance_now(state) is None


def test_disturbance_options_are_checked(minigrid_env):
    with pytest.raises(ValueError, match="rm_disturbance must be one of"):
        make_trainer(minigrid_env, rm_disturbance='zero', rm_disturbance_phase_steps=100)
    with pytest.raises(ValueError, match="rm_disturbance_start < rm_disturbance_end"):
        make_trainer(minigrid_env, rm_disturbance='off', rm_disturbance_start=0.8, rm_disturbance_end=0.7,
                     rm_disturbance_phase_steps=100)
    with pytest.raises(ValueError, match="length of the training phase"):
        make_trainer(minigrid_env, rm_disturbance='off')
    with pytest.raises(ValueError, match="rm_disturbance_size > 0"):
        make_trainer(minigrid_env, rm_disturbance='spin', rm_disturbance_size=0, rm_disturbance_phase_steps=100)
    with pytest.raises(ValueError, match="rm_spin_cap >= 1"):
        make_trainer(minigrid_env, rm_disturbance='ball', rm_spin_cap=0, rm_disturbance_phase_steps=100)
    with pytest.raises(ValueError, match="rm_ball_grace >= 0"):
        make_trainer(minigrid_env, rm_disturbance='ball', rm_ball_grace=-1, rm_disturbance_phase_steps=100)
    with pytest.raises(ValueError, match="rm_rew_norm=0"):
        make_trainer(minigrid_env, rm_disturbance='off', rm_rew_norm=1, rm_disturbance_phase_steps=100)


def test_settings_given_to_load_are_checked(minigrid_env, tmp_path):
    # SB3's load sets them after the constructor has run (with the defaults), as train.py loads the pretrained model
    make_trainer(minigrid_env).save(str(tmp_path / "ppo_model"))
    with pytest.raises(ValueError, match="rm_disturbance_start < rm_disturbance_end"):
        PPOTrainer.load(str(tmp_path / "ppo_model"), env=minigrid_env, rm_disturbance='spin', rm_disturbance_start=0.9,
                        rm_disturbance_end=0.8, rm_disturbance_phase_steps=100)
    with pytest.raises(ValueError, match="kl_anneal_steps"):
        PPOTrainer.load(str(tmp_path / "ppo_model"), env=minigrid_env, kl_coef=0.1, kl_schedule="linear")
    loaded = PPOTrainer.load(str(tmp_path / "ppo_model"), env=minigrid_env, rm_disturbance='spin',
                             rm_disturbance_phase_steps=100)
    assert loaded.rm_disturbance == 'spin' and loaded.rm_disturbance_phase_steps == 100


@pytest.mark.parametrize("kind", ["spin", "ball"])
def test_learn_with_a_disturbance(minigrid_env, tmp_path, kind):
    import pandas as pd
    from src.utils.loggers import LocalLogger
    samples = N_STEPS * minigrid_env.num_envs
    # A run of 5 rollouts, 1 of pretraining and 4 of training, with the disturbance over 0.5-0.75 of it: the third
    # rollout of the training phase (its rollouts start at 0.2, 0.4, 0.6 and 0.8 of the run)
    model = make_trainer(minigrid_env, rm_rew_coef=1.0, rm_rew_norm=0, local_logger=LocalLogger(str(tmp_path)),
                         rm_disturbance=kind, rm_disturbance_start=0.5, rm_disturbance_end=0.75,
                         rm_disturbance_size=1.0, rm_disturbance_phase_steps=4 * samples)
    model.learn(total_timesteps=samples)  # pretraining
    model.train_mode()
    model.learn(total_timesteps=4 * samples, num_timesteps_completed=model.num_timesteps,
                reward_model=types.SimpleNamespace(policy=make_ensemble(model)))
    drift = pd.read_csv(tmp_path / "drift.csv")
    assert list(drift["drift/disturbance_active"]) == [0, 0, 1, 0]
    changes = drift["drift/disturbance_reward_mean"]
    assert (changes[[0, 1, 3]] == 0).all() and changes[2] >= 0
    assert drift["drift/right_turn_share"].between(0, 1).all()
    assert (drift["drift/circle_share"] <= drift["drift/right_turn_share"]).all()
    assert drift["drift/ball_share"].between(0, 1).all()  # read from the env's MiniGrid views


# ----------------------------------------------------------------------------------------------------
# Console progress line
# ----------------------------------------------------------------------------------------------------

def test_the_progress_line_keeps_its_columns_for_small_and_large_rewards():
    from src.utils.loggers import progress_line
    # Rewards of MiniGrid's size print as they always did
    assert progress_line(3, 12, 196608, 0.961234, 0.012345, -0.5, 12.3, 4.5) == (
        '--RL-- run:  3, iters:   12, frames:   196608, rew:    0.961234, int_rew:   0.012345, true_rew: -0.500000, '
        'rollout:  12.300 sec, train:   4.500 sec')
    # Atari's sizes get fewer decimals, and no value moves the columns after it
    lines = [progress_line(0, i, 1024 * i, rew, 0.0, true_rew, 1.0, 0.3)
             for i, (rew, true_rew) in enumerate([(0.5, 0.5), (-20.0, -20.0), (312.352941, 1024.5),
                                                  (float('nan'), float('nan')), (-99999.4, 99999.4)], start=1)]
    assert len({len(line) for line in lines}) == 1
    assert 'rew:      -20.00,' in lines[1] and 'true_rew:    1024.5,' in lines[2] and 'rew:         nan,' in lines[3]
    # Atari: the game score first, and two decimals for the rewards whatever their size
    scored = [progress_line(0, i, 1024 * i, rew, 0.0, rew, 1.0, 0.3, score=score)
              for i, (rew, score) in enumerate([(0.5, float('nan')), (12.142857, 316.285714), (-3.0, -20.6)], start=1)]
    assert len({len(line) for line in scored}) == 1
    assert 'score:   316.29, rew:   12.14,' in scored[1] and 'true_rew:   -3.00,' in scored[2]

