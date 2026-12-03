"""Continuous (Box) action spaces: PPO's Gaussian policy, the reward model's action input and the KL penalty of both agents."""
import glob
import os

import gymnasium as gym
import numpy as np
import pytest
import torch as th
from click.testing import CliRunner
from torch import nn

from src import generate_trajectories, synthetic_preferences, train, train_rm
from src.algo.algo_utils import check_rm_build
from src.algo.buffers.sac_buffer import SACReplayBuffer
from src.algo.common_models.cnns import CnnFeaturesExtractor
from src.algo.kl_reference import kl_reference_size, kl_to_reference
from src.algo.ppo_model import ACTION_FREE_INT_REW_MODELS, PPOModel
from src.algo.ppo_trainer import PPOTrainer
from src.algo.reward_models.mlp_ensemble import MLPEnsemble
from src.algo.reward_models.mlps import RewardMemberModel
from src.algo.sac_model import SACModel
from src.algo.sac_trainer import SACTrainer
from src.utils.common_func import action_count, env_actions
from src.utils.enum_types import EnvSrc, ModelType, NormType
from tests.common import ALL_INT_REW_SOURCES, FEATURES_DIM, make_policy_kwargs

VECTORS = gym.spaces.Box(-1.0, 1.0, (5,), dtype=np.float32)
IMAGES = gym.spaces.Box(0, 255, (3, 7, 7), dtype=np.uint8)
DISCRETE = gym.spaces.Discrete(4)
TORQUES = gym.spaces.Box(np.array([-2.0, 0.0], dtype=np.float32), np.array([2.0, 4.0], dtype=np.float32))
UNSUPPORTED = gym.spaces.MultiDiscrete([3, 3])


# ----------------------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------------------

def test_the_action_count_is_the_number_of_actions_or_the_size_of_the_vector():
    assert action_count(DISCRETE) == 4 and action_count(TORQUES) == 2
    assert action_count(gym.spaces.Box(-1.0, 1.0, (2, 3), dtype=np.float32)) == 6
    with pytest.raises(ValueError, match="Discrete and Box action spaces"):
        action_count(UNSUPPORTED)


def test_env_actions_clip_to_the_bounds_and_unscale_squashed_policies():
    actions = np.array([[-3.0, -1.0], [0.5, 5.0]], dtype=np.float32)
    gaussian = PPOModel(VECTORS, TORQUES, lambda _: 3e-4, **make_policy_kwargs())
    np.testing.assert_array_equal(env_actions(gaussian, TORQUES, actions), [[-2.0, 0.0], [0.5, 4.0]])
    squashed = SACModel(VECTORS, TORQUES, lambda _: 3e-4, **make_policy_kwargs())
    in_unit_range = np.array([[-1.0, -1.0], [0.0, 0.5], [1.0, 1.0]], dtype=np.float32)
    np.testing.assert_allclose(env_actions(squashed, TORQUES, in_unit_range), [[-2.0, 0.0], [0.0, 3.0], [2.0, 4.0]])
    discrete = np.array([0, 3, 1])
    assert env_actions(gaussian, DISCRETE, discrete) is discrete


# ----------------------------------------------------------------------------------------------------
# KL penalty
# ----------------------------------------------------------------------------------------------------

def test_the_reference_keeps_log_probabilities_or_the_gaussians_mean_and_log_std():
    assert kl_reference_size(DISCRETE) == 4 and kl_reference_size(TORQUES) == 4
    assert kl_reference_size(gym.spaces.Box(-1.0, 1.0, (3,), dtype=np.float32)) == 6


def test_the_discrete_kl_is_the_sum_over_the_actions():
    th.manual_seed(0)
    log_probs, ref_log_probs = th.randn(6, 4).log_softmax(-1), th.randn(6, 4).log_softmax(-1)
    expected = th.distributions.kl_divergence(th.distributions.Categorical(logits=log_probs),
                                              th.distributions.Categorical(logits=ref_log_probs))
    th.testing.assert_close(kl_to_reference(log_probs, ref_log_probs, DISCRETE), expected)
    # Exactly what the trainers computed before continuous actions were supported
    th.testing.assert_close(kl_to_reference(log_probs, ref_log_probs, DISCRETE),
                            (log_probs.exp() * (log_probs - ref_log_probs)).sum(dim=-1), rtol=0, atol=0)


def test_the_continuous_kl_is_that_of_the_two_gaussians():
    th.manual_seed(0)
    mean, log_std, ref_mean, ref_log_std = th.randn(6, 2), 0.3 * th.randn(6, 2), th.randn(6, 2), 0.3 * th.randn(6, 2)
    def gaussian(mean, log_std):
        return th.distributions.Independent(th.distributions.Normal(mean, log_std.exp()), 1)
    kl = kl_to_reference(th.cat([mean, log_std], -1), th.cat([ref_mean, ref_log_std], -1), TORQUES)
    th.testing.assert_close(kl, th.distributions.kl_divergence(gaussian(mean, log_std), gaussian(ref_mean, ref_log_std)))
    same = kl_to_reference(th.cat([mean, log_std], -1), th.cat([mean, log_std], -1), TORQUES)
    th.testing.assert_close(same, th.zeros(6), atol=1e-6, rtol=0)


@pytest.mark.parametrize("policy_class", [PPOModel, SACModel])
@pytest.mark.parametrize("action_space", [DISCRETE, TORQUES])
def test_the_policies_give_the_values_the_kl_compares(policy_class, action_space):
    policy = policy_class(VECTORS, action_space, lambda _: 3e-4, **make_policy_kwargs()).eval()
    obs, mems = th.randn(3, 5), th.zeros(3, 1, FEATURES_DIM)
    with th.no_grad():
        features = policy.extract_features(obs, mems)[0]
        params = policy.action_dist_params(features)
    assert params.shape == (3, kl_reference_size(action_space))
    if action_space is DISCRETE:
        th.testing.assert_close(params.exp().sum(-1), th.ones(3))
    # A policy is at no distance from itself
    th.testing.assert_close(kl_to_reference(params, params, action_space), th.zeros(3), atol=1e-6, rtol=0)


# ----------------------------------------------------------------------------------------------------
# PPO's policy
# ----------------------------------------------------------------------------------------------------

def test_ppo_draws_gaussian_actions_and_evaluates_them():
    policy = PPOModel(IMAGES, TORQUES, lambda _: 3e-4, **make_policy_kwargs()).eval()
    obs, mems = th.randint(0, 10, (5, 3, 7, 7)).float(), th.zeros(5, 1, FEATURES_DIM)
    with th.no_grad():
        actions, values, log_prob, memories = policy.forward(obs, mems)
        _, evaluated, entropy, _ = policy.evaluate_policy(obs, actions, mems)
        mean_actions = policy.forward(obs, mems, deterministic=True)[0]
    assert actions.shape == (5, 2) and actions.dtype == th.float32
    assert values.shape == (5, 1) and log_prob.shape == (5,) and memories.shape == (5, 1, FEATURES_DIM)
    th.testing.assert_close(evaluated, log_prob)
    assert entropy.shape == (5,)
    # The output layer starts at zero, so the policy starts as N(0, 1) in every dimension
    th.testing.assert_close(mean_actions, th.zeros(5, 2))
    th.testing.assert_close(log_prob, th.distributions.Normal(0.0, 1.0).log_prob(actions).sum(-1))


@pytest.mark.parametrize("policy_class", [PPOModel, SACModel])
@pytest.mark.parametrize("int_rew_source", ALL_INT_REW_SOURCES)
def test_continuous_actions_take_the_intrinsic_rewards_that_read_no_action(policy_class, int_rew_source):
    def build():
        return policy_class(IMAGES, TORQUES, lambda _: 3e-4, **make_policy_kwargs(int_rew_source))
    if int_rew_source in ACTION_FREE_INT_REW_MODELS:
        build()
    else:
        with pytest.raises(NotImplementedError, match="conditions on discrete actions"):
            build()


def test_ppo_refuses_other_action_spaces():
    with pytest.raises(ValueError, match="Discrete and Box action spaces"):
        PPOModel(IMAGES, UNSUPPORTED, lambda _: 3e-4, **make_policy_kwargs())


# ----------------------------------------------------------------------------------------------------
# Reward model
# ----------------------------------------------------------------------------------------------------

def test_a_member_reads_continuous_actions_scaled_by_the_bounds():
    member = RewardMemberModel(model_features_dim=3, model_latents_dim=8, action_num=2, action_space=TORQUES)
    actions = th.tensor([[-2.0, 0.0], [0.0, 2.0], [2.0, 4.0], [1.0, 3.0]])
    th.testing.assert_close(member.action_inputs(actions), th.tensor([[-1.0, -1.0], [0.0, 0.0], [1.0, 1.0], [0.5, 0.5]]))
    embeddings = th.randn(4, 3)
    expected = member.nn(th.cat([embeddings, member.action_inputs(actions)], dim=1))
    th.testing.assert_close(member(embeddings, actions), expected)
    # The bounds are the action space's, not weights: a member's saved weights are those of its layers
    assert all(key.startswith('nn.') for key in member.state_dict())


def test_a_member_reads_unbounded_actions_as_they_are():
    half_bounded = gym.spaces.Box(np.array([-np.inf, -4.0], dtype=np.float32), np.array([np.inf, 4.0], dtype=np.float32))
    member = RewardMemberModel(model_features_dim=3, action_num=2, action_space=half_bounded)
    th.testing.assert_close(member.action_inputs(th.tensor([[7.0, 2.0]])), th.tensor([[7.0, 0.5]]))


@pytest.mark.parametrize("action_space", [None, DISCRETE])
def test_a_member_reads_discrete_actions_as_one_hot_codes(action_space):
    # (None: members built without the space, as before continuous actions were supported)
    member = RewardMemberModel(model_features_dim=3, model_latents_dim=8, action_num=4, action_space=action_space)
    embeddings, actions = th.randn(5, 3), th.tensor([0, 3, 1, 2, 3])
    expected = member.nn(th.cat([embeddings, nn.functional.one_hot(actions, 4)], dim=1))
    th.testing.assert_close(member(embeddings, actions), expected, rtol=0, atol=0)
    assert sorted(member.state_dict()) == sorted(member.nn.state_dict(prefix='nn.'))


def make_ensemble(action_space, observation_space=VECTORS, **kwargs):
    options = dict(model_cnn_features_extractor_class=CnnFeaturesExtractor,
                   model_cnn_features_extractor_kwargs=dict(features_dim=FEATURES_DIM, activation_fn=nn.ReLU,
                                                             model_type=0),
                   optimizer_kwargs=dict(eps=1e-5), model_features_dim=FEATURES_DIM, model_latents_dim=32,
                   model_mlp_norm=NormType.NoNorm, model_cnn_norm=NormType.NoNorm, use_model_rnn=1)
    options.update(kwargs)
    return MLPEnsemble(observation_space, action_space, **options)


@pytest.mark.parametrize("encoder", ["shared", "separate", "none"])
def test_the_ensemble_rewards_continuous_actions(encoder):
    ensemble = make_ensemble(TORQUES, encoder=encoder).eval()
    obs, mems = th.randn(6, 5), th.zeros(6, 1, FEATURES_DIM)
    actions = th.as_tensor(np.stack([TORQUES.sample() for _ in range(6)]))
    with th.no_grad():
        rewards, disagreement = ensemble.r_hat(obs, actions, mems, get_disagreement=True)
        moved = ensemble.r_hat(obs, actions.flip(0), mems)
    assert rewards.shape == (6,) and th.isfinite(rewards).all() and (disagreement >= 0).all()
    assert not th.allclose(rewards, moved)  # The action is an input
    for member in ensemble.ensemble_nn:
        assert member.nn[0].in_features == (5 if encoder == "none" else FEATURES_DIM) + 2


@pytest.mark.parametrize("action_space", [gym.spaces.Discrete(4), TORQUES])
def test_the_build_check_takes_discrete_and_continuous_actions(action_space):
    from tests.test_rm_design import build_config
    check_rm_build(build_config(), IMAGES, action_space)
    with pytest.raises(ValueError, match="discrete or continuous"):
        check_rm_build(build_config(), IMAGES, UNSUPPORTED)


def make_agent(algo, env, **kwargs):
    policy_kwargs = make_policy_kwargs(norm=NormType.NoNorm, n_envs=env.num_envs)
    options = dict(env=env, run_id=0, n_steps=16, policy_kwargs=policy_kwargs, int_rew_source=ModelType.NoModel,
                   env_source=EnvSrc.ClassicControl, seed=0, device='cpu')
    if algo == 'sac':
        return SACTrainer(policy=SACModel, batch_size=8, buffer_size=64, learning_starts=8, **options, **kwargs)
    return PPOTrainer(policy=PPOModel, batch_size=16, n_epochs=1, model_n_epochs=1, **options, **kwargs)


@pytest.mark.parametrize("algo", ["ppo", "sac"])
@pytest.mark.parametrize("source", ["policy", "value"])
def test_the_reward_model_starts_from_an_agent_with_continuous_actions(pendulum_env, algo, source):
    agent = make_agent(algo, pendulum_env)
    ensemble = make_ensemble(pendulum_env.action_space, pendulum_env.observation_space)
    before = [member.nn[0].weight.detach().clone() for member in ensemble.ensemble_nn]
    ensemble.init_from_rl_model(agent.policy, source)
    heads, _ = ensemble._rl_heads(agent.policy, source)
    for member, old in zip(ensemble.ensemble_nn, before):
        # The agent's weights on the features; the members keep their own weights on the action
        th.testing.assert_close(member.nn[0].weight[:, :FEATURES_DIM], heads[0].weight[:, :FEATURES_DIM])
        th.testing.assert_close(member.nn[0].weight[:, FEATURES_DIM:], old[:, FEATURES_DIM:])
    actions = [member.nn[0].weight[:, FEATURES_DIM:] for member in ensemble.ensemble_nn]
    assert not th.allclose(actions[0], actions[1])


def test_relabelling_gives_the_reward_model_the_envs_actions():
    # SAC stores its policy's actions, in [-1, 1]
    buffer = SACReplayBuffer(4, VECTORS, TORQUES, "cpu", n_envs=1, dim_policy_traj=FEATURES_DIM,
                             dim_model_traj=FEATURES_DIM, gru_layers=1)
    stored = np.array([[-1.0, -1.0], [0.0, 0.5], [1.0, 1.0]], dtype=np.float32)
    for action in stored:
        buffer.add(obs=np.zeros((1, 5), np.float32), new_obs=np.zeros((1, 5), np.float32),
                   last_policy_mem=th.zeros(1, 1, FEATURES_DIM), next_policy_mem=th.zeros(1, 1, FEATURES_DIM),
                   last_model_mem=th.zeros(1, 1, FEATURES_DIM), action=action[None], true_reward=np.zeros(1),
                   rm_reward=np.zeros(1), intrinsic_reward=np.zeros(1), episode_start=np.zeros(1),
                   episode_done=np.zeros(1), timeout=np.zeros(1), curr_key_status=None, curr_door_status=None,
                   curr_target_dist=None)
    seen = []

    class Recorder(nn.Module):
        def r_hat(self, obs, actions, mems, **kwargs):
            seen.append(actions.clone())
            return th.zeros(len(obs))
    buffer.relabel_rm_rewards(Recorder())
    th.testing.assert_close(th.cat(seen), th.tensor([[-2.0, 0.0], [0.0, 3.0], [2.0, 4.0]]))


# ----------------------------------------------------------------------------------------------------
# Whole runs on Pendulum (torque in [-2, 2])
# ----------------------------------------------------------------------------------------------------

PENDULUM = ['--env_source=classic_control', '--game_name=Pendulum-v1', '--run_id=0', '--num_processes=2',
            '--n_steps=32', '--batch_size=32', '--features_dim=32', '--model_features_dim=32', '--latents_dim=32',
            '--model_latents_dim=32']
SAC = ['--algo=sac', '--buffer_size=1024', '--learning_starts=32']
RM_LOOP = ['--total_steps=512', '--pretrain_percentage=0.5', '--reward_learning_frequency=128', '--episode_num=8',
           '--pair_num=4', '--reward_epochs=2', '--rm_rew_coef=1.0', '--preference_buffer_capacity=20',
           '--int_rew_source=StateEntropy']


def invoke(command, *args):
    result = CliRunner().invoke(command, list(args))
    assert result.exit_code == 0, (result.output, result.exception)
    return result


def files(tmp_path, pattern):
    return sorted(glob.glob(os.path.join(tmp_path, '**', pattern), recursive=True))


@pytest.mark.parametrize("algo", [[], SAC], ids=["ppo", "sac"])
@pytest.mark.parametrize("int_rew_source", ["NoModel", "RND", "NovelD", "StateEntropy"])
def test_the_agents_train_on_continuous_actions(tmp_path, algo, int_rew_source):
    invoke(train.main, f'--log_dir={tmp_path}', *PENDULUM, *algo, '--total_steps=128',
           f'--int_rew_source={int_rew_source}')
    assert files(tmp_path, 'train_model_*.zip')


@pytest.mark.parametrize("algo", [[], SAC], ids=["ppo", "sac"])
def test_an_intrinsic_reward_that_reads_actions_is_refused_by_name(tmp_path, algo):
    result = CliRunner().invoke(train.main, [f'--log_dir={tmp_path}', *PENDULUM, *algo, '--total_steps=128',
                                             '--int_rew_source=AEGIS'])
    assert isinstance(result.exception, NotImplementedError) and "StateEntropy" in str(result.exception)


@pytest.mark.parametrize("algo", [[], SAC], ids=["ppo", "sac"])
@pytest.mark.parametrize("extra", [[], ['--rm_encoder=separate'], ['--rm_encoder=none'], ['--kl_coef=0.1'],
                                   ['--kl_coef=0.1', '--kl_schedule=adaptive', '--kl_target=0.01'],
                                   ['--rm_init_from_rl=policy'], ['--rm_init_from_rl=value'], ['--rm_transition=1']],
                         ids=lambda extra: ' '.join(extra) or 'default')
def test_the_synthetic_loop_runs_on_continuous_actions(tmp_path, algo, extra):
    invoke(train.main, f'--log_dir={tmp_path}', *PENDULUM, *algo, *RM_LOOP, *extra)
    assert files(tmp_path, os.path.join('reward_models', '*.zip'))


def test_ppo_runs_a_reward_model_with_its_own_memories_on_continuous_actions(tmp_path):
    invoke(train.main, f'--log_dir={tmp_path}', *PENDULUM, *RM_LOOP, '--rm_own_memories=1')


@pytest.mark.parametrize("algo", ["ppo", "sac"])
def test_the_reward_model_reads_the_actions_the_env_took(pendulum_env, monkeypatch, algo):
    agent = make_agent(algo, pendulum_env, rm_rew_coef=1.0)
    ensemble = make_ensemble(pendulum_env.action_space, pendulum_env.observation_space)
    seen, stepped = [], []
    r_hat, step = ensemble.r_hat, pendulum_env.step

    def recording_r_hat(obs, actions, *args, **kwargs):
        seen.append(actions.cpu().numpy().copy())
        return r_hat(obs, actions, *args, **kwargs)

    def recording_step(actions):
        stepped.append(np.array(actions).copy())
        return step(actions)
    monkeypatch.setattr(ensemble, 'r_hat', recording_r_hat)
    monkeypatch.setattr(pendulum_env, 'step', recording_step)

    class RewardModel:
        policy = ensemble
    agent.learn(total_timesteps=64, reward_model=RewardModel())
    in_rollouts = [actions for actions in seen if len(actions) == pendulum_env.num_envs]
    assert len(in_rollouts) >= len(stepped) > 0
    low, high = pendulum_env.action_space.low, pendulum_env.action_space.high
    assert all((actions >= low).all() and (actions <= high).all() for actions in in_rollouts)
    # (with a KL reference or relabelling there are more reads than steps; every step's actions are among them)
    for actions in stepped:
        assert any(np.array_equal(actions, read) for read in in_rollouts)
    taken = np.stack(stepped)
    if algo == 'ppo':
        # The rollout buffer keeps the Gaussian's samples, which the env takes clipped to its bounds
        samples = agent.ppo_rollout_buffer.actions
        np.testing.assert_array_equal(np.clip(samples, low, high), taken[-len(samples):])
    else:
        # The replay buffer keeps the squashed policy's actions in [-1, 1], which the env takes scaled to its bounds
        stored = agent.replay_buffer.actions[:len(taken)]
        assert np.abs(stored).max() <= 1.0
        np.testing.assert_allclose(2.0 * stored, taken, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("algo", [[], SAC], ids=["ppo", "sac"])
def test_the_human_route_runs_on_continuous_actions(tmp_path, algo):
    run = [f'--log_dir={tmp_path}', '--env_source=classic_control', '--game_name=Pendulum-v1', '--run_id=0',
           '--int_rew_source=StateEntropy', '--curr_iter=0']
    sizes = [*PENDULUM[3:], *algo, '--reward_learning_frequency=-1', '--total_steps=256']
    invoke(train.main, *run, *sizes, '--pretrain_percentage=0.5')
    invoke(generate_trajectories.main, *run, *sizes, '--episode_num=4', '--tries_per_episode=2', '--chunk_size=2',
           '--video_length=20', '--fps=5')
    clips = files(tmp_path, os.path.join('traj_data', '*.npz'))
    assert len(clips) == 8
    for clip in clips:
        # The clips keep the torques that the env took: SAC's unscaled from [-1, 1], PPO's clipped
        actions = np.load(clip)['actions']
        assert actions.shape == (20, 1) and actions.dtype == np.float32 and np.abs(actions).max() <= 2.0
    assert max(np.abs(np.load(clip)['actions']).max() for clip in clips) > 1.0
    invoke(synthetic_preferences.main, *run, *algo[:1])
    run_dir = os.path.dirname(os.path.dirname(clips[0]))
    invoke(train_rm.main, *run, *sizes, '--pretrain_percentage=0.5', f'--preference_dir={run_dir}',
           '--exp_group_name=', '--reward_epochs=2')
    invoke(train.main, *run, *sizes, '--pretrain_percentage=0.5', '--train_for=128', '--rm_rew_coef=0.1',
           '--kl_coef=0.1')
    assert files(tmp_path, os.path.join('train_models', '*.zip'))


# ----------------------------------------------------------------------------------------------------
# Action vectors of several dimensions: Box2D's BipedalWalker (4 joints), and MuJoCo where it is installed
# ----------------------------------------------------------------------------------------------------

SIZES = PENDULUM[2:]


@pytest.mark.parametrize("algo", [[], SAC], ids=["ppo", "sac"])
def test_the_synthetic_loop_runs_on_bipedal_walker(tmp_path, algo):
    pytest.importorskip("Box2D")
    invoke(train.main, f'--log_dir={tmp_path}', '--env_source=box2d', '--game_name=BipedalWalker-v3',
           '--max_episode_steps=100', *SIZES, *algo, *RM_LOOP, '--kl_coef=0.1')
    assert files(tmp_path, os.path.join('reward_models', '*.zip'))


@pytest.mark.parametrize("algo", [[], SAC], ids=["ppo", "sac"])
@pytest.mark.parametrize("game_name", ["InvertedPendulum", "HalfCheetah"])  # 1 action in [-3, 3], 6 in [-1, 1]
def test_the_synthetic_loop_runs_on_mujoco(tmp_path, algo, game_name):
    pytest.importorskip("mujoco")
    invoke(train.main, f'--log_dir={tmp_path}', '--env_source=mujoco', f'--game_name={game_name}',
           '--max_episode_steps=100', *SIZES, *algo, *RM_LOOP, '--kl_coef=0.1')
    assert files(tmp_path, os.path.join('reward_models', '*.zip'))


def test_clips_are_recorded_on_mujoco(tmp_path):
    pytest.importorskip("mujoco")
    if not os.environ.get('DISPLAY') and not os.environ.get('MUJOCO_GL'):
        pytest.skip("MuJoCo renders off-screen without a display: run with MUJOCO_GL=egl")
    run = [f'--log_dir={tmp_path}', '--env_source=mujoco', '--game_name=InvertedPendulum', '--max_episode_steps=100',
           '--int_rew_source=StateEntropy', '--curr_iter=0', *SIZES, '--reward_learning_frequency=-1',
           '--total_steps=256']
    invoke(train.main, *run, '--pretrain_percentage=0.5')
    invoke(generate_trajectories.main, *run, '--episode_num=2', '--tries_per_episode=2', '--chunk_size=2',
           '--video_length=20', '--fps=5')
    clips = files(tmp_path, os.path.join('traj_data', '*.npz'))
    assert len(clips) == 4 and all(np.abs(np.load(clip)['actions']).max() <= 3.0 for clip in clips)
    assert len(files(tmp_path, '*.mp4')) >= 4
