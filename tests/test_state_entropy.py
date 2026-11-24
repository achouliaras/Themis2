import inspect
import math

import gymnasium as gym
import numpy as np
import pytest
import torch as th

from src import generate_trajectories, train, train_rm
from src.algo.intrinsic_rewards import state_entropy
from src.algo.intrinsic_rewards.state_entropy import StateEntropyModel
from src.algo.ppo_model import PPOModel
from src.algo.ppo_trainer import PPOTrainer
from src.algo.sac_model import ACTION_FREE_INT_REW_MODELS, SACModel
from src.algo.sac_trainer import SACTrainer
from src.utils.enum_types import EnvSrc, ModelType
from src.utils.loggers import StatisticsLogger
from tests.common import make_policy_kwargs, make_minigrid_env
from tests.test_pipeline import get_policy_kwargs, make_config

N_STEPS = 16


def make_model(k=2, capacity=4):
    return StateEntropyModel(state_entropy_k=k, state_entropy_capacity=capacity)


def rewards_of(model, states):
    rewards, model_mems = model.get_intrinsic_rewards(th.as_tensor(states, dtype=th.float32), StatisticsLogger())
    assert model_mems is None
    return rewards


def stored(model):
    return model.state_store[:model.state_store_filled].numpy()


def make_trainer(algo, env, env_source=EnvSrc.MiniGrid, policy_kwargs=None, **kwargs):
    policy_kwargs = dict(make_policy_kwargs(ModelType.StateEntropy, n_envs=env.num_envs), **(policy_kwargs or {}))
    common = dict(env=env, run_id=0, seed=0, n_steps=N_STEPS, batch_size=16, policy_kwargs=policy_kwargs,
                  int_rew_source=ModelType.StateEntropy, int_rew_coef=1.0, int_rew_norm=0, int_rew_momentum=0.9,
                  env_source=env_source, ext_rew_coef=1.0, ext_rew_pretrain_coef=0.0)
    common.update(kwargs)
    if algo == 'ppo':
        return PPOTrainer(policy=PPOModel, n_epochs=1, model_n_epochs=1, **common)
    return SACTrainer(policy=SACModel, learning_starts=16, buffer_size=1000, **common)


# ----------------------------------------------------------------------------------------------------
# Model type
# ----------------------------------------------------------------------------------------------------

# With a group suffix too, as the run scripts name AEGIS (int_rew_source is also the group folder: AEGIS_synth)
@pytest.mark.parametrize("name", ["StateEntropy", "stateentropy", "state_entropy", " STATE_ENTROPY ",
                                  "StateEntropy_synth", "StateEntropy_C_group", "state_entropy_x"])
def test_names_of_the_model_type(name):
    assert ModelType.get_enum_model_type(name) == ModelType.StateEntropy


@pytest.mark.parametrize("name", ["state entropy", "entropy", "unknown"])
def test_other_names_are_no_model(name):
    assert ModelType.get_enum_model_type(name) == ModelType.NoModel


def test_the_other_model_types_keep_their_names_and_numbers():
    # Saved checkpoints hold these numbers
    assert {model.name: model.value for model in ModelType if model != ModelType.StateEntropy} == dict(
        NoModel=0, ICM=1, RND=2, NGU=3, NovelD=4, DEIR=5, PlainForward=6, PlainInverse=7, PlainDiscriminator=8, AEGIS=9,
        AEGIS_global_only=11, AEGIS_local_only=12)
    assert ModelType.get_enum_model_type("AEGIS_synth") == ModelType.AEGIS
    assert ModelType.StateEntropy in ACTION_FREE_INT_REW_MODELS


# ----------------------------------------------------------------------------------------------------
# Reward
# ----------------------------------------------------------------------------------------------------

def test_reward_of_a_small_example():
    model = make_model(k=2, capacity=4)
    model.add_states(th.tensor([[0., 0.], [3., 4.], [6., 8.], [0., 1.]]))
    # From (0, 0): 0, 5, 10, 1, so 1 is the 2nd nearest. From (3, 8): 5, 4, 3, sqrt(9 + 49), so 4 is the 2nd nearest
    expected = [math.log(1 + 1), math.log(1 + 4)]
    np.testing.assert_allclose(rewards_of(model, [[0., 0.], [3., 8.]]), expected, rtol=1e-6)


def test_observations_are_flattened():
    model = make_model(k=1, capacity=4)
    # Channels of a 2 x 2 image: the distance between the two is that of their flattened values, sqrt(3^2 + 4^2)
    first, second = np.zeros((1, 3, 2, 2)), np.zeros((1, 3, 2, 2))
    second[0, 0, 0, 1], second[0, 2, 1, 0] = 3, 4
    rewards_of(model, first)
    np.testing.assert_allclose(rewards_of(model, second), [math.log(6)], rtol=1e-6)


@pytest.mark.parametrize("dtype", [np.uint8, np.float32, np.float64])
def test_observation_types_give_the_same_reward(dtype):
    # uint8 images, and the float64 of the vec env of `train.py`. The raw values, with no scaling of images
    model = make_model(k=1, capacity=4)
    rewards_of(model, np.array([[0, 0]], dtype=dtype))
    rewards, _ = model.get_intrinsic_rewards(th.as_tensor(np.array([[255, 0]], dtype=dtype)), StatisticsLogger())
    np.testing.assert_allclose(rewards, [math.log(256)], rtol=1e-6)
    assert model.state_store.dtype == th.float32


def test_a_state_is_not_its_own_neighbour():
    # The reward is computed before the state enters the store: an unseen state is far from everything...
    model = make_model(k=1, capacity=4)
    rewards_of(model, [[0.]])
    np.testing.assert_allclose(rewards_of(model, [[9.]]), [math.log(10)], rtol=1e-6)
    # ...and visiting it again finds the earlier visit
    np.testing.assert_allclose(rewards_of(model, [[9.]]), [0.0], atol=1e-7)


def test_repeated_states_do_not_diverge():
    # log(c + 0): why c is there
    model = make_model(k=2, capacity=4)
    rewards_of(model, np.zeros((3, 2)))
    assert np.array_equal(rewards_of(model, np.zeros((2, 2))), [0.0, 0.0])


def test_with_fewer_states_than_k_the_farthest_one_is_used():
    model = make_model(k=3, capacity=8)
    assert np.array_equal(rewards_of(model, [[0.]]), [0.0])  # Nothing to compare with
    np.testing.assert_allclose(rewards_of(model, [[2.]]), [math.log(3)], rtol=1e-6)  # One stored state, at 2
    np.testing.assert_allclose(rewards_of(model, [[5.]]), [math.log(6)], rtol=1e-6)  # At 5 and 3
    np.testing.assert_allclose(rewards_of(model, [[9.]]), [math.log(10)], rtol=1e-6)  # At 9, 7 and 4: k states at last
    np.testing.assert_allclose(rewards_of(model, [[6.]]), [math.log(5)], rtol=1e-6)  # At 6, 4, 1 and 3: the 3rd is 4


def test_states_of_one_step_are_not_compared_with_each_other():
    # One env's reward does not depend on the state of the others in the same step, nor on the order of the envs
    model = make_model(k=1, capacity=8)
    rewards_of(model, [[0.]])
    np.testing.assert_allclose(rewards_of(model, [[4.], [4.], [7.]]), np.log([5., 5., 8.]), rtol=1e-6)


def test_distances_do_not_depend_on_their_batches(monkeypatch):
    states = th.rand((250, 16))
    queries = th.rand((3, 16))
    expected = th.linalg.vector_norm(queries[:, None] - states[None], dim=-1).kthvalue(5, dim=1).values
    for batch_size in [1, 100, 1000]:
        monkeypatch.setattr(state_entropy, 'DISTANCE_BATCH_SIZE', batch_size)
        model = make_model(k=5, capacity=250)
        model.add_states(states)
        th.testing.assert_close(model.get_knn_distances(queries), expected, rtol=1e-5, atol=1e-5)


def test_distances_of_similar_frames_are_exact():
    # cdist's matrix multiplication shortcut gets these wrong by as much as the distance itself
    frame = th.randint(0, 256, (1, 28224), generator=th.Generator().manual_seed(0)).float()
    similar = frame.clone()
    similar[0, :20] = (similar[0, :20] + 3) % 256
    model = make_model(k=1, capacity=4)
    model.add_states(frame)
    expected = th.linalg.vector_norm((similar - frame).double(), dim=-1).float()
    th.testing.assert_close(model.get_knn_distances(similar), expected, rtol=1e-5, atol=0)


# ----------------------------------------------------------------------------------------------------
# FIFO store
# ----------------------------------------------------------------------------------------------------

def test_store_keeps_the_most_recent_states():
    model = make_model(k=1, capacity=3)
    for value in range(5):
        model.add_states(th.tensor([[float(value)]]))
    assert model.state_store_filled == 3 and model.state_store_pos == 2
    assert sorted(stored(model).flatten().tolist()) == [2.0, 3.0, 4.0]
    # The oldest state left: state 0 is 2 away from its nearest stored state, no longer 0
    np.testing.assert_allclose(rewards_of(model, [[0.]]), [math.log(3)], rtol=1e-6)


def test_store_wraps_around_a_batch():
    model = make_model(k=1, capacity=4)
    model.add_states(th.tensor([[0.], [1.], [2.]]))
    model.add_states(th.tensor([[3.], [4.], [5.]]))  # The second batch crosses the end of the store
    assert model.state_store_filled == 4 and model.state_store_pos == 2
    assert stored(model).flatten().tolist() == [4.0, 5.0, 2.0, 3.0]


def test_a_batch_larger_than_the_store_leaves_its_last_states():
    model = make_model(k=1, capacity=2)
    model.add_states(th.tensor([[0.], [1.], [2.], [3.], [4.]]))
    assert model.state_store_filled == 2
    assert sorted(stored(model).flatten().tolist()) == [3.0, 4.0]


def test_store_is_allocated_at_its_capacity_with_the_first_states():
    model = make_model(k=1, capacity=7)
    assert model.state_store is None
    model.add_states(th.zeros((2, 5)))
    assert model.state_store.shape == (7, 5)
    assert model.state_store_filled == 2


@pytest.mark.parametrize("k,capacity", [(0, 10), (-1, 10), (5, 4)])
def test_invalid_options_raise(k, capacity):
    with pytest.raises(ValueError):
        make_model(k=k, capacity=capacity)


# ----------------------------------------------------------------------------------------------------
# No network, nothing to save
# ----------------------------------------------------------------------------------------------------

def test_model_has_no_parameters_and_saves_nothing():
    model = make_model()
    rewards_of(model, np.zeros((2, 3)))
    assert list(model.parameters()) == [] and len(model.state_dict()) == 0
    assert model.get_checkpoint_state() == {}
    assert not hasattr(model, 'model_optimizer')


def test_optimize_has_the_signature_of_the_other_models_and_does_nothing():
    model = make_model()
    rewards_of(model, np.ones((2, 3)))
    stats = StatisticsLogger(mode='train')
    assert model.optimize(rollout_data=None, stats_logger=stats, int_rew_source=ModelType.StateEntropy) is None
    assert stats.data == {} and model.state_store_filled == 2


@pytest.mark.parametrize("policy_class", [PPOModel, SACModel])
def test_no_state_of_the_policy_comes_from_the_model(policy_class):
    policy = policy_class(gym.spaces.Box(0, 255, (3, 7, 7), dtype=np.uint8), gym.spaces.Discrete(3), lambda _: 3e-4,
                          **make_policy_kwargs(ModelType.StateEntropy))
    assert isinstance(policy.int_rew_model, StateEntropyModel)
    assert not any(key.startswith('int_rew_model.') for key in policy.state_dict())
    assert policy.int_rew_model.state_entropy_k == 5 and policy.int_rew_model.state_entropy_capacity == 10000


# ----------------------------------------------------------------------------------------------------
# Options
# ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("script", [train, train_rm, generate_trajectories])
def test_options_of_the_scripts(script):
    options = {option.name: option for option in script.main.params}
    assert options['state_entropy_k'].default == 5
    assert options['state_entropy_capacity'].default == 10000
    assert 'StateEntropy' in options['int_rew_source'].help
    assert {'state_entropy_k', 'state_entropy_capacity'} <= set(inspect.signature(script.main.callback).parameters)


@pytest.mark.parametrize("int_rew_source", [m for m in ModelType if m != ModelType.StateEntropy])
def test_policy_kwargs_stay_as_they_were_for_the_other_models(int_rew_source):
    # SB3 compares the policy kwargs with the checkpoint's on load
    policy_kwargs = get_policy_kwargs(make_config(int_rew_source=int_rew_source, state_entropy_k=7,
                                                  state_entropy_capacity=70))
    assert not {'state_entropy_k', 'state_entropy_capacity'} & set(policy_kwargs)


@pytest.mark.parametrize("policy_class", [PPOModel, SACModel])
def test_policy_kwargs_of_the_model(policy_class):
    policy_kwargs = get_policy_kwargs(make_config(int_rew_source=ModelType.StateEntropy, state_entropy_k=7,
                                                  state_entropy_capacity=70))
    assert policy_kwargs['state_entropy_k'] == 7 and policy_kwargs['state_entropy_capacity'] == 70
    assert set(policy_kwargs) <= set(inspect.signature(policy_class.__init__).parameters)


# ----------------------------------------------------------------------------------------------------
# Trainers
# ----------------------------------------------------------------------------------------------------

def replayed_rewards(observations, k=5, capacity=10000):
    # The rewards of observations [steps, envs, ...], collected from an empty store
    model = make_model(k, capacity)
    return np.stack([rewards_of(model, step_obs) for step_obs in observations])


@pytest.mark.parametrize("algo", ["ppo", "sac"])
def test_rollouts_reward_the_first_state_of_each_transition(algo, minigrid_env):
    model = make_trainer(algo, minigrid_env)
    model.learn(total_timesteps=2 * N_STEPS)
    if algo == 'ppo':
        buffer, steps = model.ppo_rollout_buffer, N_STEPS
    else:
        buffer, steps = model.replay_buffer, model.replay_buffer.size()
    expected = replayed_rewards(buffer.observations[:steps])
    assert expected.max() > 0
    np.testing.assert_allclose(buffer.intrinsic_rewards[:steps], expected, rtol=1e-5, atol=1e-6)
    assert model.policy.int_rew_model.state_store_filled == model.num_timesteps


def test_model_memories_are_left_alone(minigrid_env):
    model = make_trainer('ppo', minigrid_env)
    model.learn(total_timesteps=2 * N_STEPS)
    assert not model._last_model_mems.any()


def test_rollout_log_has_the_distance(minigrid_env):
    model = make_trainer('ppo', minigrid_env)
    model.learn(total_timesteps=2 * N_STEPS)
    assert model.rollout_stats.to_dict()['rollout/state_entropy_dist_mean'] >= 0


def test_store_smaller_than_the_rollout(minigrid_env):
    model = make_trainer('ppo', minigrid_env, policy_kwargs=dict(state_entropy_k=2, state_entropy_capacity=8))
    model.learn(total_timesteps=2 * N_STEPS)
    assert model.policy.int_rew_model.state_store_filled == 8


def test_sac_with_continuous_actions(pendulum_env):
    model = make_trainer('sac', pendulum_env, env_source=EnvSrc.ClassicControl)
    model.learn(total_timesteps=4 * N_STEPS)
    assert model.policy.int_rew_model.state_store_filled == model.num_timesteps
    assert np.any(model.replay_buffer.intrinsic_rewards != 0)


def test_int_rew_norm_applies_to_the_reward(minigrid_env):
    # Normalisation stays with the buffers: the same rewards, standardised
    model = make_trainer('ppo', minigrid_env, int_rew_norm=1, int_rew_momentum=-1)
    model.learn(total_timesteps=N_STEPS * 2)
    expected = replayed_rewards(model.ppo_rollout_buffer.observations)
    assert np.abs(expected.mean() - model.ppo_rollout_buffer.intrinsic_rewards.mean()) > 0.1
    np.testing.assert_allclose(model.ppo_rollout_buffer.int_rew_mean, expected.mean(), rtol=1e-5)


# ----------------------------------------------------------------------------------------------------
# Checkpoints
# ----------------------------------------------------------------------------------------------------

def train_and_save(algo, env, path):
    model = make_trainer(algo, env, policy_kwargs=dict(state_entropy_k=3, state_entropy_capacity=50))
    model.learn(total_timesteps=2 * N_STEPS)
    assert model.policy.int_rew_model.state_store_filled > 0
    weights = {k: v.clone() for k, v in model.policy.state_dict().items()}
    model.save(path)
    return weights, model


@pytest.mark.parametrize("algo,trainer_class", [("ppo", PPOTrainer), ("sac", SACTrainer)])
def test_checkpoints_save_and_load(algo, trainer_class, tmp_path):
    env = make_minigrid_env()
    try:
        weights, model = train_and_save(algo, env, str(tmp_path / "model"))
        loaded = trainer_class.load(str(tmp_path / "model"), env=env, policy_kwargs=model.policy_kwargs)
        int_rew_model = loaded.policy.int_rew_model
        assert isinstance(int_rew_model, StateEntropyModel)
        assert int_rew_model.state_entropy_k == 3 and int_rew_model.state_entropy_capacity == 50
        # The store starts empty again, and the run goes on
        assert int_rew_model.state_store is None and int_rew_model.state_store_filled == 0
        for key, value in loaded.policy.state_dict().items():
            th.testing.assert_close(value.cpu(), weights[key].cpu(), rtol=0, atol=0, msg=key)
        loaded.learn(total_timesteps=2 * N_STEPS, num_timesteps_completed=loaded.num_timesteps)
        assert int_rew_model.state_store_filled == 2 * N_STEPS
    finally:
        env.close()


@pytest.mark.parametrize("algo", ["ppo", "sac"])
def test_checkpoints_do_not_hold_the_store(algo, tmp_path):
    # This store is 100000 x 147 floats, about 59 MB
    env = make_minigrid_env()
    try:
        model = make_trainer(algo, env, policy_kwargs=dict(state_entropy_capacity=100000))
        model.learn(total_timesteps=2 * N_STEPS)
        model.save(str(tmp_path / "model"))
        assert model.policy.int_rew_model.state_store.numel() * 4 > 50 * 1024 * 1024
        assert (tmp_path / "model.zip").stat().st_size < 50 * 1024 * 1024
    finally:
        env.close()


def test_a_different_k_on_load_is_refused(tmp_path):
    # As every policy option (`load` compares them): the scripts must rebuild the model with the same options
    env = make_minigrid_env()
    try:
        _, model = train_and_save('ppo', env, str(tmp_path / "model"))
        policy_kwargs = dict(model.policy_kwargs, state_entropy_k=4)
        with pytest.raises(ValueError):
            PPOTrainer.load(str(tmp_path / "model"), env=env, policy_kwargs=policy_kwargs)
    finally:
        env.close()
