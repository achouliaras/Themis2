"""
A model saved after pretraining and loaded for training must continue exactly as the same model would without being
saved and loaded (pretraining -> training in one run).

Random number streams are not part of checkpoints, so the tests give both runs the same streams; everything else
(parameters, optimizers, IR model state, rollout buffer statistics, replay buffer) must then lead to identical results.
"""
import copy
import glob
import os
import random
import types

import numpy as np
import pytest
import torch as th

from src.algo import algo_utils
from src.algo.algo_utils import save_checkpoint, load_replay_buffer_if_available
from src.algo.ppo_model import PPOModel
from src.algo.ppo_trainer import PPOTrainer
from src.algo.sac_model import SACModel
from src.algo.sac_trainer import SACTrainer
from src.utils.enum_types import ModelType, EnvSrc
from tests.common import make_policy_kwargs, make_minigrid_env

INT_REW_SOURCES = [ModelType.NoModel, ModelType.AEGIS, ModelType.DEIR, ModelType.RND, ModelType.NGU, ModelType.NovelD]
PRETRAIN_STEPS, TRAIN_STEPS = 64, 64


def make_trainer(algo, env, int_rew_source):
    common = dict(env=env, run_id=0, seed=0, n_steps=16, policy_kwargs=make_policy_kwargs(int_rew_source, n_envs=2),
                  int_rew_source=int_rew_source, int_rew_coef=1e-2, int_rew_norm=1, int_rew_momentum=0.9,
                  env_source=EnvSrc.MiniGrid, ext_rew_coef=1.0, ext_rew_pretrain_coef=0.0)
    if algo == 'ppo':
        return PPOTrainer(policy=PPOModel, batch_size=16, n_epochs=2, model_n_epochs=2, adv_norm=2, adv_momentum=0.9, **common)
    return SACTrainer(policy=SACModel, batch_size=16, learning_starts=16, buffer_size=1000, **common)


def get_rng_states(model):
    int_rew_model = getattr(model.policy, 'int_rew_model', None)
    return copy.deepcopy(dict(
        python=random.getstate(), numpy=np.random.get_state(), torch=th.get_rng_state(),
        cuda=th.cuda.get_rng_state_all() if th.cuda.is_available() else None,
        envs=model.env.get_attr('np_random'), action_space=model.action_space.np_random,
        obs_rng=getattr(int_rew_model, 'obs_rng', None),
    ))


def set_rng_states(model, states):
    states = copy.deepcopy(states)
    random.setstate(states['python'])
    np.random.set_state(states['numpy'])
    th.set_rng_state(states['torch'])
    if states['cuda'] is not None:
        th.cuda.set_rng_state_all(states['cuda'])
    for env_id, generator in enumerate(states['envs']):
        model.env.set_attr('np_random', generator, indices=[env_id])
    model.env.unwrapped._reset_seeds()  # A new vec env would otherwise reseed its envs on the first reset
    model.action_space._np_random = states['action_space']
    if states['obs_rng'] is not None:
        model.policy.int_rew_model.obs_rng = states['obs_rng']


def train(model):
    model.train_mode()
    model.learn(total_timesteps=TRAIN_STEPS, num_timesteps_completed=PRETRAIN_STEPS)


def final_state(model):
    state = {f'policy.{k}': v.detach().cpu().clone() for k, v in model.policy.state_dict().items()}
    for name in model._get_torch_save_params()[0][1:]:  # Optimizers
        optimizer = model
        for attr in name.split('.'):
            optimizer = getattr(optimizer, attr)
        for param_id, param_state in optimizer.state_dict()['state'].items():
            for key, value in param_state.items():
                state[f'{name}.{param_id}.{key}'] = th.as_tensor(value).detach().cpu().clone()
    int_rew_model = getattr(model.policy, 'int_rew_model', None)
    if int_rew_model is not None and hasattr(int_rew_model, 'obs_queue'):
        state['obs_queue'] = th.as_tensor(int_rew_model.obs_queue.copy())
        state['obs_queue_filled'] = th.tensor(int_rew_model.obs_queue_filled)
    return state


@pytest.mark.parametrize("algo", ["ppo", "sac"])
@pytest.mark.parametrize("int_rew_source", INT_REW_SOURCES)
def test_loaded_model_continues_like_continuous_run(algo, int_rew_source, tmp_path):
    env = make_minigrid_env()
    try:
        # Pretraining, then saving
        model = make_trainer(algo, env, int_rew_source)
        model.pretrain_mode()
        model.learn(total_timesteps=PRETRAIN_STEPS)
        model.save(str(tmp_path / "pretrain_model"))
        if algo == 'sac':
            model.save_replay_buffer(str(tmp_path / "replay_buffer.pkl"))
        rng_states = get_rng_states(model)

        # Continuous run: training continues with the same model object
        train(model)
        continuous = final_state(model)
    finally:
        env.close()

    # Loaded run: a new process would build new envs and load the checkpoint
    env = make_minigrid_env()
    try:
        trainer_class = PPOTrainer if algo == 'ppo' else SACTrainer
        loaded = trainer_class.load(str(tmp_path / "pretrain_model"), env=env)
        if algo == 'sac':
            loaded.load_replay_buffer(str(tmp_path / "replay_buffer.pkl"))
        set_rng_states(loaded, rng_states)
        train(loaded)
        loaded_state = final_state(loaded)
    finally:
        env.close()

    assert continuous.keys() == loaded_state.keys()
    for key in continuous:
        th.testing.assert_close(loaded_state[key], continuous[key], rtol=0, atol=0, msg=key)


def test_checkpoints_of_earlier_versions_still_load(tmp_path):
    # Checkpoints without optimizer and IR model states (saved before these were included)
    env = make_minigrid_env()
    try:
        model = make_trainer('ppo', env, ModelType.AEGIS)
        model.learn(total_timesteps=PRETRAIN_STEPS)
        model._get_optimizer_state_names = lambda: []  # Save like an earlier version
        model.policy.int_rew_model.get_checkpoint_state = lambda: None
        model.save(str(tmp_path / "old_model"))
        with pytest.warns(UserWarning):
            loaded = PPOTrainer.load(str(tmp_path / "old_model"), env=env)
        assert loaded.policy.int_rew_model.obs_queue_filled == 0
        loaded.learn(total_timesteps=32)
    finally:
        env.close()


def test_sac_checkpoints_keep_their_own_replay_buffers(tmp_path, capsys):
    # A finished run that is started again in the same folder loads its pretraining checkpoint: the replay buffer must
    # be the one saved with that checkpoint, not the one of the end of training
    config = types.SimpleNamespace(log_dir=str(tmp_path), save_replay_buffer=1)
    env = make_minigrid_env()
    try:
        model = make_trainer('sac', env, ModelType.NoModel)
        model.pretrain_mode()
        model.learn(total_timesteps=PRETRAIN_STEPS)
        save_checkpoint(model, str(tmp_path / f"pretrain_model_{PRETRAIN_STEPS}"), config)
        pretrain_observations = model.replay_buffer.observations[:model.replay_buffer.pos].copy()
        train(model)
        save_checkpoint(model, str(tmp_path / "train_models" / f"train_model_{PRETRAIN_STEPS + TRAIN_STEPS}"), config)

        # The buffers do not show up in the checkpoint searches of train.py
        pretrain_models = glob.glob(os.path.join(str(tmp_path), 'pretrain_model_*'))
        train_models = glob.glob(os.path.join(str(tmp_path), 'train_models', 'train_model_*'))
        assert [os.path.basename(p) for p in pretrain_models] == [f"pretrain_model_{PRETRAIN_STEPS}.zip"]
        assert [os.path.basename(p) for p in train_models] == [f"train_model_{PRETRAIN_STEPS + TRAIN_STEPS}.zip"]

        for checkpoint, n_steps in [(pretrain_models[0], PRETRAIN_STEPS), (train_models[0], PRETRAIN_STEPS + TRAIN_STEPS)]:
            loaded = SACTrainer.load(checkpoint, env=env)
            load_replay_buffer_if_available(loaded, config, checkpoint)
            assert loaded.replay_buffer.size() * loaded.n_envs == n_steps
        loaded = SACTrainer.load(pretrain_models[0], env=env)
        load_replay_buffer_if_available(loaded, config, pretrain_models[0])
        np.testing.assert_array_equal(loaded.replay_buffer.observations[:loaded.replay_buffer.pos], pretrain_observations)

        # Saving a checkpoint again without its buffer removes the buffer of the earlier save
        no_buffer_config = types.SimpleNamespace(log_dir=str(tmp_path), save_replay_buffer=0)
        train_model_path = train_models[0][:-len('.zip')]
        save_checkpoint(model, train_model_path, no_buffer_config)
        assert not os.path.exists(algo_utils.get_replay_buffer_path(config, train_model_path))

        # A checkpoint without its own buffer starts with an empty one, even next to the single buffer of earlier versions
        model.save_replay_buffer(str(tmp_path / "replay_buffer.pkl"))
        os.remove(algo_utils.get_replay_buffer_path(config, pretrain_models[0]))
        capsys.readouterr()
        loaded = SACTrainer.load(pretrain_models[0], env=env)
        load_replay_buffer_if_available(loaded, config, pretrain_models[0])
        assert loaded.replay_buffer.size() == 0
        assert "replay_buffer.pkl of earlier versions is not used" in capsys.readouterr().out
    finally:
        env.close()
