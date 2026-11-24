"""Tests of --use_policy_rnn: the feed-forward path of both policies, what it leaves working, and what it refuses."""
import ast
import glob
import os
import types
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch as th
from captum.attr import Saliency
from click.testing import CliRunner
from stable_baselines3.common.save_util import load_from_zip_file
from stable_baselines3.common.vec_env import VecTransposeImage
from torch import nn

from src import generate_trajectories, generate_trajectories_pixel, train, train_rm
from src.algo import algo_utils
from src.algo.algo_utils import check_policy_rnn
from src.algo.common_models.cnns import (BatchNormCnnFeaturesExtractor, CnnFeaturesExtractor,
                                         LayerNormCnnFeaturesExtractor)
from src.algo.ppo_model import PPOModel
from src.algo.ppo_trainer import PPOTrainer
from src.algo.reward_models.mlp_ensemble import MLPEnsemble
from src.algo.reward_models.rm_trainer import RewardModelTrainer
from src.algo.sac_model import SACModel
from src.algo.sac_trainer import SACTrainer
from src.utils.enum_types import EnvSrc, ModelType, NormType, XplainMethod
from src.utils.xai_utils import (PPONetworkWrapper, SACNetworkWrapper, fetch_attribution, fetch_captum_explainer,
                                 gradcam_layer)
from tests.common import ALL_INT_REW_SOURCES, FEATURES_DIM, make_minigrid_env, make_policy_kwargs
from tests.test_pipeline import make_config, get_policy_kwargs
from tests.test_ppo import make_trainer as make_ppo_trainer, N_STEPS, policy_state
from tests.test_sac import make_trainer as make_sac_trainer

POLICIES = [PPOModel, SACModel]
RND_FAMILY = [ModelType.RND, ModelType.NGU, ModelType.NovelD]


def feed_forward_kwargs(int_rew_source=ModelType.NoModel, n_envs=2, **kwargs):
    return dict(make_policy_kwargs(int_rew_source, n_envs=n_envs), use_policy_rnn=0, **kwargs)


def make_trainer(algo, env, int_rew_source=ModelType.NoModel, **kwargs):
    if algo == 'ppo':
        return make_ppo_trainer(env, int_rew_source, **kwargs)
    return make_sac_trainer(env, EnvSrc.MiniGrid, int_rew_source, **kwargs)


def make_policy(policy_class, use_policy_rnn=1, int_rew_source=ModelType.NoModel, seed=0, **kwargs):
    env = VecTransposeImage(make_minigrid_env())
    policy_kwargs = make_policy_kwargs(int_rew_source, n_envs=2) if use_policy_rnn else feed_forward_kwargs(int_rew_source)
    th.manual_seed(seed)
    policy = policy_class(env.observation_space, env.action_space, lambda _: 3e-4, **dict(policy_kwargs, **kwargs))
    env.close()
    return policy.eval()


def batch(policy, n=4):
    obs = th.randint(0, 11, (n, *policy.observation_space.shape), dtype=th.float32, generator=th.Generator().manual_seed(1))
    return obs, th.zeros(n, policy.gru_layers, policy.dim_policy_features)


def latent(policy, obs, mem):
    # What each policy's heads read: PPO's latent, SAC's features
    return policy.extract_features(obs, mem)[0]


def cnn_features(policy, obs):
    with th.no_grad():
        return policy.features_extractor(obs / 255.0)


# ----------------------------------------------------------------------------------------------------
# Forward passes
# ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("policy_class", POLICIES)
@pytest.mark.parametrize("use_policy_rnn", [1, 0])
def test_forward_pass_with_and_without_the_gru(policy_class, use_policy_rnn):
    policy = make_policy(policy_class, use_policy_rnn)
    obs, mem = batch(policy)
    with th.no_grad():
        actions, values, log_probs, memories = policy.forward(obs, mem)
    assert actions.shape == (4,) and values.shape == (4, 1) and log_probs.shape == (4,)
    assert memories.shape == mem.shape
    assert th.isfinite(values).all() and th.isfinite(log_probs).all()
    assert bool(memories.abs().sum()) == bool(use_policy_rnn)  # The GRU writes them; without it they stay at zero
    assert len(policy.policy_rnns) == use_policy_rnn
    assert any('policy_rnn' in key for key in policy.state_dict()) == bool(use_policy_rnn)


@pytest.mark.parametrize("policy_class", POLICIES)
def test_only_the_gru_reads_the_memories(policy_class):
    obs, mem = batch(make_policy(policy_class))
    memories = th.ones_like(mem)
    with th.no_grad():
        gru, feed_forward = make_policy(policy_class), make_policy(policy_class, use_policy_rnn=0)
        assert not th.allclose(latent(gru, obs, mem), latent(gru, obs, memories))
        th.testing.assert_close(latent(feed_forward, obs, mem), latent(feed_forward, obs, memories))
        assert feed_forward.extract_features(obs, memories)[-1] is memories


def test_ppo_features_go_straight_to_the_heads():
    policy = make_policy(PPOModel, use_policy_rnn=0)
    obs, mem = batch(policy)
    with th.no_grad():
        latent_pi, latent_vf, _ = policy.extract_features(obs, mem)
        expected_pi, expected_vf = policy.mlp_extractor(cnn_features(policy, obs))
    th.testing.assert_close(latent_pi, expected_pi)
    th.testing.assert_close(latent_vf, expected_vf)


@pytest.mark.parametrize("target", [False, True])
def test_sac_features_go_straight_to_the_heads(target):
    policy = make_policy(SACModel, use_policy_rnn=0)
    obs, mem = batch(policy)
    # The two CNNs start equal
    with th.no_grad():
        for param in policy.features_extractor.parameters():
            param.add_(0.05)
    extractor = policy.features_extractor_target if target else policy.features_extractor
    other = policy.features_extractor if target else policy.features_extractor_target
    with th.no_grad():
        features, memories = policy.extract_features(obs, mem, target=target)
        th.testing.assert_close(features, extractor(obs / 255.0))
        assert not th.allclose(features, other(obs / 255.0))
    assert memories is mem


def test_a_continuous_sac_policy_runs_without_the_gru(pendulum_env):
    model = make_sac_trainer(pendulum_env, EnvSrc.ClassicControl, policy_kwargs=feed_forward_kwargs())
    model.learn(total_timesteps=64)
    assert model.policy.policy_rnns == [] and model.policy.policy_rnns_target == []
    assert model.replay_buffer.size() > 0 and not model.replay_buffer.last_policy_mems.any()


def test_sac_trains_the_cnn_and_its_target_without_the_gru(minigrid_env):
    model = make_sac_trainer(minigrid_env, EnvSrc.MiniGrid, policy_kwargs=feed_forward_kwargs())
    policy = model.policy
    assert len(policy.critic_modules()) == 2 and len(policy.critic_target_modules()) == 2
    before = {key: value.clone() for key, value in policy.features_extractor.state_dict().items()}
    target = {key: value.clone() for key, value in policy.features_extractor_target.state_dict().items()}
    model.learn(total_timesteps=128)
    assert any(not th.equal(value, before[key]) for key, value in policy.features_extractor.state_dict().items())
    assert any(not th.equal(value, target[key]) for key, value in policy.features_extractor_target.state_dict().items())


@pytest.mark.parametrize("policy_class", POLICIES)
def test_only_the_gru_leaves_the_policy(policy_class):
    # Each module draws its weights from its own name, so the feed-forward policy starts from the same CNN and heads
    gru, feed_forward = make_policy(policy_class).state_dict(), make_policy(policy_class, use_policy_rnn=0).state_dict()
    assert {key for key in gru if key not in feed_forward} == {key for key in gru if 'policy_rnn' in key}
    assert set(feed_forward) < set(gru)
    for key, value in feed_forward.items():
        assert th.equal(value, gru[key]), key


@pytest.mark.parametrize("policy_class", POLICIES)
@pytest.mark.parametrize("norm", ["LayerNorm", "BatchNorm"])
def test_a_norm_of_the_policy_gru_is_only_a_warning(policy_class, norm):
    config = make_config(use_policy_rnn=0, policy_gru_norm=norm)
    with pytest.warns(UserWarning, match="policy_gru_norm has no effect"):
        check_policy_rnn(config)
    policy = make_policy(policy_class, use_policy_rnn=0, policy_gru_norm=NormType.get_enum_norm_type(norm))
    assert policy.policy_rnns == []


# ----------------------------------------------------------------------------------------------------
# Intrinsic rewards
# ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("algo", ["ppo", "sac"])
@pytest.mark.parametrize("int_rew_source, rnd_use_policy_emb",
                         [(source, 0) for source in ALL_INT_REW_SOURCES] + [(source, 1) for source in RND_FAMILY],
                         ids=lambda value: value.name if isinstance(value, ModelType) else str(value))
def test_every_ir_source_trains_without_the_gru(minigrid_env, algo, int_rew_source, rnd_use_policy_emb):
    model = make_trainer(algo, minigrid_env, int_rew_source,
                         policy_kwargs=feed_forward_kwargs(int_rew_source, rnd_use_policy_emb=rnd_use_policy_emb))
    model.learn(total_timesteps=2 * N_STEPS * 2)
    assert np.isfinite(model.ppo_rollout_buffer.intrinsic_rewards).all() if algo == 'ppo' \
        else np.isfinite(model.replay_buffer.intrinsic_rewards).all()
    assert not model._last_policy_mems.any()


@pytest.mark.parametrize("policy_class", POLICIES)
@pytest.mark.parametrize("int_rew_source", RND_FAMILY, ids=lambda source: source.name)
def test_the_rnd_family_reads_the_cnn_features_of_a_feed_forward_policy(policy_class, int_rew_source):
    policy = make_policy(policy_class, 0, int_rew_source, rnd_use_policy_emb=1)
    obs, mem = batch(policy)
    embeddings, memories = policy.int_rew_model._get_rnd_embeddings(obs, mem)
    th.testing.assert_close(embeddings, cnn_features(policy, obs))
    assert memories is None


@pytest.mark.parametrize("policy_class", POLICIES)
@pytest.mark.parametrize("int_rew_source", RND_FAMILY, ids=lambda source: source.name)
def test_the_rnd_family_keeps_reading_the_gru_of_a_policy_that_has_one(policy_class, int_rew_source):
    policy = make_policy(policy_class, 1, int_rew_source, rnd_use_policy_emb=1)
    obs, mem = batch(policy)
    embeddings, memories = policy.int_rew_model._get_rnd_embeddings(obs, mem)
    with th.no_grad():
        expected = policy._get_rnn_embeddings(mem, cnn_features(policy, obs), policy.policy_rnns)
    th.testing.assert_close(memories, expected)
    th.testing.assert_close(embeddings, expected[:, -1, :])


@pytest.mark.parametrize("policy_class", POLICIES)
@pytest.mark.parametrize("int_rew_source", [ModelType.AEGIS, ModelType.DEIR], ids=lambda source: source.name)
def test_aegis_and_deir_keep_the_gru_of_the_model(policy_class, int_rew_source):
    model = make_policy(policy_class, 0, int_rew_source).int_rew_model
    assert len(model.model_rnns) == 1 and hasattr(model, 'model_rnn_layer_0')


def test_status_predictors_read_the_model_and_not_the_policy():
    model = make_policy(PPOModel, 0, ModelType.PlainForward, use_status_predictor=1).int_rew_model
    assert not isinstance(model.model_key_door_status_predictor, nn.Identity)
    assert len(model.model_rnns) == 1


# ----------------------------------------------------------------------------------------------------
# KL penalty
# ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("algo", ["ppo", "sac"])
def test_the_kl_reference_is_feed_forward_too(minigrid_env, algo):
    model = make_trainer(algo, minigrid_env, kl_coef=0.5, policy_kwargs=feed_forward_kwargs())
    model.pretrain_mode()
    model.learn(total_timesteps=2 * N_STEPS * 4)
    model.train_mode()
    reference = model._kl_ref_policy
    assert reference.policy_rnns == [] and not reference.use_policy_rnn
    for key, value in policy_state(reference).items():
        th.testing.assert_close(value, policy_state(model.policy)[key], msg=key)
    model.learn(total_timesteps=2 * N_STEPS * 4, num_timesteps_completed=model.num_timesteps)
    assert 'kl_ref' in model.training_stats.data
    assert not model._last_ref_mems.any()


@pytest.mark.parametrize("algo, trainer_class", [("ppo", PPOTrainer), ("sac", SACTrainer)])
def test_a_feed_forward_kl_reference_is_saved_and_loaded(minigrid_env, tmp_path, algo, trainer_class):
    model = make_trainer(algo, minigrid_env, kl_coef=0.5, policy_kwargs=feed_forward_kwargs())
    model.learn(total_timesteps=2 * N_STEPS * 4)
    model.train_mode()
    reference = policy_state(model._kl_ref_policy)
    model.learn(total_timesteps=2 * N_STEPS * 4, num_timesteps_completed=model.num_timesteps)
    model.save(str(tmp_path / "model"))
    loaded = trainer_class.load(str(tmp_path / "model"), env=minigrid_env)
    assert loaded._kl_ref_policy.policy_rnns == []
    for key, value in policy_state(loaded._kl_ref_policy).items():
        th.testing.assert_close(value.cpu(), reference[key].cpu(), msg=key)


# ----------------------------------------------------------------------------------------------------
# Save and load
# ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("algo, trainer_class", [("ppo", PPOTrainer), ("sac", SACTrainer)])
@pytest.mark.parametrize("use_policy_rnn", [1, 0])
def test_save_and_load(minigrid_env, tmp_path, algo, trainer_class, use_policy_rnn):
    policy_kwargs = make_policy_kwargs(n_envs=2) if use_policy_rnn else feed_forward_kwargs()
    model = make_trainer(algo, minigrid_env, policy_kwargs=policy_kwargs)
    model.learn(total_timesteps=64)
    model.save(str(tmp_path / "model"))

    data, _, _ = load_from_zip_file(str(tmp_path / "model"), device='cpu')
    assert ('use_policy_rnn' in data['policy_kwargs']) == (not use_policy_rnn)
    loaded = trainer_class.load(str(tmp_path / "model"), env=minigrid_env, policy_kwargs=policy_kwargs)
    assert len(loaded.policy.policy_rnns) == use_policy_rnn
    for key, value in loaded.policy.state_dict().items():
        th.testing.assert_close(value.cpu(), model.policy.state_dict()[key].cpu(), msg=key)
    loaded.learn(total_timesteps=64, init=False, reset_num_timesteps=False)


@pytest.mark.parametrize("algo, trainer_class", [("ppo", PPOTrainer), ("sac", SACTrainer)])
@pytest.mark.parametrize("saved, passed", [(1, 0), (0, 1)])
def test_a_checkpoint_needs_its_setting_passed_again(minigrid_env, tmp_path, algo, trainer_class, saved, passed):
    kwargs = lambda use_policy_rnn: make_policy_kwargs(n_envs=2) if use_policy_rnn else feed_forward_kwargs()
    model = make_trainer(algo, minigrid_env, policy_kwargs=kwargs(saved))
    model.save(str(tmp_path / "model"))
    with pytest.raises(ValueError, match="policy kwargs"):
        trainer_class.load(str(tmp_path / "model"), env=minigrid_env, policy_kwargs=kwargs(passed))


@pytest.mark.parametrize("algo", ["ppo", "sac"])
def test_a_feed_forward_checkpoint_loads_from_its_own_kwargs(minigrid_env, tmp_path, algo):
    # As `trainer_kwargs.pkl`'s readers and SB3 do: without kwargs, those saved with the checkpoint build the policy
    model = make_trainer(algo, minigrid_env, policy_kwargs=feed_forward_kwargs())
    model.save(str(tmp_path / "model"))
    loaded = {'ppo': PPOTrainer, 'sac': SACTrainer}[algo].load(str(tmp_path / "model"), env=minigrid_env)
    assert loaded.policy.policy_rnns == []


# ----------------------------------------------------------------------------------------------------
# Options
# ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("script", [train, train_rm, generate_trajectories, generate_trajectories_pixel])
def test_the_scripts_have_the_option_on_by_default(script):
    option = next(param for param in script.main.params if param.name == 'use_policy_rnn')
    assert option.default == 1


def test_the_kwarg_is_only_set_when_the_gru_is_off():
    assert 'use_policy_rnn' not in get_policy_kwargs(make_config())
    assert 'use_policy_rnn' not in get_policy_kwargs(make_config(use_policy_rnn=1))
    assert get_policy_kwargs(make_config(use_policy_rnn=0))['use_policy_rnn'] == 0


@pytest.mark.parametrize("policy_class", POLICIES)
def test_the_policies_default_to_the_gru(policy_class):
    assert make_policy(policy_class).use_policy_rnn == 1


@pytest.mark.parametrize("script", ["train", "train_rm", "generate_trajectories", "generate_trajectories_pixel"])
def test_every_script_checks_before_it_builds_anything(script):
    # The first call on the config in `main` after the options are set
    tree = ast.parse((Path(__file__).parent.parent / "src" / f"{script}.py").read_text())
    main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'main')
    calls = []
    for statement in main.body:
        if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call):
            function = statement.value.func
            calls.append(function.attr if isinstance(function, ast.Attribute) else function.id)
    assert calls.index('check_policy_rnn') < calls.index('init_env_name')
    assert 'check_policy_rnn' not in calls[calls.index('init_env_name'):]


# ----------------------------------------------------------------------------------------------------
# What is refused, before anything is built
# ----------------------------------------------------------------------------------------------------

class EnvsBuilt(Exception):
    pass


def run_script(script, tmp_path, monkeypatch, *options):
    # A script's command line, which stops at the envs (anything before them would be the check)
    def no_envs(*args, **kwargs):
        raise EnvsBuilt()
    monkeypatch.setattr(script.TrainingConfig, "get_venv", no_envs)
    return CliRunner().invoke(script.main, [
        f"--log_dir={tmp_path}", "--env_source=minigrid", "--game_name=Empty-5x5", "--num_processes=2", "--n_steps=16",
        "--batch_size=32", "--total_steps=128", "--pretrain_percentage=0.5", "--reward_learning_frequency=-1",
        "--features_dim=32", "--model_features_dim=32", "--preference_buffer_capacity=20", "--use_policy_rnn=0",
        *options])


SOME_FIX = ("--rm_encoder=none", "--use_model_rnn=0")
REFUSED = [
    # The reward model reads the agent's memories
    pytest.param([], ("--rm_own_memories=1", *SOME_FIX), id="agent-memories"),
    pytest.param(["--rm_encoder=separate"], ("--rm_own_memories=1", *SOME_FIX), id="separate-agent-memories"),
    pytest.param(["--rm_transition=1"], ("--rm_own_memories=1", *SOME_FIX), id="transition-agent-memories"),
    pytest.param(["--algo=sac"], SOME_FIX, id="sac-agent-memories"),
    # There is no GRU to copy
    pytest.param(["--rm_init_from_rl=value"], ("--rm_init_from_rl=none", "--use_model_rnn=0"), id="init-value"),
    pytest.param(["--rm_init_from_rl=policy"], ("--rm_init_from_rl=none", "--use_model_rnn=0"), id="init-policy"),
    pytest.param(["--rm_init_from_rl=value", "--rm_own_memories=1"], ("--rm_init_from_rl=none", "--use_model_rnn=0"),
                 id="init-own-memories"),
    pytest.param(["--algo=sac", "--rm_init_from_rl=policy"], ("--rm_init_from_rl=none", "--use_model_rnn=0"),
                 id="sac-init"),
    # A fix of another refusal must not lead to a late one
    pytest.param(["--rm_own_memories=1", "--use_model_rnn=0"], ("--use_model_rnn=1",), id="own-memories-without-gru"),
    pytest.param(["--algo=sac", "--rm_own_memories=1"], SOME_FIX, id="sac-own-memories"),
]


@pytest.mark.parametrize("module", [train, train_rm], ids=["train", "train_rm"])
@pytest.mark.parametrize("options, fixes", REFUSED)
def test_refused_combinations_stop_the_scripts_before_anything_is_built(module, options, fixes, tmp_path, monkeypatch):
    result = run_script(module, tmp_path, monkeypatch, *options)
    assert isinstance(result.exception, ValueError), (result.output, result.exception)
    message = str(result.exception)
    assert "--use_policy_rnn=0" in message
    for fix in fixes:
        assert fix in message
    assert not list(tmp_path.iterdir())  # Not even the logs


@pytest.mark.parametrize("algo", ["ppo", "sac"])
def test_the_fixes_for_sac_do_not_name_what_it_refuses(algo):
    config = make_config(use_policy_rnn=0, reward_learning_frequency=-1, rm_encoder='shared', rm_own_memories=0,
                         rm_init_from_rl='none', algo=algo)
    with pytest.raises(ValueError) as error:
        check_policy_rnn(config)
    assert ('--rm_own_memories=1' in str(error.value)) == (algo == 'ppo')


@pytest.mark.parametrize("fix", [dict(rm_encoder='none'), dict(use_model_rnn=0)])
def test_the_way_out_for_sac_with_own_memories_goes_through_what_it_says(fix):
    options = dict(use_policy_rnn=0, reward_learning_frequency=-1, rm_encoder='shared', rm_own_memories=1,
                   rm_init_from_rl='none', algo='sac', use_model_rnn=1)
    with pytest.raises(ValueError, match=r"--rm_own_memories=1 is PPO-only. Drop it") as error:
        check_policy_rnn(make_config(**options))
    assert "--rm_encoder=none" in str(error.value) and "--use_model_rnn=0" in str(error.value)
    # Its fixes alone leave what it refuses
    if 'use_model_rnn' in fix:
        with pytest.raises(ValueError, match="Drop it"):
            check_policy_rnn(make_config(**{**options, **fix}))
    check_policy_rnn(make_config(**{**options, **fix, 'rm_own_memories': 0}))


ACCEPTED = [
    pytest.param(["--rm_own_memories=1"], id="own-memories"),
    pytest.param(["--rm_own_memories=1", "--rm_encoder=separate"], id="separate-own-memories"),
    pytest.param(["--rm_encoder=none"], id="no-encoder"),
    pytest.param(["--algo=sac", "--rm_encoder=none"], id="sac-no-encoder"),
    pytest.param(["--use_model_rnn=0"], id="cnn-features"),
    pytest.param(["--algo=sac", "--use_model_rnn=0"], id="sac-cnn-features"),
    pytest.param(["--use_model_rnn=0", "--rm_init_from_rl=value"], id="init-without-grus"),
    pytest.param(["--algo=sac", "--use_model_rnn=0", "--rm_init_from_rl=policy"], id="sac-init-without-grus"),
    pytest.param(["--int_rew_source=RND", "--rm_own_memories=1"], id="rnd-policy-embeddings"),
    pytest.param(["--int_rew_source=AEGIS", "--rm_own_memories=1"], id="aegis"),
    pytest.param(["--rm_own_memories=1", "--kl_coef=0.5"], id="kl"),
]


@pytest.mark.parametrize("options", ACCEPTED)
def test_what_works_reaches_the_envs(options, tmp_path, monkeypatch):
    result = run_script(train, tmp_path, monkeypatch, *options)
    assert isinstance(result.exception, EnvsBuilt), (result.output, result.exception)


def test_nothing_is_refused_without_a_reward_model(tmp_path, monkeypatch):
    result = run_script(train, tmp_path, monkeypatch, "--reward_learning_frequency=0")
    assert isinstance(result.exception, EnvsBuilt), (result.output, result.exception)


@pytest.mark.parametrize("options", [
    dict(rm_encoder='shared', rm_own_memories=0, rm_init_from_rl='value', reward_learning_frequency=-1),
    dict(rm_encoder='shared', rm_own_memories=1, algo='sac', use_model_rnn=0, reward_learning_frequency=100),
])
def test_with_the_gru_nothing_is_refused_or_warned(options):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check_policy_rnn(make_config(**options, policy_gru_norm='LayerNorm'))
        check_policy_rnn(make_config(use_policy_rnn=1, **options))


def test_the_trajectory_scripts_have_no_reward_model_to_check():
    # generate_trajectories.py has none of the --rm_* options: it runs a reward_learning_frequency with no reward model
    check_policy_rnn(make_config(use_policy_rnn=0, reward_learning_frequency=-1))


# ----------------------------------------------------------------------------------------------------
# Reward models without the agent's memories
# ----------------------------------------------------------------------------------------------------

def feed_forward_reward_trainer(rl_policy_class=PPOModel, rm_init_from_rl='none', **rm_kwargs):
    env = VecTransposeImage(make_minigrid_env(n_envs=1))
    rl_policy = rl_policy_class(env.observation_space, env.action_space, lambda _: 3e-4, **feed_forward_kwargs(n_envs=1))
    rm_policy_kwargs = dict(
        optimizer_kwargs=dict(eps=1e-5), model_cnn_features_extractor_class=BatchNormCnnFeaturesExtractor,
        model_cnn_features_extractor_kwargs=dict(features_dim=FEATURES_DIM, activation_fn=nn.ReLU, model_type=0),
        model_features_dim=FEATURES_DIM, model_latents_dim=32, use_model_rnn=1, ensemble_size=2,
    )
    rm_policy_kwargs.update(rm_kwargs)
    trainer = RewardModelTrainer(policy=MLPEnsemble, env=env, rl_policy=rl_policy, preference_buffer_capacity=20,
                                 policy_kwargs=rm_policy_kwargs, rm_init_from_rl=rm_init_from_rl, _init_setup_model=False)
    rl_policy.to(trainer.device)
    trainer.n_envs = 1
    trainer.synthetic_teacher = False
    trainer._setup_model()
    return trainer


def perturbed(module):
    with th.no_grad():
        for param in module.parameters():
            param.add_(0.05)


@pytest.mark.parametrize("rl_policy_class", POLICIES)
@pytest.mark.parametrize("source", ["policy", "value"])
def test_a_reward_model_without_a_gru_starts_from_a_feed_forward_agent(rl_policy_class, source):
    trainer = feed_forward_reward_trainer(rl_policy_class, use_model_rnn=0)
    try:
        rl_policy = trainer.rl_policy
        perturbed(rl_policy)
        trainer.rm_init_from_rl = source
        trainer._setup_model()
        policy = trainer.policy
        assert policy.encoder_frozen and not policy.use_model_rnn
        for key, value in rl_policy.features_extractor.state_dict().items():
            assert th.equal(policy.model_cnn_extractor.state_dict()[key], value), key
        rl_hidden, _ = policy._rl_heads(rl_policy, source)
        for member in policy.ensemble_nn:
            first_layer, rl_layer = member.nn[0], rl_hidden[0]
            assert th.equal(first_layer.weight[:, :rl_layer.in_features], rl_layer.weight)
    finally:
        trainer.env.close()


@pytest.mark.parametrize("rl_policy_class", POLICIES)
def test_a_reward_model_without_a_gru_still_refuses_an_agent_with_one(rl_policy_class):
    trainer = feed_forward_reward_trainer(rl_policy_class, use_model_rnn=0)
    try:
        env = trainer.env
        trainer.rl_policy = rl_policy_class(env.observation_space, env.action_space, lambda _: 3e-4,
                                            **make_policy_kwargs(n_envs=1)).to(trainer.device)
        with pytest.raises(ValueError, match="use_model_rnn=1"):
            trainer.policy.init_from_rl_model(trainer.rl_policy, 'value')
    finally:
        trainer.env.close()


@pytest.mark.parametrize("rm_kwargs", [dict(use_model_rnn=0), dict(encoder='none')], ids=["cnn-features", "no-encoder"])
def test_these_reward_models_do_not_read_the_memories_they_are_given(rm_kwargs):
    trainer = feed_forward_reward_trainer(**rm_kwargs)
    try:
        policy = trainer.policy.eval()
        obs = th.randint(0, 11, (4, *trainer.observation_space.shape), device=trainer.device, dtype=th.float32)
        actions = th.zeros(4, dtype=th.int64, device=trainer.device)
        mems = th.zeros(4, 1, FEATURES_DIM, device=trainer.device)
        with th.no_grad():
            th.testing.assert_close(policy.r_hat(obs, actions, mems), policy.r_hat(obs, actions, mems + 1.0))
    finally:
        trainer.env.close()


@pytest.mark.parametrize("rm_kwargs", [dict(own_memories=True), dict(encoder='none'), dict(use_model_rnn=0)],
                         ids=["own-memories", "no-encoder", "cnn-features"])
def test_ppo_rollouts_take_the_rewards_of_these_reward_models(minigrid_env, rm_kwargs):
    model = make_ppo_trainer(minigrid_env, rm_rew_coef=1.0, rm_rew_norm=0, rm_rew_momentum=0.9,
                             policy_kwargs=feed_forward_kwargs())
    trainer = feed_forward_reward_trainer(**rm_kwargs)
    try:
        trainer.policy.eval()
        model.learn(total_timesteps=2 * N_STEPS * 2, reward_model=types.SimpleNamespace(policy=trainer.policy))
        buffer = model.ppo_rollout_buffer
        assert np.isfinite(buffer.rewards).all() and not np.allclose(buffer.rewards, buffer.true_rewards)
    finally:
        trainer.env.close()


@pytest.mark.parametrize("rm_kwargs", [dict(encoder='none'), dict(use_model_rnn=0)], ids=["no-encoder", "cnn-features"])
def test_sac_relabels_with_these_reward_models(minigrid_env, rm_kwargs):
    model = make_sac_trainer(minigrid_env, EnvSrc.MiniGrid, rm_rew_coef=1.0, rm_rew_norm=1, rm_rew_momentum=0.9,
                             policy_kwargs=feed_forward_kwargs())
    model.learn(total_timesteps=64)
    trainer = feed_forward_reward_trainer(SACModel, **rm_kwargs)
    try:
        trainer.policy.eval()
        model.learn(total_timesteps=64, init=False, reset_num_timesteps=False,
                    reward_model=types.SimpleNamespace(policy=trainer.policy))
        assert model.replay_buffer.use_rm_rewards
        assert np.isfinite(model.replay_buffer.rm_rewards).all() and model.replay_buffer.rm_rewards.any()
    finally:
        trainer.env.close()


# ----------------------------------------------------------------------------------------------------
# XAI
# ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("policy_class, wrapper_class, trainer", [(PPOModel, PPONetworkWrapper, 'ppo'),
                                                                  (SACModel, SACNetworkWrapper, 'sac')])
@pytest.mark.parametrize("network", ["value", "policy"])
@pytest.mark.parametrize("method", [method for method in XplainMethod if method != XplainMethod.LRP],
                         ids=lambda method: method.name)
def test_xai_goes_through_the_feed_forward_path(minigrid_env, policy_class, wrapper_class, trainer, network, method):
    model = make_trainer(trainer, minigrid_env, policy_kwargs=feed_forward_kwargs())
    wrapper = wrapper_class(model, network)
    explainer = fetch_captum_explainer(method, wrapper, model, kwargs={})
    obs = th.randint(0, 11, (2, *model.observation_space.shape), device=model.device, dtype=th.float32, requires_grad=True)
    mems = th.zeros(2, 1, FEATURES_DIM, device=model.device)
    actions = th.zeros(2, dtype=th.int64, device=model.device)
    model.policy.eval()
    attribution = fetch_attribution(method, explainer, obs, mems, actions)
    # (GradCAM's has one channel)
    assert attribution.shape[0] == 2 and attribution.shape[2:] == obs.shape[2:] and th.isfinite(attribution).all()


def explained_model(trainer, policy_kwargs=None, seed=3, **kwargs):
    """A small agent whose weights are pushed away from their initial values, which give zero gradients here."""
    model = make_trainer(trainer, make_minigrid_env(), policy_kwargs=policy_kwargs or feed_forward_kwargs(), **kwargs)
    model.policy.eval()
    th.manual_seed(seed)
    with th.no_grad():
        for param in model.policy.parameters():
            param.add_(0.3 * th.randn_like(param))
    return model


def explain(model, wrapper_class, network, method):
    explainer = fetch_captum_explainer(method, wrapper_class(model, network), model, kwargs={})
    obs = th.randint(0, 11, (2, *model.observation_space.shape), generator=th.Generator().manual_seed(1))
    obs = obs.float().to(model.device).requires_grad_()
    mems = th.zeros(2, model.policy.gru_layers, model.policy.dim_policy_features, device=model.device)
    actions = th.zeros(2, dtype=th.int64, device=model.device)
    attribution = fetch_attribution(method, explainer, obs, mems, actions).detach()
    return attribution, obs.detach(), mems, actions


@pytest.mark.parametrize("wrapper_class, trainer", [(PPONetworkWrapper, 'ppo'), (SACNetworkWrapper, 'sac')])
@pytest.mark.parametrize("network", ["value", "policy"])
def test_relu_rule_methods_differ_from_the_gradient_methods_they_fell_back_to(wrapper_class, trainer, network):
    # Guided Backprop, Deconvolution, DeepLIFT and DeepLIFT SHAP change how the policy's ReLU layers pass gradients
    # back. If Captum cannot find those layers, the first two return the plain gradient and the others InputXGradient.
    model = explained_model(trainer)
    gradient, obs, mems, actions = explain(model, wrapper_class, network, XplainMethod.Saliency)
    wrapper = wrapper_class(model, network)
    gradient = Saliency(wrapper).attribute(obs.clone().requires_grad_(), additional_forward_args=(mems, actions),
                                           abs=False).detach()
    assert gradient.abs().sum() > 0
    input_x_gradient = gradient * obs
    for method, fallback in [(XplainMethod.GuidedBackprop, gradient), (XplainMethod.Deconvolution, gradient),
                             (XplainMethod.DeepLift, input_x_gradient), (XplainMethod.DeepLiftShap, input_x_gradient)]:
        attribution = explain(model, wrapper_class, network, method)[0]
        assert not th.allclose(attribution, fallback, rtol=1e-4, atol=1e-6), method.name


def test_deeplift_attributions_sum_to_the_change_in_value_on_a_relu_network():
    # Convolutions, linear layers and ReLUs only: DeepLIFT's rescale rule is exact, so the attributions sum to
    # f(x) - f(0). (On the CPU: the GPU's TF32 convolutions are off by about 1%.)
    model = explained_model('ppo', feed_forward_kwargs(policy_mlp_norm=NormType.NoNorm,
                                                       features_extractor_class=CnnFeaturesExtractor), device='cpu')
    attribution, obs, mems, actions = explain(model, PPONetworkWrapper, 'value', XplainMethod.DeepLift)
    wrapper = PPONetworkWrapper(model, 'value')
    with th.no_grad():
        change = wrapper(obs, mems, actions) - wrapper(th.zeros_like(obs), mems, actions)
    assert change.abs().min() > 1e-3
    th.testing.assert_close(attribution.sum(dim=(1, 2, 3)), change, rtol=1e-3, atol=1e-4)


def test_lrp_is_refused_with_a_clear_error(minigrid_env):
    model = make_trainer('ppo', minigrid_env, policy_kwargs=feed_forward_kwargs())
    with pytest.raises(ValueError, match='LRP is not supported'):
        fetch_captum_explainer(XplainMethod.LRP, PPONetworkWrapper(model, 'value'), model)


def test_gradcam_explains_the_last_convolution_of_impala(minigrid_env):
    extractor_kwargs = dict(features_dim=FEATURES_DIM, activation_fn=nn.ReLU, model_type=2)
    model = explained_model('ppo', feed_forward_kwargs(features_extractor_class=LayerNormCnnFeaturesExtractor,
                                                       features_extractor_kwargs=extractor_kwargs))
    extractor = model.policy.features_extractor
    assert gradcam_layer(model) is extractor.impala_conv_sequences[-1][-1]
    attribution = explain(model, PPONetworkWrapper, 'value', XplainMethod.GradCAM)[0]
    assert attribution.shape == (2, 1, 7, 7) and th.isfinite(attribution).all()


def test_gradcam_refuses_an_encoder_without_convolutions(pendulum_env):
    model = make_sac_trainer(pendulum_env, EnvSrc.ClassicControl, policy_kwargs=feed_forward_kwargs())
    with pytest.raises(ValueError, match='GradCAM needs a convolutional encoder'):
        fetch_captum_explainer(XplainMethod.GradCAM, SACNetworkWrapper(model, 'value'), model)


# ----------------------------------------------------------------------------------------------------
# The scripts, end to end
# ----------------------------------------------------------------------------------------------------

SMALL_RUN = ['--env_source=minigrid', '--game_name=Empty-5x5', '--features_dim=16', '--model_features_dim=16',
             '--latents_dim=16', '--model_latents_dim=16', '--run_id=0', '--num_processes=2', '--n_steps=16',
             '--batch_size=16', '--total_steps=64', '--preference_buffer_capacity=20', '--use_policy_rnn=0']
CLIPS = ['--episode_num=2', '--tries_per_episode=2', '--chunk_size=2', '--video_length=10', '--fps=5']


def invoke(command, *args):
    result = CliRunner().invoke(command, list(args))
    assert result.exit_code == 0, (result.output, result.exception)


def traj_files(log_dir):
    return glob.glob(os.path.join(log_dir, '**', 'traj_data', '*.npz'), recursive=True)


@pytest.mark.parametrize("algo, extra", [("ppo", []), ("sac", ["--buffer_size=64", "--learning_starts=8"])])
def test_the_trajectory_script_saves_zero_memories_of_the_usual_shape(tmp_path, algo, extra):
    options = [f'--log_dir={tmp_path}', f'--algo={algo}', *SMALL_RUN, '--curr_iter=0', '--reward_learning_frequency=-1',
               *extra]
    invoke(train.main, *options, '--pretrain_percentage=0.5', '--rm_encoder=none')
    invoke(generate_trajectories.main, *options, *CLIPS)
    files = traj_files(tmp_path)
    assert len(files) == 4
    for path in files:
        with np.load(path) as data:
            mems = data['last_policy_mems']
            assert mems.shape == (len(data['actions']), 1, 16) and not mems.any()


def test_the_trajectory_script_needs_the_option_of_its_checkpoint(tmp_path):
    options = [f'--log_dir={tmp_path}', *SMALL_RUN, '--curr_iter=0', '--reward_learning_frequency=-1']
    invoke(train.main, *options, '--pretrain_percentage=0.5', '--rm_encoder=none')
    result = CliRunner().invoke(generate_trajectories.main, [*options, *CLIPS, '--use_policy_rnn=1'])
    assert isinstance(result.exception, ValueError) and 'policy kwargs' in str(result.exception)


def test_the_synthetic_loop_runs_a_feed_forward_agent_with_an_rm_of_its_own_memories(tmp_path):
    invoke(train.main, f'--log_dir={tmp_path}', *SMALL_RUN, '--total_steps=128', '--pretrain_percentage=0.5',
           '--reward_learning_frequency=64', '--episode_num=8', '--pair_num=4', '--reward_epochs=2', '--rm_rew_coef=1.0',
           '--rm_own_memories=1', '--kl_coef=0.5', '--int_rew_source=AEGIS')
    zips = glob.glob(os.path.join(tmp_path, '**', 'train_model_step_*.zip'), recursive=True)
    assert len(zips) == 1
    data, params, _ = load_from_zip_file(zips[0], device='cpu')
    assert data['policy_kwargs']['use_policy_rnn'] == 0
    assert not any('policy_rnn' in key for key in params['policy'])
