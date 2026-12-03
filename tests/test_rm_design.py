"""Tests of the reward model's design space: --rm_encoder, --rm_member_data, --rm_loss and --rm_update."""
import ast
import itertools
import pickle
import re
import types
from pathlib import Path

import numpy as np
import pytest
import torch as th
import yaml
from click.testing import CliRunner
from gymnasium import spaces
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.save_util import load_from_zip_file
from stable_baselines3.common.vec_env import DummyVecEnv, VecTransposeImage
from torch import nn

from src.algo.algo_utils import check_rm_build, rm_design_of
from src.algo.common_models.cnns import BatchNormCnnFeaturesExtractor
from src.algo.common_models.mlp_extractors import MlpFeaturesExtractor
from src.algo.ppo_model import PPOModel
from src.algo.reward_models.mlp_ensemble import MLPEnsemble, RM_ENCODERS, RM_LOSSES, RM_MEMBER_DATA, RM_UPDATES
from src.algo.reward_models.rm_trainer import RewardModelTrainer, check_rm_design, check_synthetic_options, design_flags
from src.utils.enum_types import EnvSrc, ModelType, NormType
from src.utils.loggers import StatisticsLogger
from tests.common import FEATURES_DIM, make_minigrid_env, make_policy_kwargs
from tests.test_pipeline import add_episodes, write_labels, write_trajectories
from tests.test_ppo import make_trainer as make_ppo_trainer, N_STEPS
from tests.test_sac import make_trainer as make_sac_trainer

DEFAULT_DESIGN = ("shared", "same", "mean_return", "joint")
VALID_DESIGNS = [design for design in itertools.product(RM_ENCODERS, RM_MEMBER_DATA, RM_LOSSES, RM_UPDATES)
                 if design[2] != "mean_return" or design[1:] == ("same", "mean_return", "joint")]
B_PREF = ("none", "shuffled", "member_sum", "joint")


def design_id(design):
    return "-".join(design)


def design_config(design=DEFAULT_DESIGN, **options):
    config = dict(rm_encoder=design[0], rm_member_data=design[1], rm_loss=design[2], rm_update=design[3],
                  rm_member_loss=0, rm_init_from_rl="none", rm_transition=0, rm_own_memories=0,
                  env_source=EnvSrc.MiniGrid)
    return types.SimpleNamespace(**{**config, **options})


def make_design_trainer(design=DEFAULT_DESIGN, ensemble_size=3, n_envs=1, rm_kwargs=None, rm_init_from_rl="none",
                        synthetic=False, env=None, **trainer_kwargs):
    """A trainer whose reward model has the policy kwargs that the scripts give a design (`rm_design_of`)."""
    env = env if env is not None else VecTransposeImage(make_minigrid_env(n_envs=n_envs))
    rl_policy = PPOModel(env.observation_space, env.action_space, lambda _: 3e-4,
                         **make_policy_kwargs(ModelType.NoModel, n_envs=env.num_envs))
    rm_policy_kwargs = dict(
        optimizer_kwargs=dict(eps=1e-5), model_cnn_features_extractor_class=BatchNormCnnFeaturesExtractor,
        model_cnn_features_extractor_kwargs=dict(features_dim=FEATURES_DIM, activation_fn=nn.ReLU, model_type=0),
        model_features_dim=FEATURES_DIM, model_latents_dim=32, use_model_rnn=1, ensemble_size=ensemble_size,
        **rm_design_of(design_config(design)),
    )
    rm_policy_kwargs.update(rm_kwargs or {})
    th.manual_seed(0)
    trainer = RewardModelTrainer(policy=MLPEnsemble, env=env, rl_policy=rl_policy, preference_buffer_capacity=20,
                                 policy_kwargs=rm_policy_kwargs, rm_init_from_rl=rm_init_from_rl,
                                 _init_setup_model=False, **trainer_kwargs)
    rl_policy.to(trainer.device)
    if synthetic:
        trainer._setup_model()
        trainer.add_rl_policy_models(rl_policy=rl_policy)
        return trainer
    trainer.n_envs = 1
    trainer.synthetic_teacher = False
    trainer._setup_model()
    return trainer


def prepare_pairs(trainer, n_pairs=6, seed=0, lengths=(3, 4, 2, 5, 6, 3, 2, 4)):
    """Labelled pairs of random episodes, also used as validation pairs."""
    buffer = trainer.preference_buffer
    add_episodes(buffer, lengths)
    buffer.separate_episodes()
    rng = np.random.default_rng(seed)
    buffer.observations[:] = rng.integers(0, 11, size=buffer.observations.shape)
    buffer.new_observations[:] = rng.integers(0, 11, size=buffer.new_observations.shape)
    buffer.actions[:] = rng.integers(0, trainer.action_space.n, size=buffer.actions.shape)
    buffer.last_policy_mems[:] = rng.normal(size=buffer.last_policy_mems.shape)
    pairs = np.array(list(itertools.combinations(range(len(lengths)), 2))[:n_pairs])
    labels = rng.integers(0, 2, size=len(pairs)).astype(np.float32)
    buffer.prepare_pair_data(pairs, pair_labels=labels, pair_mask=np.ones(len(pairs), dtype=bool))
    trainer.val_buffer = buffer
    return buffer


def rm_inputs(trainer, n=6, seed=0):
    rng = np.random.default_rng(seed)
    obs = th.as_tensor(rng.integers(0, 10, (n, 3, 7, 7)), dtype=th.float32, device=trainer.device)
    mems = th.as_tensor(rng.normal(size=(n, 1, FEATURES_DIM)), dtype=th.float32, device=trainer.device)
    acts = th.as_tensor(rng.integers(0, trainer.action_space.n, n), dtype=th.int64, device=trainer.device)
    return obs, mems, acts


def clone_state(policy):
    return {key: value.detach().clone() for key, value in policy.state_dict().items()}


def spy_on(obj, name, record):
    method = getattr(obj, name)

    def spy(*args, **kwargs):
        record(*args, **kwargs)
        return method(*args, **kwargs)
    setattr(obj, name, spy)


# ----------------------------------------------------------------------------------------------------
# The options and the refused designs
# ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("script", ["train", "train_rm"])
def test_scripts_expose_the_design_off_by_default(script):
    module = __import__(f"src.{script}", fromlist=["main"])
    defaults = {p.name: p.default for p in module.main.params}
    assert (defaults['rm_encoder'], defaults['rm_member_data'], defaults['rm_loss'], defaults['rm_update']) == \
        DEFAULT_DESIGN and defaults['rm_member_loss'] == 0


def test_the_default_design_adds_no_policy_kwargs():
    # SB3 compares the stored policy kwargs on load: they must stay those of the reward models saved so far
    assert rm_design_of(design_config()) == {}


def test_the_member_loss_alias_keeps_the_saved_kwargs_of_its_reward_models():
    assert rm_design_of(design_config(rm_member_loss=1)) == {'member_loss': True}
    assert rm_design_of(design_config(("shared", "same", "member_mean", "joint"))) == {'member_loss': True}
    assert rm_design_of(design_config(("shared", "same", "member_sum", "joint"))) == \
        {'member_loss': True, 'member_sum': True}


def bad_design(**kwargs):
    return kwargs


BAD_DESIGNS = [
    (bad_design(rm_member_data="shuffled"), "rm_member_data"),
    (bad_design(rm_member_data="bootstrap"), "rm_member_data"),
    (bad_design(rm_update="sequential"), "rm_update"),
    (bad_design(rm_update="sequential_random"), "rm_update"),
    (bad_design(rm_encoder="none", rm_loss="member_mean", rm_init_from_rl="policy"), "rm_init_from_rl"),
    (bad_design(rm_encoder="none", rm_init_from_rl="value"), "rm_init_from_rl"),
    (bad_design(rm_encoder="none", rm_transition=True), "rm_transition"),
    (bad_design(rm_encoder="none", rm_own_memories=True), "rm_own_memories"),
]


@pytest.mark.parametrize("design, match", BAD_DESIGNS)
def test_bad_designs_are_refused(design, match):
    with pytest.raises(ValueError, match=match):
        check_rm_design(**design)


@pytest.mark.parametrize("design", [dict(encoder="nope"), dict(member_data="nope"), dict(member_update="nope"),
                                    dict(member_data="shuffled"), dict(member_update="sequential"),
                                    dict(encoder="none", transition=True), dict(encoder="none", own_memories=True)])
def test_the_reward_model_refuses_them_too(design):
    env = VecTransposeImage(make_minigrid_env(n_envs=1))
    try:
        with pytest.raises(ValueError):
            MLPEnsemble(env.observation_space, env.action_space, optimizer_kwargs=dict(eps=1e-5), use_model_rnn=1,
                        model_cnn_features_extractor_class=BatchNormCnnFeaturesExtractor,
                        model_cnn_features_extractor_kwargs=dict(features_dim=FEATURES_DIM, activation_fn=nn.ReLU,
                                                                 model_type=0),
                        model_features_dim=FEATURES_DIM, **design)
    finally:
        env.close()


@pytest.mark.parametrize("script", ["train", "train_rm"])
def test_the_help_says_how_much_of_christiano_et_al_bootstrap_is(script):
    module = __import__(f"src.{script}", fromlist=["main"])
    text = next(option.help for option in module.main.params if option.name == "rm_member_data")
    assert "the data sampling of Christiano et al.; only that" in text and "--rm_encoder=separate or none" in text


def test_the_refusal_of_no_encoder_says_to_drop_what_it_cannot_carry():
    with pytest.raises(ValueError, match="Drop them, or use another --rm_encoder"):
        check_rm_design("none", "same", "mean_return", "joint", rm_own_memories=True)


def test_no_encoder_warns_on_atari():
    with pytest.warns(UserWarning, match="flattens"):
        check_rm_design("none", atari=True)
    check_rm_design("separate", atari=True)
    check_rm_design("none", atari=False)


def test_separate_copies_of_the_rl_agent_encoder_warn():
    with pytest.warns(UserWarning, match="frozen copies"):
        check_rm_design("separate", rm_init_from_rl="policy")
    check_rm_design("separate")
    check_rm_design("shared", rm_init_from_rl="policy")


def cli_options(design):
    names = dict(rm_encoder="--rm_encoder", rm_member_data="--rm_member_data", rm_loss="--rm_loss",
                 rm_update="--rm_update", rm_init_from_rl="--rm_init_from_rl", rm_transition="--rm_transition",
                 rm_own_memories="--rm_own_memories")
    return [f"{names[key]}={int(value) if isinstance(value, bool) else value}" for key, value in design.items()]


class EnvsBuilt(Exception):
    pass


class NoAgent:
    # In place of a trainer class, to stop a script where it would build the agent
    pass


def run_script(script, tmp_path, monkeypatch, *options):
    # A script's command line, which stops at the envs, the first thing it builds
    module = __import__(f"src.{script}", fromlist=["main"])

    def no_envs(*args, **kwargs):
        raise EnvsBuilt()
    monkeypatch.setattr(module.TrainingConfig, "get_venv", no_envs)
    return CliRunner().invoke(module.main, [
        f"--log_dir={tmp_path}", "--env_source=minigrid", "--game_name=Empty-5x5", "--num_processes=2", "--n_steps=16",
        "--batch_size=32", "--total_steps=128", "--pretrain_percentage=0.5", "--reward_learning_frequency=-1",
        "--features_dim=32", "--model_features_dim=32", "--preference_buffer_capacity=20", *options])


@pytest.mark.parametrize("script", ["train", "train_rm"])
@pytest.mark.parametrize("design, match", BAD_DESIGNS)
def test_bad_designs_stop_the_scripts_before_any_training(script, design, match, tmp_path, monkeypatch):
    result = run_script(script, tmp_path, monkeypatch, *cli_options(design))
    assert result.exit_code != 0 and isinstance(result.exception, ValueError), result.output
    assert match in str(result.exception)


@pytest.mark.parametrize("script", ["train", "train_rm"])
@pytest.mark.parametrize("loss", ["mean_return", "member_sum"])
def test_the_member_loss_alias_conflicts_with_another_explicit_loss(script, loss, tmp_path, monkeypatch):
    result = run_script(script, tmp_path, monkeypatch, "--rm_member_loss=1", f"--rm_loss={loss}")
    assert result.exit_code != 0 and isinstance(result.exception, ValueError)
    assert "conflicts" in str(result.exception)


@pytest.mark.parametrize("script", ["train", "train_rm"])
@pytest.mark.parametrize("options", [("--rm_member_loss=1",), ("--rm_member_loss=1", "--rm_loss=member_mean")])
def test_the_member_loss_alias_goes_through(script, options, tmp_path, monkeypatch):
    module = __import__(f"src.{script}", fromlist=["main"])
    seen = []
    design_of = module.rm_design_of

    def spy(config):
        design = design_of(config)
        seen.append((config.rm_loss, design))
        return design
    monkeypatch.setattr(module, "rm_design_of", spy)
    result = run_script(script, tmp_path, monkeypatch, *options)
    assert isinstance(result.exception, EnvsBuilt)
    assert seen == [("member_mean", {'member_loss': True})]


# ----------------------------------------------------------------------------------------------------
# What only shows on building the reward model, stopped before the training
# ----------------------------------------------------------------------------------------------------

IMAGES = spaces.Box(0, 255, (3, 7, 7), dtype=np.uint8)
VECTORS = spaces.Box(-1.0, 1.0, (4,), dtype=np.float32)
DISCRETE = spaces.Discrete(7)
OTHER_ACTIONS = spaces.MultiDiscrete([3, 3])  # neither discrete nor continuous (Box): no agent or reward model takes them


def build_config(**options):
    # The networks of the agent and of the reward model match here, at the sizes every reward learning run has
    config = dict(algo='ppo', rm_encoder='shared', rm_own_memories=0, rm_init_from_rl='none', use_model_rnn=1,
                  use_policy_rnn=1, features_dim=64, model_features_dim=64, latents_dim=256, model_latents_dim=256,
                  policy_mlp_layers=1, model_mlp_layers=1, policy_mlp_norm=NormType.BatchNorm,
                  model_mlp_norm=NormType.BatchNorm, policy_cnn_type=0, model_cnn_type=0,
                  policy_cnn_norm=NormType.BatchNorm, model_cnn_norm=NormType.BatchNorm,
                  policy_gru_norm=NormType.NoNorm, model_gru_norm=NormType.NoNorm)
    return types.SimpleNamespace(**{**config, **options})


REFUSED_BUILDS = [
    pytest.param(dict(rm_encoder='none'), VECTORS, OTHER_ACTIONS, ValueError, "discrete or continuous",
                 id="none-other-actions"),
    pytest.param(dict(), IMAGES, OTHER_ACTIONS, ValueError, "discrete or continuous", id="shared-other-actions"),
    pytest.param(dict(algo='sac', rm_own_memories=1), IMAGES, DISCRETE, NotImplementedError,
                 "drop --rm_own_memories=1", id="sac-own-memories"),
    pytest.param(dict(algo='sac', rm_own_memories=1, rm_encoder='separate'), IMAGES, DISCRETE, NotImplementedError,
                 "drop --rm_own_memories=1", id="sac-separate-own-memories"),
    pytest.param(dict(rm_own_memories=1, use_model_rnn=0), IMAGES, DISCRETE, ValueError,
                 "needs the reward model's GRU", id="own-memories-without-gru"),
    pytest.param(dict(rm_init_from_rl='policy', use_model_rnn=0), IMAGES, DISCRETE, ValueError,
                 "needs --use_model_rnn=1", id="init-without-gru"),
    pytest.param(dict(rm_init_from_rl='value', rm_encoder='separate', use_model_rnn=0), IMAGES, DISCRETE, ValueError,
                 "needs --use_model_rnn=1", id="init-separate-without-gru"),
    pytest.param(dict(rm_init_from_rl='policy', model_features_dim=128), IMAGES, DISCRETE, ValueError,
                 "--features_dim=64 and --model_features_dim=128", id="init-features"),
    pytest.param(dict(rm_init_from_rl='policy', model_latents_dim=128), IMAGES, DISCRETE, ValueError,
                 "--latents_dim=256 and --model_latents_dim=128", id="init-latents"),
    pytest.param(dict(rm_init_from_rl='value', model_mlp_layers=2), IMAGES, DISCRETE, ValueError,
                 "--policy_mlp_layers=1 and --model_mlp_layers=2", id="init-layers"),
    pytest.param(dict(rm_init_from_rl='value', model_mlp_norm=NormType.NoNorm), IMAGES, DISCRETE, ValueError,
                 "--policy_mlp_norm=BatchNorm and --model_mlp_norm=NoNorm", id="init-mlp-norm"),
    pytest.param(dict(rm_init_from_rl='policy', model_cnn_norm=NormType.LayerNorm), IMAGES, DISCRETE, ValueError,
                 "--policy_cnn_norm=BatchNorm and --model_cnn_norm=LayerNorm", id="init-cnn-norm"),
    pytest.param(dict(rm_init_from_rl='policy', model_cnn_type=1), IMAGES, DISCRETE, ValueError,
                 "--policy_cnn_type=0 and --model_cnn_type=1", id="init-cnn-type"),
    pytest.param(dict(rm_init_from_rl='policy', model_gru_norm=NormType.LayerNorm), IMAGES, DISCRETE, ValueError,
                 "--policy_gru_norm=NoNorm and --model_gru_norm=LayerNorm", id="init-gru-norm"),
    pytest.param(dict(rm_encoder='separate', model_features_dim=128), IMAGES, DISCRETE, ValueError,
                 "--features_dim (64) and --model_features_dim (128) must match", id="separate-memories"),
    pytest.param(dict(model_features_dim=128), IMAGES, DISCRETE, ValueError,
                 "--features_dim (64) and --model_features_dim (128) must match", id="shared-memories"),
]


@pytest.mark.parametrize("options, observations, actions, error, match", REFUSED_BUILDS)
def test_builds_that_would_crash_are_refused(options, observations, actions, error, match):
    with pytest.raises(error, match=re.escape(match)):
        check_rm_build(build_config(**options), observations, actions)


@pytest.mark.parametrize("options, observations", [
    pytest.param(dict(), IMAGES, id="default"),
    pytest.param(dict(rm_encoder='none'), VECTORS, id="none-vectors"),
    pytest.param(dict(), VECTORS, id="shared-vectors"),
    pytest.param(dict(rm_encoder='separate'), VECTORS, id="separate-vectors"),
    pytest.param(dict(rm_encoder='none', model_features_dim=128), IMAGES, id="none-reads-no-memories"),
    pytest.param(dict(rm_encoder='separate'), IMAGES, id="separate"),
    pytest.param(dict(rm_encoder='separate', model_features_dim=128, use_model_rnn=0), IMAGES, id="separate-no-gru"),
    pytest.param(dict(rm_encoder='separate', model_features_dim=128, rm_own_memories=1), IMAGES, id="separate-own"),
    pytest.param(dict(rm_own_memories=1, model_features_dim=128), IMAGES, id="shared-own"),
    pytest.param(dict(algo='sac'), IMAGES, id="sac"),
    pytest.param(dict(rm_init_from_rl='policy'), IMAGES, id="init"),
    pytest.param(dict(rm_init_from_rl='value', rm_encoder='separate'), IMAGES, id="init-separate"),
    pytest.param(dict(rm_init_from_rl='policy', policy_mlp_layers=2, model_mlp_layers=2), IMAGES, id="init-2-layers"),
    pytest.param(dict(rm_init_from_rl='policy', policy_mlp_norm=NormType.NoNorm, model_mlp_norm=NormType.NoNorm),
                 IMAGES, id="init-no-norm"),
    pytest.param(dict(rm_init_from_rl='policy', policy_gru_norm=NormType.LayerNorm,
                      model_gru_norm=NormType.LayerNorm), IMAGES, id="init-gru-norm"),
    pytest.param(dict(rm_init_from_rl='policy', use_policy_rnn=0, use_model_rnn=0), IMAGES, id="init-without-grus"),
    pytest.param(dict(rm_init_from_rl='policy', use_policy_rnn=0, use_model_rnn=0, model_gru_norm=NormType.LayerNorm),
                 IMAGES, id="init-without-grus-has-no-gru-norm"),
])
def test_builds_that_work_are_not_refused(options, observations):
    check_rm_build(build_config(**options), observations, DISCRETE)


@pytest.mark.parametrize("rm_kwargs", [
    pytest.param(dict(model_latents_dim=16), id="latents"),
    pytest.param(dict(model_mlp_layers=2), id="layers"),
    pytest.param(dict(model_mlp_norm=NormType.NoNorm), id="mlp-norm"),
    pytest.param(dict(model_gru_norm=NormType.LayerNorm), id="gru-norm"),
    pytest.param(dict(model_features_dim=FEATURES_DIM * 2), id="features"),
    pytest.param(dict(use_model_rnn=0), id="no-gru"),
])
@pytest.mark.parametrize("source", ["policy", "value"])
def test_what_is_refused_of_starting_from_the_agent_does_crash(rm_kwargs, source):
    with pytest.raises((ValueError, RuntimeError)):
        make_design_trainer(rm_kwargs=rm_kwargs, rm_init_from_rl=source)


def run_on_vectors(module, tmp_path, monkeypatch, agent, *options, action_space=DISCRETE):
    # A script's command line on an env of vector observations, up to where it would build `agent`
    monkeypatch.setattr(module.TrainingConfig, "get_venv",
                        lambda *args, **kwargs: types.SimpleNamespace(observation_space=VECTORS,
                                                                      action_space=action_space))
    monkeypatch.setattr(module, "get_algo_classes", lambda algo: (None, agent))
    return CliRunner().invoke(module.main, [
        f"--log_dir={tmp_path}", "--env_source=minigrid", "--game_name=Empty-5x5", "--num_processes=2", "--n_steps=16",
        "--batch_size=32", "--total_steps=128", "--pretrain_percentage=0.5", "--features_dim=32",
        "--model_features_dim=32", "--preference_buffer_capacity=20", *options])


def test_the_synthetic_loop_stops_a_build_before_the_pretraining(tmp_path, monkeypatch):
    result = run_on_vectors(__import__("src.train", fromlist=["main"]), tmp_path, monkeypatch, NoAgent,
                            "--reward_learning_frequency=16", "--episode_num=8", action_space=OTHER_ACTIONS)
    assert isinstance(result.exception, ValueError) and "discrete or continuous" in str(result.exception), \
        result.exception


def test_train_rm_stops_a_build_after_loading_the_agent(tmp_path, monkeypatch):
    class Agent(NoAgent):
        @classmethod
        def load(cls, **kwargs):
            return cls()

        def train_mode(self):
            pass
    run_dir = tmp_path / "MiniGrid-Empty-5x5-v0" / "PPO" / "NoModel" / "test" / "0"
    run_dir.mkdir(parents=True)
    (run_dir / "pretrain_model_64").touch()
    result = run_on_vectors(__import__("src.train_rm", fromlist=["main"]), tmp_path, monkeypatch, Agent,
                            "--reward_learning_frequency=-1", "--curr_iter=0", action_space=OTHER_ACTIONS)
    assert isinstance(result.exception, ValueError) and "discrete or continuous" in str(result.exception), \
        result.exception


def test_the_pretraining_of_the_human_pipeline_ends_before_the_reward_model(tmp_path, monkeypatch):
    # It builds none, so nothing is refused here: what the later steps need is theirs to check
    class Pretrained(Exception):
        pass

    class Agent(NoAgent):
        def __init__(self, **kwargs):
            raise Pretrained()
    result = run_on_vectors(__import__("src.train", fromlist=["main"]), tmp_path, monkeypatch, Agent,
                            "--reward_learning_frequency=-1")
    assert isinstance(result.exception, Pretrained), result.exception


def run_config_of(tmp_path, script):
    return yaml.safe_load(next(tmp_path.rglob(f"run_config_{script}_iter*.yaml")).read_text())


@pytest.mark.parametrize("script", ["train", "train_rm"])
def test_the_run_config_has_the_loss_that_runs(script, tmp_path, monkeypatch):
    result = run_script(script, tmp_path, monkeypatch, "--rm_member_loss=1")
    assert isinstance(result.exception, EnvsBuilt)
    options = run_config_of(tmp_path, script)
    assert (options['rm_member_loss'], options['rm_loss']) == (1, 'member_mean')


@pytest.mark.parametrize("script", ["train", "train_rm"])
def test_the_run_config_can_be_replayed(script, tmp_path, monkeypatch):
    run_script(script, tmp_path / "first", monkeypatch, "--rm_member_loss=1")
    options = run_config_of(tmp_path / "first", script)
    result = run_script(script, tmp_path / "again", monkeypatch, f"--rm_member_loss={options['rm_member_loss']}",
                        f"--rm_loss={options['rm_loss']}")
    assert isinstance(result.exception, EnvsBuilt), result.output


@pytest.mark.parametrize("script", ["train", "train_rm"])
def test_the_run_config_of_the_default_design_keeps_its_loss(script, tmp_path, monkeypatch):
    run_script(script, tmp_path, monkeypatch)
    options = run_config_of(tmp_path, script)
    assert (options['rm_member_loss'], options['rm_loss']) == (0, 'mean_return')


@pytest.mark.parametrize("script", ["train", "train_rm"])
@pytest.mark.parametrize("options", [["--rm_member_data=shuffled"], ["--rm_member_loss=1", "--rm_loss=member_sum"]])
def test_a_refused_design_leaves_nothing(script, options, tmp_path, monkeypatch):
    result = run_script(script, tmp_path, monkeypatch, *options)
    assert isinstance(result.exception, ValueError)
    assert not list(tmp_path.iterdir())  # Not even the logs


@pytest.mark.parametrize("script", ["train", "train_rm"])
def test_a_refused_design_leaves_the_record_of_a_valid_run(script, tmp_path, monkeypatch):
    run_script(script, tmp_path, monkeypatch, "--rm_member_loss=1")
    record = run_config_of(tmp_path, script)
    run_script(script, tmp_path, monkeypatch, "--rm_member_data=shuffled")
    assert run_config_of(tmp_path, script) == record


@pytest.mark.parametrize("script", ["generate_trajectories", "generate_trajectories_pixel", "video_pipeline"])
def test_the_scripts_that_do_not_build_the_reward_model_stay_out_of_it(script):
    # They share no option of the design, and need none: their source never reaches the reward model's classes
    source = Path(__file__).parent.parent / "src" / f"{script}.py"
    names = {node.id if isinstance(node, ast.Name) else node.attr for node in ast.walk(ast.parse(source.read_text()))
             if isinstance(node, (ast.Name, ast.Attribute))}
    assert not names & {"MLPEnsemble", "RewardModelTrainer"}


# ----------------------------------------------------------------------------------------------------
# Every design trains
# ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("design", VALID_DESIGNS, ids=design_id)
def test_every_valid_design_builds_and_trains(design):
    trainer = make_design_trainer(design, reward_epochs=2, reward_batch_size=4)
    try:
        prepare_pairs(trainer)
        before = clone_state(trainer.policy)
        epochs, best_val_loss = trainer.train(timestep_log=0)
        assert epochs == 2 and np.isfinite(best_val_loss)
        stats = trainer.training_stats.data
        assert len(stats['rew_model_loss']) == 2  # 6 pairs in batches of 4
        assert all(len(stats[f'rew_model_loss_member_{k}']) == 2 for k in range(3))
        assert len(stats['rew_model_diversity']) == 2 and np.isfinite(stats['rew_model_diversity']).all()
        state = trainer.policy.state_dict()
        for k in range(3):
            assert any(not th.equal(before[key], state[key]) for key in state if key.startswith(f'ensemble_nn.{k}.'))
        obs, mems, acts = rm_inputs(trainer)
        with th.no_grad():
            r_hat, disagreement = trainer.policy.r_hat(obs, acts, mems, get_disagreement=True)
        assert r_hat.shape == (6,) and disagreement.shape == (6, 1) and th.isfinite(r_hat).all()
    finally:
        trainer.env.close()


@pytest.mark.parametrize("own_memories, transition", [(True, False), (False, True), (True, True)])
@pytest.mark.parametrize("design", [("separate", "same", "mean_return", "joint"),
                                    ("separate", "bootstrap", "member_mean", "joint"),
                                    ("separate", "shuffled", "member_sum", "sequential"),
                                    ("shared", "shuffled", "member_sum", "sequential_random")], ids=design_id)
def test_the_designs_train_with_own_memories_and_transitions(design, own_memories, transition):
    rm_kwargs = dict(own_memories=own_memories, transition=transition)
    trainer = make_design_trainer(design, rm_kwargs=rm_kwargs, reward_epochs=2, reward_batch_size=4)
    try:
        prepare_pairs(trainer)
        assert np.isfinite(trainer.train(timestep_log=0)[1])
    finally:
        trainer.env.close()


@pytest.mark.parametrize("encoder", ["shared", "separate", "none"])
def test_member_sum_gradients_are_k_times_those_of_member_mean(encoder, monkeypatch):
    # (TF32 convolutions on Ampere+ GPUs round well above the 1e-5 tolerance)
    monkeypatch.setattr(th.backends.cudnn, "allow_tf32", False)
    design = (encoder, "same", "member_sum", "joint")
    trainer = make_design_trainer(design, rm_kwargs=dict(max_grad_norm=float("inf")))
    try:
        buffer = prepare_pairs(trainer)
        batch = next(buffer.get(6, shuffle=False))
        policy = trainer.policy
        policy.model_optimizer.step = lambda: None  # (the gradients stay, the weights too)
        policy.train()

        def gradients(member_sum):
            policy.member_sum = member_sum
            policy.optimize(batch, StatisticsLogger(mode='train'))
            return {name: param.grad.clone() for name, param in policy.named_parameters() if param.grad is not None}
        mean_gradients, sum_gradients = gradients(False), gradients(True)
        assert mean_gradients.keys() == sum_gradients.keys() and len(mean_gradients) > 0
        for name, gradient in mean_gradients.items():
            # (float32: the biases after a normalisation layer have gradients of about 1e-6 that are only rounding)
            th.testing.assert_close(sum_gradients[name], 3 * gradient, msg=name, rtol=1e-5, atol=1e-5)
    finally:
        trainer.env.close()


def test_the_validation_loss_follows_the_training_loss():
    trainer = make_design_trainer(("shared", "same", "member_sum", "joint"))
    try:
        buffer = prepare_pairs(trainer)
        batch = next(buffer.get(6, shuffle=False))
        trainer.policy.eval()
        loss, per_member, _ = trainer.policy.evaluate(batch)
        th.testing.assert_close(loss, per_member.sum())
    finally:
        trainer.env.close()


# ----------------------------------------------------------------------------------------------------
# --rm_update
# ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("sequential", ["sequential", "sequential_random"])
@pytest.mark.parametrize("member_data", ["same", "shuffled"])
@pytest.mark.parametrize("encoder", ["separate", "none"])
def test_sequential_updates_of_independent_members_equal_the_joint_one(encoder, member_data, sequential):
    # Without clipping or anything shared, a member's step does not depend on the others': the order is of no consequence
    joint = make_design_trainer((encoder, member_data, "member_sum", "joint"),
                                rm_kwargs=dict(max_grad_norm=float("inf")), reward_epochs=3, reward_batch_size=4)
    other = make_design_trainer((encoder, member_data, "member_sum", sequential),
                                rm_kwargs=dict(max_grad_norm=float("inf")), reward_epochs=3, reward_batch_size=4)
    try:
        for trainer in (joint, other):
            prepare_pairs(trainer)
        other.policy.load_state_dict(joint.policy.state_dict())
        start = clone_state(joint.policy)
        # (the random order from a generator of its own: both trainers must draw the same batches)
        orders = np.random.default_rng(1)
        if sequential == "sequential_random":
            other.policy._update_order = lambda: orders.permutation(3).tolist()
        for trainer in (joint, other):
            np.random.seed(0)
            trainer.train(timestep_log=0)
        state = other.policy.state_dict()
        for key, value in joint.policy.state_dict().items():
            th.testing.assert_close(state[key].float(), value.float(), msg=key, rtol=1e-5, atol=1e-6)
        assert any(not th.equal(start[key], value) for key, value in state.items())
    finally:
        joint.env.close()
        other.env.close()


def test_sequential_steps_of_a_shared_encoder_differ_from_the_joint_one():
    updated = {}
    for update in ("joint", "sequential"):
        trainer = make_design_trainer(("shared", "same", "member_sum", update),
                                      rm_kwargs=dict(max_grad_norm=float("inf")))
        try:
            buffer = prepare_pairs(trainer)
            trainer.policy.train()
            trainer.policy.optimize(next(buffer.get(6, shuffle=False)), StatisticsLogger(mode='train'))
            updated[update] = clone_state(trainer.policy)
        finally:
            trainer.env.close()
    assert not th.allclose(updated["joint"]["ensemble_nn.1.nn.0.weight"], updated["sequential"]["ensemble_nn.1.nn.0.weight"])


@pytest.mark.parametrize("member_data", ["same", "shuffled"])
def test_each_sequential_member_reads_the_weights_of_the_step_before(member_data):
    trainer = make_design_trainer(("shared", member_data, "member_mean", "sequential"))
    try:
        buffer = prepare_pairs(trainer)
        policy = trainer.policy
        policy.train()
        forwards, steps = [], []
        first_cnn_weight = next(policy.model_cnn_extractor.parameters())
        spy_on(policy, "_member_loss", lambda k, batch: forwards.append((k, first_cnn_weight.detach().clone())))
        heads = [member.nn[0].weight for member in policy.ensemble_nn]

        def step(loss):
            before = [head.detach().clone() for head in heads]
            gradient_step(loss)
            steps.append([not th.equal(head, old) for head, old in zip(heads, before)])
        gradient_step, policy._gradient_step = policy._gradient_step, step
        batches = next(buffer.get_member_batches(6, [np.arange(6)] * 3)) if member_data == "shuffled" \
            else next(buffer.get(6, shuffle=False))
        policy.optimize(batches, StatisticsLogger(mode='train'))
        assert [k for k, _ in forwards] == [0, 1, 2]
        assert steps == [[True, False, False], [False, True, False], [False, False, True]]  # one head at a time
        for (_, weight), (_, next_weight) in zip(forwards[:-1], forwards[1:]):
            assert not th.equal(weight, next_weight)
    finally:
        trainer.env.close()


def test_a_sequential_step_goes_forward_through_its_member_alone():
    # The other members' normalisation layers do not see the batch
    trainer = make_design_trainer(("shared", "same", "member_mean", "sequential"))
    try:
        buffer = prepare_pairs(trainer)
        policy = trainer.policy
        policy.train()
        loss = policy._member_loss(1, next(buffer.get(6, shuffle=False)))
        assert loss.ndim == 0
        batches = {key: value.item() for key, value in policy.state_dict().items()
                   if key.startswith('ensemble_nn.') and key.endswith('num_batches_tracked')}
        assert all(count == (2 if key.startswith('ensemble_nn.1.') else 0) for key, count in batches.items())
    finally:
        trainer.env.close()


@pytest.mark.parametrize("loss, scale", [("member_mean", 1 / 3), ("member_sum", 1.0)])
def test_a_sequential_step_scales_the_member_loss_as_the_joint_objective(loss, scale):
    # (Adam hardly reads the scale of the gradients: the equalities above would not show a wrong one)
    trainer = make_design_trainer(("shared", "same", loss, "sequential"))
    try:
        buffer = prepare_pairs(trainer)
        policy = trainer.policy
        policy.train()
        member_losses, step_losses = [], []
        member_loss = policy._member_loss

        def spy(k, batch):
            value = member_loss(k, batch)
            member_losses.append(value.detach().clone())
            return value
        policy._member_loss = spy
        spy_on(policy, "_gradient_step", lambda value: step_losses.append(value.detach().clone()))
        stats = StatisticsLogger(mode='train')
        policy.optimize(next(buffer.get(6, shuffle=False)), stats)
        assert len(step_losses) == 3
        for value, step in zip(member_losses, step_losses):
            th.testing.assert_close(step, value * scale)
        assert stats.data['rew_model_loss'][0] == pytest.approx(
            sum(value.item() for value in member_losses) * scale, rel=1e-5)
    finally:
        trainer.env.close()


@pytest.mark.parametrize("design", [("shared", "same", "member_mean", "sequential"),
                                    ("separate", "shuffled", "member_sum", "joint")], ids=design_id)
def test_member_wise_training_stays_in_train_mode_and_only_trains_the_statistics_once(design):
    trainer = make_design_trainer(design)
    try:
        buffer = prepare_pairs(trainer)
        policy = trainer.policy
        policy.train()
        batch = next(buffer.get(6, shuffle=False))
        policy.optimize([batch] * 3 if design[1] == "shuffled" else batch, StatisticsLogger(mode='train'))
        assert policy.training and all(module.training for module in policy.modules())
        # Each side once in each head's normalisation layers: the diversity's forward pass leaves them alone
        tracked = {key: value.item() for key, value in policy.state_dict().items()
                   if key.startswith('ensemble_nn.') and key.endswith('num_batches_tracked')}
        assert len(tracked) > 0 and set(tracked.values()) == {2}
    finally:
        trainer.env.close()


@pytest.mark.parametrize("update", ["sequential", "sequential_random"])
def test_the_order_of_the_sequential_updates(update):
    trainer = make_design_trainer(("shared", "same", "member_mean", update), ensemble_size=4, reward_batch_size=2,
                                  reward_epochs=2)
    try:
        prepare_pairs(trainer, n_pairs=12)
        order = []
        spy_on(trainer.policy, "_member_loss", lambda k, batch: order.append(k))
        trainer.train(timestep_log=0)
        orders = [tuple(order[i:i + 4]) for i in range(0, len(order), 4)]
        assert len(orders) == 12 and all(sorted(batch) == [0, 1, 2, 3] for batch in orders)
        if update == "sequential":
            assert set(orders) == {(0, 1, 2, 3)}
        else:
            assert len(set(orders)) > 1
    finally:
        trainer.env.close()


@pytest.mark.parametrize("update, n_steps", [("joint", 1), ("sequential", 3)])
def test_the_gradients_are_clipped_at_each_step(update, n_steps):
    # One norm over all the members in a joint step, over the member (and the shared encoder) in a sequential one
    trainer = make_design_trainer(("shared", "same", "member_mean", update), rm_kwargs=dict(max_grad_norm=1e-3))
    try:
        buffer = prepare_pairs(trainer)
        policy = trainer.policy
        policy.train()
        norms = []

        def step():
            gradients = [p.grad for p in policy.parameters() if p.grad is not None]
            norms.append(th.linalg.vector_norm(th.cat([g.reshape(-1) for g in gradients])).item())
            heads = sum(p.grad is not None for member in policy.ensemble_nn for p in member.nn[0].parameters())
            assert heads == (6 if update == "joint" else 2)  # (weight and bias, of each member or of one)
        policy.model_optimizer.step = step
        policy.optimize(next(buffer.get(6, shuffle=False)), StatisticsLogger(mode='train'))
        assert len(norms) == n_steps and all(norm == pytest.approx(1e-3, rel=1e-3) for norm in norms)
    finally:
        trainer.env.close()


# ----------------------------------------------------------------------------------------------------
# --rm_member_data
# ----------------------------------------------------------------------------------------------------

def member_batches_of_epochs(trainer, epochs=2):
    """The pair positions of each batch of each member over `train` (the members' batches come in turn)."""
    seen = []
    buffer = trainer.preference_buffer
    get_samples = buffer._get_samples
    spy_on(buffer, "_get_samples", lambda batch_inds: seen.append(np.asarray(batch_inds)))
    trainer.reward_epochs = epochs
    trainer.train(timestep_log=0)
    buffer._get_samples = get_samples
    return [batch.tolist() for batch in seen]


def test_shuffled_members_see_every_pair_once_per_epoch_each_in_its_own_order():
    trainer = make_design_trainer(("shared", "shuffled", "member_mean", "joint"), ensemble_size=3, reward_batch_size=4)
    try:
        prepare_pairs(trainer, n_pairs=12)
        trainer.val_buffer = make_validation_stub()
        batches = member_batches_of_epochs(trainer, epochs=2)
        assert len(batches) == 2 * 3 * 3  # epochs x batches x members
        orders = [[[pair for step in range(3) for pair in batches[epoch * 9 + step * 3 + member]]
                   for member in range(3)] for epoch in range(2)]
        for epoch in orders:
            assert all(sorted(member) == list(range(12)) for member in epoch)
            assert len({tuple(member) for member in epoch}) == 3
        assert orders[0][0] != orders[1][0]  # A new order at each epoch
    finally:
        trainer.env.close()


def make_validation_stub():
    # No validation pairs: nothing of `_get_samples` comes from validation
    return types.SimpleNamespace(num_pairs=0)


def test_bootstrap_datasets_have_d_entries_drawn_with_replacement_and_differ_across_members():
    trainer = make_design_trainer(("shared", "bootstrap", "member_mean", "joint"), ensemble_size=3)
    try:
        trainer.preference_buffer.labels_array = np.zeros(200)
        np.random.seed(0)
        datasets = trainer._member_datasets()
        assert len(datasets) == 3 and all(len(dataset) == 200 for dataset in datasets)
        assert all(dataset.min() >= 0 and dataset.max() < 200 for dataset in datasets)
        assert all(len(np.unique(dataset)) < 200 for dataset in datasets)  # (about 63% distinct)
        assert all(not np.array_equal(a, b) for a, b in itertools.combinations(datasets, 2))
    finally:
        trainer.env.close()


def test_bootstrap_datasets_are_drawn_once_per_training_call_and_shuffled_within_it():
    trainer = make_design_trainer(("separate", "bootstrap", "member_mean", "joint"), ensemble_size=2,
                                  reward_batch_size=4)
    try:
        prepare_pairs(trainer, n_pairs=12)
        trainer.val_buffer = make_validation_stub()
        calls = []
        spy_on(trainer, "_member_datasets", lambda: calls.append(1))
        draws = []
        for _ in range(2):  # Two rounds
            batches = member_batches_of_epochs(trainer, epochs=2)
            epochs = [[[pair for step in range(3) for pair in batches[epoch * 6 + step * 2 + member]]
                       for member in range(2)] for epoch in range(2)]
            for member in range(2):
                assert len(epochs[0][member]) == 12
                assert sorted(epochs[0][member]) == sorted(epochs[1][member])  # The same dataset ...
                assert epochs[0][member] != epochs[1][member]  # ... in another order
            draws.append(epochs[0])
        assert len(calls) == 2
        assert sorted(draws[0][0]) != sorted(draws[1][0])  # A new draw per training call
    finally:
        trainer.env.close()


def test_validation_is_one_split_whatever_the_members_train_on():
    trainer = make_design_trainer(("shared", "bootstrap", "member_sum", "sequential"), reward_batch_size=4)
    try:
        prepare_pairs(trainer)
        validation = types.SimpleNamespace(num_pairs=6, get=lambda batch_size, shuffle: pytest.fail("shuffled")
                                           if shuffle else trainer.preference_buffer.get(batch_size, shuffle=False))
        trainer.val_buffer = validation
        trainer.reward_epochs = 1
        trainer.train(timestep_log=0)
    finally:
        trainer.env.close()


def test_the_human_path_keeps_its_split_and_its_rule_for_mirrored_pairs(tmp_path, monkeypatch):
    names = [f"traj00_{i:02d}_00" for i in range(12)]
    write_trajectories(tmp_path, [(name, 3) for name in names])
    unordered = [(i, j) for i in range(12) for j in (i + 1, i + 2) if j < 12][:20]
    rows = [(f"{names[i]}__{names[j]}.mp4", "Left", 0, 0) for i, j in unordered]
    rows += [(f"{names[j]}__{names[i]}.mp4", "Right", 0, 0) for i, j in unordered]
    write_labels(tmp_path, rows)
    splits = {}
    for design in (DEFAULT_DESIGN, ("separate", "bootstrap", "member_sum", "sequential")):
        trainer = make_design_trainer(design, ensemble_size=2)
        try:
            np.random.seed(3)
            train_data, val_data, _, _ = trainer.load_preference_data(str(tmp_path), str(tmp_path))
            splits[design] = (train_data['pair_indices'], val_data['pair_indices'])
            assert not {frozenset(p) for p in train_data['pair_indices'].tolist()} & \
                {frozenset(p) for p in val_data['pair_indices'].tolist()}
        finally:
            trainer.env.close()
    (train1, val1), (train2, val2) = splits.values()
    np.testing.assert_array_equal(train1, train2)
    np.testing.assert_array_equal(val1, val2)


@pytest.mark.parametrize("encoder", RM_ENCODERS)
def test_learn_from_human_trains_each_encoder(encoder, tmp_path):
    write_trajectories(tmp_path, [(f"traj00_{i:02d}_00", 3 + i) for i in range(8)])
    pairs = list(itertools.combinations(range(8), 2))
    write_labels(tmp_path, [(f"traj00_{i:02d}_00__traj00_{j:02d}_00.mp4", ("Left", "Right")[(i + j) % 2], 0, 0)
                            for i, j in pairs])
    trainer = make_design_trainer((encoder, "bootstrap", "member_sum", "sequential_random"), reward_epochs=2)
    try:
        trainer.learn_from_human(data_path=str(tmp_path), preference_path=str(tmp_path), curr_iter=0)
        assert trainer.policy.encoder == encoder and not trainer.policy.training
    finally:
        trainer.env.close()


# ----------------------------------------------------------------------------------------------------
# The defaults draw nothing new
# ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("design, permutations", [
    (DEFAULT_DESIGN, 1), (("shared", "same", "member_mean", "joint"), 1), (("shared", "same", "member_sum", "sequential"), 1),
    (("separate", "same", "member_mean", "joint"), 1), (("none", "same", "mean_return", "joint"), 1),
    (("shared", "shuffled", "member_mean", "joint"), 3)], ids=lambda value: design_id(value) if isinstance(value, tuple) else None)
def test_a_design_draws_only_the_shuffles_it_needs(design, permutations):
    trainer = make_design_trainer(design, reward_epochs=2, reward_batch_size=4)
    try:
        prepare_pairs(trainer)
        np.random.seed(5)
        th.manual_seed(5)
        torch_state = th.get_rng_state()
        trainer.train(timestep_log=0)
        state = np.random.get_state()
        assert th.equal(th.get_rng_state(), torch_state)
        np.random.seed(5)
        for _ in range(2 * permutations):
            np.random.permutation(6)
        expected = np.random.get_state()
        np.testing.assert_array_equal(state[1], expected[1])
        assert state[2] == expected[2]
    finally:
        trainer.env.close()


def test_the_default_design_keeps_its_modules_and_its_saved_data(tmp_path):
    trainer = make_design_trainer()
    try:
        keys = trainer.policy.state_dict().keys()
        assert {key.split('.')[0] for key in keys} == {'model_cnn_extractor', 'ensemble_nn', 'model_rnn_layer_0'}
        trainer.save(str(tmp_path / "reward_model"))
        data, _, _ = load_from_zip_file(str(tmp_path / "reward_model.zip"))
        for name in ("member_sum", "member_data", "member_update", "encoder"):
            assert name not in data and name not in data["policy_kwargs"]
    finally:
        trainer.env.close()


# ----------------------------------------------------------------------------------------------------
# The encoders
# ----------------------------------------------------------------------------------------------------

def test_separate_members_have_their_own_independently_initialised_encoders():
    trainer = make_design_trainer(("separate", "same", "mean_return", "joint"))
    try:
        policy = trainer.policy
        assert len(policy.member_encoders) == 3 and not hasattr(policy, 'model_cnn_extractor')
        cnns = [encoder.cnn.get_parameter('cnn.1.weight') for encoder in policy.member_encoders]  # (the first conv)
        grus = [next(encoder.rnns.parameters()) for encoder in policy.member_encoders]
        assert all(not th.allclose(a, b) for a, b in itertools.combinations(cnns, 2))
        assert all(not th.allclose(a, b) for a, b in itertools.combinations(grus, 2))
        policy_params = {id(param) for param in policy.parameters()}
        assert {id(p) for group in policy.model_optimizer.param_groups for p in group['params']} == policy_params
    finally:
        trainer.env.close()


def test_separate_encoders_go_forward_alone():
    trainer = make_design_trainer(("separate", "same", "member_mean", "joint"))
    try:
        policy = trainer.policy
        policy.eval()
        obs, mems, acts = rm_inputs(trainer)
        with th.no_grad():
            all_members = policy.r_hat_members(obs, acts, mems)
            for k in range(3):
                th.testing.assert_close(policy.r_hat_members(obs, acts, mems, member=k)[0], all_members[k])
            before = all_members.clone()
            for param in policy.member_encoders[1].parameters():
                param.add_(0.1)
            after = policy.r_hat_members(obs, acts, mems)
        assert th.equal(after[0], before[0]) and th.equal(after[2], before[2]) and not th.equal(after[1], before[1])
    finally:
        trainer.env.close()


def test_no_encoder_is_an_mlp_on_the_flattened_observation_and_the_action():
    trainer = make_design_trainer(B_PREF, rm_kwargs=dict(model_mlp_layers=3, model_latents_dim=256))
    try:
        policy = trainer.policy
        assert {key.split('.')[0] for key in policy.state_dict()} == {'ensemble_nn'}
        first = policy.ensemble_nn[0].nn[0]
        assert first.in_features == 3 * 7 * 7 + trainer.action_space.n and first.out_features == 256
        assert sum(isinstance(module, nn.Linear) for module in policy.ensemble_nn[0].nn) == 4
        assert isinstance(policy.ensemble_nn[0].nn[-1], nn.Linear)  # Unsquashed
        policy.eval()
        obs, mems, acts = rm_inputs(trainer)
        with th.no_grad():
            flat = obs.flatten(1) / 255.0  # (as the CNN's input)
            expected = policy.ensemble_nn[2].nn(
                th.cat([flat, nn.functional.one_hot(acts, trainer.action_space.n)], dim=1))
            th.testing.assert_close(policy.r_hat_members(obs, acts, mems)[2], expected)
            # The agent's memories are not read
            th.testing.assert_close(policy.r_hat(obs, acts, mems), policy.r_hat(obs, acts, 100 * mems + 1))
            th.testing.assert_close(policy.r_hat(obs, acts, mems), policy.r_hat(obs, acts))
    finally:
        trainer.env.close()


def test_no_encoder_works_on_vector_observations():
    env = make_vec_env("CartPole-v1", vec_env_cls=DummyVecEnv, n_envs=1, seed=0)
    trainer = None
    try:
        kwargs = make_policy_kwargs(ModelType.NoModel, n_envs=1)
        rl_policy = PPOModel(env.observation_space, env.action_space, lambda _: 3e-4, **kwargs)
        trainer = RewardModelTrainer(
            policy=MLPEnsemble, env=env, rl_policy=rl_policy, preference_buffer_capacity=4, reward_epochs=1,
            policy_kwargs=dict(optimizer_kwargs=dict(eps=1e-5), model_features_dim=FEATURES_DIM, model_latents_dim=32,
                               use_model_rnn=1, ensemble_size=2, encoder="none"))
        policy = trainer.policy
        assert policy.ensemble_nn[0].nn[0].in_features == 4 + 2
        policy.eval()
        with th.no_grad():
            rewards = policy.r_hat(th.zeros(3, 4, device=trainer.device), th.zeros(3, dtype=th.int64, device=trainer.device))
        assert rewards.shape == (3,)
    finally:
        env.close()


@pytest.mark.parametrize("source", ["policy", "value"])
def test_every_separate_encoder_starts_from_the_rl_agent(source):
    separate = make_design_trainer(("separate", "same", "member_mean", "joint"), rm_init_from_rl=source)
    shared = make_design_trainer(("shared", "same", "member_mean", "joint"), rm_init_from_rl=source)
    try:
        shared.rl_policy.load_state_dict(separate.rl_policy.state_dict())
        rl_policy = separate.rl_policy
        with th.no_grad():
            for param in rl_policy.features_extractor.parameters():
                param.add_(0.05)
        for trainer in (shared, separate):
            trainer.rl_policy = rl_policy
            trainer._setup_model()
        policy = separate.policy
        assert policy.encoder_frozen
        for encoder in policy.member_encoders:
            for key, value in rl_policy.features_extractor.state_dict().items():
                th.testing.assert_close(encoder.cnn.state_dict()[key], value, msg=key)
            for rnn, rl_rnn in zip(encoder.rnns, rl_policy.policy_rnns):
                for key, value in rl_rnn.state_dict().items():
                    th.testing.assert_close(rnn.state_dict()[key], value, msg=key)
            assert not any(param.requires_grad for param in encoder.parameters())
            assert not encoder.cnn.training or not policy.training
        # The heads as today: each member's, as with the shared encoder
        for member, shared_member in zip(policy.ensemble_nn, shared.policy.ensemble_nn):
            for key, value in shared_member.state_dict().items():
                th.testing.assert_close(member.state_dict()[key], value, msg=key)
        policy.eval()
        shared.policy.eval()
        obs, mems, acts = rm_inputs(separate)
        with th.no_grad():
            th.testing.assert_close(policy.r_hat(obs, acts, mems), shared.policy.r_hat(obs, acts, mems))

        # In training the encoders stay as they were, the statistics of their normalisation layers too
        before = {key: value.clone() for key, value in policy.member_encoders.state_dict().items()}
        prepare_pairs(separate)
        separate.reward_epochs = 2
        separate.reward_batch_size = 4
        separate.policy.train()
        assert all(not encoder.cnn.training for encoder in policy.member_encoders) and policy.ensemble_nn.training
        separate.train(timestep_log=0)
        for key, value in policy.member_encoders.state_dict().items():
            assert th.equal(value, before[key]), key
    finally:
        separate.env.close()
        shared.env.close()


def test_no_encoder_refuses_to_start_from_the_rl_agent():
    trainer = make_design_trainer(B_PREF)
    try:
        with pytest.raises(ValueError, match="no encoder"):
            trainer.policy.init_from_rl_model(trainer.rl_policy, 'value')
    finally:
        trainer.env.close()


def test_separate_own_memories_are_the_same_in_training_and_rl():
    trainer = make_design_trainer(("separate", "same", "member_mean", "joint"), rm_kwargs=dict(own_memories=True))
    try:
        policy = trainer.policy
        policy.eval()
        obs, _, acts = rm_inputs(trainer, n=7)
        with th.no_grad():
            valid = th.ones(1, len(obs), dtype=th.bool, device=trainer.device)
            mems = policy.rm_memories_of_trajectories(obs[None], valid)
            assert mems.shape == (1, 7, 3, 1, FEATURES_DIM)
            training_rewards = policy.r_hat_members(obs, acts, mems[0]).mean(dim=0).reshape(-1)
            rl_mems, rl_rewards = policy.init_memories(1, trainer.device), []
            assert rl_mems.shape == (1, 3, 1, FEATURES_DIM)
            for t in range(len(obs)):
                next_mems = policy.next_memories(obs[t:t + 1], rl_mems)
                reward, rl_mems = policy.r_hat_and_memories(obs[t:t + 1], acts[t:t + 1], rl_mems)
                th.testing.assert_close(next_mems, rl_mems)
                rl_rewards.append(reward)
            th.testing.assert_close(training_rewards, th.cat(rl_rewards))
            assert not th.allclose(mems[0, -1, 0], mems[0, -1, 1])  # Each member its own
    finally:
        trainer.env.close()


@pytest.mark.parametrize("encoder", ["shared", "separate"])
def test_a_member_alone_returns_what_it_returns_with_the_others(encoder):
    trainer = make_design_trainer((encoder, "same", "member_mean", "joint"), rm_kwargs=dict(own_memories=True))
    try:
        buffer = prepare_pairs(trainer)
        policy = trainer.policy
        policy.eval()
        batch = next(buffer.get(6, shuffle=False))
        with th.no_grad():
            returns1, returns2 = policy.member_returns(batch.data1), policy.member_returns(batch.data2)
            for k in range(3):
                th.testing.assert_close(policy._member_loss(k, batch), nn.functional.binary_cross_entropy_with_logits(
                    returns2[k] - returns1[k], batch.labels), rtol=1e-5, atol=1e-6)
    finally:
        trainer.env.close()


def test_a_separate_transition_member_reads_its_own_cnn():
    trainer = make_design_trainer(("separate", "same", "mean_return", "joint"), rm_kwargs=dict(transition=True))
    try:
        policy = trainer.policy
        policy.eval()
        assert trainer.preference_buffer.with_next_obs
        obs, mems, acts = rm_inputs(trainer)
        next_obs, _, _ = rm_inputs(trainer, seed=1)
        with th.no_grad():
            for member in policy.ensemble_nn:
                member.transition_nn.weight.normal_(0.0, 0.3)
            rewards = policy.r_hat_members(obs, acts, mems, next_obs=next_obs)
            for k, (member, encoder) in enumerate(zip(policy.ensemble_nn, policy.member_encoders)):
                both = th.cat([obs, next_obs], dim=0) / 255.0
                embs = encoder.cnn(both)
                curr_embs, deltas = embs[:6], embs[6:] - embs[:6]
                hidden = encoder.rnns[0](curr_embs, mems[:, 0])
                th.testing.assert_close(rewards[k], member(hidden, acts, deltas))
    finally:
        trainer.env.close()


# ----------------------------------------------------------------------------------------------------
# Saving and loading
# ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("design", [design for design in VALID_DESIGNS if design != DEFAULT_DESIGN], ids=design_id)
def test_a_saved_design_loads_and_gives_the_same_rewards(design, tmp_path):
    trainer = make_design_trainer(design, reward_epochs=1, reward_batch_size=4)
    try:
        prepare_pairs(trainer)
        trainer.train(timestep_log=0)
        trainer.save(str(tmp_path / "reward_model"))
        # As train.py's human branch: with the settings passed again, which SB3 compares with the stored ones
        loaded = RewardModelTrainer.load(str(tmp_path / "reward_model"), env=trainer.env, rl_policy=trainer.rl_policy,
                                         policy_kwargs=trainer.policy_kwargs)
        policy, other = trainer.policy, loaded.policy
        assert (other.encoder, other.member_data, other.member_update) == (design[0], design[1], design[3])
        assert other.member_loss == (design[2] != "mean_return") and other.member_sum == (design[2] == "member_sum")
        policy.eval()
        other.eval()
        assert policy.state_dict().keys() == other.state_dict().keys()
        obs, mems, acts = rm_inputs(trainer)
        with th.no_grad():
            th.testing.assert_close(other.r_hat(obs, acts, mems), policy.r_hat(obs, acts, mems))
    finally:
        trainer.env.close()


def test_a_saved_design_needs_its_settings_passed_again(tmp_path):
    trainer = make_design_trainer(("separate", "bootstrap", "member_sum", "sequential"))
    try:
        trainer.save(str(tmp_path / "reward_model"))
        policy_kwargs = {key: value for key, value in trainer.policy_kwargs.items() if key != "encoder"}
        with pytest.raises(ValueError, match="policy kwargs"):
            RewardModelTrainer.load(str(tmp_path / "reward_model"), env=trainer.env, rl_policy=trainer.rl_policy,
                                    policy_kwargs=policy_kwargs)
    finally:
        trainer.env.close()


def stored_with(design, **rm_kwargs):
    # A saved reward model and its policy kwargs: (trainer, kwargs)
    trainer = make_design_trainer(design, rm_kwargs=rm_kwargs)
    return trainer, dict(trainer.policy_kwargs)


@pytest.mark.parametrize("design, rm_kwargs, flags", [
    (("separate", "same", "member_mean", "joint"), dict(), ["--rm_encoder=separate", "--rm_loss=member_mean"]),
    (("none", "bootstrap", "member_sum", "sequential"), dict(),
     ["--rm_encoder=none", "--rm_member_data=bootstrap", "--rm_loss=member_sum", "--rm_update=sequential"]),
    (("shared", "same", "mean_return", "joint"), dict(own_memories=True), ["--rm_own_memories=1"]),
    (("shared", "same", "mean_return", "joint"), dict(transition=True), ["--rm_transition=1"]),
])
def test_loading_without_the_design_names_the_flags_to_pass(design, rm_kwargs, flags, tmp_path):
    trainer, policy_kwargs = stored_with(design, **rm_kwargs)
    try:
        trainer.save(str(tmp_path / "reward_model"))
        defaults = {key: value for key, value in policy_kwargs.items() if key not in (
            "encoder", "member_data", "member_loss", "member_sum", "member_update", "own_memories", "transition")}
        with pytest.raises(ValueError) as error:
            RewardModelTrainer.load(str(tmp_path / "reward_model"), env=trainer.env, rl_policy=trainer.rl_policy,
                                    policy_kwargs=defaults)
        for flag in flags:
            assert flag in str(error.value)
        assert "Stored kwargs" not in str(error.value)
        assert "Stored kwargs" in str(error.value.__cause__)  # SB3's comparison stays reachable
    finally:
        trainer.env.close()


def test_loading_with_a_design_it_was_not_trained_with_names_its_own(tmp_path):
    trainer, policy_kwargs = stored_with(("shared", "same", "mean_return", "joint"))
    try:
        trainer.save(str(tmp_path / "reward_model"))
        with pytest.raises(ValueError, match="pass --rm_encoder=shared") as error:
            RewardModelTrainer.load(str(tmp_path / "reward_model"), env=trainer.env, rl_policy=trainer.rl_policy,
                                    policy_kwargs=dict(policy_kwargs, encoder="separate"))
        assert "--rm_loss" not in str(error.value)
    finally:
        trainer.env.close()


def test_a_mismatch_outside_the_design_keeps_the_message_of_sb3(tmp_path):
    trainer, policy_kwargs = stored_with(("shared", "same", "mean_return", "joint"))
    try:
        trainer.save(str(tmp_path / "reward_model"))
        with pytest.raises(ValueError, match="Stored kwargs"):
            RewardModelTrainer.load(str(tmp_path / "reward_model"), env=trainer.env, rl_policy=trainer.rl_policy,
                                    policy_kwargs=dict(policy_kwargs, model_latents_dim=7))
    finally:
        trainer.env.close()


def test_the_flags_of_a_design_are_those_of_its_options():
    # Every flag named reaches back the same policy kwargs
    for design in VALID_DESIGNS:
        encoder, member_data, loss, update = design
        flags = design_flags(rm_design_of(design_config(design)))
        assert (flags["--rm_encoder"], flags["--rm_member_data"], flags["--rm_loss"], flags["--rm_update"]) == design


@pytest.mark.parametrize("rm_kwargs", [dict(own_memories=True), dict(transition=True),
                                       dict(own_memories=True, transition=True)])
def test_saved_separate_encoders_with_memories_and_transitions_load(rm_kwargs, tmp_path):
    trainer = make_design_trainer(("separate", "same", "member_mean", "joint"), rm_kwargs=rm_kwargs, reward_epochs=1)
    try:
        prepare_pairs(trainer)
        trainer.train(timestep_log=0)
        trainer.save(str(tmp_path / "reward_model"))
        loaded = RewardModelTrainer.load(str(tmp_path / "reward_model"), env=trainer.env, rl_policy=trainer.rl_policy,
                                         policy_kwargs=trainer.policy_kwargs)
        for (key, value), other in zip(trainer.policy.state_dict().items(), loaded.policy.state_dict().values()):
            assert th.equal(value, other), key
        assert trainer.preference_buffer.with_next_obs == loaded.preference_buffer.with_next_obs
    finally:
        trainer.env.close()


def test_the_script_saves_the_design_with_the_reward_model(tmp_path, monkeypatch):
    from src import train as train_script
    monkeypatch.setattr(train_script.RewardModelTrainer, "learn_from_synthetic", lambda self, **kwargs: None)
    result = CliRunner().invoke(train_script.main, [
        f"--log_dir={tmp_path}", "--env_source=minigrid", "--game_name=Empty-5x5", "--num_processes=2", "--n_steps=16",
        "--batch_size=32", "--total_steps=128", "--pretrain_percentage=0.5", "--reward_learning_frequency=32",
        "--features_dim=32", "--model_features_dim=32", "--latents_dim=32", "--model_latents_dim=32",
        "--preference_buffer_capacity=20", "--episode_num=8", "--rm_encoder=none", "--rm_member_data=shuffled",
        "--rm_loss=member_sum", "--rm_update=sequential_random", "--sampling_strategy=KCenterDisagreement"])
    assert result.exit_code == 0, result.output
    with open(next(tmp_path.rglob("r_model_kwargs.pkl")), "rb") as file:
        policy_kwargs = pickle.load(file)["policy_kwargs"]
    assert policy_kwargs["encoder"] == "none" and policy_kwargs["member_data"] == "shuffled"
    assert policy_kwargs["member_update"] == "sequential_random"
    assert policy_kwargs["member_loss"] and policy_kwargs["member_sum"]


# ----------------------------------------------------------------------------------------------------
# With the synthetic teacher's loop and RL
# ----------------------------------------------------------------------------------------------------

def test_member_sum_counts_as_a_member_loss_for_the_strategies(minigrid_env):
    with pytest.raises(ValueError, match="rm_loss"):
        check_synthetic_options("Disagreement", False)
    check_synthetic_options("Disagreement", True)
    # Also when only member_sum is given: what reads member_loss treats both alike
    env = VecTransposeImage(minigrid_env)
    ensemble = MLPEnsemble(
        env.observation_space, env.action_space, optimizer_kwargs=dict(eps=1e-5), member_sum=True,
        model_cnn_features_extractor_class=BatchNormCnnFeaturesExtractor,
        model_cnn_features_extractor_kwargs=dict(features_dim=FEATURES_DIM, activation_fn=nn.ReLU, model_type=0),
        model_features_dim=FEATURES_DIM)
    assert ensemble.member_loss and ensemble.member_sum


@pytest.mark.parametrize("design, strategy, teacher", [
    (B_PREF, "KCenter", {}),
    (B_PREF, "KCenterDisagreement", dict(teacher_segment_length=4)),
    (B_PREF, "Entropy", {}),
    (("separate", "bootstrap", "member_sum", "joint"), "Disagreement", {}),
    (("shared", "shuffled", "member_sum", "sequential_random"), "KCenterEntropy", {}),
], ids=["none-kcenter", "none-kcenter-states", "none-entropy", "separate-disagreement", "shared-kcenterentropy"])
def test_the_synthetic_loop_trains_a_design_with_each_strategy(design, strategy, teacher, monkeypatch):
    trainer = make_design_trainer(design, ensemble_size=2, n_envs=2, synthetic=True, sampling_strategy=strategy,
                                  query_candidates=2, reward_epochs=1, reward_batch_size=4,
                                  kcenter_features="states" if teacher else "mean")
    try:
        selected = []
        spy_on(trainer, "_query_pairs", lambda n, uniform: selected.append(uniform))
        for init in (True, False):
            trainer.learn_from_synthetic(episode_num=8, pair_num=4, init=init, teacher_config=teacher)
        assert selected == [True, False] and trainer.preference_buffer.num_pairs == 8
    finally:
        trainer.env.close()


def test_the_strategies_read_each_member_of_a_summed_loss(monkeypatch):
    from src.algo.reward_models import rm_trainer as rm_trainer_module
    trainer = make_design_trainer(("shared", "same", "member_sum", "joint"), ensemble_size=2, n_envs=2, synthetic=True,
                                  sampling_strategy="Entropy", query_candidates=3)
    try:
        monkeypatch.setattr(trainer, "train", lambda timestep_log: (1, 0.0))
        trainer.learn_from_synthetic(episode_num=8, pair_num=6)
        scores = {}
        select = rm_trainer_module.select_pairs

        def spy(name, candidates, n, **kwargs):
            scores.update(kwargs)
            return select(name, candidates, n, **kwargs)
        monkeypatch.setattr(rm_trainer_module, "select_pairs", spy)
        trainer._query_pairs(6, uniform=False)
        assert scores['predictor_returns'].shape[0] == 2  # Each member, as with the mean of their losses
    finally:
        trainer.env.close()


def design_ensemble(model, design, **rm_kwargs):
    return MLPEnsemble(
        model.observation_space, model.action_space, optimizer_kwargs=dict(eps=1e-5),
        model_cnn_features_extractor_class=BatchNormCnnFeaturesExtractor,
        model_cnn_features_extractor_kwargs=dict(features_dim=FEATURES_DIM, activation_fn=nn.ReLU, model_type=0),
        model_features_dim=FEATURES_DIM, model_latents_dim=32, use_model_rnn=1, ensemble_size=2,
        **rm_design_of(design_config(design)), **rm_kwargs,
    ).to(model.device)


@pytest.mark.parametrize("design, rm_kwargs", [
    (("separate", "same", "member_mean", "joint"), {}), (B_PREF, {}),
    (("separate", "same", "member_mean", "joint"), dict(own_memories=True)),
    (("separate", "same", "member_mean", "joint"), dict(transition=True)),
    (("separate", "same", "member_mean", "joint"), dict(own_memories=True, transition=True)),
], ids=["separate", "none", "separate-own", "separate-transition", "separate-own-transition"])
def test_ppo_rollouts_take_the_rewards_of_a_design(minigrid_env, design, rm_kwargs):
    model = make_ppo_trainer(minigrid_env, rm_rew_coef=1.0, rm_rew_norm=0, rm_rew_momentum=0.9)
    ensemble = design_ensemble(model, design, **rm_kwargs)
    ensemble.eval()
    queries = []
    spy_on(ensemble, "r_hat_and_memories" if rm_kwargs.get('own_memories') else "r_hat",
           lambda *a, **k: queries.append((a, k)))
    model.learn(total_timesteps=2 * N_STEPS * 4, reward_model=types.SimpleNamespace(policy=ensemble))
    assert len(queries) == N_STEPS * 4
    buffer = model.ppo_rollout_buffer
    assert np.isfinite(buffer.rewards).all() and not np.allclose(buffer.rewards, buffer.true_rewards)
    if rm_kwargs.get('own_memories'):
        assert model._last_rm_mems.shape == (2, 2, 1, FEATURES_DIM)
    elif not rm_kwargs:
        # (unnormalised, at coefficient 1: the reward model's own rewards of the last rollout's steps)
        with th.no_grad():
            expected = ensemble.r_hat(
                th.as_tensor(buffer.observations.reshape(-1, *buffer.obs_shape), dtype=th.float32, device=model.device),
                th.as_tensor(buffer.actions.reshape(-1), dtype=th.int64, device=model.device),
                th.as_tensor(buffer.last_policy_mems.reshape(-1, 1, FEATURES_DIM), device=model.device),
            ).cpu().numpy()
        np.testing.assert_allclose(buffer.rewards.reshape(-1), expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("design", [("separate", "same", "member_mean", "joint"), B_PREF], ids=design_id)
def test_sac_rewards_and_relabelling_read_a_design(minigrid_env, design):
    model = make_sac_trainer(minigrid_env, EnvSrc.MiniGrid, rm_rew_coef=1.0, rm_rew_norm=1, rm_rew_momentum=0.9)
    model.learn(total_timesteps=64)
    ensemble = design_ensemble(model, design)
    reward_model = types.SimpleNamespace(policy=ensemble)
    relabel_calls = []
    relabel = model.replay_buffer.relabel_rm_rewards
    model.replay_buffer.relabel_rm_rewards = lambda *a, **k: relabel_calls.append(1) or relabel(*a, **k)
    model.learn(total_timesteps=64, init=False, reset_num_timesteps=False, reward_model=reward_model)
    assert model.replay_buffer.use_rm_rewards and len(relabel_calls) == 1
    buffer, n_stored = model.replay_buffer, model.replay_buffer.size()
    with th.no_grad():
        expected = ensemble.r_hat(
            th.as_tensor(buffer.observations[:n_stored].reshape(-1, *buffer.obs_shape), dtype=th.float32, device=model.device),
            th.as_tensor(buffer.actions[:n_stored].reshape(-1), dtype=th.int64, device=model.device),
            th.as_tensor(buffer.last_policy_mems[:n_stored].reshape(-1, buffer.gru_layers, buffer.dim_policy_traj),
                         device=model.device),
        ).cpu().numpy()
    np.testing.assert_allclose(buffer.rm_rewards[:n_stored].reshape(-1), expected, rtol=1e-5, atol=1e-6)

    # The fingerprint reads all the reward model's weights: unchanged, no relabelling ...
    model.learn(total_timesteps=64, init=False, reset_num_timesteps=False, reward_model=reward_model)
    assert len(relabel_calls) == 1
    # ... changed anywhere (the last member's), relabelling
    with th.no_grad():
        changed = ensemble.member_encoders[-1].cnn if design[0] == "separate" else ensemble.ensemble_nn[-1]
        next(changed.parameters()).add_(0.1)
    model.learn(total_timesteps=64, init=False, reset_num_timesteps=False, reward_model=reward_model)
    assert len(relabel_calls) == 2


CARTPOLE_RM_LOOP = ['--env_source=classic_control', '--game_name=CartPole-v1', '--num_processes=2', '--n_steps=32',
                    '--batch_size=32', '--total_steps=256', '--pretrain_percentage=0.5', '--reward_learning_frequency=64',
                    '--episode_num=8', '--pair_num=8', '--reward_epochs=2', '--rm_rew_coef=1.0',
                    '--preference_buffer_capacity=20']


@pytest.mark.parametrize("algo", ["ppo", "sac"])
@pytest.mark.parametrize("encoder", RM_ENCODERS)
def test_every_design_learns_and_gives_rewards_on_vector_observations(tmp_path, algo, encoder):
    # The encoders take the MLP of the agents' vector observations instead of the CNN
    extra = ['--buffer_size=256', '--learning_starts=16'] if algo == 'sac' else []
    result = CliRunner().invoke(__import__("src.train", fromlist=["main"]).main, [
        f'--log_dir={tmp_path}', f'--algo={algo}', f'--rm_encoder={encoder}', *CARTPOLE_RM_LOOP, *extra])
    assert result.exit_code == 0, (result.output, result.exception)
    assert list(tmp_path.rglob('reward_models/*'))


@pytest.mark.parametrize("vectors", [False, True], ids=["images", "vectors"])
def test_the_reward_model_encodes_images_with_its_cnn_and_vectors_with_an_mlp(vectors):
    env = make_vec_env("CartPole-v1", vec_env_cls=DummyVecEnv, n_envs=1, seed=0) if vectors else None
    trainer = make_design_trainer(env=env)
    encoder = trainer.policy.model_cnn_extractor
    assert isinstance(encoder, MlpFeaturesExtractor if vectors else BatchNormCnnFeaturesExtractor)
    # The MLP keeps the CNN's norm, as the agents' (`get_features_extractor_for_obs`)
    assert not vectors or encoder.norm_type == NormType.BatchNorm
