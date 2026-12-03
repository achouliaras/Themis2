"""Tests of the options added for reward learning on Atari: the decaying schedule of the rounds
(--reward_learning_decay), the first round's own size (--init_pair_num, --init_reward_epochs), the score area hidden
from the reward model (--rm_blank_score) and PPO's orthogonal start (--policy_init)."""
import types

import numpy as np
import pytest
import torch as th
from gymnasium import spaces
from stable_baselines3.common.vec_env import VecTransposeImage
from torch import nn

from src.algo import algo_utils
from src.algo.algo_utils import rm_design_of
from src.algo.common_models.cnns import CnnFeaturesExtractor
from src.algo.ppo_model import POLICY_INITS, PPOModel
from src.algo.reward_models.mlp_ensemble import MLPEnsemble
from src.algo.reward_models.rm_trainer import check_round_options, design_flags
from src.env.atari_envs import SCORE_ROWS, score_rows
from src.train import feedback_rounds, reward_learning_rounds
from src.utils.enum_types import EnvSrc, ModelType, NormType
from tests.common import make_minigrid_env, make_policy_kwargs
from tests.test_pipeline import get_policy_kwargs, make_config
from tests.test_rm_design import design_config
from tests.test_synthetic_teacher import make_synthetic_trainer, run_train_script, saved_reward_model_kwargs

ATARI_FRAMES = spaces.Box(0, 255, (4, 84, 84), dtype=np.uint8)


# ----------------------------------------------------------------------------------------------------
# The rounds' schedule
# ----------------------------------------------------------------------------------------------------

def test_the_rounds_of_a_budget():
    assert feedback_rounds(5500, 256) == 22 and feedback_rounds(1400, 128) == 11
    # A larger first round leaves fewer for the others; the last one takes what is left
    assert feedback_rounds(5500, 256, 500) == 21
    assert feedback_rounds(500, 256, 500) == 1 and feedback_rounds(501, 256, 500) == 2
    assert feedback_rounds(100, 256) == 1


def test_decaying_rounds_cover_the_run_with_most_of_them_early():
    train_steps, step = 5_000_000 - 3_072, 1_024
    rounds = reward_learning_rounds(train_steps, step, 100_000, decay=500_000, n_rounds=21)
    assert len(rounds) == 21 and rounds[0] == 0
    assert all(i % step == 0 for i in rounds) and rounds == sorted(set(rounds))
    gaps = np.diff(rounds)
    assert all(gaps[1:] >= gaps[:-1])  # ever further apart
    assert 50_000 < gaps[0] < 70_000 and 450_000 < gaps[-1] < 600_000
    assert sum(i <= 2_000_000 for i in rounds) == 15
    # The agent still trains after the last round
    assert 4_000_000 < rounds[-1] < train_steps - 500_000
    # Each round at the first rollout at or after its step
    for k, i in enumerate(rounds):
        at = 500_000 * ((1 + train_steps / 500_000) ** (k / 21) - 1)
        assert i - step < at <= i + 1e-6


def test_decaying_rounds_keep_a_rollout_each_and_stop_at_the_end_of_the_run():
    # More rounds than fit their steps: one rollout each, as many as the run has
    rounds = reward_learning_rounds(20_480, 1_024, 1_000, decay=100, n_rounds=30)
    assert rounds == list(range(0, 20_480, 1_024))
    assert reward_learning_rounds(20_480, 1_024, 1_000, decay=5_000, n_rounds=1) == [0]


def test_the_schedule_is_unchanged_without_the_decay():
    assert reward_learning_rounds(40_960, 4_096, 10_000) == [0, 12_288, 20_480, 32_768]
    assert reward_learning_rounds(40_960, 4_096, 10_000, 0, 21) == [0, 12_288, 20_480, 32_768]


def test_round_options_refuse_a_decay_without_a_budget_and_negative_sizes():
    check_round_options(8, 16, 20, 1, 100, 32, 5, 1_000)
    with pytest.raises(ValueError, match="--max_feedback"):
        check_round_options(8, 16, 20, reward_learning_decay=1_000)
    for negative in (dict(init_pair_num=-1), dict(init_reward_epochs=-1), dict(reward_learning_decay=-1)):
        with pytest.raises(ValueError, match="must not be negative"):
            check_round_options(8, 16, 20, max_feedback=100, **negative)


def test_train_gives_the_first_round_its_own_pairs_and_epochs(tmp_path, monkeypatch):
    result, rounds = run_train_script(tmp_path / "default", monkeypatch)
    assert result.exit_code == 0, result.output
    assert len(rounds) == 2  # (64 training steps, a round every 32)
    assert [kwargs["pair_num"] for _, kwargs in rounds] == [128, 128]
    assert [kwargs["reward_epochs"] for _, kwargs in rounds] == [0, 0]
    assert [kwargs["init"] for _, kwargs in rounds] == [True, False]

    result, rounds = run_train_script(tmp_path / "first", monkeypatch, "--pair_num=16", "--init_pair_num=40",
                                      "--init_reward_epochs=7")
    assert result.exit_code == 0, result.output
    assert [kwargs["pair_num"] for _, kwargs in rounds] == [40, 16]
    assert [kwargs["reward_epochs"] for _, kwargs in rounds] == [7, 0]


def test_train_spreads_the_budget_over_the_run_with_the_decay(tmp_path, monkeypatch):
    # 96 training steps of 32: a budget of 40 queries is a first round of 20 and two of 10, at the steps 0, 32 and 64
    result, rounds = run_train_script(tmp_path / "decay", monkeypatch, "--total_steps=192", "--pair_num=10",
                                      "--init_pair_num=20", "--max_feedback=40", "--reward_learning_decay=1000")
    assert result.exit_code == 0, result.output
    assert "Reward model rounds at the steps 0, 32, 64 of the training phase" in result.output
    assert [kwargs["pair_num"] for _, kwargs in rounds] == [20, 10, 10]

    result, _ = run_train_script(tmp_path / "no_budget", monkeypatch, "--reward_learning_decay=1000")
    assert result.exit_code != 0 and "--max_feedback" in str(result.exception)


def test_a_round_trains_for_its_own_epochs_and_the_trainer_keeps_its_own(monkeypatch):
    trainer = make_synthetic_trainer(2)
    try:
        usual, seen = trainer.reward_epochs, []
        monkeypatch.setattr(trainer, "train", lambda timestep_log: seen.append(trainer.reward_epochs) or (1, 0.0))
        trainer.learn_from_synthetic(episode_num=8, pair_num=6, init=True, reward_epochs=7)
        trainer.learn_from_synthetic(episode_num=8, pair_num=6, init=False)
        assert seen == [7, usual] and trainer.reward_epochs == usual

        def failing(timestep_log):
            raise RuntimeError("stopped")
        monkeypatch.setattr(trainer, "train", failing)
        with pytest.raises(RuntimeError):
            trainer.learn_from_synthetic(episode_num=8, pair_num=6, init=False, reward_epochs=7)
        assert trainer.reward_epochs == usual
    finally:
        trainer.env.close()


# ----------------------------------------------------------------------------------------------------
# The score area hidden from the reward model
# ----------------------------------------------------------------------------------------------------

def make_reward_model(observation_space=ATARI_FRAMES, **options):
    th.manual_seed(0)
    return MLPEnsemble(
        observation_space, spaces.Discrete(6), optimizer_kwargs=dict(eps=1e-5),
        model_cnn_features_extractor_class=CnnFeaturesExtractor,
        model_cnn_features_extractor_kwargs=dict(features_dim=32, activation_fn=nn.ReLU, model_type=1),
        model_features_dim=32, model_latents_dim=32, model_mlp_norm=NormType.NoNorm, model_cnn_norm=NormType.NoNorm,
        use_model_rnn=0, ensemble_size=2, **options).eval()


def frames_and_actions(n=5, seed=0):
    rng = np.random.default_rng(seed)
    return th.as_tensor(rng.integers(0, 256, (n, 4, 84, 84), dtype=np.uint8)), th.as_tensor(rng.integers(0, 6, n))


def test_the_score_rows_of_the_chapters_games():
    assert set(SCORE_ROWS) == {"Pong", "MsPacman", "Breakout"}
    for game, (first, end) in SCORE_ROWS.items():
        assert 0 <= first < end <= 84
        assert score_rows(game) == [first, end] == score_rows(f"ALE/{game}-v5")
    with pytest.raises(ValueError, match="SCORE_ROWS"):
        score_rows("Seaquest")


@pytest.mark.parametrize("encoder", ["shared", "separate", "none"])
def test_a_reward_model_with_blank_rows_does_not_read_them(encoder):
    options = dict(encoder=encoder) if encoder != "shared" else {}
    model, plain = make_reward_model(blank_rows=[0, 9], **options), make_reward_model(**options)
    obs, actions = frames_and_actions()
    with th.no_grad():
        rewards, plain_rewards = model.r_hat(obs, actions), plain.r_hat(obs, actions)
        other_score = obs.clone()
        other_score[:, :, 0:9, :] = 255 - other_score[:, :, 0:9, :]
        assert th.equal(model.r_hat(other_score, actions), rewards)
        assert not th.equal(plain.r_hat(other_score, actions), plain_rewards)
        # The rows below still count: the first one after the blank ones
        other_field = obs.clone()
        other_field[:, :, 9, :] = 255 - other_field[:, :, 9, :]
        assert not th.equal(model.r_hat(other_field, actions), rewards)
        # With the rows already at zero, the model is the one without the option (same seed, same weights)
        blanked = obs.clone()
        blanked[:, :, 0:9, :] = 0
        assert th.equal(plain.r_hat(blanked, actions), rewards)


def test_blanking_leaves_the_given_observations_as_they_are():
    # Float observations that need no scaling come back from SB3's preprocessing as the tensor given
    floats = spaces.Box(0.0, 1.0, (4, 84, 84), dtype=np.float32)
    model = make_reward_model(floats, normalize_images=False, blank_rows=[69, 84])
    obs = th.rand(3, 4, 84, 84)
    before = obs.clone()
    with th.no_grad():
        model.r_hat(obs, th.zeros(3, dtype=th.long))
    assert th.equal(obs, before)
    assert float(model._preprocess_obs(obs)[:, :, 69:, :].abs().sum()) == 0
    assert th.equal(model._preprocess_obs(obs)[:, :, :69, :], obs[:, :, :69, :])


def test_blank_rows_need_image_rows():
    for rows in ([0, 85], [9, 9], [-1, 4]):
        with pytest.raises(ValueError, match="blank rows"):
            make_reward_model(blank_rows=rows)
    with pytest.raises(ValueError, match="blank rows"):
        make_reward_model(spaces.Box(-1.0, 1.0, (4,), dtype=np.float32), blank_rows=[0, 2])
    assert make_reward_model().blank_rows is None


def test_the_design_has_the_blank_rows_only_when_asked_and_only_on_atari():
    atari = dict(env_source=EnvSrc.Atari, game_name="Pong")
    assert "blank_rows" not in rm_design_of(design_config(**atari))
    assert "blank_rows" not in rm_design_of(design_config(rm_blank_score=0, **atari))
    design = rm_design_of(design_config(rm_blank_score=1, **atari))
    assert design["blank_rows"] == [0, 9]
    assert design_flags(design)["--rm_blank_score"] == 1 and design_flags({})["--rm_blank_score"] == 0
    with pytest.raises(ValueError, match="Atari"):
        rm_design_of(design_config(rm_blank_score=1, game_name="Empty-5x5"))
    with pytest.raises(ValueError, match="SCORE_ROWS"):
        rm_design_of(design_config(rm_blank_score=1, env_source=EnvSrc.Atari, game_name="Seaquest"))


def test_train_saves_no_blank_rows_by_default_and_refuses_them_off_atari(tmp_path, monkeypatch):
    result, _ = run_train_script(tmp_path / "default", monkeypatch)
    assert result.exit_code == 0, result.output
    assert "blank_rows" not in saved_reward_model_kwargs(tmp_path / "default")["policy_kwargs"]
    result, _ = run_train_script(tmp_path / "minigrid", monkeypatch, "--rm_blank_score=1")
    assert result.exit_code != 0 and "Atari" in str(result.exception)
    assert not list((tmp_path / "minigrid").rglob("*.pkl"))  # refused before anything is written


# ----------------------------------------------------------------------------------------------------
# PPO's orthogonal start
# ----------------------------------------------------------------------------------------------------

def make_policy(seed=0, **kwargs):
    env = VecTransposeImage(make_minigrid_env(n_envs=2))
    try:
        th.manual_seed(seed)
        return PPOModel(env.observation_space, env.action_space, lambda _: 3e-4,
                        **make_policy_kwargs(ModelType.NoModel, n_envs=2), **kwargs)
    finally:
        env.close()


def weights(policy):
    return {name: value.clone() for name, value in policy.state_dict().items()}


def test_the_default_start_is_the_one_without_the_option():
    assert POLICY_INITS[0] == "default"
    plain, default = weights(make_policy()), weights(make_policy(policy_init="default"))
    assert plain.keys() == default.keys() and all(th.equal(plain[name], default[name]) for name in plain)
    policy = make_policy()
    for head in (policy.action_net, policy.value_net):
        assert not head.weight.any() and not head.bias.any()
    with pytest.raises(ValueError, match="Unknown policy initialisation"):
        make_policy(policy_init="xavier")


def test_the_orthogonal_start_has_the_gains_of_ppo_on_atari():
    policy = make_policy(policy_init="orthogonal")

    def gain_of(layer):
        # The rows (or the columns, of a layer with more outputs than inputs) are orthogonal, of norm `gain`
        w = layer.weight.detach().flatten(1)
        gram = w @ w.T if w.shape[0] <= w.shape[1] else w.T @ w
        gain = gram.diagonal().mean().sqrt().item()
        assert th.allclose(gram, gain ** 2 * th.eye(gram.shape[0]), atol=1e-4)
        return gain

    trunk = [m for part in (policy.features_extractor, policy.mlp_extractor) for m in part.modules()
             if isinstance(m, (nn.Conv2d, nn.Linear))]
    assert len(trunk) >= 3
    for layer in trunk:
        assert gain_of(layer) == pytest.approx(2 ** 0.5, rel=1e-4) and not layer.bias.any()
    assert gain_of(policy.action_net) == pytest.approx(0.01, rel=1e-3) and not policy.action_net.bias.any()
    assert gain_of(policy.value_net) == pytest.approx(1.0, rel=1e-4) and not policy.value_net.bias.any()
    # The other layers (the GRU, the normalisation layers) start as by default
    default = weights(make_policy())
    untouched = [name for name, value in policy.state_dict().items()
                 if name.startswith("policy_rnn") or "norm" in name.lower() or "bn" in name.lower()]
    assert any(name.startswith("policy_rnn") for name in untouched)
    assert all(th.equal(policy.state_dict()[name], default[name]) for name in untouched)


def test_the_orthogonal_start_follows_the_seed_and_gives_a_value_that_depends_on_the_observation():
    first, again, other = (weights(make_policy(seed, policy_init="orthogonal")) for seed in (0, 0, 1))
    assert all(th.equal(first[name], again[name]) for name in first)
    assert not th.equal(first["value_net.weight"], other["value_net.weight"])

    obs = th.as_tensor(np.random.default_rng(0).integers(0, 256, (16, 3, 7, 7), dtype=np.uint8))
    for policy_init, same_value in (("default", True), ("orthogonal", False)):
        policy = make_policy(policy_init=policy_init).eval()
        with th.no_grad():
            features = policy.extract_features(obs, th.zeros(16, policy.gru_layers, policy.dim_policy_features))[0]
            values = policy.value_net(policy.mlp_extractor(features)[1])
        assert bool(values.std() == 0) == same_value


def test_the_policy_kwargs_have_the_start_only_when_set_and_only_for_ppo():
    assert "policy_init" not in get_policy_kwargs(make_config())
    assert "policy_init" not in get_policy_kwargs(make_config(policy_init="default"))
    assert "policy_init" not in get_policy_kwargs(make_config(algo="sac", policy_init="default"))
    assert get_policy_kwargs(make_config(policy_init="orthogonal"))["policy_init"] == "orthogonal"
    with pytest.raises(ValueError, match="PPO's"):
        get_policy_kwargs(make_config(algo="sac", policy_init="orthogonal"))


@pytest.mark.parametrize("script", ["train", "train_rm", "generate_trajectories"])
def test_every_script_that_builds_the_policy_has_the_option(script):
    import importlib
    params = {param.name: param for param in importlib.import_module(f"src.{script}").main.params}
    assert params["policy_init"].default == "default"
    assert list(params["policy_init"].type.choices) == list(POLICY_INITS)
