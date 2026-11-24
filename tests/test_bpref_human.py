"""Tests of B-Pref's query strategies in the human pipeline (`BPrefSampling`, video_pipeline.py --sampling_strategy)."""
import os
import types

import numpy as np
import pandas as pd
import pytest
from stable_baselines3.common.vec_env import VecTransposeImage
from torch import nn

from src import video_pipeline
from src.algo.buffers.preference_buffer import PreferenceBuffer
from src.algo.common_models.cnns import BatchNormCnnFeaturesExtractor
from src.algo.ppo_model import PPOModel
from src.algo.reward_models.mlp_ensemble import MLPEnsemble
from src.algo.reward_models.rm_trainer import RewardModelTrainer
from src.algo.reward_models.sampling_strategies.bpref import entropy_scores, disagreement_scores, kcenter_greedy, \
    select_pairs
from src.algo.reward_models.sampling_strategies.bpref_human import BPrefSampling, HUMAN_STRATEGIES, clip_features, \
    clip_member_returns, draw_pairs, labelled_pairs, load_clip, load_reward_model
from src.utils.enum_types import ModelType, SamplingStrategy
from tests.common import FEATURES_DIM, make_minigrid_env, make_policy_kwargs
from tests.test_ppo import make_trainer as make_ppo_trainer

N_PAIRS = 4


# ----------------------------------------------------------------------------------------------------
# A run's log dir: clips, labels, an RL checkpoint and a reward model
# ----------------------------------------------------------------------------------------------------

def clip_names(n, run=0, env=0):
    return [f"traj{run:02}_{env + i // 4:02}_{i % 4:02}" for i in range(n)]


def write_clips(run_dir, names, seed=0):
    """Clips in the format of `generate_trajectories.py`: traj_data/<name>.npz, next to traj_videos/."""
    rng = np.random.default_rng(seed)
    traj_dir = run_dir / "traj_data"
    traj_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "traj_videos").mkdir(exist_ok=True)
    for name in names:
        length = int(rng.integers(2, 7))
        episode_starts = np.zeros(length, dtype=bool)
        episode_starts[0] = True
        dones = np.zeros(length, dtype=bool)
        dones[-1] = True
        rewards = np.zeros(length, dtype=np.float32)
        rewards[-1] = rng.random()
        np.savez_compressed(
            traj_dir / f"{name}.npz",
            last_obs=rng.integers(0, 11, (length, 3, 7, 7)).astype(np.uint8),
            next_obs=rng.integers(0, 11, (length, 3, 7, 7)).astype(np.uint8),
            last_policy_mems=rng.normal(size=(length, 1, FEATURES_DIM)).astype(np.float32),
            actions=rng.integers(0, 3, length),
            rewards=rewards,
            episode_starts=episode_starts,
            dones=dones,
        )
    return str(run_dir / "traj_videos")


def write_labels(csv_path, rows):
    pd.DataFrame([dict(filename=f"{left}__{right}.mp4", label=label, iteration=0, round=0)
                  for left, right, label in rows]).to_csv(csv_path, index=False)


def make_reward_model(member_loss=False, ensemble_size=2, **policy_kwargs):
    # As `tests.test_pipeline.make_reward_trainer`, with the RL policy of a PPO checkpoint's sizes
    env = VecTransposeImage(make_minigrid_env(n_envs=1))
    rl_policy = PPOModel(env.observation_space, env.action_space, lambda _: 3e-4,
                         **make_policy_kwargs(ModelType.NoModel, n_envs=1))
    rm_policy_kwargs = dict(
        optimizer_kwargs=dict(eps=1e-5), model_cnn_features_extractor_class=BatchNormCnnFeaturesExtractor,
        model_cnn_features_extractor_kwargs=dict(features_dim=FEATURES_DIM, activation_fn=nn.ReLU, model_type=0),
        model_features_dim=FEATURES_DIM, model_latents_dim=32, use_model_rnn=1, ensemble_size=ensemble_size,
        **policy_kwargs)
    if member_loss:
        rm_policy_kwargs['member_loss'] = True
    trainer = RewardModelTrainer(policy=MLPEnsemble, env=env, rl_policy=rl_policy, preference_buffer_capacity=20,
                                 policy_kwargs=rm_policy_kwargs, _init_setup_model=False,
                                 device="cpu")  # (as the sampler scores, so that no GPU rounding reorders the scores)
    rl_policy.to(trainer.device)
    # As `learn_from_human`
    trainer.n_envs = 1
    trainer.synthetic_teacher = False
    trainer._setup_model()
    return trainer


def save_run(run_dir, r_model):
    """The checkpoints of a human-feedback run: pretrain_model_*, and reward_models/reward_model_step_* (train_rm.py)."""
    rl_env = make_minigrid_env(n_envs=1)
    make_ppo_trainer(rl_env).save(str(run_dir / "pretrain_model_64"))
    rl_env.close()
    r_model.save(str(run_dir / "reward_models" / "reward_model_step_64"))


def expected_returns(r_model, run_dir, names):
    # Each member's return of each clip from the reward model in memory, through its own buffer as
    # `load_preference_data` fills it
    buffer = r_model.preference_buffer
    buffer.reset()
    for name in names:
        buffer.add_clip(load_clip(str(run_dir / "traj_data"), name))
    buffer.separate_episodes()
    slices = np.array([buffer._episode_slice(i) for i in buffer.episode_ids])
    return r_model._slice_member_returns(buffer, slices)


@pytest.fixture
def run(tmp_path):
    names = clip_names(12)
    input_dir = write_clips(tmp_path, names)
    return types.SimpleNamespace(dir=tmp_path, names=names, input_dir=input_dir, csv=str(tmp_path / "prefs.csv"))


def sampler(run, strategy, curr_iter=1, **kwargs):
    kwargs = dict(dict(query_candidates=3), **kwargs)
    return BPrefSampling(traj_ids=run.names, new_episodes=run.names, strategy=strategy, n_pairs=N_PAIRS,
                         preferences_csv=run.csv, rm_dir=str(run.dir), curr_iter=curr_iter, **kwargs)


def pairs_of(sampler_, run, seed=0, new_episodes=None):
    np.random.seed(seed)
    return sampler_.get_all_pairs(input_dir=run.input_dir, traj_ids=run.names,
                                  new_episodes=run.names if new_episodes is None else new_episodes)


# ----------------------------------------------------------------------------------------------------
# Options and names
# ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name, strategy", [
    ("bpref_uniform", "BPrefUniform"), ("BPrefUniform", "BPrefUniform"), ("Entropy", "Entropy"),
    ("disagreement", "Disagreement"), ("KCenter", "KCenter"), ("KCenterEntropy", "KCenterEntropy"),
    ("kcenter_entropy", "KCenterEntropy"), ("KCenterDisagreement", "KCenterDisagreement"),
    ("kcenter_disagreement", "KCenterDisagreement")])
def test_the_six_strategies_have_human_names(name, strategy):
    parsed = SamplingStrategy.get_enum_sampling_strategy(name)
    assert parsed.name == strategy and parsed.name in HUMAN_STRATEGIES


def test_the_human_names_map_to_the_synthetic_teachers():
    assert sorted(HUMAN_STRATEGIES.values()) == sorted(
        ("Uniform", "Disagreement", "Entropy", "KCenter", "KCenterDisagreement", "KCenterEntropy"))
    # The pipeline's own Uniform stays its own sampler
    assert SamplingStrategy.get_enum_sampling_strategy("uniform") == SamplingStrategy.Uniform
    assert "Uniform" not in HUMAN_STRATEGIES


def test_the_pipeline_options_default_to_the_current_behaviour():
    defaults = {param.name: param.default for param in video_pipeline.main.params}
    assert defaults['sampling_strategy'] == 'SwissTournament' and defaults['pair_num'] == 64
    assert defaults['query_candidates'] == 10 and defaults['rm_dir'] is None


def test_the_pipeline_builds_the_sampler(run):
    # `_init_sampler_and_processor` on a framework without its folders; the reward model's dir is the run's by default
    framework = types.SimpleNamespace(
        sampling_strategy=SamplingStrategy.get_enum_sampling_strategy("kcenter"), video_processing_mode=None,
        video_names=run.names, new_episodes_names=run.names[6:], preferences_csv=run.csv,
        config=types.SimpleNamespace(pair_num=5, curr_iter=2, query_candidates=7, rm_dir=None, log_dir=str(run.dir)))
    with pytest.raises(ValueError, match="video processing mode"):
        video_pipeline.VideoFramework._init_sampler_and_processor(framework)
    built = framework.sampler
    assert isinstance(built, BPrefSampling) and built.strategy == "KCenter" and built.n_pairs == 5
    assert built.query_candidates == 7 and built.rm_dir == str(run.dir) and built.curr_iter == 2
    assert framework.config.pair_num == 5  # not -1, as the exhaustive samplers set it


def test_bad_sizes_and_names_are_refused(run):
    with pytest.raises(ValueError, match="Unknown B-Pref"):
        sampler(run, "Uniform")
    with pytest.raises(ValueError, match="at least 1"):
        BPrefSampling(run.names, run.names, "KCenter", 0, run.csv, str(run.dir), curr_iter=1)
    with pytest.raises(ValueError, match="at least 1"):
        sampler(run, "KCenter", query_candidates=0)


# ----------------------------------------------------------------------------------------------------
# Candidates
# ----------------------------------------------------------------------------------------------------

def test_draw_pairs_are_distinct_and_never_asked_before():
    clips = clip_names(6)
    asked = {frozenset((clips[0], clips[1])), frozenset((clips[2], clips[3])), frozenset(("other", clips[4]))}
    for seed in range(20):
        np.random.seed(seed)
        pairs = draw_pairs(clips, 10, asked)
        assert len(pairs) == 10 and all(left != right for left, right in pairs.tolist())
        unordered = {frozenset(pair) for pair in pairs.tolist()}
        assert len(unordered) == 10 and not unordered & asked
    # All that are left: 15 pairs of 6 clips, 2 of them asked
    assert len(draw_pairs(clips, 100, asked)) == 13
    assert len(draw_pairs(clips[:1], 5)) == 0


def test_labelled_pairs_read_the_csv(run):
    assert labelled_pairs(run.csv) == []  # no file yet
    write_labels(run.csv, [(run.names[0], run.names[1], "Left"), (run.names[2], run.names[3], "Equal")])
    assert labelled_pairs(run.csv) == [(run.names[0], run.names[1], "Left"), (run.names[2], run.names[3], "Equal")]


@pytest.mark.parametrize("strategy", list(HUMAN_STRATEGIES))
def test_the_first_iteration_is_uniform_without_any_reward_model(run, strategy):
    # No reward model in the run's dir: none is needed at curr_iter 0, whatever the strategy
    pairs = pairs_of(sampler(run, strategy, curr_iter=0), run)
    np.random.seed(0)
    assert pairs == [tuple(pair) for pair in draw_pairs(sorted(run.names), N_PAIRS).tolist()]


def test_pairs_are_of_the_new_clips_and_not_asked_again(run):
    new = run.names[6:]
    write_labels(run.csv, [(new[0], new[1], "Left"), (new[3], new[2], "Right")])
    for seed in range(10):
        pairs = pairs_of(sampler(run, "KCenter", curr_iter=1), run, seed=seed, new_episodes=new)
        assert len(pairs) == N_PAIRS and all(left in new and right in new for left, right in pairs)
        assert not {frozenset(pair) for pair in pairs} & {frozenset((new[0], new[1])), frozenset((new[2], new[3]))}


def test_bpref_uniform_needs_no_reward_model_after_the_first_iteration(run):
    pairs = pairs_of(sampler(run, "BPrefUniform", curr_iter=3), run)
    np.random.seed(0)
    assert pairs == [tuple(pair) for pair in draw_pairs(sorted(run.names), N_PAIRS).tolist()]


# ----------------------------------------------------------------------------------------------------
# KCenter: the clips' features against the labelled pairs
# ----------------------------------------------------------------------------------------------------

def test_clip_features_are_the_buffers_mean_observations(run):
    env = VecTransposeImage(make_minigrid_env(n_envs=1))
    buffer = PreferenceBuffer(200, env.observation_space, env.action_space, n_envs=1, dim_policy_traj=FEATURES_DIM)
    env.close()
    traj_dir = str(run.dir / "traj_data")
    for name in run.names:
        buffer.add_clip(load_clip(traj_dir, name))
    buffer.separate_episodes()
    slices = [buffer._episode_slice(i) for i in buffer.episode_ids]
    np.testing.assert_allclose(clip_features(traj_dir, run.names), buffer.slice_features(slices, "mean"), rtol=1e-6)


def test_kcenter_selects_the_candidates_farthest_from_the_labelled_pairs(run):
    # No reward model in the run's dir: KCenter needs none
    labelled = [(run.names[0], run.names[1], "Left"), (run.names[2], run.names[3], "Equal"),
                (run.names[4], "traj09_00_00", "Right")]  # (a clip missing from traj_data/ is left out)
    write_labels(run.csv, labelled)
    new = run.names[5:]
    pairs = pairs_of(sampler(run, "KCenter"), run, new_episodes=new)
    np.random.seed(0)
    candidates = draw_pairs(sorted(new), 3 * N_PAIRS, {frozenset(pair[:2]) for pair in labelled})
    traj_dir = str(run.dir / "traj_data")
    features = lambda pairs_: np.concatenate([clip_features(traj_dir, pairs_[:, 0]),
                                              clip_features(traj_dir, pairs_[:, 1])], axis=1)
    chosen = kcenter_greedy(features(candidates), features(np.array([pair[:2] for pair in labelled[:2]])), N_PAIRS)
    assert pairs == [tuple(pair) for pair in candidates[chosen].tolist()]


# ----------------------------------------------------------------------------------------------------
# The reward model's strategies
# ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("design", [{}, dict(own_memories=True), dict(transition=True)], ids=["agent_mems", "own", "transition"])
def test_the_saved_reward_model_scores_the_clips_as_in_training(run, design):
    r_model = make_reward_model(member_loss=True, **design)
    save_run(run.dir, r_model)
    loaded = load_reward_model(str(run.dir))
    assert loaded.rm_path.endswith("reward_model_step_64.zip")
    traj_dir = str(run.dir / "traj_data")
    returns = clip_member_returns(loaded, traj_dir, run.names)
    assert returns.shape == (2, len(run.names))
    np.testing.assert_allclose(returns, expected_returns(r_model, run.dir, run.names), rtol=1e-5, atol=1e-6)
    # Buffers of one clip each give the same returns
    np.testing.assert_allclose(clip_member_returns(loaded, traj_dir, run.names, max_buffer_bytes=1), returns,
                               rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("strategy, member_loss", [("Entropy", False), ("Entropy", True), ("Disagreement", True),
                                                   ("KCenterEntropy", False), ("KCenterDisagreement", True)])
def test_the_reward_models_strategies_select_as_the_synthetic_teacher(run, strategy, member_loss):
    r_model = make_reward_model(member_loss=member_loss)
    save_run(run.dir, r_model)
    write_labels(run.csv, [(run.names[0], run.names[1], "Left")])
    new = run.names[2:]
    pairs = pairs_of(sampler(run, strategy), run, new_episodes=new)

    np.random.seed(0)
    candidates = draw_pairs(sorted(new), 3 * N_PAIRS, {frozenset(run.names[:2])})
    names = sorted(set(candidates.ravel().tolist()))
    sides = np.vectorize({name: i for i, name in enumerate(names)}.__getitem__)(candidates)
    returns = expected_returns(r_model, run.dir, names)
    predictors = returns if member_loss else returns.mean(axis=0, keepdims=True)
    traj_dir = str(run.dir / "traj_data")
    features = np.concatenate([clip_features(traj_dir, candidates[:, 0]), clip_features(traj_dir, candidates[:, 1])], 1)
    labelled = np.concatenate([clip_features(traj_dir, run.names[:1]), clip_features(traj_dir, run.names[1:2])], 1)
    chosen = select_pairs(strategy, sides, N_PAIRS, member_returns=returns, predictor_returns=predictors,
                          candidate_features=features, labelled_features=labelled)
    assert pairs == [tuple(pair) for pair in candidates[chosen].tolist()]
    if strategy in ("Entropy", "Disagreement"):
        scores = (entropy_scores(predictors, sides) if strategy == "Entropy" else disagreement_scores(returns, sides))
        assert len(set(chosen.tolist())) == N_PAIRS and scores[chosen].min() >= np.delete(scores, chosen).max()


@pytest.mark.parametrize("strategy", ["Disagreement", "KCenterDisagreement"])
def test_disagreement_is_refused_for_a_reward_model_without_member_losses(run, strategy):
    save_run(run.dir, make_reward_model(member_loss=False))
    with pytest.raises(ValueError, match="own loss"):
        sampler(run, strategy)
    # (not at the first iteration, which reads no reward model)
    sampler(run, strategy, curr_iter=0)


def test_disagreement_is_refused_for_a_single_member(run):
    save_run(run.dir, make_reward_model(member_loss=False, ensemble_size=1))
    with pytest.raises(ValueError, match="at least 2 members"):
        sampler(run, "Disagreement")


@pytest.mark.parametrize("strategy", ["Entropy", "Disagreement", "KCenterEntropy", "KCenterDisagreement"])
def test_a_missing_reward_model_is_an_error_after_the_first_iteration(run, strategy):
    with pytest.raises(FileNotFoundError, match="rm_dir"):
        sampler(run, strategy)


def test_the_latest_reward_model_is_used(run):
    r_model = make_reward_model(member_loss=True)
    save_run(run.dir, r_model)
    later = run.dir / "reward_models" / "reward_model_step_128"
    r_model.save(str(later))
    os.utime(str(later) + ".zip", (2e9, 2e9))
    assert load_reward_model(str(run.dir)).rm_path == str(later) + ".zip"
