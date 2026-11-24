"""Tests of the synthetic teacher (B-Pref's SimTeacher and query selection) and its reward-learning loop."""
import pickle

import numpy as np
import pytest
import torch as th
from stable_baselines3.common.vec_env import VecTransposeImage
from torch import nn

from src.algo.buffers.preference_buffer import PreferenceBuffer, myopic_returns, teacher_labels
from src.algo.common_models.cnns import BatchNormCnnFeaturesExtractor
from src.algo.ppo_model import PPOModel
from src.algo.reward_models.mlp_ensemble import MLPEnsemble
from src.algo.reward_models.rm_trainer import RewardModelTrainer, TEACHER_DEFAULTS, check_round_options, \
    check_synthetic_options
from src.algo.reward_models import rm_trainer as rm_trainer_module
from src.algo.reward_models.sampling_strategies.bpref import disagreement_scores, distinct_queries, entropy_scores, \
    kcenter_greedy, segment_starts, select_pairs, uniform_pairs
from src.utils.enum_types import ModelType
from tests.common import FEATURES_DIM, make_minigrid_env, make_policy_kwargs
from tests.test_pipeline import add_episodes, make_reward_trainer


def teacher(**overrides):
    # The teacher dict of `RewardModelTrainer._setup_synthetic_teacher` (B-Pref's Oracle: no equal threshold)
    return dict(dict(beta=-1.0, gamma=1.0, eps_mistake=0.0, eps_skip=0.0, eps_equal=0.0, thres_equal=0.0,
                     thres_skip=0.0, tie="equal", episode_length=0, segment_length=0), **overrides)


def labels_of(returns1, returns2, **overrides):
    return teacher_labels(returns1, returns2, returns1, returns2, teacher(**overrides))


# ----------------------------------------------------------------------------------------------------
# The simulated teacher (B-Pref, Alg. 1)
# ----------------------------------------------------------------------------------------------------

def test_myopic_returns_weigh_the_last_steps_of_each_episode_most():
    # sum_t gamma^(H - t) r_t, H each episode's own length: a reward at the last step weighs 1 (B-Pref Eq. 1)
    rewards = np.zeros((3, 5))
    rewards[0, 0] = rewards[1, 4] = rewards[2, 2] = 1.0
    mask = np.ones((3, 5), dtype=bool)
    mask[2, 3:] = False  # the third episode has 3 steps (padded): its reward is at its last step
    np.testing.assert_allclose(myopic_returns(rewards, mask, 0.9), [0.9 ** 4, 1.0, 1.0])
    np.testing.assert_allclose(myopic_returns(rewards, mask, 1.0), [1.0, 1.0, 1.0])


def test_rational_teacher_prefers_the_higher_return_and_ties_are_equal():
    keep, labels = labels_of([1.0, 2.0, 0.0], [2.0, 1.0, 0.0])
    assert keep.all()
    np.testing.assert_array_equal(labels, [1.0, 0.0, 0.5])  # P(second preferred); an exact tie is 0.5


def test_equal_threshold_on_the_plain_returns():
    _, labels = labels_of([1.0, 1.0], [1.005, 1.5], thres_equal=0.01)
    np.testing.assert_array_equal(labels, [0.5, 1.0])


def test_skip_threshold_drops_pairs_where_neither_return_reaches_it():
    keep, _ = labels_of([0.0, 0.0, 0.3], [0.05, 0.2, 0.0], thres_skip=0.1)
    np.testing.assert_array_equal(keep, [False, True, True])
    keep, _ = labels_of([0.0], [0.0])  # (no skipping without a threshold)
    assert keep.all()


def test_stochastic_teacher_follows_bradley_terry():
    # P(second preferred) = sigmoid(beta (R2 - R1)) (B-Pref Eq. 1); with beta > 0 it crashed (the returns were joined
    # into one vector before the softmax)
    np.random.seed(0)
    n = 40_000
    for beta, diff in [(1.0, -0.1), (2.0, 0.45)]:
        _, labels = labels_of(np.zeros(n), np.full(n, diff), beta=beta)
        assert set(np.unique(labels)) <= {0.0, 1.0}
        assert labels.mean() == pytest.approx(1 / (1 + np.exp(-beta * diff)), abs=0.01)


def test_myopic_teacher_prefers_by_the_discounted_returns_but_tests_equality_on_the_plain_ones():
    rewards = np.zeros((2, 4))
    rewards[0, 0] = 1.0   # first episode: its reward at the start
    rewards[1, 3] = 0.9   # second: a smaller reward at the end
    mask = np.ones((2, 4), dtype=bool)
    plain, myopic = rewards.sum(1), myopic_returns(rewards, mask, 0.9)
    _, labels = teacher_labels(plain[:1], plain[1:], myopic[:1], myopic[1:], teacher(gamma=0.9))
    assert labels[0] == 1.0  # 0.9 at the end beats 1.0 three steps before it (0.729)


@pytest.mark.parametrize("tie, label", [("equal", 0.5), ("first", 0.0), ("second", 1.0)])
def test_exact_ties_follow_the_tie_option(tie, label):
    # B-Pref's code answers 'first' (1 * (R1 < R2)) and its text 'second'; the default is the limit of its Eq. 1
    _, labels = labels_of([0.0, 1.0], [0.0, 2.0], tie=tie)
    np.testing.assert_array_equal(labels, [label, 1.0])


def test_mistakes_flip_preferences_only():
    np.random.seed(1)
    n = 20_000
    _, labels = labels_of(np.zeros(n), np.ones(n), eps_mistake=0.3)
    assert (1 - labels.mean()) == pytest.approx(0.3, abs=0.015)
    _, labels = labels_of(np.zeros(n), np.zeros(n), eps_mistake=0.3, thres_equal=0.01)
    assert (labels == 0.5).all()  # equally preferable pairs keep 0.5


def test_teacher_options_default_and_reject_unknown_keys(reward_trainer):
    reward_trainer._setup_synthetic_teacher({'teacher_beta': 1.0})  # a partial config raised KeyError
    assert reward_trainer.teacher['beta'] == 1.0 and reward_trainer.teacher['thres_equal'] == 0.01
    reward_trainer._setup_synthetic_teacher(None)
    assert reward_trainer.teacher == dict(beta=-1.0, gamma=1.0, eps_mistake=0.0, eps_skip=0.0, eps_equal=0.0,
                                          thres_equal=0.01, thres_skip=0.0, tie="equal", episode_length=0,
                                          segment_length=0)
    with pytest.raises(ValueError, match="Unknown"):
        reward_trainer._setup_synthetic_teacher({'teacher_betta': 1.0})
    with pytest.raises(ValueError, match="gamma"):
        reward_trainer._setup_synthetic_teacher({'teacher_gamma': 0.0})


def test_adaptive_thresholds_only_for_positive_eps(reward_trainer):
    # B-Pref Eq. 9: delta = (H / T) R_avg eps, with H / T = 1 for whole episodes
    reward_trainer._setup_synthetic_teacher({'teacher_eps_skip': 0.1, 'teacher_eps_equal': 0.2})
    reward_trainer.set_teacher_thresholds(0.5)
    assert reward_trainer.teacher['thres_skip'] == pytest.approx(0.05)
    assert reward_trainer.teacher['thres_equal'] == pytest.approx(0.1)
    reward_trainer._setup_synthetic_teacher(None)
    reward_trainer.set_teacher_thresholds(0.5)  # (eps 0: no skipping, and the fixed equal threshold)
    assert reward_trainer.teacher['thres_skip'] == 0.0 and reward_trainer.teacher['thres_equal'] == 0.01


# ----------------------------------------------------------------------------------------------------
# Preparing the teacher's pairs
# ----------------------------------------------------------------------------------------------------

def synthetic_buffer(trainer, lengths, reward_offset=0.0):
    trainer.preference_buffer.synthetic_teacher = True
    add_episodes(trainer.preference_buffer, lengths, reward_offset)  # episode k: reward offset + k per step
    trainer.preference_buffer.separate_episodes()
    return trainer.preference_buffer


def test_teacher_labels_the_pairs_and_skips_some(reward_trainer):
    buffer = synthetic_buffer(reward_trainer, [3, 3, 3, 3])  # returns 0, 3, 6, 9
    added = buffer.prepare_pair_data(np.array([[0, 1], [3, 2], [0, 0]]), teacher=teacher(thres_skip=0.5))
    assert added == 2  # [0, 0]: both returns 0, below the threshold
    np.testing.assert_array_equal(buffer.labels_array, [1.0, 0.0])
    assert buffer.obs1_array.shape[0] == buffer.mask2_array.shape[0] == 2
    assert buffer.prepare_pair_data(np.array([[0, 0]]), teacher=teacher(thres_skip=0.5)) == 0


def test_stochastic_teacher_prepares_pairs(reward_trainer):
    buffer = synthetic_buffer(reward_trainer, [2, 2, 2])
    assert buffer.prepare_pair_data(np.array([[0, 1], [1, 2], [2, 0]]), teacher=teacher(beta=1.0)) == 3
    assert buffer.labels_array.shape == (3,) and set(buffer.labels_array) <= {0.0, 1.0}


def test_partly_labelled_pairs_keep_their_labels(reward_trainer):
    # Only the pairs labelled -1 are the teacher's (this crashed: their masks were not filtered with them)
    buffer = synthetic_buffer(reward_trainer, [2, 4, 3])
    buffer.prepare_pair_data(np.array([[0, 1], [1, 2], [2, 0]]), pair_labels=np.array([0.0, -1.0, 1.0]),
                             teacher=teacher())
    np.testing.assert_array_equal(buffer.labels_array, [0.0, 1.0, 1.0])


def test_pairs_accumulate_over_rounds(reward_trainer):
    # B-Pref's dataset of preferences: each round's pairs are added (reset clears the episodes, not the pairs), each
    # padded to the longest episode so far
    buffer = synthetic_buffer(reward_trainer, [2, 3])
    buffer.prepare_pair_data(np.array([[0, 1]]), teacher=teacher(), accumulate=True)
    buffer.reset()
    add_episodes(buffer, [5, 1], reward_offset=10.0)
    buffer.separate_episodes()
    assert buffer.prepare_pair_data(np.array([[1, 0]]), teacher=teacher(), accumulate=True) == 1  # returns 11 < 50
    np.testing.assert_array_equal(buffer.labels_array, [1.0, 1.0])
    assert buffer.obs1_array.shape[:2] == (2, 2) and buffer.obs2_array.shape[:2] == (2, 5)
    np.testing.assert_array_equal(buffer.mask1_array.sum(1), [2, 1])
    np.testing.assert_array_equal(buffer.mask2_array.sum(1), [3, 5])
    assert sum(batch.labels.shape[0] for batch in buffer.get(1)) == 2
    buffer.prepare_pair_data(np.array([[0, 1]]), teacher=teacher())  # without accumulate: replaced
    assert buffer.num_pairs == 1
    buffer.clear_pairs()
    assert buffer.num_pairs == 0


def test_separate_episodes_does_not_add_the_same_episodes_again(reward_trainer):
    buffer = reward_trainer.preference_buffer
    add_episodes(buffer, [2, 3])
    assert buffer.separate_episodes() == [0, 1]
    add_episodes(buffer, [4])  # without a reset: only the new episode is new
    assert buffer.separate_episodes() == [2]
    np.testing.assert_array_equal(buffer.episode_ids, [0, 1, 2])
    np.testing.assert_array_equal(buffer.episode_index, [[0, 2], [2, 5], [5, 9]])
    buffer.reset()
    assert buffer.separate_episodes() == [] and buffer.episode_index.shape == (0, 2)


# ----------------------------------------------------------------------------------------------------
# Query selection (B-Pref, App. C)
# ----------------------------------------------------------------------------------------------------

def test_uniform_pairs_are_distinct_unordered_pairs_up_to_all_of_them():
    np.random.seed(0)
    ids = np.arange(5)
    pairs = uniform_pairs(ids, 100)  # at most the 10 distinct pairs (the ring sampler gave at most 2N)
    assert pairs.shape == (10, 2) and (pairs[:, 0] != pairs[:, 1]).all()
    assert len({tuple(sorted(p)) for p in pairs.tolist()}) == 10
    assert uniform_pairs(np.arange(64), 16).shape == (16, 2)  # fewer pairs than episodes (an AssertionError before)
    assert uniform_pairs(np.arange(1), 5).shape == (0, 2)
    # Uniform over the pairs, in both orders
    counts = {}
    for _ in range(3000):
        pair = tuple(uniform_pairs(np.arange(4), 1)[0])
        counts[pair] = counts.get(pair, 0) + 1
    assert len(counts) == 12 and max(counts.values()) / min(counts.values()) < 1.6


def rows(n_steps, env=0):
    # Episodes of the given lengths, one after the other
    ends = np.cumsum(n_steps)
    return np.stack([ends - n_steps, ends, np.full(len(n_steps), env)], axis=1)


def test_segment_windows_are_uniform_and_reach_the_last_step():
    # B-Pref draws from T - H offsets, so that the last step is never queried: here it holds the only reward
    np.random.seed(0)
    n = 20_000
    starts = segment_starts(np.zeros(n, dtype=int), np.full(n, 5), 3)
    assert set(starts.tolist()) == {0, 1, 2} and np.bincount(starts).min() > 6000
    np.testing.assert_array_equal(segment_starts(np.array([7]), np.array([9]), 3), [7])  # too short: its own start


def test_segment_queries_are_windows_of_the_episodes(reward_trainer):
    np.random.seed(0)
    buffer = reward_trainer.preference_buffer
    lengths = [10, 2, 7, 12]
    add_episodes(buffer, lengths)
    buffer.separate_episodes()
    queries = buffer.sample_queries(50, segment_length=4)
    assert queries.shape == (50, 2, 3)  # more queries than episode pairs: windows differ
    episodes = buffer.episode_index
    for start, end, env in queries.reshape(-1, 3):
        k = np.searchsorted(episodes[:, 1], start, side='right')
        assert env == 0 and episodes[k, 0] <= start and end <= episodes[k, 1] and end - start == min(4, lengths[k])
    # Each side is drawn on its own: from every episode, one episode at times on both sides (B-Pref), every window
    draws = np.concatenate([buffer.sample_queries(50, segment_length=4) for _ in range(40)])
    side1, side2 = (np.searchsorted(episodes[:, 1], draws[:, i, 0], side='right') for i in range(2))
    assert 0.15 < (side1 == side2).mean() < 0.35
    assert min(np.bincount(side1, minlength=4).min(), np.bincount(side2, minlength=4).min()) > 100
    assert len(set(draws[side1 == 0, 0, 0].tolist())) == 7  # all the 7 windows of 4 steps in 10
    assert (draws[..., 1] == episodes[0, 1]).any()  # including the episode's last step


def test_segment_queries_never_compare_a_slice_with_itself_or_repeat_a_pair(reward_trainer):
    # Episodes shorter than the length stay whole, so the same slice is drawn again and again; against itself it would
    # have the highest entropy, and Entropy would spend the budget on it
    np.random.seed(0)
    buffer = reward_trainer.preference_buffer
    add_episodes(buffer, [3, 3, 3])
    buffer.separate_episodes()
    queries = buffer.sample_queries(10, segment_length=50)
    assert len(queries) == 3  # only 3 distinct pairs
    assert (queries[:, 0, 0] != queries[:, 1, 0]).all()
    assert len({tuple(sorted(pair)) for pair in queries[..., 0].tolist()}) == 3
    np.testing.assert_array_equal(
        distinct_queries(np.array([[[0, 3, 0], [3, 6, 0]], [[3, 6, 0], [0, 3, 0]], [[0, 3, 0], [0, 3, 0]]])),
        [[[0, 3, 0], [3, 6, 0]]])


def test_episode_length_cuts_every_episode_at_a_common_start(reward_trainer):
    buffer = reward_trainer.preference_buffer
    add_episodes(buffer, [10, 2, 7])
    buffer.separate_episodes()
    queries = buffer.sample_queries(3, episode_length=5)
    assert len(queries) == 3 and set(queries[..., 0].ravel()) == set(buffer.episode_index[:, 0])
    assert set((queries[..., 1] - queries[..., 0]).ravel()) == {5, 2}  # the short episode stays whole


def test_cut_queries_are_labelled_on_their_own_rewards(reward_trainer):
    # Only the steps of the query count: a reward after the cut does not
    buffer = reward_trainer.preference_buffer
    buffer.synthetic_teacher = True
    add_episodes(buffer, [6, 6])
    buffer.separate_episodes()
    buffer.rewards[:] = 0.0
    buffer.rewards[5, 0] = 1.0  # at the last step of the first episode
    buffer.prepare_pair_data(queries=np.array([[[0, 3, 0], [6, 9, 0]], [[3, 6, 0], [6, 9, 0]]]), teacher=teacher())
    np.testing.assert_array_equal(buffer.labels_array, [0.5, 0.0])
    assert buffer.mask1_array.sum(1).tolist() == [3, 3]


def test_kcenter_states_are_the_concatenated_fixed_length_queries(reward_trainer):
    buffer = reward_trainer.preference_buffer
    buffer.synthetic_teacher = True
    add_episodes(buffer, [4, 2])
    buffer.separate_episodes()
    obs_dim = int(np.prod(buffer.obs_shape))
    buffer.observations[:] = np.arange(buffer.observations.size).reshape(buffer.observations.shape) % 11
    slices = np.array([[0, 3, 0], [4, 6, 0]])
    states = buffer.slice_features(slices, "states", 3)
    assert states.shape == (2, 3 * obs_dim)
    np.testing.assert_array_equal(states[0], buffer.observations[0:3, 0].reshape(-1))
    assert (states[1, 2 * obs_dim:] == 0).all()  # zero-padded
    # The stored pairs' features are those of their sides, so that candidates and labelled pairs compare
    buffer.prepare_pair_data(queries=slices.reshape(1, 2, 3), teacher=teacher())
    np.testing.assert_array_equal(buffer.pair_features("states", 3), states.reshape(1, -1))
    np.testing.assert_allclose(buffer.pair_features("mean"), buffer.slice_features(slices).reshape(1, -1), rtol=1e-6)


def test_disagreement_and_entropy_scores():
    # Episodes 0 and 1: the members disagree; 2 and 3: they agree, but the RM cannot tell the episodes apart
    member_returns = np.array([[0.0, 3.0, 1.0, 1.0],
                               [0.0, -3.0, 1.0, 1.0]])
    pairs = np.array([[0, 1], [2, 3]])
    disagreement = disagreement_scores(member_returns, pairs)
    assert disagreement[0] > 0.4 and disagreement[1] == 0.0
    mean_returns = member_returns.mean(axis=0, keepdims=True)  # the RM's own predictor
    entropy = entropy_scores(mean_returns, pairs)
    assert entropy[0] == pytest.approx(np.log(2)) and entropy[1] == pytest.approx(np.log(2))
    assert entropy_scores(member_returns, pairs)[0] < np.log(2)  # each member is sure, on opposite sides
    np.testing.assert_array_equal(select_pairs("Disagreement", pairs, 1, member_returns=member_returns), [0])


def test_kcenter_picks_the_points_farthest_from_the_labelled_ones():
    candidates = np.array([[0.0], [1.0], [2.0], [10.0], [10.0]])
    np.testing.assert_array_equal(kcenter_greedy(candidates, np.array([[0.0]]), 3), [3, 2, 1])
    # A copy of a selected point is not picked again while others are left; without labelled points the first is
    np.testing.assert_array_equal(kcenter_greedy(candidates, np.empty((0, 1)), 3), [0, 3, 2])


def test_hybrid_selection_takes_kcenter_among_the_most_uncertain_half():
    pairs = np.array([[0, 1], [2, 3], [4, 5], [6, 7]])
    returns = np.array([[0.0, 0.0, 0.0, 5.0, 0.0, 0.1, 0.0, 6.0]])  # pairs 0 and 2 uncertain, 1 and 3 sure
    features = np.array([[0.0], [9.0], [1.0], [8.0]])
    chosen = select_pairs("KCenterEntropy", pairs, 1, predictor_returns=returns, candidate_features=features,
                          labelled_features=np.array([[0.0]]))
    np.testing.assert_array_equal(chosen, [2])  # the uncertain pair farthest from the labelled one


def test_unknown_or_unsupported_strategies_fail_before_any_collection():
    with pytest.raises(ValueError, match="Unknown sampling strategy"):
        check_synthetic_options("SwissInfoGain", member_loss=False)
    with pytest.raises(ValueError, match="rm_member_loss"):
        check_synthetic_options("Disagreement", member_loss=False)
    check_synthetic_options("Disagreement", member_loss=True)
    check_synthetic_options("Entropy", member_loss=False)
    with pytest.raises(ValueError, match="not both"):
        check_synthetic_options("Uniform", False, episode_length=10, segment_length=10)
    with pytest.raises(ValueError, match="own memories"):
        check_synthetic_options("Uniform", False, segment_length=10, own_memories=True)
    check_synthetic_options("Uniform", False, episode_length=10, own_memories=True)  # (a common start is fine)
    with pytest.raises(ValueError, match="fixed-length"):
        check_synthetic_options("KCenterEntropy", False, kcenter_features="states")
    check_synthetic_options("KCenter", False, kcenter_features="states", segment_length=10)


# ----------------------------------------------------------------------------------------------------
# The reward-learning loop
# ----------------------------------------------------------------------------------------------------

def make_synthetic_trainer(n_envs, ensemble_size=2, member_loss=False, **trainer_kwargs):
    """A reward model trainer that collects episodes with an RL policy in n_envs MiniGrid envs (synthetic teacher)."""
    env = VecTransposeImage(make_minigrid_env(n_envs=n_envs))
    rl_policy = PPOModel(env.observation_space, env.action_space, lambda _: 3e-4,
                         **make_policy_kwargs(ModelType.NoModel, n_envs=n_envs))
    rm_policy_kwargs = dict(
        optimizer_kwargs=dict(eps=1e-5), model_cnn_features_extractor_class=BatchNormCnnFeaturesExtractor,
        model_cnn_features_extractor_kwargs=dict(features_dim=FEATURES_DIM, activation_fn=nn.ReLU, model_type=0),
        model_features_dim=FEATURES_DIM, model_latents_dim=32, use_model_rnn=1, ensemble_size=ensemble_size,
    )
    if member_loss:
        rm_policy_kwargs['member_loss'] = True
    trainer = RewardModelTrainer(policy=MLPEnsemble, env=env, rl_policy=rl_policy, preference_buffer_capacity=20,
                                 policy_kwargs=rm_policy_kwargs, **trainer_kwargs)
    rl_policy.to(trainer.device)
    trainer.add_rl_policy_models(rl_policy=rl_policy)  # As in `train.py`
    return trainer


@pytest.mark.parametrize("n_envs", [2, 4, 8])
def test_rounds_with_several_envs_collect_complete_validation_episodes(n_envs, monkeypatch):
    # The validation collection continues the envs, whose first episodes started before it: they ended the collection
    # early (counted, though incomplete), which crashed it or shrank the validation set (2 of 6 seeds at 4 envs)
    for seed in range(3):
        np.random.seed(seed); th.manual_seed(seed)
        trainer = make_synthetic_trainer(n_envs)
        try:
            monkeypatch.setattr(trainer, "train", lambda timestep_log: (1, 0.0))
            trainer.learn_from_synthetic(episode_num=8, pair_num=16)
            assert len(trainer.preference_buffer.episode_ids) >= 8 and len(trainer.val_buffer.episode_ids) >= 2
            assert trainer.preference_buffer.num_pairs == 16 and trainer.val_buffer.num_pairs >= 1
        finally:
            trainer.env.close()


@pytest.mark.parametrize("strategy, member_loss", [("Entropy", False), ("KCenter", False),
                                                    ("KCenterDisagreement", True), ("Disagreement", True)])
def test_rounds_accumulate_the_labelled_pairs_and_select_queries(strategy, member_loss, monkeypatch):
    trainer = make_synthetic_trainer(2, member_loss=member_loss, sampling_strategy=strategy, query_candidates=2)
    try:
        trained = []
        monkeypatch.setattr(trainer, "train", lambda timestep_log: trained.append(trainer.preference_buffer.num_pairs) or (1, 0.0))
        queried = []
        query_pairs = trainer._query_pairs
        monkeypatch.setattr(trainer, "_query_pairs", lambda n, uniform: queried.append(uniform) or query_pairs(n, uniform))
        trainer.learn_from_synthetic(episode_num=8, pair_num=6, init=True)
        trainer.learn_from_synthetic(episode_num=8, pair_num=6, init=False)
        assert trained == [6, 12] and trainer.val_buffer.num_pairs == 2  # one validation pair per round
        assert queried == [True, False]  # the first round's queries are uniform (untrained RM)
        assert trainer.total_feedback == 12
        trainer.learn_from_synthetic(episode_num=8, pair_num=6, init=True)  # a new run starts over
        assert trained[-1] == 6
    finally:
        trainer.env.close()


@pytest.mark.parametrize("strategy, features, options", [
    ("Uniform", "mean", dict(teacher_segment_length=5)),
    ("Entropy", "mean", dict(teacher_segment_length=5)),
    ("KCenter", "states", dict(teacher_segment_length=5)),
    ("KCenterEntropy", "states", dict(teacher_episode_length=8)),
    ("KCenter", "mean", dict(teacher_episode_length=8, teacher_tie="first", teacher_thres_equal=0.0)),
])
def test_rounds_on_cut_queries(strategy, features, options, monkeypatch):
    trainer = make_synthetic_trainer(2, sampling_strategy=strategy, query_candidates=2, kcenter_features=features)
    try:
        monkeypatch.setattr(trainer, "train", lambda timestep_log: (1, 0.0))
        for i in range(2):
            trainer.learn_from_synthetic(episode_num=8, pair_num=6, teacher_config=options, init=(i == 0))
        buffer = trainer.preference_buffer
        length = options.get("teacher_segment_length", options.get("teacher_episode_length"))
        assert buffer.num_pairs == 12 and trainer.val_buffer.num_pairs == 2
        assert buffer.obs1_array.shape[1] <= length and buffer.mask2_array.sum(1).max() <= length
        if options.get("teacher_tie") == "first":
            assert set(buffer.labels_array) <= {0.0, 1.0}  # fail/fail pairs tie: B-Pref's Oracle answers
    finally:
        trainer.env.close()


def test_adaptive_thresholds_scale_with_the_queries_length(monkeypatch):
    # B-Pref Eq. 9: (H / T) R_avg eps
    trainer = make_synthetic_trainer(2)
    try:
        trainer._setup_synthetic_teacher(dict(teacher_segment_length=25))
        assert trainer._length_scale() == pytest.approx(25 / trainer.max_episode_length)
        trainer._setup_synthetic_teacher(None)
        assert trainer._length_scale() == 1.0
    finally:
        trainer.env.close()


def test_the_budget_of_queries_limits_the_rounds(monkeypatch):
    trainer = make_synthetic_trainer(2, max_feedback=10)
    try:
        trained = []
        monkeypatch.setattr(trainer, "train", lambda timestep_log: trained.append(trainer.preference_buffer.num_pairs) or (1, 0.0))
        for i in range(3):
            trainer.learn_from_synthetic(episode_num=8, pair_num=6, init=(i == 0))
        assert trained == [6, 10] and trainer.total_feedback == 10  # the second round asks the 4 left, the third none
    finally:
        trainer.env.close()


def test_a_round_whose_pairs_are_all_skipped_does_not_train(monkeypatch):
    trainer = make_synthetic_trainer(2)
    try:
        monkeypatch.setattr(trainer, "train", lambda timestep_log: pytest.fail("trained without pairs"))
        # A random policy rarely succeeds in 8 episodes: with a skip threshold every fail/fail pair is skipped
        monkeypatch.setattr(trainer, "set_teacher_thresholds", lambda margin: trainer.teacher.update(thres_skip=10.0))
        trainer.learn_from_synthetic(episode_num=8, pair_num=6)
        assert trainer.preference_buffer.num_pairs == 0 and trainer.feedback_rounds == 0
    finally:
        trainer.env.close()


def test_reward_learning_rounds_follow_the_frequency_in_steps():
    from src.train import reward_learning_rounds
    # The first rollout at or after each multiple of the frequency (with 4,096-step rollouts, a frequency of 10,000
    # retrained only once in the training phase: i % 10_000 == 0 only at i = 0 before 2,560,000)
    assert reward_learning_rounds(40_960, 4_096, 10_000) == [0, 12_288, 20_480, 32_768]
    assert reward_learning_rounds(540_672, 4_096, 40_960) == list(range(0, 540_672, 40_960))
    assert reward_learning_rounds(16_384, 4_096, 1_000) == [0, 4_096, 8_192, 12_288]


@pytest.mark.parametrize("script", ["train", "train_rm"])
def test_scripts_expose_the_member_loss_off_by_default(script):
    module = __import__(f"src.{script}", fromlist=["main"])
    assert {p.name: p.default for p in module.main.params}['rm_member_loss'] == 0


def test_train_exposes_the_teacher_options():
    from src import train
    defaults = {p.name: p.default for p in train.main.params}
    assert {key: defaults[key] for key in TEACHER_DEFAULTS} == TEACHER_DEFAULTS
    assert defaults['max_feedback'] == 0 and defaults['query_candidates'] == 10 and defaults['kcenter_features'] == 'mean'


# ----------------------------------------------------------------------------------------------------
# The ensemble's loss
# ----------------------------------------------------------------------------------------------------

def test_member_loss_trains_each_member_on_its_own_loss(reward_trainer):
    # With member_loss, the loss is the mean of the members' BCEs (B-Pref's ensemble); by default the BCE of their
    # mean return (every reward model so far)
    buffer = reward_trainer.preference_buffer
    add_episodes(buffer, [3, 4, 2, 5])
    buffer.separate_episodes()
    rng = np.random.default_rng(0)
    for start, end in buffer.episode_index:
        buffer.observations[start:end] = rng.integers(0, 11, size=buffer.observations[start:end].shape)
    buffer.prepare_pair_data(np.array([[0, 1], [2, 3], [1, 2]]), pair_labels=np.array([1.0, 0.0, 1.0]),
                             pair_mask=np.ones(3, dtype=bool))
    batch = next(buffer.get(3, shuffle=False))
    policy = reward_trainer.policy
    policy.eval()
    loss, per_member, _ = policy.evaluate(batch)
    returns1, returns2 = policy.member_returns(batch.data1), policy.member_returns(batch.data2)
    expected = th.nn.functional.binary_cross_entropy_with_logits(returns2.mean(0) - returns1.mean(0), batch.labels)
    th.testing.assert_close(loss, expected)
    th.testing.assert_close(per_member, th.stack([th.nn.functional.binary_cross_entropy_with_logits(
        returns2[i] - returns1[i], batch.labels) for i in range(policy.ensemble_size)]))
    policy.member_loss = True
    th.testing.assert_close(policy.evaluate(batch)[0], per_member.mean())


def test_member_returns_are_the_episode_returns(reward_trainer):
    buffer = reward_trainer.preference_buffer
    add_episodes(buffer, [3, 5])
    buffer.separate_episodes()
    policy = reward_trainer.policy
    policy.eval()
    with th.no_grad():
        returns = policy.member_returns(buffer.slice_data([(0, 3, 0), (3, 8, 0)]))  # padded to 5 steps
        for k, (start, end) in enumerate(buffer.episode_index):
            o = th.as_tensor(buffer.observations[start:end, 0], device=reward_trainer.device)
            a = th.as_tensor(buffer.actions[start:end, 0], device=reward_trainer.device).long().flatten()
            m = th.as_tensor(buffer.last_policy_mems[start:end, 0], device=reward_trainer.device)
            th.testing.assert_close(returns[:, k], policy.r_hat_members(o, a, m).sum(dim=1).squeeze(-1))


def test_equal_and_skip_read_the_plain_returns_and_preferences_the_myopic_ones():
    _, labels = teacher_labels([1.0], [1.0], [0.5], [0.9], teacher(thres_equal=0.01))
    assert labels[0] == 0.5
    _, labels = teacher_labels([1.0], [3.0], [0.5], [0.5], teacher(thres_equal=0.01, tie="second"))
    assert labels[0] == 1.0  # a tie of the myopic returns, not of the plain ones
    keep, _ = teacher_labels([1.0], [0.0], [0.0], [0.0], teacher(thres_skip=0.5))
    assert keep[0]
    np.random.seed(0)
    n = 20_000
    _, labels = teacher_labels(np.zeros(n), np.full(n, 5.0), np.zeros(n), np.zeros(n), teacher(beta=50.0))
    assert labels.mean() == pytest.approx(0.5, abs=0.03)  # beta reads the myopic returns


def test_mistakes_flip_a_stochastic_teacher_too():
    np.random.seed(0)
    n = 20_000
    _, labels = labels_of(np.zeros(n), np.full(n, 100.0), beta=1.0, eps_mistake=0.3)
    assert 1 - labels.mean() == pytest.approx(0.3, abs=0.02)


def test_the_equal_threshold_comes_before_the_tie_option():
    _, labels = labels_of([0.0], [0.0], tie="first", thres_equal=0.01)
    assert labels[0] == 0.5  # --teacher_tie needs --teacher_thres_equal=0


def test_the_teacher_options_reach_the_labels(reward_trainer):
    buffer = reward_trainer.preference_buffer
    buffer.synthetic_teacher = True
    add_episodes(buffer, [4, 4])
    buffer.separate_episodes()
    buffer.rewards[:] = 0.0
    buffer.rewards[0, 0] = 1.0
    buffer.rewards[7, 0] = 0.9
    buffer.prepare_pair_data(np.array([[0, 1]]), teacher=teacher(gamma=0.9))
    assert buffer.labels_array[0] == 1.0  # myopic: 0.9 at the end beats 1.0 at the start
    np.random.seed(0)
    pairs = np.tile([[1, 0]], (2000, 1))  # plain returns 0.9 and 1.0
    buffer.prepare_pair_data(pairs, teacher=teacher(beta=20.0))
    assert buffer.labels_array.mean() == pytest.approx(1 / (1 + np.exp(-20 * 0.1)), abs=0.04)
    buffer.prepare_pair_data(pairs, teacher=teacher(eps_mistake=0.3))
    assert buffer.labels_array.mean() == pytest.approx(0.7, abs=0.04)


def test_teacher_option_values_are_checked(reward_trainer):
    reward_trainer._setup_synthetic_teacher(dict(teacher_gamma=0.9, teacher_eps_mistake=0.1, teacher_tie="first"))
    settings = reward_trainer.teacher
    assert settings['gamma'] == 0.9 and settings['eps_mistake'] == 0.1 and settings['tie'] == "first"
    for bad in (dict(teacher_tie="x"), dict(teacher_segment_length=-1), dict(teacher_segment_length=1),
                dict(teacher_episode_length=1), dict(teacher_eps_skip=2.0)):
        with pytest.raises(ValueError):
            reward_trainer._setup_synthetic_teacher(bad)


def test_round_sizes_are_checked():
    check_round_options(8, 16, 20)
    for sizes in [(0, 16, 20), (30, 16, 20), (6, 16, 20), (8, 0, 20), (8, 16, 20, 0), (8, 16, 20, 10, -1)]:
        with pytest.raises(ValueError):
            check_round_options(*sizes)
    with pytest.raises(ValueError, match="at least 2 members"):
        check_synthetic_options("Disagreement", True, ensemble_size=1)


def test_entropy_stays_finite_and_symmetric_on_float32_returns():
    # A float32 probability rounds to 1 from a return gap of 17.5, where the entropy became NaN, in one order of the
    # sides only, and the NaN of one member discarded the whole pair
    returns = np.array([[0.0, 25.0], [0.0, 0.1], [0.0, -0.1]], dtype=np.float32)
    forward, backward = entropy_scores(returns, np.array([[0, 1]])), entropy_scores(returns, np.array([[1, 0]]))
    assert np.isfinite(forward[0]) and forward[0] == pytest.approx(backward[0])
    assert forward[0] == pytest.approx(2 * np.log(2) / 3, rel=1e-2)


def test_select_pairs_ranks_by_the_strategy():
    pairs = np.array([[0, 1], [2, 3]])
    returns = np.array([[0.0, 9.0, 0.0, 0.0]])
    np.testing.assert_array_equal(select_pairs("Entropy", pairs, 1, predictor_returns=returns), [1])
    members = np.array([[0.0, 0.0, 0.0, 3.0], [0.0, 0.0, 0.0, -3.0]])
    chosen = select_pairs("KCenterDisagreement", pairs, 1, member_returns=members,
                          predictor_returns=np.array([[0.0, 0.0, 0.0, 3.0]]),
                          candidate_features=np.array([[0.0], [1.0]]), labelled_features=np.array([[0.0]]))
    np.testing.assert_array_equal(chosen, [1])  # disagreement ranks pair 1 first, entropy would rank pair 0


def test_pair_features_ignore_the_padding(reward_trainer):
    buffer = reward_trainer.preference_buffer
    buffer.synthetic_teacher = True
    add_episodes(buffer, [4, 2, 3, 3])
    buffer.separate_episodes()
    buffer.observations[:] = 7
    buffer.prepare_pair_data(queries=np.array([[[0, 4, 0], [6, 9, 0]], [[4, 6, 0], [9, 12, 0]]]), teacher=teacher())
    assert (buffer.pair_features("mean") == 7).all()


def test_episode_returns_are_the_true_returns(reward_trainer):
    buffer = synthetic_buffer(reward_trainer, [3, 3], 1.0)
    np.testing.assert_array_equal(buffer.episode_returns(), [3.0, 6.0])


def test_episode_length_pairs_are_distinct(reward_trainer):
    buffer = reward_trainer.preference_buffer
    add_episodes(buffer, [10, 2, 7])
    buffer.separate_episodes()
    for seed in range(20):
        np.random.seed(seed)
        queries = buffer.sample_queries(3, episode_length=5)
        assert len({tuple(sorted(pair)) for pair in queries[..., 0].tolist()}) == 3


@pytest.mark.parametrize("options, length", [(dict(teacher_segment_length=25), 25), (dict(teacher_episode_length=25), 25),
                                             (dict(), None), (dict(teacher_segment_length=10 ** 6), None)])
def test_rounds_set_the_eq9_thresholds(options, length, monkeypatch):
    trainer = make_synthetic_trainer(2)
    try:
        monkeypatch.setattr(trainer, "train", lambda timestep_log: (1, 0.0))
        seen = []

        def returns():
            seen.append(np.arange(1.0, 9.0) + len(seen))
            return seen[-1]
        monkeypatch.setattr(trainer.preference_buffer, "episode_returns", returns)
        for i in range(2):  # (a new margin each round)
            trainer.learn_from_synthetic(episode_num=8, pair_num=6, init=(i == 0),
                                         teacher_config=dict(options, teacher_eps_skip=0.1, teacher_eps_equal=0.2))
            scale = (length or trainer.max_episode_length) / trainer.max_episode_length
            assert trainer.teacher['thres_skip'] == pytest.approx(seen[-1].mean() * scale * 0.1)
            assert trainer.teacher['thres_equal'] == pytest.approx(seen[-1].mean() * scale * 0.2)
    finally:
        trainer.env.close()


def test_validation_queries_are_cut_like_the_training_ones_and_use_the_same_teacher(monkeypatch):
    trainer = make_synthetic_trainer(2)
    try:
        monkeypatch.setattr(trainer, "train", lambda timestep_log: (1, 0.0))
        trainer.learn_from_synthetic(episode_num=8, pair_num=16, teacher_config=dict(
            teacher_segment_length=5, teacher_tie="first", teacher_thres_equal=0.0))
        assert 1 <= trainer.val_buffer.num_pairs <= 4
        assert trainer.val_buffer.obs1_array.shape[1] <= 5 and trainer.val_buffer.obs2_array.shape[1] <= 5
        assert set(trainer.val_buffer.labels_array) <= {0.0, 1.0}
    finally:
        trainer.env.close()


@pytest.mark.parametrize("strategy, member_loss", [("Entropy", False), ("KCenter", False), ("KCenterEntropy", False),
                                                    ("Disagreement", True)])
def test_the_loop_queries_what_the_strategy_selects(strategy, member_loss, monkeypatch):
    trainer = make_synthetic_trainer(2, member_loss=member_loss, sampling_strategy=strategy, query_candidates=3)
    try:
        monkeypatch.setattr(trainer, "train", lambda timestep_log: (1, 0.0))
        trainer.learn_from_synthetic(episode_num=8, pair_num=6)
        selection, drawn = {}, []
        select, sample = rm_trainer_module.select_pairs, trainer._sample_queries

        def spy(name, candidates, n, **scores):
            chosen = select(name, candidates, n, **scores)[::-1]
            selection.update(scores, name=name, candidates=candidates, chosen=chosen)
            return chosen
        monkeypatch.setattr(rm_trainer_module, "select_pairs", spy)
        monkeypatch.setattr(trainer, "_sample_queries", lambda buffer, n: drawn.append(sample(buffer, n)) or drawn[-1])
        queries = trainer._query_pairs(6, uniform=False)
        assert selection['name'] == strategy and len(drawn[-1]) == len(selection['candidates']) == 18
        np.testing.assert_array_equal(queries, drawn[-1][selection['chosen']])
        _, sides = np.unique(drawn[-1].reshape(-1, 3), axis=0, return_inverse=True)
        np.testing.assert_array_equal(selection['candidates'], sides.reshape(-1, 2))
        if strategy == "Entropy":
            assert selection['predictor_returns'].shape[0] == 1  # the RM's own predictor, with the mean loss
        if "KCenter" in strategy:
            buffer = trainer.preference_buffer
            assert len(selection['labelled_features']) == 6
            np.testing.assert_allclose(selection['candidate_features'],
                                       buffer.slice_features(drawn[-1].reshape(-1, 3)).reshape(18, -1))
    finally:
        trainer.env.close()


def test_skipped_queries_spend_the_budget_and_keep_the_earlier_pairs(monkeypatch):
    trainer = make_synthetic_trainer(2, max_feedback=10)
    try:
        monkeypatch.setattr(trainer, "train", lambda timestep_log: (1, 0.0))
        trainer.learn_from_synthetic(episode_num=8, pair_num=4)
        assert trainer.preference_buffer.num_pairs == 4
        monkeypatch.setattr(trainer, "set_teacher_thresholds", lambda margin: trainer.teacher.update(thres_skip=10.0))
        trainer.learn_from_synthetic(episode_num=8, pair_num=4, init=False)
        assert trainer.total_feedback == 8 and trainer.preference_buffer.num_pairs == 4
    finally:
        trainer.env.close()


def test_skipping_all_pairs_without_accumulating_replaces_them(reward_trainer):
    buffer = synthetic_buffer(reward_trainer, [3, 3, 3, 3])
    buffer.prepare_pair_data(np.array([[1, 2]]), teacher=teacher())
    assert buffer.prepare_pair_data(np.array([[0, 0]]), teacher=teacher(thres_skip=0.5)) == 0
    assert buffer.num_pairs == 0


def test_a_round_trains_on_its_labels_without_validation_pairs(monkeypatch):
    # The queries' labels are paid for: without a validation pair (all skipped) the RM still trains, for all its epochs
    trainer = make_synthetic_trainer(2)
    try:
        real = PreferenceBuffer.prepare_pair_data
        monkeypatch.setattr(PreferenceBuffer, "prepare_pair_data",
                            lambda self, *a, **k: 0 if self is trainer.val_buffer else real(self, *a, **k))
        trainer.reward_epochs = 2
        trainer.learn_from_synthetic(episode_num=8, pair_num=6)
        assert trainer.val_buffer.num_pairs == 0 and trainer.feedback_rounds == 1
        assert np.isnan(trainer.validation_loss())
    finally:
        trainer.env.close()


def test_init_starts_a_new_run_over(monkeypatch):
    trainer = make_synthetic_trainer(2)
    try:
        monkeypatch.setattr(trainer, "train", lambda timestep_log: (1, 0.0))
        trainer.learn_from_synthetic(episode_num=8, pair_num=6)
        trainer.learn_from_synthetic(episode_num=8, pair_num=6, init=False)
        trainer.learn_from_synthetic(episode_num=8, pair_num=6, init=True)
        assert trainer.total_feedback == 6 and trainer.feedback_rounds == 1 and trainer.val_buffer.num_pairs == 1
    finally:
        trainer.env.close()


def test_bad_options_fail_before_any_collection(monkeypatch):
    trainer = make_synthetic_trainer(2, sampling_strategy="Nope")
    try:
        monkeypatch.setattr(trainer, "collect_rollouts", lambda *a, **k: pytest.fail("collected"))
        with pytest.raises(ValueError, match="Unknown sampling"):
            trainer.learn_from_synthetic(episode_num=8, pair_num=6)
        trainer.sampling_strategy, trainer.kcenter_features = "KCenter", "states"
        with pytest.raises(ValueError, match="fixed-length"):
            trainer.learn_from_synthetic(episode_num=8, pair_num=6)
        trainer.kcenter_features = "mean"
        trainer.policy.own_memories = True
        with pytest.raises(ValueError, match="own memories"):
            trainer.learn_from_synthetic(episode_num=8, pair_num=6, teacher_config=dict(teacher_segment_length=5))
    finally:
        trainer.env.close()


def run_train_script(tmp_path, monkeypatch, *options):
    # train.py's command line, through its synthetic loop, with the rounds recorded instead of run
    from click.testing import CliRunner
    from src import train as train_script
    rounds = []
    monkeypatch.setattr(train_script.RewardModelTrainer, "learn_from_synthetic",
                        lambda self, **kwargs: rounds.append((self, kwargs)))
    result = CliRunner().invoke(train_script.main, [
        f"--log_dir={tmp_path}", "--env_source=minigrid", "--game_name=Empty-5x5", "--num_processes=2", "--n_steps=16",
        "--batch_size=32", "--total_steps=128", "--pretrain_percentage=0.5", "--reward_learning_frequency=32",
        "--features_dim=32", "--model_features_dim=32", "--latents_dim=32", "--model_latents_dim=32",
        "--preference_buffer_capacity=20", "--episode_num=8", *options])
    return result, rounds


def saved_reward_model_kwargs(tmp_path):
    path = next(tmp_path.rglob("r_model_kwargs.pkl"))
    with open(path, "rb") as file:
        return pickle.load(file)


def test_max_episode_steps_reaches_the_trainer_only_when_set(tmp_path, monkeypatch):
    result, rounds = run_train_script(tmp_path / "default", monkeypatch)
    assert result.exit_code == 0, result.output
    assert rounds[0][0].max_episode_steps == 0
    assert "max_episode_steps" not in saved_reward_model_kwargs(tmp_path / "default")

    result, rounds = run_train_script(tmp_path / "capped", monkeypatch, "--max_episode_steps=6")
    assert result.exit_code == 0, result.output
    trainer = rounds[0][0]
    assert trainer.max_episode_steps == 6 and trainer.max_episode_length == 6
    assert trainer.preference_buffer.buffer_size == 20 * 6
    assert saved_reward_model_kwargs(tmp_path / "capped")["max_episode_steps"] == 6


def test_the_command_line_reaches_the_rounds(tmp_path, monkeypatch):
    result, rounds = run_train_script(
        tmp_path, monkeypatch, "--pair_num=6", "--max_feedback=30", "--query_candidates=4", "--kcenter_features=states",
        "--sampling_strategy=KCenterDisagreement", "--rm_member_loss=1", "--teacher_beta=2", "--teacher_gamma=0.9",
        "--teacher_eps_mistake=0.1", "--teacher_eps_skip=0.2", "--teacher_eps_equal=0.3", "--teacher_thres_equal=0",
        "--teacher_tie=first", "--teacher_segment_length=7")
    assert result.exit_code == 0, result.output
    assert len(rounds) == 2  # steps 0 and 32 of the training phase's 64 (rollouts of 2 x 16)
    trainer, kwargs = rounds[0]
    assert kwargs["episode_num"] == 8 and kwargs["pair_num"] == 6 and kwargs["init"] and not rounds[1][1]["init"]
    assert kwargs["teacher_config"] == dict(
        teacher_beta=2.0, teacher_gamma=0.9, teacher_eps_mistake=0.1, teacher_eps_skip=0.2, teacher_eps_equal=0.3,
        teacher_thres_equal=0.0, teacher_tie="first", teacher_episode_length=0, teacher_segment_length=7)
    assert trainer.max_feedback == 30 and trainer.query_candidates == 4 and trainer.kcenter_features == "states"
    assert trainer.sampling_strategy == "KCenterDisagreement" and trainer.policy.member_loss


@pytest.mark.parametrize("options", [
    ("--sampling_strategy=SwissInfoGain",), ("--sampling_strategy=Disagreement",), ("--teacher_gamma=0",),
    ("--teacher_segment_length=1",), ("--teacher_segment_length=5", "--teacher_episode_length=5"),
    ("--kcenter_features=states", "--sampling_strategy=KCenter"), ("--episode_num=4",), ("--pair_num=0",),
])
def test_bad_options_fail_before_the_pretraining(options, tmp_path, monkeypatch):
    from src.algo.ppo_trainer import PPOTrainer
    monkeypatch.setattr(PPOTrainer, "learn", lambda *a, **k: pytest.fail("pretrained"))
    result, _ = run_train_script(tmp_path, monkeypatch, *options)
    assert result.exit_code != 0 and isinstance(result.exception, ValueError)


@pytest.fixture
def reward_trainer():
    trainer = make_reward_trainer()
    yield trainer
    trainer.env.close()
