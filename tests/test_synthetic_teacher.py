"""Tests of the synthetic teacher (B-Pref's SimTeacher and query selection) and its reward-learning loop."""
import numpy as np
import pytest
import torch as th
from stable_baselines3.common.vec_env import VecTransposeImage
from torch import nn

from src.algo.buffers.preference_buffer import myopic_returns, teacher_labels
from src.algo.common_models.cnns import BatchNormCnnFeaturesExtractor
from src.algo.ppo_model import PPOModel
from src.algo.reward_models.mlp_ensemble import MLPEnsemble
from src.algo.reward_models.rm_trainer import RewardModelTrainer, TEACHER_DEFAULTS, check_synthetic_options
from src.algo.reward_models.sampling_strategies.bpref import disagreement_scores, entropy_scores, kcenter_greedy, \
    select_pairs, uniform_pairs
from src.utils.enum_types import ModelType
from tests.common import FEATURES_DIM, make_minigrid_env, make_policy_kwargs
from tests.test_pipeline import add_episodes, make_reward_trainer


def teacher(**overrides):
    # The teacher dict of `RewardModelTrainer._setup_synthetic_teacher` (B-Pref's Oracle: no equal threshold)
    return dict(dict(beta=-1.0, gamma=1.0, eps_mistake=0.0, eps_skip=0.0, eps_equal=0.0, thres_equal=0.0,
                     thres_skip=0.0), **overrides)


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
                                          thres_equal=0.01, thres_skip=0.0)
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
    assert defaults['max_feedback'] == 0 and defaults['query_candidates'] == 10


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
        returns = policy.member_returns(buffer.episode_data([0, 1]))  # padded to 5 steps
        for k, (start, end) in enumerate(buffer.episode_index):
            o = th.as_tensor(buffer.observations[start:end, 0], device=reward_trainer.device)
            a = th.as_tensor(buffer.actions[start:end, 0], device=reward_trainer.device).long().flatten()
            m = th.as_tensor(buffer.last_policy_mems[start:end, 0], device=reward_trainer.device)
            th.testing.assert_close(returns[:, k], policy.r_hat_members(o, a, m).sum(dim=1).squeeze(-1))


@pytest.fixture
def reward_trainer():
    trainer = make_reward_trainer()
    yield trainer
    trainer.env.close()
