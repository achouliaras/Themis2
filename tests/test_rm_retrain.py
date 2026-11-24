"""Tests of --rm_retrain: whether each feedback iteration trains the reward model anew or from its last weights."""
import itertools
import os
import types

import numpy as np
import pytest
import torch as th
from stable_baselines3.common.save_util import load_from_zip_file

from src.algo.reward_models.rm_trainer import RM_RETRAIN, RewardModelTrainer, retrain_seed, stable_validation_draw
from src.algo.reward_models.sampling_strategies.bpref_human import load_reward_model, reward_model_checkpoint
from src.algo.sac_rollout import SACRollout
from tests.test_bpref_human import save_run
from tests.test_pipeline import make_reward_trainer, prepare_validation_pairs, write_labels, write_trajectories
from tests.test_rm_design import clone_state, make_design_trainer
from tests.test_synthetic_teacher import make_synthetic_trainer, run_train_script, saved_reward_model_kwargs


def same_state(first, second):
    return first.keys() == second.keys() and all(th.equal(first[k].cpu(), second[k].cpu()) for k in first)


def weights_of(policy):
    # The parameters only (BatchNorm's counters start alike in every new model)
    return {name: param.detach().clone() for name, param in policy.named_parameters()}


def optimizer_params(policy):
    return [id(param) for group in policy.model_optimizer.param_groups for param in group['params']]


def rng_states():
    cuda = th.cuda.get_rng_state_all() if th.cuda.is_initialized() else []
    return th.get_rng_state(), cuda, th.initial_seed(), np.random.get_state()[1].copy()


def same_rng_states(first, second):
    return (th.equal(first[0], second[0]) and len(first[1]) == len(second[1])
            and all(th.equal(a, b) for a, b in zip(first[1], second[1]))
            and first[2] == second[2] and np.array_equal(first[3], second[3]))


# ----------------------------------------------------------------------------------------------------
# The option
# ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("script, default", [("train", "continue"), ("train_rm", "fresh")])
def test_the_scripts_keep_their_current_behaviour_by_default(script, default):
    module = __import__(f"src.{script}", fromlist=["main"])
    option = {p.name: p for p in module.main.params}['rm_retrain']
    assert option.default == default and tuple(option.type.choices) == RM_RETRAIN


def test_the_trainer_continues_by_default_and_refuses_unknown_modes():
    trainer = make_reward_trainer()
    try:
        assert trainer.rm_retrain == "continue"
    finally:
        trainer.env.close()
    with pytest.raises(ValueError, match="rm_retrain"):
        make_reward_trainer(rm_retrain="warm")


def test_retrain_seeds_differ_from_the_run_seed_and_between_rounds_and_runs():
    seeds = {(run, k): retrain_seed(run, k) for run in range(5) for k in range(1, 50)}
    assert len(set(seeds.values())) == len(seeds)
    assert all(seed % 2**31 != run for (run, _), seed in seeds.items())  # (`init_module_with_name` masks 31 bits)
    assert retrain_seed(3, 7) == retrain_seed(3, 7)
    with pytest.raises(ValueError, match="Round 0"):
        retrain_seed(0, 0)


# ----------------------------------------------------------------------------------------------------
# Synthetic teacher (train.py)
# ----------------------------------------------------------------------------------------------------

def record_rounds(trainer, monkeypatch):
    """Replaces the training of each round by a step that moves every weight, recording the model it starts from."""
    rounds = []

    def train(timestep_log):
        policy = trainer.policy
        rounds.append(dict(policy=policy, optimizer=policy.model_optimizer, start=weights_of(policy),
                           optimizer_state=len(policy.model_optimizer.state), optimizer_params=optimizer_params(policy),
                           lrs=[group['lr'] for group in policy.model_optimizer.param_groups],
                           pairs=trainer.preference_buffer.num_pairs, val_pairs=trainer.val_buffer.num_pairs))
        with th.no_grad():
            for param in policy.parameters():
                param.add_(1.0)
        rounds[-1]["end"] = weights_of(policy)
        return 1, 0.0
    monkeypatch.setattr(trainer, "train", train)
    return rounds


def run_rounds(trainer, n_rounds=3):
    for i in range(n_rounds):
        trainer.learn_from_synthetic(episode_num=8, pair_num=6, init=(i == 0))


def test_synthetic_rounds_continue_from_the_previous_weights_by_default(monkeypatch):
    trainer = make_synthetic_trainer(2)
    try:
        rounds = record_rounds(trainer, monkeypatch)
        run_rounds(trainer)
        assert all(r["policy"] is rounds[0]["policy"] and r["optimizer"] is rounds[0]["optimizer"] for r in rounds)
        assert same_state(rounds[1]["start"], rounds[0]["end"]) and same_state(rounds[2]["start"], rounds[1]["end"])
        assert [r["pairs"] for r in rounds] == [6, 12, 18] and [r["val_pairs"] for r in rounds] == [1, 2, 3]
    finally:
        trainer.env.close()


def test_synthetic_fresh_rounds_train_a_new_model_and_optimizer_on_all_the_pairs(monkeypatch):
    trainer = make_synthetic_trainer(2, rm_retrain="fresh", learning_rate=1e-3)
    try:
        rounds = record_rounds(trainer, monkeypatch)
        run_rounds(trainer)
        policies = [r["policy"] for r in rounds]
        assert len({id(policy) for policy in policies}) == 3
        assert len({id(r["optimizer"]) for r in rounds}) == 3
        # Each round's optimizer has no state yet, steps the new model's parameters, at the reward learning rate
        for r in rounds:
            assert r["optimizer_state"] == 0 and r["lrs"] and all(lr == 1e-3 for lr in r["lrs"])
            assert r["optimizer_params"] == [id(param) for param in r["policy"].parameters()]
        # New weights: not the previous round's, nor those of the first model or of another round
        for k in (1, 2):
            assert not same_state(rounds[k]["start"], rounds[k - 1]["end"])
            assert not same_state(rounds[k]["start"], rounds[0]["start"])
        assert not same_state(rounds[1]["start"], rounds[2]["start"])
        # The labelled pairs and the validation pairs still accumulate
        assert [r["pairs"] for r in rounds] == [6, 12, 18] and [r["val_pairs"] for r in rounds] == [1, 2, 3]
        assert trainer.policy is policies[-1]
    finally:
        trainer.env.close()


def test_fresh_rounds_number_their_models_from_the_first_round_of_each_run(monkeypatch):
    # The first round of a run (init) trains the model it has; the next ones a new model each, numbered by the rounds
    # that trained
    trainer = make_synthetic_trainer(2, rm_retrain="fresh")
    try:
        record_rounds(trainer, monkeypatch)
        reinits = []
        reinit = trainer._reinit_reward_model
        monkeypatch.setattr(trainer, "_reinit_reward_model", lambda k: reinits.append(k) or reinit(k))
        trainer.learn_from_synthetic(episode_num=8, pair_num=6, init=True)
        trainer.learn_from_synthetic(episode_num=8, pair_num=6, init=False)
        trainer.learn_from_synthetic(episode_num=8, pair_num=6, init=True)  # a new run: its first model is not new
        trainer.learn_from_synthetic(episode_num=8, pair_num=6, init=False)
        assert reinits == [1, 1]
    finally:
        trainer.env.close()


def test_a_new_model_is_drawn_from_its_round_seed_and_leaves_the_global_generators_alone():
    trainer = make_reward_trainer()
    try:
        first = weights_of(trainer.policy)
        before = rng_states()
        trainer._reinit_reward_model(1)
        assert same_rng_states(before, rng_states())
        round_1 = weights_of(trainer.policy)
        trainer._reinit_reward_model(2)
        round_2 = weights_of(trainer.policy)
        trainer._reinit_reward_model(1)
        assert same_state(weights_of(trainer.policy), round_1)  # the same round, the same model
        assert not same_state(round_1, first) and not same_state(round_2, first) and not same_state(round_1, round_2)
        # The first model is the run seed's: drawing it again gives it back
        trainer._setup_model()
        assert same_state(weights_of(trainer.policy), first)
    finally:
        trainer.env.close()


def test_a_new_model_copies_the_agents_current_networks_with_init_from_rl():
    trainer = make_reward_trainer(rm_init_from_rl='value')
    try:
        rl_policy = trainer.rl_policy
        with th.no_grad():  # the agent trained since the first round
            for param in itertools.chain(rl_policy.features_extractor.parameters(),
                                         rl_policy.mlp_extractor.value_latent_nn.parameters()):
                param.add_(0.5)
        old_policy = trainer.policy
        trainer._reinit_reward_model(1)
        policy = trainer.policy
        assert policy is not old_policy and policy.encoder_frozen
        for cnn, _ in policy._encoders():
            assert same_state(cnn.state_dict(), rl_policy.features_extractor.state_dict())
            assert not any(param.requires_grad for param in cnn.parameters())
        rl_first = rl_policy.mlp_extractor.value_latent_nn[0]
        for member in policy.ensemble_nn:
            assert th.equal(member.nn[0].weight[:, :rl_first.in_features], rl_first.weight)
        # The optimizer steps the new model's parameters
        assert optimizer_params(policy) == [id(param) for param in policy.parameters()]
    finally:
        trainer.env.close()


def test_sac_relabels_its_replay_buffer_for_the_new_model():
    # SAC's replay buffer is relabelled when the reward model's fingerprint changes (`SACRollout.relabel_rm_rewards`)
    trainer = make_reward_trainer()
    try:
        before = SACRollout._get_reward_model_fingerprint(trainer)
        trainer._reinit_reward_model(1)
        after = SACRollout._get_reward_model_fingerprint(trainer)
        assert before != after and after[0] == id(trainer.policy)
    finally:
        trainer.env.close()


def test_train_passes_the_option_to_the_trainer_only_when_fresh(tmp_path, monkeypatch):
    result, rounds = run_train_script(tmp_path / "default", monkeypatch)
    assert result.exit_code == 0, result.output
    assert rounds[0][0].rm_retrain == "continue"
    assert "rm_retrain" not in saved_reward_model_kwargs(tmp_path / "default")

    result, rounds = run_train_script(tmp_path / "fresh", monkeypatch, "--rm_retrain=fresh")
    assert result.exit_code == 0, result.output
    assert rounds[0][0].rm_retrain == "fresh"
    assert saved_reward_model_kwargs(tmp_path / "fresh")["rm_retrain"] == "fresh"


@pytest.mark.parametrize("mode", RM_RETRAIN)
def test_the_option_survives_a_save_and_a_load_and_is_left_out_at_its_default(mode, tmp_path):
    trainer = make_reward_trainer(rm_retrain=mode, device="cpu")
    try:
        path = str(tmp_path / "reward_model")
        trainer.save(path)
        data = load_from_zip_file(path + ".zip", device="cpu")[0]
        assert ("rm_retrain" in data) == (mode == "fresh")
        loaded = RewardModelTrainer.load(path + ".zip", env=None, device="cpu", rl_policy=trainer.rl_policy,
                                         preference_buffer_capacity=1, max_episode_steps=1, n_envs=1)
        assert loaded.rm_retrain == mode
        assert same_state(loaded.policy.state_dict(), trainer.policy.state_dict())
    finally:
        trainer.env.close()


# ----------------------------------------------------------------------------------------------------
# Human pipeline (train_rm.py)
# ----------------------------------------------------------------------------------------------------

def write_labelled_clips(data_dir, n=6):
    names = [f"traj00_{i:02d}_00" for i in range(n)]
    write_trajectories(data_dir, [(name, 3 + i % 3) for i, name in enumerate(names)])
    write_labels(data_dir, [(f"{a}__{b}.mp4", ("Left", "Right")[(i + j) % 2], 0, 0)
                            for (i, a), (j, b) in itertools.combinations(enumerate(names), 2)])


def record_human_training(trainer, monkeypatch):
    received = {}

    def train(timestep_log, keep_start=False):
        received.update(start=clone_state(trainer.policy), keep_start=keep_start)
        return 1, 0.0
    monkeypatch.setattr(trainer, "train", train)
    return received


def save_trained(trainer, run_dir, step=64):
    # A reward model of an earlier iteration, with weights of its own
    with th.no_grad():
        for param in trainer.policy.parameters():
            param.add_(0.25)
    path = run_dir / "reward_models" / f"reward_model_step_{step}"
    trainer.save(str(path))
    return str(path) + ".zip"


def test_human_iterations_train_a_new_model_by_default(tmp_path, monkeypatch):
    write_labelled_clips(tmp_path)
    earlier = make_design_trainer()
    initial = clone_state(earlier.policy)
    save_trained(earlier, tmp_path)
    earlier.env.close()
    trainer = make_design_trainer()
    try:
        received = record_human_training(trainer, monkeypatch)
        trainer.learn_from_human(data_path=str(tmp_path), preference_path=str(tmp_path), curr_iter=1)
        assert not received["keep_start"]
        assert same_state(received["start"], initial)  # the run seed's new model, not the saved one (moved by 0.25)
    finally:
        trainer.env.close()


def test_human_continue_starts_from_the_saved_weights(tmp_path, monkeypatch):
    write_labelled_clips(tmp_path)
    earlier = make_design_trainer()
    path = save_trained(earlier, tmp_path)
    saved = clone_state(earlier.policy)
    earlier.env.close()
    trainer = make_design_trainer()
    try:
        received = record_human_training(trainer, monkeypatch)
        trainer.learn_from_human(data_path=str(tmp_path), preference_path=str(tmp_path), curr_iter=1, start_from=path)
        assert received["keep_start"] and same_state(received["start"], saved)
        assert len(trainer.policy.model_optimizer.state) == 0  # (the optimizer's state is not saved)
    finally:
        trainer.env.close()


def test_human_continue_with_init_from_rl_keeps_the_encoder_frozen(tmp_path, monkeypatch):
    write_labelled_clips(tmp_path)
    earlier = make_design_trainer(rm_init_from_rl="value")
    path = save_trained(earlier, tmp_path)
    saved = clone_state(earlier.policy)
    earlier.env.close()
    trainer = make_design_trainer(rm_init_from_rl="value")
    try:
        received = record_human_training(trainer, monkeypatch)
        trainer.learn_from_human(data_path=str(tmp_path), preference_path=str(tmp_path), curr_iter=1, start_from=path)
        assert same_state(received["start"], saved) and trainer.policy.encoder_frozen
        assert not any(param.requires_grad for cnn, _ in trainer.policy._encoders() for param in cnn.parameters())
    finally:
        trainer.env.close()


@pytest.mark.parametrize("saved, run, message", [
    (dict(design=("shared", "same", "member_mean", "joint")), {}, "--rm_loss=member_mean"),
    ({}, dict(design=("separate", "same", "mean_return", "joint")), "--rm_encoder=shared"),
    (dict(ensemble_size=2), {}, "ensemble_size is 2 there and 3 here"),
    (dict(rm_kwargs=dict(model_latents_dim=16)), {}, "model_latents_dim"),
    (dict(rm_init_from_rl="value"), {}, "--rm_init_from_rl=value"),
], ids=["loss", "encoder", "ensemble", "latents", "init-from-rl"])
def test_human_continue_refuses_a_reward_model_of_other_options(saved, run, message, tmp_path, monkeypatch):
    write_labelled_clips(tmp_path)
    earlier = make_design_trainer(**saved)
    path = save_trained(earlier, tmp_path)
    earlier.env.close()
    trainer = make_design_trainer(**run)
    try:
        monkeypatch.setattr(trainer, "load_preference_data", lambda *args: pytest.fail("read the labels"))
        monkeypatch.setattr(trainer, "train", lambda *args, **kwargs: pytest.fail("trained"))
        with pytest.raises(ValueError, match=message) as error:
            trainer.learn_from_human(data_path=str(tmp_path), preference_path=str(tmp_path), curr_iter=1,
                                     start_from=path)
        assert "--rm_retrain=fresh" in str(error.value)
    finally:
        trainer.env.close()


def test_train_rm_starts_from_the_latest_earlier_reward_model(tmp_path, capsys):
    from src.train_rm import start_checkpoint
    config = types.SimpleNamespace(log_dir=str(tmp_path), rm_retrain="continue")
    assert start_checkpoint(config, 64) is None
    assert "a fresh one is trained" in capsys.readouterr().out
    rm_dir = tmp_path / "reward_models"
    rm_dir.mkdir()
    for step, mtime in ((64, 1e9), (128, 2e9), (192, 3e9)):
        (rm_dir / f"reward_model_step_{step}.zip").write_bytes(b"")
        os.utime(rm_dir / f"reward_model_step_{step}.zip", (mtime, mtime))
    assert start_checkpoint(config, 256) == str(rm_dir / "reward_model_step_192.zip")
    # A rerun of a step replaces its reward model: it starts from the one before
    assert start_checkpoint(config, 192) == str(rm_dir / "reward_model_step_128.zip")
    assert start_checkpoint(types.SimpleNamespace(log_dir=str(tmp_path), rm_retrain="fresh"), 256) is None
    # The latest reward model is the one the human pipeline's samplers score with
    assert reward_model_checkpoint(str(tmp_path)) == str(rm_dir / "reward_model_step_192.zip")


def test_human_continue_round_trip(tmp_path):
    # An iteration trains a fresh model (no earlier one), the next continues from it, and its saved model loads as
    # train.py's human branch and the B-Pref samplers load it
    from src.train_rm import start_checkpoint
    write_labelled_clips(tmp_path)
    config = types.SimpleNamespace(log_dir=str(tmp_path), rm_retrain="continue")
    first = make_design_trainer(reward_epochs=2, device="cpu")
    try:
        assert start_checkpoint(config, 64) is None
        first.learn_from_human(data_path=str(tmp_path), preference_path=str(tmp_path), curr_iter=0)
        save_run(tmp_path, first)  # pretrain_model_64 and reward_models/reward_model_step_64
    finally:
        first.env.close()
    second = make_design_trainer(reward_epochs=2, device="cpu")
    try:
        start = start_checkpoint(config, 128)
        assert start == str(tmp_path / "reward_models" / "reward_model_step_64.zip")
        second.learn_from_human(data_path=str(tmp_path), preference_path=str(tmp_path), curr_iter=1, start_from=start)
        later = tmp_path / "reward_models" / "reward_model_step_128"
        second.save(str(later))
        os.utime(str(later) + ".zip", (4e9, 4e9))
        loaded = RewardModelTrainer.load(str(later) + ".zip", env=None, device="cpu", rl_policy=second.rl_policy,
                                         policy_kwargs=second.policy_kwargs, preference_buffer_capacity=1,
                                         max_episode_steps=1, n_envs=1)
        assert same_state(loaded.policy.state_dict(), second.policy.state_dict())
        assert loaded.rm_retrain == "continue" and "rm_retrain" not in load_from_zip_file(str(later) + ".zip")[0]
        assert load_reward_model(str(tmp_path)).rm_path == str(later) + ".zip"
        assert start_checkpoint(config, 192) == str(later) + ".zip"
    finally:
        second.env.close()


# ----------------------------------------------------------------------------------------------------
# The starting model as a candidate (epoch 0)
# ----------------------------------------------------------------------------------------------------

def scripted_validation(trainer, monkeypatch, losses):
    """Each call of the validation loss returns the next of `losses`, recording the model it was given."""
    models = []
    losses = iter(losses)

    def validation_loss():
        models.append(clone_state(trainer.policy))
        return next(losses)
    monkeypatch.setattr(trainer, "validation_loss", validation_loss)
    return models


@pytest.fixture
def epoch_trainer():
    trainer = make_reward_trainer(reward_epochs=3, learning_rate=1e-2, reward_batch_size=3)
    prepare_validation_pairs(trainer)
    yield trainer
    trainer.env.close()


def test_the_starting_model_is_kept_when_no_epoch_beats_it(epoch_trainer, monkeypatch):
    start = clone_state(epoch_trainer.policy)
    models = scripted_validation(epoch_trainer, monkeypatch, [0.1, 0.5, 0.4, 0.3])
    epochs, best = epoch_trainer.train(timestep_log=0, keep_start=True)
    assert len(models) == 4 and same_state(models[0], start)
    assert (epochs, best) == (3, 0.1) and same_state(epoch_trainer.policy.state_dict(), start)


def test_an_epoch_that_beats_the_starting_model_is_kept(epoch_trainer, monkeypatch):
    models = scripted_validation(epoch_trainer, monkeypatch, [0.5, 0.6, 0.2, 0.3])
    _, best = epoch_trainer.train(timestep_log=0, keep_start=True)
    assert best == 0.2 and same_state(epoch_trainer.policy.state_dict(), models[2])


def test_a_tie_keeps_the_starting_model(epoch_trainer, monkeypatch):
    start = clone_state(epoch_trainer.policy)
    scripted_validation(epoch_trainer, monkeypatch, [0.3, 0.3, 0.4, 0.3])
    _, best = epoch_trainer.train(timestep_log=0, keep_start=True)
    assert best == 0.3 and same_state(epoch_trainer.policy.state_dict(), start)


def test_without_validation_pairs_the_last_epoch_is_kept_as_before(epoch_trainer, monkeypatch):
    models = scripted_validation(epoch_trainer, monkeypatch, [float('nan')] * 4)
    epoch_trainer.train(timestep_log=0, keep_start=True)
    assert len(models) == 4 and not same_state(epoch_trainer.policy.state_dict(), models[0])


def test_by_default_the_starting_model_is_no_candidate(epoch_trainer, monkeypatch):
    models = scripted_validation(epoch_trainer, monkeypatch, [0.5, 0.6, 0.7])
    _, best = epoch_trainer.train(timestep_log=0)
    assert len(models) == 3 and best == 0.5 and same_state(epoch_trainer.policy.state_dict(), models[0])


def test_continuing_never_ends_with_a_higher_validation_loss_than_it_started_with(tmp_path):
    # Real training, at a learning rate that makes it worse
    trainer = make_reward_trainer(reward_epochs=3, learning_rate=10.0, reward_batch_size=3)
    try:
        prepare_validation_pairs(trainer)
        trainer.policy.eval()
        start_loss = trainer.validation_loss()
        _, best = trainer.train(timestep_log=0, keep_start=True)
        assert best <= start_loss and trainer.validation_loss() == pytest.approx(best, rel=1e-6)
    finally:
        trainer.env.close()


# ----------------------------------------------------------------------------------------------------
# The validation split of --rm_retrain=continue
# ----------------------------------------------------------------------------------------------------

def clip_name(i):
    return f"traj00_{i:02d}_00"


def write_pairs(data_dir, pairs):
    """Labels of the (left, right) clip numbers, in their order; the clips are those of `write_labelled_clips`."""
    write_labels(data_dir, [(f"{clip_name(a)}__{clip_name(b)}.mp4", ("Left", "Right")[(a + b) % 2], 0, 0)
                            for a, b in pairs])


def split_of(data_dir, **kwargs):
    """The unordered pairs (frozensets of clip numbers) of each side, from a new trainer as `learn_from_human`'s."""
    trainer = make_reward_trainer()
    try:
        train_data, val_data, _, _ = trainer.load_preference_data(str(data_dir), str(data_dir), **kwargs)
    finally:
        trainer.env.close()
    return ([frozenset(pair) for pair in train_data['pair_indices'].tolist()],
            [frozenset(pair) for pair in val_data['pair_indices'].tolist()])


def test_stable_draws_are_uniform_and_independent_of_the_order():
    rng = np.random.default_rng(0)
    names = [f"traj{rng.integers(100):02d}_{rng.integers(100):02d}_{rng.integers(100):02d}" for _ in range(4000)]
    draws = np.array([stable_validation_draw(a, b) for a, b in zip(names[::2], names[1::2])])
    assert np.all((draws >= 0) & (draws < 1))
    assert abs(draws.mean() - 0.5) < 0.03 and abs((draws < 0.1).mean() - 0.1) < 0.03
    assert all(stable_validation_draw(a, b) == stable_validation_draw(b, a) for a, b in zip(names[:20], names[1:21]))


def test_continue_keeps_each_pair_on_its_side_as_the_labels_grow(tmp_path):
    write_labelled_clips(tmp_path, n=12)
    pairs = list(itertools.combinations(range(12), 2))  # 66 pairs: under 100, the ratio stays 10%
    rng = np.random.default_rng(1)
    first = [pairs[i] for i in rng.permutation(len(pairs))[:30]]
    write_pairs(tmp_path, first)
    np.random.seed(0)
    train_1, val_1 = split_of(tmp_path, stable_split=True)
    # The next iteration: more labels, the rows in another order, some pairs labelled the other way round
    grown = [(b, a) if k % 3 == 0 else (a, b) for k, (a, b) in enumerate(pairs)]
    write_pairs(tmp_path, [grown[i] for i in rng.permutation(len(grown))])
    np.random.seed(1)
    train_2, val_2 = split_of(tmp_path, stable_split=True)
    assert train_1 and val_1 and val_2
    assert set(train_1) <= set(train_2) and set(val_1) <= set(val_2)
    assert not set(train_2) & set(val_2)
    # The side is the pair's draw against the ratio
    assert all(stable_validation_draw(clip_name(min(p)), clip_name(max(p))) < 0.1 for p in val_2)
    assert all(stable_validation_draw(clip_name(min(p)), clip_name(max(p))) >= 0.1 for p in train_2)


def test_continue_puts_mirror_rows_on_the_same_side(tmp_path):
    write_labelled_clips(tmp_path, n=10)
    pairs = list(itertools.combinations(range(10), 2))
    write_pairs(tmp_path, [pair for a, b in pairs for pair in ((a, b), (b, a))])
    train, val = split_of(tmp_path, stable_split=True)
    assert len(train) + len(val) == 2 * len(pairs) and val
    assert not set(train) & set(val)
    assert all(train.count(pair) == 2 for pair in train) and all(val.count(pair) == 2 for pair in val)


def old_random_split(pair_indices, val_ratio):
    # The split before --rm_retrain (`load_preference_data` without stable_split), as it was written
    pair_num = len(pair_indices)
    _, pair_group = np.unique(np.sort(pair_indices, axis=1), axis=0, return_inverse=True)
    pair_group = pair_group.reshape(-1)
    group_num = int(pair_group.max()) + 1 if pair_num else 0
    val_groups = np.random.choice(group_num, int(group_num * val_ratio), replace=False)
    return np.flatnonzero(np.isin(pair_group, val_groups))


@pytest.mark.parametrize("kwargs", [{}, dict(stable_split=False)], ids=["default", "explicit"])
def test_fresh_keeps_the_random_split_and_its_draws(kwargs, tmp_path):
    write_labelled_clips(tmp_path, n=12)
    pairs = list(itertools.combinations(range(12), 2))
    rows = [(b, a) if k % 4 == 0 else (a, b) for k, (a, b) in enumerate(pairs)]
    rows += [(b, a) for a, b in rows[:10]]  # mirror rows
    write_pairs(tmp_path, rows)
    trainer = make_reward_trainer()
    try:
        np.random.seed(7)
        train_data, val_data, _, pair_num = trainer.load_preference_data(str(tmp_path), str(tmp_path), **kwargs)
        after = np.random.get_state()
    finally:
        trainer.env.close()
    np.random.seed(7)
    pair_indices = np.array(rows)
    val_idx = old_random_split(pair_indices, 0.1)
    expected_after = np.random.get_state()
    train_idx = np.setdiff1d(np.arange(pair_num), val_idx, assume_unique=True)
    assert len(val_idx) and np.array_equal(val_data['pair_indices'], pair_indices[val_idx])
    assert np.array_equal(train_data['pair_indices'], pair_indices[train_idx])
    assert np.array_equal(after[1], expected_after[1]) and after[2] == expected_after[2]


@pytest.mark.parametrize("stable_split", [True, False], ids=["continue", "fresh"])
def test_without_any_validation_pair_the_last_epoch_is_kept(stable_split, tmp_path):
    # A few pairs that all draw training: no validation pair, as the random split leaves for under 10 pairs (it
    # crashed on them), and the last epoch's model is kept
    write_labelled_clips(tmp_path, n=6)
    pairs = [(a, b) for a, b in itertools.combinations(range(6), 2)
             if stable_validation_draw(clip_name(a), clip_name(b)) >= 0.1][:4]
    assert len(pairs) == 4
    write_pairs(tmp_path, pairs)
    assert split_of(tmp_path, stable_split=True)[1] == [] and split_of(tmp_path)[1] == []
    trainer = make_reward_trainer(reward_epochs=2)
    try:
        trainer.learn_from_human(data_path=str(tmp_path), preference_path=str(tmp_path), curr_iter=1,
                                 stable_split=stable_split)
        assert trainer.val_buffer.num_pairs == 0 and trainer.preference_buffer.num_pairs == 4
        assert np.isnan(trainer.validation_loss())
    finally:
        trainer.env.close()


@pytest.mark.parametrize("stable_split", [False, True])
def test_learn_from_human_reads_the_labels_with_the_split_of_its_mode(stable_split, tmp_path, monkeypatch):
    write_labelled_clips(tmp_path)
    trainer = make_reward_trainer()
    try:
        calls = []
        load = trainer.load_preference_data
        monkeypatch.setattr(trainer, "load_preference_data",
                            lambda *args, **kwargs: calls.append((args, kwargs)) or load(*args, **kwargs))
        monkeypatch.setattr(trainer, "train", lambda timestep_log: (1, 0.0))
        trainer.learn_from_human(data_path=str(tmp_path), preference_path=str(tmp_path), curr_iter=0,
                                 stable_split=stable_split)
        expected_kwargs = dict(stable_split=True) if stable_split else {}
        assert calls == [((str(tmp_path), str(tmp_path), "traj_data"), expected_kwargs)]
    finally:
        trainer.env.close()
