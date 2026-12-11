"""Tests of the reward model's regularisation: --rm_dropout, --rm_l2 and --rm_l2_adapt."""
import numpy as np
import pytest
import torch as th

from src.algo.algo_utils import rm_design_of
from src.algo.reward_models.mlp_ensemble import L2_ADAPT_FACTOR, L2_ADAPT_RANGE, MLPEnsemble
from src.algo.reward_models.rm_trainer import design_flags
from src.utils.loggers import StatisticsLogger
from tests.test_rm_design import DEFAULT_DESIGN, clone_state, design_config, make_design_trainer, prepare_pairs, \
    rm_inputs, spy_on

SEQUENTIAL = ("shared", "same", "member_mean", "sequential")


@pytest.mark.parametrize("script", ["train", "train_rm"])
def test_scripts_expose_the_regularisation_off_by_default(script):
    module = __import__(f"src.{script}", fromlist=["main"])
    defaults = {p.name: p.default for p in module.main.params}
    assert (defaults['rm_dropout'], defaults['rm_l2'], defaults['rm_l2_adapt']) == (0.0, 0.0, 0)


def test_no_regularisation_adds_no_policy_kwargs():
    # SB3 compares the stored policy kwargs on load: the reward models saved so far must keep loading
    assert rm_design_of(design_config(rm_dropout=0.0, rm_l2=0.0, rm_l2_adapt=0)) == {}


def test_the_regularisation_goes_into_the_policy_kwargs_and_its_flags():
    design = rm_design_of(design_config(rm_dropout=0.3, rm_l2=1e-4, rm_l2_adapt=1))
    assert design == {'dropout': 0.3, 'l2': 1e-4, 'l2_adapt': True}
    flags = design_flags(design)
    assert (flags['--rm_dropout'], flags['--rm_l2'], flags['--rm_l2_adapt']) == (0.3, 1e-4, 1)
    assert (design_flags({})['--rm_dropout'], design_flags({})['--rm_l2'], design_flags({})['--rm_l2_adapt']) == \
        (0.0, 0.0, 0)


@pytest.mark.parametrize("options, match", [
    (dict(rm_dropout=1.0), "rm_dropout"),
    (dict(rm_dropout=-0.1), "rm_dropout"),
    (dict(rm_l2=-1e-4), "rm_l2 must"),
    (dict(rm_l2_adapt=1), "starting value above 0"),
])
def test_bad_regularisations_are_refused(options, match):
    with pytest.raises(ValueError, match=match):
        rm_design_of(design_config(**options))
    kwargs = {key.removeprefix('rm_'): value for key, value in options.items()}
    with pytest.raises(ValueError, match=match):
        make_design_trainer(rm_kwargs=kwargs)


def test_dropout_acts_in_training_only():
    plain = make_design_trainer()
    dropped = make_design_trainer(rm_kwargs=dict(dropout=0.5))
    try:
        # (the weights follow the modules' names: both models start the same)
        for key, value in clone_state(plain.policy).items():
            assert th.equal(value, dropped.policy.state_dict()[key]), key
        obs, mems, acts = rm_inputs(plain)
        plain.policy.eval(), dropped.policy.eval()
        with th.no_grad():
            th.testing.assert_close(dropped.policy.r_hat(obs, acts, mems), plain.policy.r_hat(obs, acts, mems))
            dropped.policy.train()
            first, second = dropped.policy.r_hat(obs, acts, mems), dropped.policy.r_hat(obs, acts, mems)
        assert not th.equal(first, second)
    finally:
        plain.env.close(), dropped.env.close()


def gradients_of_one_step(trainer, batch):
    policy = trainer.policy
    policy.model_optimizer.step = lambda: None  # (the gradients stay, the weights too)
    policy.train()
    th.manual_seed(1)  # (the same batch statistics and draws in both models)
    policy.optimize(batch, StatisticsLogger(mode='train'))
    return {name: param.grad.clone() for name, param in policy.named_parameters() if param.grad is not None}


@pytest.mark.parametrize("design", [DEFAULT_DESIGN, SEQUENTIAL])
def test_l2_adds_its_gradient_to_the_weights_only(design, monkeypatch):
    monkeypatch.setattr(th.backends.cudnn, "allow_tf32", False)
    l2 = 1e-2
    plain = make_design_trainer(design, rm_kwargs=dict(max_grad_norm=float("inf")))
    decayed = make_design_trainer(design, rm_kwargs=dict(max_grad_norm=float("inf"), l2=l2))
    try:
        batch = next(prepare_pairs(plain).get(6, shuffle=False))
        prepare_pairs(decayed)
        plain_gradients, decayed_gradients = gradients_of_one_step(plain, batch), gradients_of_one_step(decayed, batch)
        assert plain_gradients.keys() == decayed_gradients.keys() and len(plain_gradients) > 0
        params = dict(decayed.policy.named_parameters())
        for name, gradient in plain_gradients.items():
            expected = gradient + 2 * l2 * params[name].detach() if params[name].dim() > 1 else gradient
            th.testing.assert_close(decayed_gradients[name], expected, msg=name, rtol=1e-5, atol=1e-6)
    finally:
        plain.env.close(), decayed.env.close()


def test_a_sequential_l2_step_leaves_the_other_members_alone():
    trainer = make_design_trainer(SEQUENTIAL, rm_kwargs=dict(l2=1e-2))
    try:
        batch = next(prepare_pairs(trainer).get(6, shuffle=False))
        policy = trainer.policy
        policy.train()
        before = clone_state(policy)
        policy._gradient_step(policy._member_loss(0, batch))
        state = policy.state_dict()
        for k in (1, 2):
            for key in state:
                if key.startswith(f'ensemble_nn.{k}.'):
                    assert th.equal(before[key], state[key]), key
        assert any(not th.equal(before[key], state[key]) for key in state if key.startswith('ensemble_nn.0.'))
    finally:
        trainer.env.close()


@pytest.mark.parametrize("train_loss, val_loss, factor", [
    (0.2, 0.8, L2_ADAPT_FACTOR),  # learnt by heart: more L2
    (0.5, 0.52, 1 / L2_ADAPT_FACTOR),  # no gap: less
    (0.5, 0.65, 1.0),  # in the band (1.3 times)
    (0.5, float('nan'), 1.0),  # no validation pairs
])
def test_the_l2_coefficient_adapts_as_christiano_et_al(train_loss, val_loss, factor):
    trainer = make_design_trainer(rm_kwargs=dict(l2=1e-3, l2_adapt=True))
    try:
        trainer.policy.adapt_l2(train_loss, val_loss)
        assert trainer.policy.l2 == pytest.approx(1e-3 * factor)
    finally:
        trainer.env.close()


@pytest.mark.parametrize("train_loss, val_loss, bound", [(0.2, 0.8, L2_ADAPT_RANGE), (0.5, 0.5, 1 / L2_ADAPT_RANGE)])
def test_the_adapted_coefficient_stays_within_its_range(train_loss, val_loss, bound):
    trainer = make_design_trainer(rm_kwargs=dict(l2=1e-3, l2_adapt=True))
    try:
        for _ in range(100):  # (far more steps than reach the bound)
            trainer.policy.adapt_l2(train_loss, val_loss)
        assert trainer.policy.l2 == pytest.approx(1e-3 * bound)
        # and comes back from it
        trainer.policy.adapt_l2(*((0.5, 0.5) if bound > 1 else (0.2, 0.8)))
        assert trainer.policy.l2 == pytest.approx(1e-3 * bound * (1 / L2_ADAPT_FACTOR if bound > 1 else L2_ADAPT_FACTOR))
    finally:
        trainer.env.close()


def test_without_adapt_the_coefficient_stays():
    trainer = make_design_trainer(rm_kwargs=dict(l2=1e-3))
    try:
        trainer.policy.adapt_l2(0.1, 1.0)
        assert trainer.policy.l2 == 1e-3
    finally:
        trainer.env.close()


def test_training_adapts_after_every_epoch_and_logs_the_coefficient():
    trainer = make_design_trainer(rm_kwargs=dict(l2=1e-3, l2_adapt=True), reward_epochs=3, reward_batch_size=4)
    logged, calls = [], []
    trainer.local_logger = type("Logger", (), {"write": lambda self, data, log_type: logged.append(dict(data))})()
    try:
        prepare_pairs(trainer)
        spy_on(trainer.policy, 'adapt_l2', lambda train_loss, val_loss: calls.append((train_loss, val_loss)))
        trainer.train(timestep_log=0)
        assert len(calls) == 3 and len(logged) == 3
        # (the training pairs' loss measured as the validation loss, logged next to the epoch's mean)
        assert [(row['train/eval_loss'], row['val/loss']) for row in logged] == calls
        # (each row logs the coefficient its epoch trained with)
        assert logged[0]['train/l2_coef'] == 1e-3
        coefs = [row['train/l2_coef'] for row in logged] + [trainer.policy.l2]
        for before, after in zip(coefs, coefs[1:]):
            assert after == pytest.approx(before) or after == pytest.approx(before * L2_ADAPT_FACTOR) \
                or after == pytest.approx(before / L2_ADAPT_FACTOR)
    finally:
        trainer.env.close()


def test_the_adapted_coefficient_compares_losses_without_dropout():
    # With dropout, the epoch's training loss is higher than the model's loss on the same pairs without it, which held
    # the ratio below 1.1 and divided the coefficient at every epoch; the training pairs' loss in eval mode equals the
    # validation loss on the same pairs
    trainer = make_design_trainer(rm_kwargs=dict(dropout=0.5, l2=1e-3, l2_adapt=True), reward_epochs=1,
                                  reward_batch_size=4)
    calls = []
    try:
        prepare_pairs(trainer)
        trainer.val_buffer = trainer.preference_buffer
        spy_on(trainer.policy, 'adapt_l2', lambda train_loss, val_loss: calls.append((train_loss, val_loss)))
        trainer.train(timestep_log=0)
        assert len(calls) == 1 and calls[0][0] == calls[0][1]
    finally:
        trainer.env.close()


def test_without_l2_nothing_is_logged():
    trainer = make_design_trainer(reward_epochs=1, reward_batch_size=4)
    logged = []
    trainer.local_logger = type("Logger", (), {"write": lambda self, data, log_type: logged.append(dict(data))})()
    try:
        prepare_pairs(trainer)
        trainer.train(timestep_log=0)
        assert 'train/l2_coef' not in logged[0] and 'train/eval_loss' not in logged[0]
    finally:
        trainer.env.close()


def test_a_regularised_reward_model_saves_and_loads(tmp_path):
    trainer = make_design_trainer(rm_kwargs=dict(dropout=0.2, l2=1e-3, l2_adapt=True), reward_epochs=1,
                                  reward_batch_size=4)
    try:
        prepare_pairs(trainer)
        trainer.train(timestep_log=0)
        trainer.save(tmp_path / "rm.zip")
        loaded = trainer.__class__.load(tmp_path / "rm.zip", env=trainer.env, rl_policy=trainer.rl_policy,
                                        policy_kwargs=trainer.policy_kwargs)
        assert isinstance(loaded.policy, MLPEnsemble)
        assert (loaded.policy.dropout, loaded.policy.l2, loaded.policy.l2_adapt) == (0.2, 1e-3, True)
        obs, mems, acts = rm_inputs(trainer)
        trainer.policy.eval(), loaded.policy.eval()
        with th.no_grad():
            th.testing.assert_close(loaded.policy.r_hat(obs, acts, mems), trainer.policy.r_hat(obs, acts, mems))
    finally:
        trainer.env.close()
