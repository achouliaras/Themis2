"""Evaluation: batch independence, eval-mode enforcement, and exact recomposition from per-member logits."""
import numpy as np
import pytest
import torch as th

from tools.xplain_rm.semantic_ablation.evaluation import Evaluator


def _frames(episodes, n=16, seed=0):
    rng = np.random.default_rng(seed)
    pool = np.concatenate([e.model_obs for e in episodes.values()])
    mems = np.concatenate([e.policy_mem_in for e in episodes.values()])
    idx = rng.choice(len(pool), size=n, replace=False)
    return pool[idx], th.as_tensor(mems[idx])


def test_batch_independence(episodes, evaluator):
    obs, mems = _frames(episodes)
    evaluator.check_batch_independence(obs, mems)
    batched = evaluator.evaluate(obs, mems)
    for i in range(len(obs)):
        single = evaluator.evaluate(obs[i:i + 1], mems[i:i + 1])
        for field in ("r_hat", "disagreement", "mean_logit", "member_logits"):
            assert np.array_equal(getattr(single, field)[0], getattr(batched, field)[i]), (i, field)
    print(f"\nunpadded batch-vs-single drift on this device (informational): {evaluator.raw_batch_max_abs_diff:.3g}")


def test_results_do_not_depend_on_position_or_neighbours(episodes, model, r_model):
    obs, mems = _frames(episodes, n=16, seed=1)
    ev = Evaluator(model, r_model, eval_batch_frames=4)             # 16 frames spread over 4 chunks
    forward, reverse = ev.evaluate(obs, mems), ev.evaluate(obs[::-1].copy(), mems.flip(0))
    assert np.array_equal(forward.r_hat, reverse.r_hat[::-1])
    assert np.array_equal(forward.disagreement, reverse.disagreement[::-1])


@pytest.mark.parametrize("which", ["policy", "reward_model"])
def test_eval_mode_is_enforced(episodes, evaluator, model, r_model, which):
    obs, mems = _frames(episodes, n=2)
    module = model.policy if which == "policy" else r_model.policy
    module.train()
    try:
        with pytest.raises(RuntimeError, match="eval mode"):
            evaluator.evaluate(obs, mems)
    finally:
        module.eval()
    evaluator.evaluate(obs, mems)


def test_recomposition_matches_r_hat_exactly(episodes, evaluator):
    obs, mems = _frames(episodes, n=16, seed=2)
    evaluator.check_recomposition(obs, mems)
    res = evaluator.evaluate(obs, mems)
    assert res.r_hat.shape == res.disagreement.shape == res.mean_logit.shape == (16, 7)
    assert res.member_logits.shape == (16, 7, evaluator.n_members)
    assert np.allclose(res.member_logits.mean(axis=-1), res.mean_logit, atol=1e-6)
