"""Family C: action contrasts sum to zero per state; every contrast view is populated from the quick study."""
import numpy as np

from tools.xplain_rm.semantic_ablation.analysis.contrasts import STATE_KEYS, VIEWS, add_action_contrasts, all_contrast_views


def test_contrasts_sum_to_zero_per_state_on_both_scales(study):
    res = study["results"]
    with_c = add_action_contrasts(res[res.scenario_id.isin(["A1", "A4", "A5"])])
    sums = with_c.groupby(STATE_KEYS, dropna=False)[["contrast_r", "contrast_logit"]].sum()
    counts = with_c.groupby(STATE_KEYS, dropna=False).size()
    assert (counts == 7).all()
    assert np.allclose(sums.contrast_r, 0, atol=1e-9) and np.allclose(sums.contrast_logit, 0, atol=1e-9)


def test_contrast_views_are_populated(study):
    views = all_contrast_views(study["results"])
    assert set(views) == set(VIEWS)
    for name, view in views.items():
        assert len(view) > 0, name
        assert view.contrast_r.notna().all() and view.is_front.notna().all(), name
    assert set(views["pickup_vs_key"].split) <= {"nothing", "ball"}
    assert set(views["toggle_vs_door"].split) <= {"key", "nothing", "ball"}
    assert {"open", "locked"} <= set(views["forward_vs_goal"].split)       # door factor + A4
    assert views["drop_ball_on_blocking_cell"].is_front.any()
