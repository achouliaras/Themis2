"""Calibration: the real pretrain targets, the action-mix measurement (overall, idle, other, event-free, per carry
state), the comparison, the calibration layouts' disjointness, and the calibrated default on fresh calibration
layouts."""
from types import SimpleNamespace

import pytest

from semantic_prefs.calibration import (ACTION_LIST, TOLERANCE, action_mix, calibration_layouts, compare, loss,
                                        max_abs, real_mix, report, run_model)
from semantic_prefs.config import ACTION_MODEL, NOISE_ACTIONS, Config
from semantic_prefs.env import LayoutSelector, select_layouts


def test_real_pretrain_targets():
    real = real_mix()
    assert {a: round(v, 1) for a, v in real["overall"].items()} == dict(
        left=19.0, right=21.0, forward=40.6, pickup=7.8, drop=6.2, toggle=3.9, done=1.5)
    assert round(real["noop"], 1) == 13.0 and real["steps"]["all"] == 26892
    assert {a: round(real["inert_share"][a], 1) for a in ("pickup", "drop", "toggle", "forward")} == dict(
        pickup=38.0, drop=31.2, toggle=90.0, forward=7.7)


def test_action_mix_and_compare():
    clips = [SimpleNamespace(family_id="train_000", actions=(2, 2, 3, 0, 3, 6),
                             tags=("planned", "noise", "planned", "filler", "filler", "dawdle"),
                             inert=(False, True, False, False, True, True),
                             events=((), (), ("key_picked",), (), (), ()), carried=(None, None, None, "key", None, "key"))]
    mix = action_mix(clips)
    assert mix["steps"] == dict(all=6, idle=3, other=3, event_free=2, idle_empty=1, idle_carrying=2)
    assert mix["overall"]["forward"] == pytest.approx(100 / 3) and mix["idle"]["forward"] == 0
    assert mix["other"]["pickup"] == pytest.approx(100 / 3) and mix["event_free"] == dict(
        dict.fromkeys(ACTION_LIST, 0.0), forward=100.0)  # the effective pickup fired an event
    assert mix["idle_empty"]["pickup"] == 100 and mix["idle_carrying"]["left"] == mix["idle_carrying"]["done"] == 50
    assert mix["noop"] == 50 and mix["noops"] == dict(all=50, idle=pytest.approx(200 / 3), other=pytest.approx(100 / 3),
                                                      event_free=50)
    assert mix["inert_share"]["forward"] == 50 and mix["inert_share"]["pickup"] == 50
    real = real_mix()
    same = dict(real["overall"])
    perfect = dict(real, idle=same, other=same, event_free=same, idle_empty=same, idle_carrying=same,
                   noops=dict.fromkeys(("all", "idle", "other", "event_free"), real["noop"]),
                   steps=dict.fromkeys(("all", "idle", "other", "event_free", "idle_empty", "idle_carrying"), 1))
    deviation = compare(perfect)
    assert all(deviation["passed"].values()) and loss(deviation) == pytest.approx(0, abs=1e-9)
    assert set(deviation["passed"]) == set(TOLERANCE)
    worse = dict(perfect, noop=real["noop"] + 4, noops=dict(perfect["noops"], idle=real["noop"] + 3))
    assert not compare(worse)["passed"]["noop"] and not compare(worse)["passed"]["idle_noop"]
    assert loss(compare(worse)) > 2
    carrying = dict(perfect, idle_carrying=dict(same, drop=same["drop"] + 3, left=same["left"] - 3))
    assert not compare(carrying)["passed"]["carry"] and compare(carrying)["carry"]["drop"] == pytest.approx(3)
    unmeasured = dict(perfect, steps=dict(perfect["steps"], idle_carrying=0))
    assert compare(unmeasured)["carry"] is None and not compare(unmeasured)["passed"]["carry"]
    assert "no-op rate" in report(perfect) and set(ACTION_LIST) == set(real["overall"])


def test_event_free_steps_are_compared_within_families():
    """Each family's event-free mix weighs as much as its idle steps: two families whose idle steps look exactly like
    their event-free ones show no idle vs event-free difference, although the noisier family has most of the
    event-free steps (pooled, its done steps would make 80% of them)."""
    def clip(family, actions, tags, inert):
        n = len(actions)
        return SimpleNamespace(family_id=family, actions=actions, tags=tags, inert=inert, events=((),) * n,
                               carried=(None,) * n)
    clips = [clip("a", (2, 2, 2, 2, 2), ("filler",) * 4 + ("planned",), (False,) * 5),
             clip("b", (6, 6, 6, 6, 6), ("filler",) + ("noise",) * 4, (True,) * 5)]
    mix = action_mix(clips)
    assert mix["steps"]["event_free"] == 5 and mix["idle"]["forward"] == 80 and mix["noops"]["idle"] == 20
    assert mix["event_free"]["forward"] == pytest.approx(80) and mix["noops"]["event_free"] == pytest.approx(20)
    assert mix["other"]["done"] == 80  # pooled
    deviation = compare(mix)
    assert max_abs(deviation["idle_vs_event_free"]) == pytest.approx(0, abs=1e-9)
    assert deviation["idle_noop"] == pytest.approx(0, abs=1e-9)


def test_calibration_layouts_are_disjoint_from_the_pools():
    pools = select_layouts(Config(), LayoutSelector())
    taken = {layout.structural for split in pools for layout in pools[split]}
    calib = calibration_layouts(30)
    assert all(layout.split == "calib" and layout.seed >= 3 * 10**6 for layout in calib)
    assert not taken & {layout.structural for layout in calib} and len({l.structural for l in calib}) == 30


def test_default_model_is_calibrated():
    """On calibration layouts the calibration never saw (240-251), every target within its tolerance plus 1 point
    (the tolerances hold over a whole pool): the actions and the no-op rate against the real pretrain mix, idle
    against the other event-free steps (actions, no-op rate), idle carrying against empty-handed."""
    assert set(ACTION_MODEL) == set(NOISE_ACTIONS) and sum(ACTION_MODEL.values()) == pytest.approx(1, abs=1e-3)
    _, mix, _ = run_model(ACTION_MODEL, calibration_layouts(252)[-12:])
    deviation = compare(mix)
    print("\n" + report(mix))
    for name, tolerance in TOLERANCE.items():
        assert max_abs(deviation[name]) <= tolerance + 1, name
