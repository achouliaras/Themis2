"""The label rule: its four rules in order, A/B swaps, categories, and ties under a decimal point system."""
import itertools
from typing import NamedTuple

from tools.semantic_prefs.annotator import MILESTONES, PENALTIES, score_of
from tools.semantic_prefs.labels import CATEGORIES, LABELS, REASONS, category, label


class Clip(NamedTuple):
    """What label() reads of a clip."""
    success: bool
    score: float
    length: int = 100


def test_label_rules_in_order():
    s6, s6_long, s5 = Clip(True, 6, 40), Clip(True, 6, 70), Clip(True, 5, 30)
    f5, f3, f3b = Clip(False, 5), Clip(False, 3), Clip(False, 3)
    assert label(s5, f5) == ("Left", "goal") and label(f5, s5) == ("Right", "goal")    # 1: success beats failure
    assert label(s6, f5) == ("Left", "score")
    assert label(f5, Clip(True, 4, 50)) == ("Right", "goal")                            # even scoring below it
    assert label(f3, f5) == ("Right", "score")                                          # 2: higher score
    assert label(s6_long, s5) == ("Left", "score")                                      # even when longer
    assert label(f3, f3b) == ("Equal", "equal")                                         # 3: both fail
    assert label(Clip(False, 3, 30), f3) == ("Equal", "equal")                          # whatever their lengths
    assert label(s6, s6_long) == ("Left", "length") and label(s6_long, s6) == ("Right", "length")  # 4: shorter
    assert label(s6, Clip(True, 6, 40)) == ("Equal", "equal")
    # A/B swaps mirror the label and keep the reason; every label and reason is a known one
    grid = [Clip(s, score, length) for s in (False, True) for score in (0, 4, 5, 6) for length in (30, 100)]
    for a, b in itertools.product(grid, repeat=2):
        lab, reason = label(a, b)
        assert lab in LABELS and reason in REASONS
        assert label(b, a) == ({"Left": "Right", "Right": "Left", "Equal": "Equal"}[lab], reason)
        assert category(a, b) == category(b, a) in CATEGORIES
    assert category(s6, f5) == category(f5, s6) == "SF" and category(s6, s5) == "SS" and category(f3, f5) == "FF"


def test_decimal_point_system():
    """Under a decimal point system, mathematically equal scores tie (annotator.score_of rounds them): two failures
    of equal score are Equal (rule 3), two successes of equal score go by length (rule 4)."""
    points = {**{e: 0.1 for e in MILESTONES[:5]}, "reached_goal": 1.0, **{e: -0.3 for e in PENALTIES}}
    ball = Clip(False, score_of(["ball_removed"], points))
    closed = Clip(False, score_of(["key_picked", "ball_removed", "at_door_with_key", "door_opened",
                                   "closed_door_in_room1"], points))
    assert label(ball, closed) == ("Equal", "equal")
    full = Clip(True, score_of(MILESTONES, points), 40)
    assert label(full, Clip(True, full.score, 60)) == ("Left", "length")
