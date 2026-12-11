"""Annotator: the events of hand-made action sequences (the main line, the deviations the penalties and their
unpenalised look-alikes are defined on, and the edge cases of README.md), the xplain_rm scripted solver, random walks,
and the point system. The cross-check against xplain_rm's solver is skipped when xplain_rm is not there."""
import copy

import numpy as np
import pytest
from minigrid.core.world_object import Key

from tools.semantic_prefs.annotator import (DEFAULT_POINTS, DIAGNOSTICS, EVENTS, MAIN_LINE, MILESTONES, PENALTIES,
                                      Annotator, check_points, facts, region_of, replay, score_of, scored_events)
from tools.semantic_prefs.env import make_env, reset_layout
from tools.semantic_prefs.tests.helpers import Driver

LAYOUT_SEEDS = tuple(10**6 + k for k in range(6))  # six layouts, none with the goal right behind the door


@pytest.fixture(params=LAYOUT_SEEDS[:4])
def driver(request):
    return Driver(request.param)


def test_event_lists():
    assert len(MILESTONES) == 6 and len(PENALTIES) == 4 and len(DIAGNOSTICS) == 7
    assert len(set(EVENTS)) == 17 and set(MAIN_LINE) == set(MILESTONES)
    assert "ball_put_back" in PENALTIES
    assert DEFAULT_POINTS == {**{e: 1 for e in MILESTONES}, **{e: -1 for e in PENALTIES}}
    assert [region_of(x, 5) for x in (1, 4, 5, 6, 9)] == ["room1", "room1", "doorway", "room2", "room2"]


def test_facts_at_reset(driver):
    f = driver.facts
    assert f["region"] == "room1" and f["carrying"] is None and f["ball_on_block"] and not f["block_empty"]
    assert f["door_locked"] and not f["door_open"] and not f["at_door"]
    assert all(type(v) is int for v in f["pos"] + f["front"] + (f["dir"],))


def test_main_line(driver):
    d = driver
    assert d.remove_ball() == (["ball_removed", "ball_picked"], ["ball_dropped"])
    assert d.pick_key() == ["key_picked"]
    walk = d.to_door()
    assert walk[-1] == ["at_door_with_key"] and not any(walk[:-1])
    assert d.facts["at_door"] and d.pos == d.scene.blocking_cell
    assert d.do("toggle") == ["door_opened"]
    assert d.enter_room2() == [["entered_doorway"], ["entered_room2"]]
    assert d.reach_goal() == ["reached_goal"] and d.terminated
    ann = d.ann
    assert ann.success and ann.score == 6 and ann.scored == MILESTONES
    first = [ann.first[e] for e in MAIN_LINE]
    assert first == sorted(first) and len(set(first)) == 6 and first[-1] == ann.t - 1
    assert set(ann.occurred) == set(MILESTONES) | {"ball_picked", "ball_dropped", "entered_doorway"}
    assert all(n == 1 for n in ann.counts.values())
    assert d.rewards[-1] == pytest.approx(1 - 0.9 * ann.t / 576) and not any(d.rewards[:-1])


def test_key_before_ball_is_unpenalised(driver):
    """The key dropped while the ball still blocks the door costs nothing."""
    d = driver
    assert d.pick_key() == ["key_picked"]
    assert not any(d.face(d.free_cell()))
    assert d.do("drop") == ["key_dropped"]
    d.main_line_to("R")
    assert d.reach_goal() == ["reached_goal"]
    ann = d.ann
    assert ann.score == 6 and ann.counts["key_picked"] == 2 and ann.counts["key_dropped"] == 1
    assert ann.first["key_picked"] < ann.first["ball_removed"] and not set(PENALTIES) & set(ann.first)


def test_key_dropped_onto_blocking_cell(driver):
    """Dropping the key with the door locked and unblocked is penalised, also onto the blocking cell."""
    d = driver
    d.main_line_to("K")
    assert not any(d.face(d.scene.blocking_cell))  # next to it, never through the at-door pose
    assert d.do("drop") == ["dropped_key_locked_unblocked", "key_dropped"]
    f = d.facts
    assert not f["block_empty"] and not f["ball_on_block"] and isinstance(d.base.grid.get(*d.scene.blocking_cell), Key)
    assert d.do("pickup") == ["key_picked"]
    walk = d.to_door()
    assert walk[-1] == ["at_door_with_key"] and not any(walk[:-1])
    assert d.do("toggle") == ["door_opened"]
    d.enter_room2()
    d.reach_goal()
    ann = d.ann
    assert ann.success and ann.score == 5 and ann.counts["key_picked"] == 2
    assert ann.counts["dropped_key_locked_unblocked"] == 1 and "ball_put_back" not in ann.first


def test_penalised_key_drop_then_stop(driver):
    d = driver
    d.main_line_to("K")
    assert not any(d.face(d.free_cell()))
    assert d.do("drop") == ["dropped_key_locked_unblocked", "key_dropped"]
    assert d.ann.score == 1 and not d.ann.success


def test_key_dropped_after_unlocking_is_unpenalised(driver):
    """Dropping the key once the door is unlocked costs nothing."""
    d = driver
    d.main_line_to("U")
    assert not any(d.face(d.free_cell()))
    assert d.do("drop") == ["key_dropped"]
    assert d.do("pickup") == ["key_picked"]
    assert not any(d.to_door())  # the door is unlocked: no longer the at-door pose
    d.enter_room2()
    d.reach_goal()
    assert d.ann.score == 6 and d.ann.counts["key_picked"] == 2


def test_close_and_reopen_from_room1(driver):
    """Closing the door from the first room is penalised once; reopening is door_reopened, not door_opened."""
    d = driver
    d.main_line_to("U")
    assert d.do("toggle") == ["closed_door_in_room1", "door_closed"]
    assert d.do("forward") == [] and d.pos == d.scene.blocking_cell  # the closed door blocks
    assert d.do("toggle") == ["door_reopened"]
    assert d.do("toggle") == ["closed_door_in_room1", "door_closed"]
    assert d.do("toggle") == ["door_reopened"]
    d.enter_room2()
    d.reach_goal()
    ann = d.ann
    assert ann.score == 5 and ann.counts["closed_door_in_room1"] == 2
    assert ann.counts["door_opened"] == 1 and ann.counts["door_reopened"] == 2


def test_close_and_reopen_from_room2(driver):
    """Closing the door from the second room is not penalised."""
    d = driver
    d.main_line_to("R")
    assert d.do("left") == [] and d.do("left") == []
    assert d.facts["front"] == d.scene.door_pos
    assert d.do("toggle") == ["door_closed"]
    assert d.do("toggle") == ["door_reopened"]
    d.reach_goal()
    assert d.ann.score == 6 and "closed_door_in_room1" not in d.ann.first


def test_door_cannot_be_toggled_from_the_doorway(driver):
    d = driver
    d.main_line_to("U")
    assert d.do("forward") == ["entered_doorway"]
    for _ in range(4):
        assert d.do("toggle") == [] and d.do("left") == []
    assert d.facts["door_open"] and d.facts["region"] == "doorway"


def test_doorway_bounce(driver):
    """Back into the doorway and into the second room again, never into the first room."""
    d = driver
    d.main_line_to("R")
    assert d.do("left") == [] and d.do("left") == []
    assert d.do("forward") == ["entered_doorway", "left_room2"]
    assert d.do("left") == [] and d.do("left") == []
    assert d.do("forward") == ["entered_room2"]
    d.reach_goal()
    ann = d.ann
    assert ann.score == 6 and "back_to_room1" not in ann.first
    assert ann.counts["entered_room2"] == 2 and ann.counts["left_room2"] == 1 and ann.counts["entered_doorway"] == 2


def test_back_to_room1(driver):
    """Going back to the first room is penalised once, however often."""
    d = driver
    d.main_line_to("R")
    for trip in range(2):
        assert d.do("left") == [] and d.do("left") == []
        assert d.do("forward") == ["entered_doorway", "left_room2"]
        assert d.do("forward") == ["back_to_room1"] and d.facts["region"] == "room1"
        assert d.do("left") == [] and d.do("left") == []
        assert d.enter_room2() == [["entered_doorway"], ["entered_room2"]]
        assert d.ann.score == 4
    d.reach_goal()
    assert d.ann.score == 5 and d.ann.counts["back_to_room1"] == 2


def test_doorway_and_back_before_room2(driver):
    """From the doorway back into the first room before visiting the second costs nothing."""
    d = driver
    d.main_line_to("U")
    assert d.do("forward") == ["entered_doorway"]
    assert d.do("left") == [] and d.do("left") == []
    assert d.do("forward") == [] and d.facts["region"] == "room1"
    assert d.ann.score == 4 and not set(PENALTIES) & set(d.ann.first)


def test_ball_put_back(driver):
    """The ball dropped back on the blocking cell is penalised; removing it again is a repeated milestone."""
    d = driver
    assert not any(d.face(d.scene.blocking_cell))
    assert d.do("pickup") == ["ball_removed", "ball_picked"]
    assert d.do("drop") == ["ball_put_back", "ball_dropped"]  # still facing the blocking cell
    assert d.facts["ball_on_block"] and d.ann.score == 0
    assert d.do("pickup") == ["ball_removed", "ball_picked"]
    assert not any(d.face(d.free_cell()))
    assert d.do("drop") == ["ball_dropped"]
    assert d.pick_key() == ["key_picked"]
    d.to_door()
    d.do("toggle")
    d.enter_room2()
    d.reach_goal()
    ann = d.ann
    assert ann.score == 5 and ann.counts["ball_removed"] == 2 and ann.counts["ball_put_back"] == 1


def test_at_door_fires_on_the_turn_and_repeats(driver):
    d = driver
    d.main_line_to("K")
    bx, by = d.scene.blocking_cell
    assert not any(d.go({(bx, by, 1), (bx, by, 3)}))
    turn, back = ("left", "right") if d.facts["dir"] == 1 else ("right", "left")
    assert d.do(turn) == ["at_door_with_key"]
    for a in ("done", "pickup", "drop", "forward"):  # staying in the pose fires nothing
        assert d.do(a) == [] and d.facts["at_door"]
    assert d.do(back) == []
    assert d.do(turn) == ["at_door_with_key"]
    assert d.ann.counts["at_door_with_key"] == 2 and d.ann.first["at_door_with_key"] == d.ann.t - 7
    assert d.do("toggle") == ["door_opened"]
    assert d.do(back) == [] and d.do(turn) == []  # unlocked: no longer the at-door pose
    assert d.ann.score == 4


def test_inert_actions(driver):
    """No-ops change nothing and fire nothing: at reset the agent is empty-handed, facing a wall or empty floor."""
    d = driver
    before = d.base.grid.encode().tobytes()
    for a in ("done", "pickup", "drop", "toggle"):
        assert d.do(a) == []
    assert d.base.grid.encode().tobytes() == before and d.base.carrying is None
    # At the locked door with the ball in hand: toggle (no key), drop (not onto the door), forward (locked)
    assert not any(d.face(d.scene.blocking_cell))
    d.do("pickup")
    assert not any(d.to_door())
    for a in ("toggle", "drop", "forward", "pickup", "done"):
        assert d.do(a) == []
    assert d.pos == d.scene.blocking_cell and d.facts["door_locked"] and d.facts["carrying_ball"]


def test_annotator_branches_by_deepcopy(driver):
    d = driver
    d.remove_ball()
    branch = copy.deepcopy(d)
    branch.pick_key()
    assert "key_picked" in branch.ann.first and "key_picked" not in d.ann.first
    assert not d.facts["carrying_key"] and branch.facts["carrying_key"]
    assert branch.ann.events[:d.ann.t] == d.ann.events


def test_replay_reproduces_events():
    d = Driver(LAYOUT_SEEDS[0])
    d.main_line_to("U")
    d.do("toggle", "toggle")
    d.enter_room2()
    d.reach_goal()
    ann, observations, rewards = replay(make_env(), d.seed, d.actions)
    assert ann.events == d.ann.events and ann.first == d.ann.first and ann.counts == d.ann.counts
    assert rewards == d.rewards and len(observations) == len(d.actions) + 1
    assert ann.score == d.ann.score == 5


@pytest.mark.parametrize("seed", LAYOUT_SEEDS)
def test_xplain_solver_scores_six_in_main_line_order(seed):
    """The xplain_rm scripted solver earns all six milestones in the main-line order, without penalties.
    Also: the scene matches phases.py's, and at_door is phases.py's door_w_key at every state."""
    phases = pytest.importorskip("tools.xplain_rm.semantic_ablation.phases")
    phase_of, xplain_scene_from_reset = phases.phase_of, phases.scene_from_reset
    make_scripted_solver = pytest.importorskip("tools.xplain_rm.trajectory_probing.bfs_solver").make_scripted_solver
    env = make_env()
    reset_layout(env, seed)
    base = env.unwrapped
    ann = Annotator(base)
    xscene = xplain_scene_from_reset(base)  # tags the objects with ids, which the dynamics never read
    assert (xscene.blocking_cell, xscene.door_pos) == (ann.scene.blocking_cell, ann.scene.door_pos)
    policy = make_scripted_solver()
    for _ in range(100):
        assert facts(base, ann.scene)["at_door"] == (phase_of(base, xscene) == "door_w_key")
        a = policy(base)
        _, reward, terminated, _, _ = env.step(a)
        ann.observe(base, a, terminated, reward)
        if terminated:
            break
    assert ann.success and ann.score == 6 and ann.scored == MILESTONES
    first = [ann.first[e] for e in MAIN_LINE]
    assert first == sorted(first) and len(set(first)) == 6


@pytest.mark.parametrize("stage", ["reset", "U", "R"])
def test_random_walks(stage):
    """Random actions from several stages: predict() leaves the env untouched and agrees with observe(); every
    change of object state fires an event; and the events respect the task's structure."""
    rng = np.random.default_rng(0)
    for seed in LAYOUT_SEEDS[:4]:
        d = Driver(seed)
        if stage != "reset":
            d.main_line_to(stage)
        for _ in range(300):
            a = int(rng.choice(7, p=[0.19, 0.21, 0.41, 0.08, 0.06, 0.04, 0.01]))
            grid, carrying, pose = d.base.grid.encode().tobytes(), type(d.base.carrying), d.facts["pos"]
            step_count = d.base.step_count
            d.ann.predict(d.base, a)
            assert (d.base.grid.encode().tobytes(), d.base.step_count, d.facts["pos"]) == (grid, step_count, pose)
            seen = set(d.ann.first)
            events = set(d.do(a))  # asserts predict == observe
            if d.base.grid.encode().tobytes() != grid or type(d.base.carrying) is not carrying:
                assert events, "an object changed without an event"
            assert not events & {"door_opened"} or "door_opened" not in seen  # the door is never re-locked
            assert not events & {"door_reopened"} or "door_closed" in seen
            assert not events & {"back_to_room1"} or "entered_room2" in seen
            assert not events & {"entered_room2"} or "door_opened" in seen | events
            for implied, by in (("ball_picked", "ball_removed"), ("ball_dropped", "ball_put_back"),
                                ("key_dropped", "dropped_key_locked_unblocked"),
                                ("door_closed", "closed_door_in_room1"), ("entered_doorway", "left_room2")):
                assert implied in events or by not in events
            if d.terminated:
                assert "reached_goal" in events
                break


def test_point_system():
    points = {"key_picked": 2, "ball_removed": 0.5, "door_closed": -1}
    d = Driver(LAYOUT_SEEDS[0], points=points)
    d.main_line_to("U")
    d.do("toggle")  # closes it: closed_door_in_room1 has no points here
    assert d.ann.score == pytest.approx(1.5) and d.ann.scored == ("key_picked", "ball_removed", "door_closed")
    assert scored_events(points) == ("key_picked", "ball_removed", "door_closed")
    assert scored_events(DEFAULT_POINTS) == MILESTONES + PENALTIES
    assert score_of(["key_picked", "key_picked", "back_to_room1", "ball_picked"], DEFAULT_POINTS) == 0
    floats = {"key_picked": 0.1, "ball_removed": 0.2, "at_door_with_key": 0.3}
    assert score_of(["at_door_with_key", "ball_removed", "key_picked"], floats) == pytest.approx(0.6)
    assert type(score_of(MILESTONES, DEFAULT_POINTS)) is int  # integer points keep integer scores
    with pytest.raises(ValueError):
        check_points({"bogus": 1})
    with pytest.raises(ValueError):
        check_points({"key_picked": "1"})
    with pytest.raises(ValueError):
        Annotator(d.base, {"key_picked": True}, scene=d.scene)


def test_decimal_scores_compare_exactly():
    """Scores are rounded once, at the source: under a decimal point system, mathematically equal scores of
    different event sets are equal floats (unrounded, 0.1 + 0.1 + 0.1 + 0.1 - 0.3 is 0.10000000000000003)."""
    points = {**{e: 0.1 for e in MILESTONES}, **{e: -0.3 for e in PENALTIES}}
    ball = ["ball_removed"]
    closed = ["key_picked", "ball_removed", "at_door_with_key", "door_opened", "closed_door_in_room1"]
    two, back = ["ball_removed", "key_picked"], MILESTONES[:5] + ("back_to_room1",)
    assert sum(points[e] for e in EVENTS if e in closed) != 0.1  # the float sum alone misses the tie
    assert score_of(ball, points) == score_of(closed, points) == 0.1
    assert score_of(two, points) == score_of(back, points) == 0.2
    assert repr(score_of(closed, points)) == "0.1"  # and is written to the CSVs as such
