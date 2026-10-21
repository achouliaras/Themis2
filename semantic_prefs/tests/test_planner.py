"""Planner: the randomized-tie BFS (shortest, region-bound, never through the goal or a forbidden pose), the event
guard, action-model draws (event-free, feasible, inert interactions, feasibility independent of what is carried), idle
steps (walking with the family's eps noise), the filler, the dawdle's exact landing, determinism and branching by
deepcopy."""
import copy

import numpy as np
import pytest

from semantic_prefs.annotator import ACTIONS, facts
from semantic_prefs.behaviours import stage_B, stage_D, stage_K, stage_R, stage_U
from semantic_prefs.config import ACTION_MODEL, NOISE_ACTIONS
from semantic_prefs.env import make_env, reset_layout
from semantic_prefs.planner import ALL_REGIONS, Agent, ClipFull, SegmentFailed, Unreachable, stand_poses
from semantic_prefs.tests.helpers import Driver

STAGES = dict(B=stage_B, K=stage_K, D=stage_D, U=stage_U, R=stage_R)


def make_agent(seed, rng=0, eps=0.0, waypoint_p=0.0, model=None, clip_len=100):
    env = make_env()
    reset_layout(env, seed)
    return Agent(env, eps, waypoint_p, model, clip_len, rng=np.random.default_rng(rng))


def agent_after(seed, stage, rng=0, **kwargs):
    """A noise-free agent that ran the main line up to and including `stage` ("" for none)."""
    agent = make_agent(seed, rng, **kwargs)
    for name in "BKDUR"[:"BKDUR".index(stage) + 1] if stage else "":
        STAGES[name](agent)
    return agent


def follow(agent, path):
    """The poses visited by `path` (simulated on a copy) and the copy."""
    sim = copy.deepcopy(agent)
    poses = []
    for a in path:
        sim.step(a, "planned", tuple(sim.ann.predict(sim.base, a)))
        poses.append(sim.pose)
    return poses, sim


def test_bfs_is_shortest_with_random_ties(layouts):
    """Every randomized path has the length of the deterministic BFS (the test Driver's), and the tie-breaking
    varies the path where shortest paths tie (turns cost an action, so mostly the side of a turn-around)."""
    varied = 0
    for layout in layouts:
        driver = Driver(layout.seed)
        agent = make_agent(layout.seed)
        cells = [(x, y) for x in range(1, 5) for y in range(1, 5) if agent.base.grid.get(x, y) is None]
        for cell in cells:
            target = stand_poses(cell)
            if agent.pose in target:
                continue
            if agent.bfs(target, ("room1",)) is None:  # a cell walled in by the objects
                with pytest.raises(AssertionError, match="no path"):
                    driver.path(target, ("room1",))
                continue
            reference = len(driver.path(target, ("room1",)))
            paths = set()
            for seed in range(6):
                agent.rng = np.random.default_rng(seed)
                path = agent.bfs(target, ("room1",))
                assert len(path) == reference
                poses, _ = follow(agent, path)
                assert poses[-1] in target and all(p[0] < 5 for p in poses)
                paths.add(tuple(path))
            varied += len(paths) > 1
    assert varied >= 3


def test_bfs_regions_goal_and_forbidden_pose(layouts):
    for layout in layouts[:4]:
        # Carrying the key with the door locked: the at-door pose is avoided unless allowed
        agent = agent_after(layout.seed, "K")
        at_door = (*agent.scene.blocking_cell, 0)
        assert agent.forbidden() == {at_door} and agent.forbidden(("at_door_with_key",)) == set()
        bx, by = agent.scene.blocking_cell
        for seed in range(10):
            agent.rng = np.random.default_rng(seed)
            path = agent.bfs({(bx - 1, by, 2)} | stand_poses((1, 1)), ("room1",))
            poses, _ = follow(agent, path)
            assert at_door not in poses
        assert agent.bfs({at_door}, ("room1",)) is None
        assert agent.bfs({at_door}, ("room1",), ("at_door_with_key",))
        # In the second room the goal is never walked through, and the doorway only when allowed
        agent = agent_after(layout.seed, "R")
        goal = agent.scene.goal_pos
        assert not agent.walkable(goal, ALL_REGIONS) and not agent.walkable(agent.scene.door_pos, ("room2",))
        for cell in agent.free_cells("room2"):
            path = agent.bfs(stand_poses(cell), ("room2",))
            poses, _ = follow(agent, path)
            assert all(p[:2] != goal and p[0] > agent.scene.door_pos[0] for p in poses)
        assert agent.bfs(stand_poses(agent.scene.blocking_cell), ("room2",)) is None


def test_guard_blocks_before_stepping(layouts):
    agent = make_agent(layouts[0].seed)
    stage_B(agent)  # the ball is now on a free cell; K's pickup fires key_picked
    agent.navigate(lambda: agent.facing_poses(agent.find("key"), ("room1",)), ("room1",))
    state = (agent.base.grid.encode().tobytes(), agent.pose, agent.t, list(agent.ann.events))
    with pytest.raises(SegmentFailed, match="guard"):
        agent.step(ACTIONS["pickup"], "planned", ("ball_picked",))
    assert (agent.base.grid.encode().tobytes(), agent.pose, agent.t, list(agent.ann.events)) == state
    assert agent.act("pickup", ("key_picked",), ("key_picked",)) == ["key_picked"]
    with pytest.raises(Unreachable):
        agent.navigate(lambda: {(*agent.scene.goal_pos, 0)}, ("room1",))
    with pytest.raises(SegmentFailed, match="did not fire"):
        agent.act("done", (), ("door_opened",))


def test_clip_full_and_episode_end(layouts):
    agent = make_agent(layouts[0].seed, clip_len=3)
    for _ in range(3):
        agent.act("done")
    with pytest.raises(ClipFull):
        agent.act("done")
    agent = agent_after(layouts[0].seed, "R")
    agent.interact(lambda: agent.scene.goal_pos, "forward", ("reached_goal",), ("room2",), ("reached_goal",))
    assert agent.terminated and agent.ann.success and agent.rewards[-1] > 0
    with pytest.raises(ClipFull):
        agent.act("done")


@pytest.mark.parametrize("stage", ["", "B", "K", "D", "U", "R"])
def test_model_draws_are_event_free(layouts, stage):
    """Noise and idle draws never fire an event: forwards only into empty floor of the regions or into a blocked
    cell; pickup, drop, toggle and done only when inert."""
    model = dict(ACTION_MODEL, forward=0.2, forward_blocked=0.1)
    for layout in layouts[:3]:
        agent = agent_after(layout.seed, stage, model=model, rng=1)
        regions = (agent.region,)
        t0 = agent.t
        for tag in ("noise", "filler", "dawdle", "noise"):
            for _ in range(40):
                if agent.t >= agent.clip_len:
                    break
                before = (agent.pose, agent.base.grid.encode().tobytes())
                front = agent.base.grid.get(*agent.front)
                action = agent.draw(regions, tag)
                if action is None:
                    continue
                assert not agent.ann.events[-1] and agent.tags[-1] == tag
                if action in (ACTIONS["pickup"], ACTIONS["drop"], ACTIONS["toggle"], ACTIONS["done"]):
                    assert agent.inert[-1] and agent.base.grid.encode().tobytes() == before[1]
                if action == ACTIONS["forward"]:
                    assert (front is None and agent.region in regions) or (front is not None and agent.inert[-1])
        assert agent.t > t0 and set(agent.tags[t0:]) <= {"noise", "filler", "dawdle"}


@pytest.mark.parametrize("stage", ["B", "K"])
def test_model_feasibility_ignores_what_is_carried(layouts, stage):
    """In every pose of the first room, empty-handed (after B) and carrying the key (after K): a model kind is
    feasible exactly when the same kind is feasible facing the same kind of cell in the other state, and every
    feasible pickup, drop, toggle, done and blocked forward is inert."""
    for layout in layouts[:3]:
        feasible = {}
        for state in ("B", "K"):
            agent = agent_after(layout.seed, state)
            base, door_x = agent.base, agent.scene.door_pos[0]
            cells = [(x, y) for x in range(1, door_x) for y in range(1, base.height - 1)
                     if base.grid.get(x, y) is None]
            for cell in cells:
                for d in range(4):
                    base.agent_pos, base.agent_dir = np.array(cell), d
                    agent.ann.prev = facts(base, agent.scene)
                    obj = base.grid.get(*agent.front)
                    front = (None if obj is None else obj.type, agent.front == agent.scene.door_pos)
                    for kind in ("forward_blocked", "pickup", "drop", "toggle", "done"):
                        action = agent._model_action(kind, ("room1",))
                        feasible.setdefault((front, kind), set()).add(action is not None)
                        if action is not None:
                            assert not agent.ann.predict(base, action), (state, cell, d, kind)
            assert agent.ann.prev["carrying"] == (None if state == "B" else "key")
        assert all(len(v) == 1 for v in feasible.values()), feasible  # the front cell decides, nothing else
        assert feasible[((None, False), "drop")] == {False} and feasible[(("wall", False), "drop")] == {True}


def test_idle_steps_walk_with_the_family_noise(layouts):
    """An idle step is an action-model draw with probability eps, otherwise a walk step (a turn or a forward that
    moves): eps 0 walks only, eps 1 only draws, eps 0.3 about 30% draws."""
    only_done = dict.fromkeys(NOISE_ACTIONS, 0.0) | dict(done=1.0)
    shares = {}
    for eps in (0.0, 0.3, 1.0):
        agent = make_agent(layouts[0].seed, rng=3, eps=eps, model=only_done)
        agent.filler()
        assert agent.t == 100 and set(agent.tags) == {"filler"} and not any(agent.ann.events)
        dones = [a == ACTIONS["done"] for a in agent.actions]
        assert all(inert == done for inert, done in zip(agent.inert, dones))  # walk steps change the pose
        shares[eps] = np.mean(dones)
    assert shares[0.0] == 0 and shares[1.0] == 1 and 0.15 < shares[0.3] < 0.45
    agent = make_agent(layouts[0].seed, eps=0.0)
    for _ in range(30):
        assert agent.walk(("room1",), "filler") in (ACTIONS["left"], ACTIONS["right"], ACTIONS["forward"])
    assert agent.walk(("room2",), "filler") is None  # not in the region


@pytest.mark.parametrize("stage", ["", "K", "D", "R"])
def test_filler_is_event_free_in_its_region(layouts, stage):
    for layout in layouts[:3]:
        agent = agent_after(layout.seed, stage, rng=2)
        region, t0 = agent.region, agent.t
        agent.filler()
        assert agent.t == 100 and agent.filler_start == t0
        assert not any(agent.ann.events[t0:]) and set(agent.tags[t0:]) == {"filler"}
        sim = make_agent(layout.seed)
        regions = []
        for a in agent.actions:
            sim.step(a, "planned", tuple(sim.ann.predict(sim.base, a)))
            regions.append(sim.region)
        assert set(regions[t0:]) == {region}


def test_dawdle_lands_on_every_target(layouts):
    for layout in layouts[:3]:
        agent = agent_after(layout.seed, "R", rng=3)
        table = agent.goal_table()
        natural = agent.t + table[agent.pose]
        for target in sorted({natural, natural + 1, natural + 2, (natural + 100) // 2, 99, 100}):
            branch = copy.deepcopy(agent)
            branch.rng = np.random.default_rng(target)
            branch.dawdle(target)
            assert branch.t == target and branch.ann.success and branch.ann.first["reached_goal"] == target - 1
            assert branch.dawdle_target == target and not any(branch.ann.events[agent.t:target - 1])
            tags = branch.tags[agent.t:]  # the dawdle, then the noise-free approach
            first_planned = tags.index("planned")
            assert set(tags[:first_planned]) <= {"dawdle"} and set(tags[first_planned:]) == {"planned"}
        with pytest.raises(SegmentFailed):
            copy.deepcopy(agent).dawdle(natural - 1)


def test_same_rng_same_actions(layouts):
    runs = []
    for _ in range(2):
        agent = make_agent(layouts[1].seed, rng=7, eps=0.2, waypoint_p=0.5)
        for name in "BKDUR":
            STAGES[name](agent)
        agent.filler()
        runs.append((agent.actions, agent.tags, agent.ann.events))
    assert runs[0] == runs[1]
    other = make_agent(layouts[1].seed, rng=8, eps=0.2, waypoint_p=0.5)
    for name in "BKDUR":
        STAGES[name](other)
    other.filler()
    assert other.actions != runs[0][0]


def test_branching_by_deepcopy(layouts):
    agent = agent_after(layouts[2].seed, "K", rng=4, eps=0.2)
    prefix = list(agent.actions)
    branch = copy.deepcopy(agent)
    branch.rng = np.random.default_rng(5)
    STAGES["D"](branch)
    STAGES["U"](branch)
    assert branch.actions[:len(prefix)] == prefix and agent.actions == prefix
    assert agent.ann.prev["door_locked"] and not branch.ann.prev["door_locked"]
    # The original continues untouched by its branch
    STAGES["D"](agent)
    assert agent.ann.counts["at_door_with_key"] == 1 and "door_opened" not in agent.ann.counts
