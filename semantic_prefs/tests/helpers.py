"""Test helpers: a Driver that steps one episode by hand along deterministic shortest paths, annotating each step."""
from collections import deque

from minigrid.core.constants import DIR_TO_VEC
from minigrid.core.world_object import Ball, Goal, Key

from semantic_prefs.annotator import ACTIONS, Annotator, facts, region_of
from semantic_prefs.env import agent_pose, make_env, reset_layout


class Driver:
    """One episode on the layout of `seed`. Every step also checks that Annotator.predict foresaw the events that
    observe() records."""

    def __init__(self, seed, points=None):
        self.env = make_env()
        self.seed = seed
        reset_layout(self.env, seed)
        self.base = self.env.unwrapped
        self.ann = Annotator(self.base, points)
        self.scene = self.ann.scene
        self.actions, self.rewards = [], []
        self.terminated = False

    # --- stepping ----------------------------------------------------------------------------
    def do(self, *actions):
        """Take the actions (names or ids); returns the events of the last one."""
        events = []
        for a in actions:
            a = ACTIONS[a] if isinstance(a, str) else int(a)
            predicted = self.ann.predict(self.base, a)
            _, reward, self.terminated, _, _ = self.env.step(a)
            events = self.ann.observe(self.base, a, self.terminated, reward)
            assert events == predicted, (a, events, predicted)
            self.actions.append(a)
            self.rewards.append(float(reward))
        return events

    def go(self, poses, regions=("room1",)):
        """Walk a shortest path to one of `poses` (x, y, dir); returns the events of each step."""
        return [self.do(a) for a in self.path(set(poses), regions)]

    def face(self, cell, regions=("room1",)):
        """Walk to a cell next to `cell`, facing it; returns the events of each step."""
        poses = set()
        for d in range(4):
            vx, vy = DIR_TO_VEC[d]
            stand = (cell[0] - int(vx), cell[1] - int(vy))
            if stand == self.pos or self.walkable(stand, regions):
                poses.add((stand[0], stand[1], d))
        return self.go(poses, regions)

    def path(self, poses, regions):
        """BFS over poses in the fixed order left, right, forward, avoiding the at-door pose unless it's a target."""
        start = agent_pose(self.base)
        if start in poses:
            return []
        f = self.facts
        at_door = (*self.scene.blocking_cell, 0)
        forbidden = {at_door} if f["carrying_key"] and f["door_locked"] and at_door not in poses else set()
        queue, seen = deque([(start, [])]), {start}
        while queue:
            (x, y, d), path = queue.popleft()
            vx, vy = DIR_TO_VEC[d]
            succ = [(ACTIONS["left"], (x, y, (d - 1) % 4)), (ACTIONS["right"], (x, y, (d + 1) % 4))]
            if self.walkable((x + int(vx), y + int(vy)), regions):
                succ.append((ACTIONS["forward"], (x + int(vx), y + int(vy), d)))
            for a, state in succ:
                if state in seen or state in forbidden:
                    continue
                if state in poses:
                    return path + [a]
                seen.add(state)
                queue.append((state, path + [a]))
        raise AssertionError(f"no path from {start} to {sorted(poses)}")

    def walkable(self, cell, regions):
        if region_of(cell[0], self.scene.door_pos[0]) not in regions:
            return False
        obj = self.base.grid.get(*cell)
        return obj is None or (obj.can_overlap() and not isinstance(obj, Goal))

    # --- state -------------------------------------------------------------------------------
    @property
    def pos(self):
        return agent_pose(self.base)[:2]

    @property
    def facts(self):
        return facts(self.base, self.scene)

    def find(self, cls):
        for x in range(self.base.width):
            for y in range(self.base.height):
                if isinstance(self.base.grid.get(x, y), cls):
                    return x, y
        return None

    @property
    def key_pos(self):
        return self.find(Key)

    @property
    def ball_pos(self):
        return self.find(Ball)

    def free_cell(self):
        """The free first-room cell farthest from the blocking cell (a corner when free, so an object dropped there
        never cuts the room), other than the blocking cell and the agent's cell."""
        bx, by = self.scene.blocking_cell
        cells = [(x, y) for x in range(1, self.scene.door_pos[0]) for y in range(1, self.base.height - 1)
                 if self.base.grid.get(x, y) is None and (x, y) not in ((bx, by), self.pos)]
        return min(cells, key=lambda c: (-abs(c[0] - bx) - abs(c[1] - by), c))

    # --- main-line stages --------------------------------------------------------------------
    def remove_ball(self):
        """B: pick the ball off the blocking cell and drop it on free_cell(). Returns the pickup and drop events."""
        assert not any(self.face(self.scene.blocking_cell))
        picked = self.do("pickup")
        assert not any(self.face(self.free_cell()))
        return picked, self.do("drop")

    def pick_key(self):
        """K: face the key and pick it up; returns the pickup's events."""
        assert not any(self.face(self.key_pos))
        return self.do("pickup")

    def to_door(self):
        """D: walk to the at-door pose (the blocking cell facing the door); returns the events of each step."""
        return self.go({(*self.scene.blocking_cell, 0)})

    def enter_room2(self):
        """R, from the blocking cell facing the open door: the doorway, then the second room."""
        return [self.do("forward"), self.do("forward")]

    def reach_goal(self):
        """G, from the second room; returns the final forward's events."""
        assert not any(self.face(self.scene.goal_pos, ("room2",)))
        return self.do("forward")

    def main_line_to(self, stage):
        """Run the main line B K D U R up to and including `stage` (one of "BKDUR")."""
        for name in "BKDUR"[:"BKDUR".index(stage) + 1]:
            {"B": self.remove_ball, "K": self.pick_key, "D": self.to_door, "U": lambda: self.do("toggle"),
             "R": self.enter_room2}[name]()
