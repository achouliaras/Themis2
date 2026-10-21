"""The scripted agent behind every clip (SPEC.md, Planner, noise and guard).

An Agent is one episode in progress: the wrapped env, its Annotator and the planner state, so a family branches by
copy.deepcopy(agent). It plans from live state with a randomized-tie BFS over poses (x, y, dir). A cell is walkable
when it is in an allowed region and empty or overlappable but not the goal (the goal is entered only by the final
forward of a solve), and the at-door pose is forbidden while carrying the key with the door locked unless the task
allows at_door_with_key. Every action passes the event guard in step(): it is simulated on a deepcopy of the env and
its events, diagnostics included, must lie in the task's allowed set.

Noise comes from the action model (config.ACTION_MODEL). Before each planned navigation step, with probability eps, an
action-model draw replaces it and the task re-plans; with probability waypoint_p a stage first walks to a random free
cell of the current region (maybe_waypoint). Model actions never fire an event, and whether one is feasible depends on
the cell in front only, never on what is carried (so the realised mix is the same empty-handed and carrying):
forwards only into empty floor of the task's regions or into a blocked cell; pickup facing anything but the key or
ball, drop facing anything but empty floor, toggle facing anything but the door (all inert); done. The idle steps
(filler, dawdle) walk with the same noise: each is an action-model draw with probability eps, otherwise the next step
of a walk leg (a BFS leg to a random pose of the region). So idle steps look like the event-free steps of the
behaviour segments of the same family.

Task kinds: interact, goto, goto_pose, act, filler and dawdle; behaviours.py scripts the near misses from them with the
near_miss tag. Every step is tagged planned, noise (eps draws and waypoint detours), near_miss, dawdle or filler."""
from collections import deque

import numpy as np
from minigrid.core.constants import DIR_TO_VEC
from minigrid.core.world_object import Goal

from semantic_prefs.annotator import ACTIONS, Annotator, region_of
from semantic_prefs.config import ACTION_MODEL, NOISE_ACTIONS
from semantic_prefs.env import agent_pose
from xplain_rm.common.env_utils import ACTION_NAMES

ALL_REGIONS = ("room1", "doorway", "room2")
TAGS = ("planned", "noise", "near_miss", "dawdle", "filler")
IDLE_TAGS = ("dawdle", "filler")  # walk, with an action-model draw at a rate of eps (idle_step)
MAX_DRAWS = 50                    # draws of an infeasible or event-firing model action before giving up
VEC = tuple((int(v[0]), int(v[1])) for v in DIR_TO_VEC)  # dir -> (dx, dy)


class SegmentFailed(Exception):
    """The segment in progress can't be completed as scripted: a planned action would violate the guard, a target is
    unreachable, an expected event did not fire, or the clip ran out of steps."""


class Unreachable(SegmentFailed):
    """No path to the targets."""


class ClipFull(SegmentFailed):
    """An action was requested after the clip's last step (clip_len actions taken, or the episode ended)."""


def stand_poses(cell):
    """The four poses on `cell`."""
    return {(cell[0], cell[1], d) for d in range(4)}


def _cdf(weights):
    w = np.asarray(weights, float)
    return np.cumsum(w / w.sum()) if w.sum() > 0 else None


class Agent:
    """One clip in progress. `rng` drives every random choice (BFS ties, noise, waypoints, drop cells); behaviours.py
    replaces it at each branch point with the segment's own generator."""

    def __init__(self, env, eps=0.0, waypoint_p=0.0, action_model=None, clip_len=100, points=None, rng=None):
        """Create on the freshly reset env (the Annotator takes the scene from it)."""
        self.env, self.base = env, env.unwrapped
        self.ann = Annotator(self.base, points)
        self.scene = self.ann.scene
        self.eps, self.waypoint_p, self.clip_len = float(eps), float(waypoint_p), int(clip_len)
        model = ACTION_MODEL if action_model is None else action_model
        self.noise_cdf = _cdf([float(model.get(k, 0.0)) for k in NOISE_ACTIONS])
        self.rng = np.random.default_rng(0) if rng is None else rng
        self.actions, self.tags, self.inert, self.rewards = [], [], [], []
        self.carried = []          # per step, the object carried before it (None, "key" or "ball")
        self.terminated = False
        self.leg = None            # walk leg in progress: [target pose, actions, pose before each action]
        self.redraws = 0           # model draws rejected (infeasible, event-firing or not accepted)
        self.filler_start = None   # step at which the filler began
        self.dawdle_target = None  # goal step count a dawdle aimed at
        self.near_miss = None      # whether a stop variant's near miss ran (behaviours.py)
        self.segments = []         # per tree node from the root (behaviours.py)

    # --- state -----------------------------------------------------------------------------------------------------
    @property
    def t(self):
        """Steps taken."""
        return len(self.actions)

    @property
    def pose(self):
        return agent_pose(self.base)

    @property
    def region(self):
        return region_of(int(self.base.agent_pos[0]), self.scene.door_pos[0])

    @property
    def front(self):
        return int(self.base.front_pos[0]), int(self.base.front_pos[1])

    def find(self, kind):
        """The cell of the object of type `kind` ("ball", "key") on the grid, or None if it is carried."""
        for x in range(self.base.width):
            for y in range(self.base.height):
                obj = self.base.grid.get(x, y)
                if obj is not None and obj.type == kind:
                    return x, y
        return None

    def free_cells(self, region):
        """Empty cells of `region` other than the agent's, sorted."""
        dx, here = self.scene.door_pos[0], self.pose[:2]
        return [(x, y) for x in range(1, self.base.width - 1) for y in range(1, self.base.height - 1)
                if region_of(x, dx) == region and (x, y) != here and self.base.grid.get(x, y) is None]

    # --- the guarded step ------------------------------------------------------------------------------------------
    def step(self, action, tag, allowed=(), events=None):
        """Take `action` through the event guard: simulated on a deepcopy of the env first (unless `events`, that
        prediction, is given), its events must lie in `allowed`. Records the action, its tag, the object carried
        before it, whether it was inert (no event and the pose unchanged) and the reward; returns the events."""
        assert tag in TAGS, tag
        if self.terminated or self.t >= self.clip_len:
            raise ClipFull(f"no step left for {ACTION_NAMES[action]} at step {self.t}")
        if events is None:
            events = self.ann.predict(self.base, action)
        bad = [e for e in events if e not in allowed]
        if bad:
            raise SegmentFailed(f"guard: {ACTION_NAMES[action]} at step {self.t} would fire {bad}")
        before, carried = self.pose, self.ann.prev["carrying"]
        _, reward, terminated, truncated, _ = self.env.step(action)
        observed = self.ann.observe(self.base, action, terminated, reward)
        assert observed == list(events), (action, observed, events)
        self.actions.append(int(action))
        self.tags.append(tag)
        self.carried.append(carried)
        self.inert.append(not observed and self.pose == before)
        self.rewards.append(float(reward))
        self.terminated = bool(terminated or truncated)
        return observed

    # --- planning --------------------------------------------------------------------------------------------------
    def walkable(self, cell, regions):
        """In bounds, in one of `regions`, and empty or overlappable (an open door) but not the goal."""
        x, y = cell
        if not (0 <= x < self.base.width and 0 <= y < self.base.height):
            return False
        if region_of(x, self.scene.door_pos[0]) not in regions:
            return False
        obj = self.base.grid.get(x, y)
        return obj is None or (obj.can_overlap() and not isinstance(obj, Goal))

    def forbidden(self, allowed=()):
        """The at-door pose while carrying the key with the door locked, unless `allowed` has at_door_with_key."""
        f = self.ann.prev
        if f["carrying_key"] and f["door_locked"] and "at_door_with_key" not in allowed:
            return {(*self.scene.blocking_cell, 0)}
        return set()

    def bfs(self, targets, regions, allowed=()):
        """A shortest action list (left, right, forward) from the agent's pose to one of `targets` through walkable
        cells of `regions`, avoiding forbidden poses, with ties broken at random; [] if already there, None if
        unreachable."""
        start, forbidden = self.pose, self.forbidden(allowed)
        targets = set(targets) - forbidden
        if start in targets:
            return []
        parent = {start: None}
        queue = deque([start])
        while queue:
            pose = queue.popleft()
            x, y, d = pose
            vx, vy = VEC[d]
            moves = [(ACTIONS["left"], (x, y, (d - 1) % 4)), (ACTIONS["right"], (x, y, (d + 1) % 4))]
            if self.walkable((x + vx, y + vy), regions):
                moves.append((ACTIONS["forward"], (x + vx, y + vy, d)))
            for i in self.rng.permutation(len(moves)):
                action, nxt = moves[i]
                if nxt in parent or nxt in forbidden:
                    continue
                parent[nxt] = (pose, action)
                if nxt in targets:
                    path = []
                    while parent[nxt] is not None:
                        nxt, action = parent[nxt]
                        path.append(action)
                    return path[::-1]
                queue.append(nxt)
        return None

    def facing_poses(self, cell, regions):
        """Poses next to `cell` and facing it, on a walkable cell of `regions` or on the agent's own cell."""
        here, poses = self.pose[:2], set()
        for d, (vx, vy) in enumerate(VEC):
            stand = (cell[0] - vx, cell[1] - vy)
            if stand == here or self.walkable(stand, regions):
                poses.add((stand[0], stand[1], d))
        return poses

    def distance_table(self, targets, regions):
        """{pose: actions to one of `targets`} through walkable cells of `regions` (a reverse BFS; the grid is
        static while no event fires)."""
        dist = {p: 0 for p in targets}
        queue = deque(targets)
        while queue:
            pose = queue.popleft()
            x, y, d = pose
            vx, vy = VEC[d]
            preds = [(x, y, (d + 1) % 4), (x, y, (d - 1) % 4)]  # turned left, turned right
            if self.walkable((x - vx, y - vy), regions) and self.walkable((x, y), regions):
                preds.append((x - vx, y - vy, d))                # stepped forward
            for p in preds:
                if p not in dist:
                    dist[p] = dist[pose] + 1
                    queue.append(p)
        return dist

    def pose_after(self, action, regions):
        """The pose after `action` from the current one, if it fires no event (static grid)."""
        x, y, d = self.pose
        if action == ACTIONS["left"]:
            return x, y, (d - 1) % 4
        if action == ACTIONS["right"]:
            return x, y, (d + 1) % 4
        vx, vy = VEC[d]
        if action == ACTIONS["forward"] and self.walkable((x + vx, y + vy), regions):
            return x + vx, y + vy, d
        return x, y, d

    # --- tasks -----------------------------------------------------------------------------------------------------
    def navigate(self, targets, regions, allowed=(), noise=True, tag="planned"):
        """Walk to one of the poses targets() returns (re-evaluated at every re-plan). Before each planned step,
        with probability eps (if `noise`), an action-model draw replaces it and the walk re-plans from live state."""
        while True:
            goal = targets()
            path = self.bfs(goal, regions, allowed)
            if path is None:
                raise Unreachable(f"no path from {self.pose} to {sorted(goal)} in {regions}")
            for action in path:
                if noise and self.eps > 0 and self.rng.random() < self.eps and self.draw(regions, "noise") is not None:
                    break
                self.step(action, tag, allowed)
            else:
                return

    def maybe_waypoint(self):
        """With probability waypoint_p, walk (event-free, with eps-noise, tag noise) to a random free cell of the
        current region; skipped if there is none or it is unreachable."""
        if self.rng.random() >= self.waypoint_p:
            return
        region = self.region
        cells = self.free_cells(region)
        if cells:
            cell = cells[int(self.rng.integers(len(cells)))]
            t0 = self.t
            try:
                self.navigate(lambda: stand_poses(cell), (region,), tag="noise")
            except Unreachable:
                if self.t != t0:
                    raise

    def act(self, action, allowed=(), expect=(), tag="planned"):
        """One scripted action (a name or id), without noise; the `expect` events must fire on it."""
        action = ACTIONS[action] if isinstance(action, str) else int(action)
        events = self.step(action, tag, allowed)
        missing = [e for e in expect if e not in events]
        if missing:
            raise SegmentFailed(f"{ACTION_NAMES[action]} at step {self.t - 1} did not fire {missing}")
        return events

    def interact(self, target, action, allowed, regions, expect=(), noise=True, tag="planned"):
        """Walk to face the cell target(), then take `action`, which must fire the `expect` events."""
        self.navigate(lambda: self.facing_poses(target(), regions), regions, allowed, noise, tag)
        return self.act(action, allowed, expect, tag)

    def goto(self, cell, allowed, regions, expect=(), noise=True, tag="planned"):
        """Walk onto the cell cell(), in any direction; the `expect` events must fire on the way."""
        t0 = self.t
        self.navigate(lambda: stand_poses(cell()), regions, allowed, noise, tag)
        self._expect(expect, t0)

    def goto_pose(self, pose, allowed, regions, expect=(), noise=True, tag="planned"):
        """Walk to the pose pose(); the `expect` events must fire on the way."""
        t0 = self.t
        self.navigate(lambda: {pose()}, regions, allowed, noise, tag)
        self._expect(expect, t0)

    def _expect(self, expect, t0):
        fired = {e for events in self.ann.events[t0:] for e in events}
        missing = [e for e in expect if e not in fired]
        if missing:
            raise SegmentFailed(f"steps {t0}-{self.t - 1} did not fire {missing}")

    # --- the action model and walking -------------------------------------------------------------------------------
    def draw(self, regions, tag, accept=None):
        """Take one action drawn from the action model. A kind that is infeasible here (_model_action), would fire
        any event, or fails `accept(action)` is redrawn. Returns the action, or None if MAX_DRAWS draws failed."""
        cdf = self.noise_cdf
        if cdf is None:
            return None
        for _ in range(MAX_DRAWS):
            kind = NOISE_ACTIONS[min(int(np.searchsorted(cdf, self.rng.random(), side="right")), len(cdf) - 1)]
            action = self._model_action(kind, regions)
            if action is not None and (accept is None or accept(action)):
                events = self.ann.predict(self.base, action)
                if not events:
                    self.step(action, tag, (), events)
                    return action
            self.redraws += 1
        return None

    def _model_action(self, kind, regions):
        """The action of a model kind if it is feasible in front of the agent, else None. Feasibility looks at the
        cell in front only, never at what is carried: forward into empty floor of `regions`; a blocked forward into
        a cell it can't enter; pickup facing anything but the key or ball; drop facing anything but empty floor;
        toggle facing anything but the door (so these three are inert empty-handed and carrying alike)."""
        front = self.front
        obj = self.base.grid.get(*front)
        if kind == "forward":
            ok = obj is None and region_of(front[0], self.scene.door_pos[0]) in regions
        elif kind == "forward_blocked":
            ok = obj is not None and not obj.can_overlap()
        elif kind == "pickup":
            ok = obj is None or obj.type not in ("key", "ball")
        elif kind == "drop":
            ok = obj is not None
        elif kind == "toggle":
            ok = front != self.scene.door_pos
        else:  # left, right, done
            ok = True
        return ACTIONS["forward" if kind == "forward_blocked" else kind] if ok else None

    def walk(self, regions, tag, accept=None):
        """Take the next step of the walk: a BFS leg (random ties) to a random pose (a free cell of the current
        region, a random direction: like a planned approach, a leg ends turned), re-planned to its target if the
        agent was moved off it. A step that would fire an event or fails `accept(action)` ends the leg, and legs to
        other poses are tried. Returns the action, or None if no leg gives an acceptable step (nowhere to walk)."""
        region, pose = self.region, self.pose
        if region not in regions:
            return None

        def ok(action):
            return (accept is None or accept(action)) and not self.ann.predict(self.base, action)

        if self.leg is None or self.leg[2][0] != pose or not ok(self.leg[1][0]):
            cells = self.free_cells(region)
            targets = [(*cells[i], int(d)) for i, d in zip(self.rng.permutation(len(cells)),
                                                          self.rng.integers(0, 4, len(cells)))]
            if self.leg is not None and self.leg[2][0] != pose and self.leg[0][:2] in cells:
                targets.insert(0, self.leg[0])  # moved off the leg: back to its target first
            self.leg = None
            for target in targets:
                path = self.bfs({target}, (region,))
                if path and ok(path[0]):
                    self.leg = [target, path, self._poses_along(pose, path)]
                    break
            if self.leg is None:
                return None
        action = self.leg[1][0]
        self.step(action, tag, (), ())
        del self.leg[1][0], self.leg[2][0]
        if not self.leg[1]:
            self.leg = None
        return action

    def idle_step(self, regions, tag, accept=None):
        """One idle step (filler, dawdle), with the noise of the behaviour segments: an action-model draw with
        probability eps, otherwise a walk step. When no walk step is acceptable (nowhere to walk, or the dawdle's
        budget), a draw; failing that, an inert done."""
        if self.eps > 0 and self.rng.random() < self.eps and self.draw(regions, tag, accept) is not None:
            return
        if self.walk(regions, tag, accept) is None and self.draw(regions, tag, accept) is None:
            self.step(ACTIONS["done"], tag)

    @staticmethod
    def _poses_along(pose, path):
        """The pose before each action of `path`."""
        (x, y, d), poses = pose, []
        for action in path:
            poses.append((x, y, d))
            if action == ACTIONS["left"]:
                d = (d - 1) % 4
            elif action == ACTIONS["right"]:
                d = (d + 1) % 4
            else:
                x, y = x + VEC[d][0], y + VEC[d][1]
        return poses

    # --- idle segments ---------------------------------------------------------------------------------------------
    def filler(self):
        """Event-free wandering in the current region until the clip is full (idle steps, tag filler)."""
        self.filler_start = self.t
        regions = (self.region,)
        while self.t < self.clip_len and not self.terminated:
            self.idle_step(regions, "filler")

    def goal_table(self):
        """{pose: steps of the goal approach from it}: the BFS length through the second room to a pose facing the
        goal, plus the final forward."""
        regions = ("room2",)
        dist = self.distance_table(self.facing_poses(self.scene.goal_pos, regions), regions)
        return {pose: n + 1 for pose, n in dist.items()}

    def dawdle(self, target, table=None):
        """Event-free wandering in the second room (idle steps, tag dawdle) until the step count plus the remaining
        approach equals `target`, then the approach without noise: the goal is reached at step `target` (the clip
        has `target` steps). No action that would overshoot is taken; an inert action fills any last gap."""
        regions = ("room2",)
        table = self.goal_table() if table is None else table
        remaining = lambda pose: table.get(pose, 10**6)
        self.dawdle_target = target
        if self.t + remaining(self.pose) > target:
            raise SegmentFailed(f"the goal can't be reached by step {target} (step {self.t}, "
                                f"{remaining(self.pose)} to go)")
        accept = lambda action: self.t + 1 + remaining(self.pose_after(action, regions)) <= target
        while self.t + remaining(self.pose) < target:
            self.idle_step(regions, "dawdle", accept)
        self.interact(lambda: self.scene.goal_pos, "forward", ("reached_goal",), regions, ("reached_goal",),
                      noise=False)
        assert self.t == target, (self.t, target)
