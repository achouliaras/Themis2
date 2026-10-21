"""Semantic state facts, the events of each step (milestones, penalties, unscored diagnostics), and the Annotator,
which records the first step and occurrence count of every event and scores a clip (SPEC.md, Annotator).

A transition s --a--> s' is step t of the clip, the step whose last_obs[t] is s (the npz indexing)."""
import copy

from minigrid.core.world_object import Ball, Key

from semantic_prefs.env import reset_layout, scene_from_reset
from xplain_rm.common.env_utils import ACTIONS

MILESTONES = ("key_picked", "ball_removed", "at_door_with_key", "door_opened", "entered_room2", "reached_goal")
PENALTIES = ("back_to_room1", "dropped_key_locked_unblocked", "closed_door_in_room1", "ball_put_back")
DIAGNOSTICS = ("ball_picked", "ball_dropped", "key_dropped", "door_closed", "door_reopened", "entered_doorway",
               "left_room2")
EVENTS = MILESTONES + PENALTIES + DIAGNOSTICS
# The order in which the main line (ball, key, at door, unlock, room 2, goal) earns the milestones
MAIN_LINE = ("ball_removed", "key_picked", "at_door_with_key", "door_opened", "entered_room2", "reached_goal")
# The agreed point system: +1 per milestone and -1 per penalty, each counted once (achievable scores 0..6)
DEFAULT_POINTS = {**{e: 1 for e in MILESTONES}, **{e: -1 for e in PENALTIES}}


def check_points(points):
    """Raise ValueError unless `points` maps known events to numbers."""
    unknown = set(points) - set(EVENTS)
    if unknown:
        raise ValueError(f"unknown events in the point system: {sorted(unknown)}; known: {EVENTS}")
    for event, value in points.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"points of {event} must be a number, got {value!r}")


def scored_events(points):
    """The events with non-zero points, in EVENTS order."""
    return tuple(e for e in EVENTS if points.get(e, 0) != 0)


SCORE_DECIMALS = 9  # scores are rounded once, here: equal sums under a decimal point system compare equal


def score_of(occurred, points):
    """Score of a clip in which the events `occurred` (names, repeats allowed): each event's points count once.
    Summed in EVENTS order and rounded to SCORE_DECIMALS, so a decimal point system gives mathematically equal
    scores as equal floats (0.1 + 0.3 - 0.3 is 0.1) and every comparison of scores (labels, candidates, checks) is
    exact. Integer points stay integers."""
    occurred = set(occurred)
    return round(sum(points.get(e, 0) for e in EVENTS if e in occurred), SCORE_DECIMALS)


def region_of(x, door_x):
    """room1 left of the door's wall, doorway on the door cell, room2 right of it."""
    return "room1" if x < door_x else ("doorway" if x == door_x else "room2")


def facts(base_env, scene):
    """The state facts the events are defined on (pure; positions as ints)."""
    pos = (int(base_env.agent_pos[0]), int(base_env.agent_pos[1]))
    front = (int(base_env.front_pos[0]), int(base_env.front_pos[1]))
    door = base_env.grid.get(*scene.door_pos)
    block = base_env.grid.get(*scene.blocking_cell)
    carrying = base_env.carrying
    carrying_key, door_locked = isinstance(carrying, Key), bool(door.is_locked)
    return dict(
        pos=pos, dir=int(base_env.agent_dir), front=front, region=region_of(pos[0], scene.door_pos[0]),
        carrying=None if carrying is None else carrying.type,
        carrying_key=carrying_key, carrying_ball=isinstance(carrying, Ball),
        ball_on_block=isinstance(block, Ball), block_empty=block is None,
        door_locked=door_locked, door_open=bool(door.is_open),
        # Standing on the blocking cell facing the door with the key: the precondition of the unlocking toggle
        # (phases.py's door_w_key)
        at_door=carrying_key and door_locked and front == scene.door_pos,
    )


def step_events(pre, action, post, terminated, reward, history):
    """Events of the transition pre --action--> post, in EVENTS order. history["visited_room2"]: the second room was
    visited at or before `pre`."""
    fired = {
        "key_picked": not pre["carrying_key"] and post["carrying_key"],
        "ball_removed": pre["ball_on_block"] and not post["ball_on_block"],  # at the pickup
        "at_door_with_key": not pre["at_door"] and post["at_door"],  # on the turn or forward completing the pose
        "door_opened": pre["door_locked"] and not post["door_locked"],  # unlock and open are one toggle
        "entered_room2": pre["region"] != "room2" and post["region"] == "room2",
        "reached_goal": bool(terminated) and reward > 0,
        "back_to_room1": history["visited_room2"] and pre["region"] != "room1" and post["region"] == "room1",
        # Includes dropping the key onto the blocking cell
        "dropped_key_locked_unblocked": action == ACTIONS["drop"] and pre["carrying_key"]
                                        and post["carrying"] is None and pre["door_locked"] and pre["block_empty"],
        # Only possible from the blocking cell facing the door; closing it from the second room is not penalised
        "closed_door_in_room1": pre["door_open"] and not post["door_open"] and pre["region"] == "room1",
        "ball_put_back": not pre["ball_on_block"] and post["ball_on_block"],
        "ball_picked": not pre["carrying_ball"] and post["carrying_ball"],
        "ball_dropped": pre["carrying_ball"] and not post["carrying_ball"],
        "key_dropped": pre["carrying_key"] and not post["carrying_key"],
        "door_closed": pre["door_open"] and not post["door_open"],
        "door_reopened": not pre["door_open"] and post["door_open"] and not pre["door_locked"],
        "entered_doorway": pre["region"] != "doorway" and post["region"] == "doorway",
        "left_room2": pre["region"] == "room2" and post["region"] != "room2",
    }
    return [e for e in EVENTS if fired[e]]


class Annotator:
    """The events of one clip, step by step: first step and occurrence count per event, and the score under a point
    system. Holds no env reference, so it deep-copies with the agent when a family branches."""

    def __init__(self, base_env, points=None, scene=None):
        """Call on the freshly reset env (the scene is taken from it unless given)."""
        self.points = dict(DEFAULT_POINTS if points is None else points)
        check_points(self.points)
        self.scene = scene if scene is not None else scene_from_reset(base_env)
        self.prev = facts(base_env, self.scene)
        self.history = {"visited_room2": self.prev["region"] == "room2"}
        self.events = []  # per step, the tuple of its events
        self.first = {}   # event -> first step
        self.counts = {}  # event -> occurrences

    @property
    def t(self):
        """Steps observed so far."""
        return len(self.events)

    def observe(self, base_env, action, terminated, reward):
        """Record the step just taken (base_env is in the new state); returns its events."""
        post = facts(base_env, self.scene)
        events = step_events(self.prev, action, post, terminated, reward, self.history)
        for e in events:
            self.first.setdefault(e, self.t)
            self.counts[e] = self.counts.get(e, 0) + 1
        self.events.append(tuple(events))
        self.history["visited_room2"] |= post["region"] == "room2"
        self.prev = post
        return events

    def predict(self, base_env, action):
        """The events `action` would produce from the current state, simulated on a deepcopy (the env is untouched)."""
        sim = copy.deepcopy(base_env)
        _, reward, terminated, _, _ = sim.step(action)
        return step_events(self.prev, action, facts(sim, self.scene), terminated, reward, self.history)

    @property
    def occurred(self):
        """The events that occurred, in EVENTS order."""
        return tuple(e for e in EVENTS if e in self.first)

    @property
    def scored(self):
        """The scored events (non-zero points) that occurred, in EVENTS order."""
        return tuple(e for e in self.occurred if self.points.get(e, 0) != 0)

    @property
    def score(self):
        return score_of(self.first, self.points)

    @property
    def success(self):
        return "reached_goal" in self.first


def replay(env, seed, actions, points=None, on_step=None):
    """Replay `actions` from the layout of `seed` (double reset) until the episode ends. Returns (annotator,
    observations, rewards): the reset observation and one per step (HWC), and the rewards as floats. `on_step(env)`
    runs after each step (e.g. to render a video frame)."""
    observations = [reset_layout(env, seed)]
    base_env = env.unwrapped
    annotator = Annotator(base_env, points)
    rewards = []
    for action in actions:
        img, reward, terminated, truncated, _ = env.step(int(action))
        annotator.observe(base_env, int(action), terminated, reward)
        observations.append(img)
        rewards.append(float(reward))
        if on_step is not None:
            on_step(env)
        if terminated or truncated:
            break
    return annotator, observations, rewards
