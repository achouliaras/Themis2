"""The family of one layout (SPEC.md, Behaviours): the main line B K D U R G and its branches, 21 variant clips grown
by branching copies of the planner's Agent; resampling; the RNG derivation; and the single rule's pairs with their
acceptance rule.

A tree node runs its stages on a deepcopy of its parent's final Agent, with the generator of its own segment
SeedSequence([dataset_seed, split_id, layout_index, crc32(branch_path), attempt]). A failing segment is resampled
from its branch point with the next attempt, up to max_attempts tries; its descendants grow from the try that worked.
A leaf variant that fails every try is dropped for the layout, and so is every leaf under a failed branch node; if
the main line fails, the family fails and its layout is replaced (generate_split). Family-level draws (eps, waypoint
p, the near-miss coin of each stop leaf and the success mode of each success leaf) come from
SeedSequence([dataset_seed, split_id, layout_index, crc32("family")]), so they never depend on an attempt.

The fast clip (generate_fast, only with cfg.include_fast) is not part of the tree: a shortest solve of the layout
from its reset within full's event structure (B K D U R G, each event once), found by a joint BFS over the whole state
(FastModel), with clip index len(VARIANTS) = 21. Its own segment SeedSequence ([dataset_seed, split_id, layout_index,
crc32("fast"), attempt]) draws one of the shortest solves; it makes no family draw and leaves every family clip
unchanged, so it can be added to an existing dataset.

The single pairs (generate_single) are not part of the tree either: each of the 14 PAIR_CONTEXTS is built as a pair on
the layout (pair-first; SPEC.md, Decisions log, 2026-10-20). A prefix runs the main-line stages before the context's
stage; the 'with' clip runs the stage from its start s up to the step e of its event, and the clip ends there (T = e +
1: no step after the event); the 'without' clip shares the 'with' clip's steps up to a branch step b in [s, e] (never
in the doorway), then runs its near miss (when drawn) and event-free idle steps up to the same length T. So the two
clips are equal up to b, have the same length, and differ only from b on: the event against no event. Their clip
indices are config.PAIR_INDEX_BASE (22) + 2 * context + (0 without, 1 with). Each part has its own generator,
SeedSequence([dataset_seed, split_id, layout_index, crc32("single/<context>/<part>"), attempt]), and the pair draws (b
and the near-miss coin) come from SeedSequence([dataset_seed, split_id, layout_index, crc32("single_pairs")]); no tree
node or "fast" path starts with "single", so the family clips and the fast clip are unchanged.

Clips are records without frames (Clip): later steps replay `actions` from the layout's double reset."""
import copy
import dataclasses
import time
import zlib
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from semantic_prefs.annotator import (EVENTS, MAIN_LINE, MILESTONES, PENALTIES, region_of, score_of, scored_events,
                                      step_events)
from semantic_prefs.config import ALL_VARIANTS, FAST, PAIR_INDEX_BASE, VARIANTS
from semantic_prefs.env import SPLITS, LayoutSelector, agent_pose, make_env, reset_layout, scene_from_reset
from semantic_prefs.planner import ALL_REGIONS, Agent, ClipFull, SegmentFailed, Unreachable

ROOM1, ROOM2 = ("room1",), ("room2",)

# --- RNG derivation -------------------------------------------------------------------------------------------------
SPLIT_IDS = {"train": 0, "test": 1, "calib": 2}
RUN_BASE = {"train": 10, "test": 20, "calib": 30}  # RR in the file names: RUN_BASE[split] + memory seed


def crc32(text):
    return zlib.crc32(text.encode("utf-8"))


def segment_entropy(dataset_seed, split, layout_index, branch_path, attempt):
    return int(dataset_seed), SPLIT_IDS[split], int(layout_index), crc32(branch_path), int(attempt)


def family_entropy(dataset_seed, split, layout_index):
    return int(dataset_seed), SPLIT_IDS[split], int(layout_index), crc32("family")


def pairing_entropy(dataset_seed, split, rule):
    """Pair sampling and the A/B order of `rule`'s pairs on `split`."""
    return int(dataset_seed), SPLIT_IDS[split], crc32(rule)


def rng_from(entropy):
    return np.random.default_rng(np.random.SeedSequence(list(entropy)))


# --- variants and contrasts -----------------------------------------------------------------------------------------
def _main(n):
    return {e: 1 for e in MAIN_LINE[:n]}


# Intended outcome and occurrence counts of the milestones and penalties per variant (SPEC.md, Variants). Generation
# checks the realised counts against them; labels never use them.
INTENDED = {
    "full": (True, _main(6)),
    "stop0": (False, {}),
    "stop1_ball": (False, _main(1)),
    "stop1_key": (False, {"key_picked": 1}),
    "stop2": (False, _main(2)),
    "stop3": (False, _main(3)),
    "stop4": (False, _main(4)),
    "stop5": (False, _main(5)),
    "key_first": (True, {**_main(6), "key_picked": 2}),
    "juggle": (True, _main(6)),
    "pb_stop": (False, {**_main(1), "ball_put_back": 1}),
    "pb_resume": (True, {**_main(6), "ball_removed": 2, "ball_put_back": 1}),
    "dk_stop": (False, {**_main(2), "dropped_key_locked_unblocked": 1}),
    "dk_resume": (True, {**_main(6), "key_picked": 2, "dropped_key_locked_unblocked": 1}),
    "dk_control": (True, {**_main(6), "key_picked": 2}),
    "cd_stop": (False, {**_main(4), "closed_door_in_room1": 1}),
    "cd_resume": (True, {**_main(6), "closed_door_in_room1": 1}),
    "cd_control": (True, _main(6)),
    "b1_stop": (False, {**_main(5), "back_to_room1": 1}),
    "b1_resume": (True, {**_main(6), "entered_room2": 2, "back_to_room1": 1}),
    "b1_control": (True, {**_main(6), "entered_room2": 2}),
    FAST: (True, _main(6)),
}
assert tuple(INTENDED) == ALL_VARIANTS


def intended_score(variant, points):
    return score_of(INTENDED[variant][1], points)


@dataclass(frozen=True)
class Contrast:
    """A contrast between two variants of a layout. single's (CONTRASTS, one per PAIR_CONTEXTS entry) are pairs built
    together: kind event, the `without` clip lacks `event` and the `with_` clip has it once, all else equal; kind
    control, no scored event differs (the label is Equal). single_plus_bfs's len contrast (kind len) is the fast clip
    against full, decided by length."""
    type: str
    event: str
    without: str
    with_: str
    category: str  # by design: FF, SF or SS (pairs record the realised category)
    kind: str = "event"


def minimal_difference(counts_a, counts_b, event, points):
    """The acceptance rule of a single contrast, on realised occurrence counts: the differing scored event occurs once
    in one clip and never in the other, and every other scored event has equal counts."""
    scored = scored_events(points)
    if event not in scored or sorted((counts_a.get(event, 0), counts_b.get(event, 0))) != [0, 1]:
        return False
    return all(counts_a.get(e, 0) == counts_b.get(e, 0) for e in scored if e != event)


def equal_scored_counts(counts_a, counts_b, points):
    """Every scored event has equal occurrence counts in the two clips."""
    return all(counts_a.get(e, 0) == counts_b.get(e, 0) for e in scored_events(points))


def accepts(contrast, a, b, points):
    """The acceptance rule of a contrast on its two clips (anything with counts, length and success). single's pairs
    have equal lengths, and kind event: minimal_difference; kind control: equal scored-event counts, both failing (an
    Equal pair). len: equal scored-event counts and different lengths (the shorter wins)."""
    if contrast.kind == "len":
        return equal_scored_counts(a.counts, b.counts, points) and a.length != b.length
    if a.length != b.length:
        return False
    if contrast.kind == "control":
        return equal_scored_counts(a.counts, b.counts, points) and not a.success and not b.success
    return minimal_difference(a.counts, b.counts, contrast.event, points)


# --- records --------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Segment:
    """A tree node's part of a clip (or a single pair's part: prefix, shared, with or without): steps start..end-1,
    generated by try `attempt` with this entropy."""
    node: str
    path: str
    start: int
    end: int
    attempt: int
    entropy: tuple


@dataclass
class Clip:
    """One generated clip, without frames: replay `actions` from the layout's double reset of env_seed for its
    observations, memories and video. Per-step lists have one entry per action."""
    split: str
    layout_index: int
    memory_seed: int
    seed_index: int      # EE
    env_seed: int
    clip_index: int      # TT: the variant's index in config.ALL_VARIANTS (21: the fast clip; 22-49: pair clips)
    variant: str
    branch_path: str     # node names from the root, e.g. "B/K/D/U/R/full"
    parent: str          # the parent node ("root" for stop0)
    branch_step: int     # steps shared with the parent (where the clip's own segment starts)
    entropy: tuple       # SeedSequence entropy of the clip's own segment
    attempts: int        # tries of the clip's own segment (1: not resampled)
    segments: tuple      # Segment per node from the root, the clip's own last
    eps: float
    waypoint_p: float
    success_mode: Optional[str]   # natural, dawdle or late for successes; None for failures
    near_miss: Optional[bool]     # failures: whether the near miss ran; None for successes
    dawdle_target: Optional[int]  # dawdlers and late successes: the planned goal step count
    filler_start: Optional[int]
    actions: tuple
    tags: tuple          # planned, noise (eps draws, waypoint detours), near_miss, dawdle or filler
    inert: tuple         # no event and the pose unchanged
    carried: tuple       # the object carried before the step: None, "key" or "ball"
    rewards: tuple
    events: tuple        # per step, its events (annotator.EVENTS order)
    first: dict          # event -> first step
    counts: dict         # event -> occurrences
    score: float
    success: bool
    length: int

    @property
    def run_id(self):
        return RUN_BASE[self.split] + self.memory_seed

    @property
    def stem(self):
        """traj{RR}_{EE}_{TT}, the npz and mp4 name."""
        return f"traj{self.run_id:02d}_{self.seed_index:02d}_{self.clip_index:02d}"

    @property
    def family_id(self):
        return f"{self.split}_{self.layout_index:03d}"

    def tag_counts(self):
        return {tag: self.tags.count(tag) for tag in ("planned", "noise", "near_miss", "dawdle", "filler")}

    def to_dict(self):
        return dataclasses.asdict(self)


@dataclass
class Family:
    layout: object                    # env.Layout
    eps: float
    waypoint_p: float
    entropy: tuple                    # of the family draws
    clips: list = field(default_factory=list)     # Clip, in clip-index order; dropped variants are absent
    dropped: dict = field(default_factory=dict)   # variant (a single family's: design) -> reason
    attempts: dict = field(default_factory=dict)  # node path -> tries made
    failures: dict = field(default_factory=dict)  # node path -> the failed tries' reasons
    ok: bool = True                   # False: the main line failed and the layout must be replaced
    reason: str = ""
    seconds: float = 0.0
    pairs: dict = field(default_factory=dict)     # a single family's: design -> {near_miss outcome, diverge}

    @property
    def by_variant(self):
        return {clip.variant: clip for clip in self.clips}

    @property
    def resamples(self):
        """Failed tries over all nodes."""
        return sum(len(reasons) for reasons in self.failures.values())


class MainLineFailed(Exception):
    pass


# --- stages ---------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class LeafPlan:
    """A leaf's family-level draws."""
    near_miss: bool = False  # failures: run the near miss before the filler
    mode: str = None         # successes: natural, dawdle or late
    frac: float = 0.0        # dawdlers: where the goal step lands between the natural estimate and clip_len


def _neighbours(cell):
    x, y = cell
    return {(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)}


def _connected(cells):
    if not cells:
        return True
    start = min(cells)
    seen, stack = {start}, [start]
    while stack:
        for n in _neighbours(stack.pop()) & cells:
            if n not in seen:
                seen.add(n)
                stack.append(n)
    return seen == cells


def drop_cells(agent, exclude=()):
    """Free first-room cells to drop an object on, sorted: not the blocking cell, the agent's cell or `exclude`, and
    keeping the other free first-room cells connected with each object on the floor next to one (later stages stay
    reachable). All candidates if no cell keeps that."""
    base, scene = agent.base, agent.scene
    room = [(x, y) for x in range(1, scene.door_pos[0]) for y in range(1, base.height - 1)]
    free = {c for c in room if base.grid.get(*c) is None}
    return _drop_choice(room, free, scene.blocking_cell, agent.pose[:2], exclude)


def _drop_choice(room, free, blocking_cell, here, exclude=()):
    """drop_cells on a first room given as cells (`room`, in x-then-y order) and its free ones (shared with the fast
    clip's state model, FastModel)."""
    objects = [c for c in room if c not in free]
    candidates = sorted(c for c in free if c not in (blocking_cell, here) and c not in exclude)
    kept = [c for c in candidates
            if _connected(free - {c}) and all(_neighbours(o) & (free - {c}) for o in objects)]
    return kept or candidates


def _drop(agent, events, cell=None, exclude=()):
    """Drop the carried object on `cell` (default: a random drop cell), firing `events`."""
    if cell is None:
        cells = drop_cells(agent, exclude)
        if not cells:
            raise SegmentFailed("no free cell to drop on")
        cell = cells[int(agent.rng.integers(len(cells)))]
    agent.interact(lambda: cell, "drop", events, ROOM1, events)


def behind_door(agent):
    """The second-room cell next to the door."""
    return agent.scene.door_pos[0] + 1, agent.scene.door_pos[1]


def stage_B(agent, leaf=None):
    """Pick the ball off the blocking cell and drop it on a random free first-room cell."""
    agent.maybe_waypoint()
    events = ("ball_removed", "ball_picked")
    agent.interact(lambda: agent.scene.blocking_cell, "pickup", events, ROOM1, events)
    _drop(agent, ("ball_dropped",))


def stage_K(agent, leaf=None):
    """Pick up the key."""
    agent.maybe_waypoint()
    agent.interact(lambda: agent.find("key"), "pickup", ("key_picked",), ROOM1, ("key_picked",))


def stage_D(agent, leaf=None):
    """Take the at-door pose (on the blocking cell facing the door, with the key)."""
    agent.maybe_waypoint()
    agent.goto_pose(lambda: (*agent.scene.blocking_cell, 0), ("at_door_with_key",), ROOM1, ("at_door_with_key",))


def stage_U(agent, leaf=None):
    """Toggle from the at-door pose: unlock and open."""
    agent.act("toggle", ("door_opened",), ("door_opened",))


def stage_R(agent, leaf=None):
    """Step into the second room (onto the cell behind the door); never through the first room once in the
    doorway."""
    agent.maybe_waypoint()
    regions = ALL_REGIONS if agent.region == "room1" else ("doorway", "room2")
    agent.goto(lambda: behind_door(agent), ("entered_doorway", "entered_room2"), regions, ("entered_room2",))


def stage_G(agent, leaf):
    """Step onto the goal. A natural success approaches with the family's noise. A late success or a dawdler first
    dawdles in the second room, until its goal step lands on clip_len or on a step drawn uniformly between the
    natural estimate (the step count plus the remaining approach) and clip_len."""
    if leaf.mode == "natural":
        agent.maybe_waypoint()
        agent.interact(lambda: agent.scene.goal_pos, "forward", ("reached_goal",), ROOM2, ("reached_goal",))
        return
    table = agent.goal_table()
    natural = agent.t + table[agent.pose]
    if natural > agent.clip_len:
        raise SegmentFailed(f"natural goal step {natural} beyond {agent.clip_len}")
    target = agent.clip_len if leaf.mode == "late" else natural + int(leaf.frac * (agent.clip_len - natural + 1))
    agent.dawdle(target, table)


def drop_key(penalised):
    """Drop the key on a random free first-room cell: penalised while the door is locked and unblocked."""
    events = ("dropped_key_locked_unblocked", "key_dropped") if penalised else ("key_dropped",)

    def stage(agent, leaf=None):
        agent.maybe_waypoint()
        _drop(agent, events)
    return stage


def _pick_ball(agent):
    agent.interact(lambda: agent.find("ball"), "pickup", ("ball_picked",), ROOM1, ("ball_picked",))


def stage_put_back(agent, leaf=None):
    """Pick the ball up again and drop it back on the blocking cell."""
    agent.maybe_waypoint()
    _pick_ball(agent)
    _drop(agent, ("ball_put_back", "ball_dropped"), cell=agent.scene.blocking_cell)


def stage_juggle(agent, leaf=None):
    """1-3 more pick/drop cycles of the ball, each to another free first-room cell."""
    for _ in range(int(agent.rng.integers(1, 4))):
        agent.maybe_waypoint()
        old = agent.find("ball")
        _pick_ball(agent)
        _drop(agent, ("ball_dropped",), exclude=(old,))


def stage_close_room1(agent, leaf=None):
    """Close the open door from the at-door cell (penalised)."""
    events = ("closed_door_in_room1", "door_closed")
    agent.act("toggle", events, events)


def stage_close_room2(agent, leaf=None):
    """Close the door from the second room, facing it from the cell behind it (not penalised)."""
    agent.maybe_waypoint()
    dx, dy = agent.scene.door_pos
    agent.goto_pose(lambda: (dx + 1, dy, 2), (), ROOM2)
    agent.act("toggle", ("door_closed",), ("door_closed",))


def stage_reopen(agent, leaf=None):
    """Reopen the closed door, still facing it."""
    agent.act("toggle", ("door_reopened",), ("door_reopened",))


def stage_back_to_room1(agent, leaf=None):
    """From the second room through the doorway onto the blocking cell."""
    agent.maybe_waypoint()
    events = ("left_room2", "entered_doorway", "back_to_room1")
    agent.goto(lambda: agent.scene.blocking_cell, events, ALL_REGIONS, ("back_to_room1",))


def stage_step_back(agent, leaf=None):
    """From the second room back into the doorway (not into the first room)."""
    agent.maybe_waypoint()
    agent.goto(lambda: agent.scene.door_pos, ("left_room2", "entered_doorway"), ("doorway", "room2"),
               ("entered_doorway",))


# Near misses: scripted, without noise, tagged near_miss. Each returns False if it can't start (unreachable).
def _try(agent, run):
    t0 = agent.t
    try:
        run()
    except Unreachable:
        if agent.t != t0:
            raise
        return False
    return True


def _face_then_done(kind):
    def near_miss(agent):
        regions = (agent.region,)
        return _try(agent, lambda: agent.interact(lambda: agent.find(kind), "done", (), regions, noise=False,
                                                  tag="near_miss"))
    return near_miss


def _done(agent):
    agent.act("done", tag="near_miss")
    return True


def _block_side(agent):
    """On the blocking cell facing up or down (whichever is nearer): not quite the at-door pose."""
    bx, by = agent.scene.blocking_cell
    return _try(agent, lambda: agent.navigate(lambda: {(bx, by, 1), (bx, by, 3)}, ROOM1, (), False, "near_miss"))


def _doorway_and_back(agent):
    """Into the doorway and back onto the blocking cell, before ever visiting the second room."""
    allowed, regions = ("entered_doorway", "left_room2"), ("room1", "doorway")

    def run():
        agent.goto(lambda: agent.scene.door_pos, allowed, regions, ("entered_doorway",), False, "near_miss")
        agent.goto(lambda: agent.scene.blocking_cell, allowed, regions, (), False, "near_miss")
    return _try(agent, run)


def _face_goal_turn_away(agent):
    def run():
        agent.navigate(lambda: agent.facing_poses(agent.scene.goal_pos, ROOM2), ROOM2, (), False, "near_miss")
        agent.act("left" if agent.rng.random() < 0.5 else "right", tag="near_miss")
    return _try(agent, run)


def _face_doorway_done(agent):
    pose = (*agent.scene.blocking_cell, 0)  # the door is open: not the at-door pose

    def run():
        agent.goto_pose(lambda: pose, (), ROOM1, (), False, "near_miss")
        agent.act("done", tag="near_miss")
    return _try(agent, run)


NEAR_MISSES = {
    "stop0": _face_then_done("ball"),
    "stop1_ball": _face_then_done("key"),
    "stop1_key": _face_then_done("ball"),
    "stop2": _block_side,
    "stop3": _done,             # facing the door
    "stop4": _doorway_and_back,
    "stop5": _face_goal_turn_away,
    "pb_stop": _face_then_done("key"),
    "dk_stop": _face_then_done("key"),
    "cd_stop": _done,           # facing the closed door
    "b1_stop": _face_doorway_done,
}


def stage_stop(variant):
    """A stop variant's end: its near miss (when drawn), then the filler until clip_len."""
    def stage(agent, leaf):
        agent.near_miss = False
        if leaf.near_miss:
            try:
                agent.near_miss = NEAR_MISSES[variant](agent)
            except ClipFull:
                agent.near_miss = True  # cut short by the end of the clip
        agent.filler()
    return stage


# --- the single pairs: designs ---------------------------------------------------------------------------------------
def stage_pick_off_block(agent, leaf=None):
    """Stage B up to its pickup: pick the ball off the blocking cell (ball_removed fires on the pickup)."""
    agent.maybe_waypoint()
    events = ("ball_removed", "ball_picked")
    agent.interact(lambda: agent.scene.blocking_cell, "pickup", events, ROOM1, events)


@dataclass(frozen=True)
class PairContext:
    """A single pair's design (SPEC.md, Single pairs). The prefix runs `prefix` (main-line stages) from the reset, to
    the stage start s; the 'with' clip then runs `stage` and ends on the step of `cut_event`, its first occurrence from
    s on (step e, the clip's last); the 'without' clip shares the 'with' clip's steps up to the branch step b, then
    runs `near_miss` (when drawn) and idle steps to the same length. kind event: `event` is the scored event that
    differs (once in 'with', never in 'without'); kind control: no scored event differs (`event` ""), the cut event is
    the control action's diagnostic and the pair is Equal."""
    name: str
    type: str
    event: str
    cut_event: str
    prefix: tuple
    stage: object
    near_miss: object  # a NEAR_MISSES function: True if it ran, False if it could not start
    category: str      # by design: FF, or SF for rg
    kind: str = "event"

    @property
    def without(self):
        return f"{self.name}_without"

    @property
    def with_(self):
        return f"{self.name}_with"

    @property
    def winner(self):
        """'with' (a milestone), 'without' (a penalty) or None (a control: Equal)."""
        return None if self.kind == "control" else ("with" if self.event in MILESTONES else "without")


_main_to = lambda n: (stage_B, stage_K, stage_D, stage_U, stage_R)[:n]
# The 14 designs, in the order of the earlier tree contrasts (the type's slots alternate in this order). The near miss
# of each 'without' clip is the stop variant's of the same stage (NEAR_MISSES), except kp_root's, which faces the key
# its 'with' clip picks up (stop0's faces the ball).
PAIR_CONTEXTS = (
    PairContext("br", "br", "ball_removed", "ball_removed", (), stage_pick_off_block, NEAR_MISSES["stop0"], "FF"),
    PairContext("kp_root", "kp", "key_picked", "key_picked", (), stage_K, _face_then_done("key"), "FF"),
    PairContext("kp", "kp", "key_picked", "key_picked", _main_to(1), stage_K, NEAR_MISSES["stop1_ball"], "FF"),
    PairContext("ad", "ad", "at_door_with_key", "at_door_with_key", _main_to(2), stage_D, NEAR_MISSES["stop2"], "FF"),
    PairContext("do", "do", "door_opened", "door_opened", _main_to(3), stage_U, NEAR_MISSES["stop3"], "FF"),
    PairContext("e2", "e2", "entered_room2", "entered_room2", _main_to(4), stage_R, NEAR_MISSES["stop4"], "FF"),
    PairContext("rg", "rg", "reached_goal", "reached_goal", _main_to(5), stage_G, NEAR_MISSES["stop5"], "SF"),
    PairContext("pb", "pb", "ball_put_back", "ball_put_back", _main_to(1), stage_put_back, NEAR_MISSES["stop1_ball"],
                "FF"),
    PairContext("dk", "dk", "dropped_key_locked_unblocked", "dropped_key_locked_unblocked", _main_to(2),
                drop_key(True), NEAR_MISSES["stop2"], "FF"),
    PairContext("dk_control", "dk", "", "key_dropped", _main_to(4), drop_key(False), NEAR_MISSES["stop4"], "FF",
                "control"),
    PairContext("cd", "cd", "closed_door_in_room1", "closed_door_in_room1", _main_to(4), stage_close_room1,
                NEAR_MISSES["stop4"], "FF"),
    PairContext("cd_control", "cd", "", "door_closed", _main_to(5), stage_close_room2, NEAR_MISSES["stop5"], "FF",
                "control"),
    PairContext("b1", "b1", "back_to_room1", "back_to_room1", _main_to(5), stage_back_to_room1, NEAR_MISSES["stop5"],
                "FF"),
    PairContext("b1_control", "b1", "", "entered_doorway", _main_to(5), stage_step_back, NEAR_MISSES["stop5"], "FF",
                "control"),
)
CONTEXTS = {c.name: c for c in PAIR_CONTEXTS}
# The pair clips' variants in clip-index order: context i's 'without' clip has clip index PAIR_INDEX_BASE + 2i, its
# 'with' clip PAIR_INDEX_BASE + 2i + 1
PAIR_VARIANTS = tuple(v for c in PAIR_CONTEXTS for v in (c.without, c.with_))
assert PAIR_INDEX_BASE + len(PAIR_VARIANTS) <= 100  # TT has two digits
CONTRASTS = tuple(Contrast(c.type, c.event, c.without, c.with_, c.category, c.kind) for c in PAIR_CONTEXTS)
CONTRAST_TYPES = ("br", "kp", "ad", "do", "e2", "rg", "pb", "dk", "cd", "b1")
assert tuple(dict.fromkeys(c.type for c in CONTRASTS)) == CONTRAST_TYPES
# single_plus_bfs's 11th type: the fast clip against full (tree clips), the same scored events (each once), decided by
# length. Its "event" is empty: it is accepted by equal_scored_counts and a length difference.
LEN_CONTRAST = Contrast("len", "", "full", FAST, "SS", "len")
PLUS_CONTRASTS = CONTRASTS + (LEN_CONTRAST,)
PLUS_CONTRAST_TYPES = CONTRAST_TYPES + ("len",)


def pair_clip_index(variant):
    """The clip index (TT) of a pair clip's variant."""
    return PAIR_INDEX_BASE + PAIR_VARIANTS.index(variant)


def is_pair_variant(variant):
    return variant in PAIR_VARIANTS


def family_contrasts(family, points):
    """The accepted single contrasts of a layout's pair clips (a generate_single family: both clips generated,
    acceptance rule met), as dicts with the contrast, the 'without' and 'with' clips and the realised category."""
    clips = family.by_variant
    accepted = []
    for c in CONTRASTS:
        a, b = clips.get(c.without), clips.get(c.with_)
        if a is not None and b is not None and accepts(c, a, b, points):
            category = "".join(sorted("S" if clip.success else "F" for clip in (a, b))[::-1])
            accepted.append(dict(contrast=c, a=a, b=b, category=category))
    return accepted


# --- the tree -------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Node:
    name: str               # a leaf's name is its variant
    stages: tuple = ()
    children: tuple = ()
    main: bool = False      # on the main line: its failure fails the family

    @property
    def leaf(self):
        return not self.children

    def leaves(self):
        return {self.name} if self.leaf else set().union(*(c.leaves() for c in self.children))


def _stop(variant):
    return Node(variant, (stage_stop(variant),))


B, K, D, U, R, G = stage_B, stage_K, stage_D, stage_U, stage_R, stage_G
TREE = Node("root", children=(
    _stop("stop0"),
    Node("Kf", (K,), (
        _stop("stop1_key"),
        Node("key_first", (drop_key(False), B, K, D, U, R, G)),
    )),
    Node("B", (B,), main=True, children=(
        _stop("stop1_ball"),
        Node("juggle", (stage_juggle, K, D, U, R, G)),
        Node("PB", (stage_put_back,), (
            _stop("pb_stop"),
            Node("pb_resume", (B, K, D, U, R, G)),
        )),
        Node("K", (K,), main=True, children=(
            _stop("stop2"),
            Node("DK", (drop_key(True),), (
                _stop("dk_stop"),
                Node("dk_resume", (K, D, U, R, G)),
            )),
            Node("D", (D,), main=True, children=(
                _stop("stop3"),
                Node("U", (U,), main=True, children=(
                    _stop("stop4"),
                    Node("dk_control", (drop_key(False), K, R, G)),
                    Node("CD", (stage_close_room1,), (
                        _stop("cd_stop"),
                        Node("cd_resume", (stage_reopen, R, G)),
                    )),
                    Node("R", (R,), main=True, children=(
                        Node("full", (G,), main=True),
                        _stop("stop5"),
                        Node("cd_control", (stage_close_room2, stage_reopen, G)),
                        Node("B1", (stage_back_to_room1,), (
                            _stop("b1_stop"),
                            Node("b1_resume", (R, G)),
                        )),
                        Node("b1_control", (stage_step_back, R, G)),
                    )),
                )),
            )),
        )),
    )),
))
assert TREE.leaves() == set(VARIANTS)


# --- generation -----------------------------------------------------------------------------------------------------
def family_plan(cfg, split, layout_index):
    """(eps, waypoint p, {variant: LeafPlan}) from the family's draws. All 21 variants draw, in VARIANTS order, so a
    variant subset leaves the others' draws unchanged."""
    rng = rng_from(family_entropy(cfg.dataset_seed, split, layout_index))
    eps, p = float(rng.uniform(*cfg.eps_range)), float(rng.uniform(*cfg.waypoint_p_range))
    plans = {}
    for variant in VARIANTS:
        a, b, c = rng.random(3)
        if INTENDED[variant][0]:
            mode = "late" if a < cfg.late_success_p else ("dawdle" if b < cfg.dawdle_p else "natural")
            plans[variant] = LeafPlan(mode=mode, frac=float(c))
        else:
            plans[variant] = LeafPlan(near_miss=bool(a < cfg.near_miss_p))
    return eps, p, plans


def _check_leaf(agent, variant, plan):
    """The clip rules and the variant's intended outcome and scored-event counts (SegmentFailed otherwise)."""
    success, intended = INTENDED[variant]
    ann = agent.ann
    if ann.success != success:
        raise SegmentFailed(f"{variant}: intended {'success' if success else 'failure'}")
    if success:
        assert agent.terminated and agent.rewards[-1] > 0 and agent.pose[:2] == agent.scene.goal_pos
        if plan.mode == "late" and agent.t != agent.clip_len:
            raise SegmentFailed(f"late success at step {agent.t}")
    else:
        assert agent.t == agent.clip_len and not agent.terminated
    realised = {e: ann.counts.get(e, 0) for e in MILESTONES + PENALTIES}
    if realised != {e: intended.get(e, 0) for e in MILESTONES + PENALTIES}:
        raise SegmentFailed(f"{variant}: unintended scored events {realised}")


def _clip(agent, node, path, plan, family, attempts):
    layout, ann = family.layout, agent.ann
    own = agent.segments[-1]
    success = ann.success
    return Clip(
        split=layout.split, layout_index=layout.index, memory_seed=layout.memory_seed, seed_index=layout.seed_index,
        env_seed=layout.seed, clip_index=ALL_VARIANTS.index(node.name), variant=node.name, branch_path=path,
        parent=agent.segments[-2].node if len(agent.segments) > 1 else "root", branch_step=own.start,
        entropy=own.entropy, attempts=attempts, segments=tuple(agent.segments), eps=family.eps,
        waypoint_p=family.waypoint_p, success_mode=plan.mode if success else None,
        near_miss=None if success else agent.near_miss, dawdle_target=agent.dawdle_target,
        filler_start=agent.filler_start, actions=tuple(agent.actions), tags=tuple(agent.tags),
        inert=tuple(agent.inert), carried=tuple(agent.carried), rewards=tuple(agent.rewards), events=tuple(ann.events),
        first=dict(ann.first),
        counts=dict(ann.counts), score=ann.score, success=success, length=agent.t)


def _expand(node, parent, path, family, plans, cfg, wanted):
    layout = family.layout
    for child in node.children:
        leaves = child.leaves() & wanted
        if not leaves:
            continue
        child_path = f"{path}/{child.name}" if path else child.name
        plan = plans.get(child.name)
        agent, failures = None, []
        for attempt in range(cfg.max_attempts):
            entropy = segment_entropy(cfg.dataset_seed, layout.split, layout.index, child_path, attempt)
            trial = copy.deepcopy(parent)
            trial.rng = rng_from(entropy)
            start = trial.t
            try:
                for stage in child.stages:
                    stage(trial, plan)
                trial.segments.append(Segment(child.name, child_path, start, trial.t, attempt, entropy))
                if child.leaf:
                    _check_leaf(trial, child.name, plan)
            except SegmentFailed as e:
                failures.append(f"{type(e).__name__}: {e}")
                continue
            agent = trial
            break
        family.attempts[child_path] = len(failures) + (agent is not None)
        if failures:
            family.failures[child_path] = failures
        if agent is None:
            if child.main:
                raise MainLineFailed(f"{child_path} failed {cfg.max_attempts} tries; last: {failures[-1]}")
            for variant in sorted(leaves):
                family.dropped[variant] = f"{child_path}: {failures[-1]}"
            continue
        if child.leaf:
            family.clips.append(_clip(agent, child, child_path, plan, family, len(failures) + 1))
        else:
            _expand(child, agent, child_path, family, plans, cfg, wanted)


def generate_family(layout, cfg, env=None):
    """The family of `layout` (an env.Layout) under `cfg`: its clips in VARIANTS order (cfg.variants only), dropped
    variants, resampling counts and timing. family.ok is False if the main line failed."""
    t0 = time.perf_counter()
    env = make_env() if env is None else env
    reset_layout(env, layout.seed)
    eps, p, plans = family_plan(cfg, layout.split, layout.index)
    family = Family(layout=layout, eps=eps, waypoint_p=p,
                    entropy=family_entropy(cfg.dataset_seed, layout.split, layout.index))
    root = Agent(env, eps, p, cfg.action_model, cfg.clip_len, cfg.points)
    try:
        _expand(TREE, root, "", family, plans, cfg, set(cfg.variants))
    except MainLineFailed as e:
        family.ok, family.reason = False, str(e)
    family.clips.sort(key=lambda clip: clip.clip_index)
    family.seconds = time.perf_counter() - t0
    return family


def generate_split(cfg, split, selector, env=None, max_replacements=50, log=None):
    """The families of `split`'s first cfg.n_layouts(split) layouts, taken in order from `selector` (a
    LayoutSelector): a layout whose main line fails is replaced by the split's next kept layout, under the same
    index. Returns (families, replaced), replaced being the failed families. Generate train before test."""
    env = make_env() if env is None else env
    families, replaced = [], []
    for index in range(cfg.n_layouts(split)):
        for _ in range(max_replacements + 1):
            family = generate_family(selector.take(split, index, cfg.memory_seeds), cfg, env)
            if family.ok:
                break
            replaced.append(family)
            if log:
                log(f"{split} layout {index}: seed {family.layout.seed} replaced ({family.reason})")
        else:
            raise RuntimeError(f"{split} layout {index}: {max_replacements} replacements failed")
        families.append(family)
        if log:
            log(f"{split} layout {index}: seed {family.layout.seed}, {len(family.clips)} clips, "
                f"{family.resamples} resamples, {len(family.dropped)} dropped, {family.seconds:.2f}s")
    return families, replaced


def generate_pools(cfg, selector=None, env=None, log=None):
    """{split: (families, replaced)} for both splits, train first (layout selection is sequential)."""
    selector = LayoutSelector(cfg.layout_filters) if selector is None else selector
    env = make_env() if env is None else env
    return {split: generate_split(cfg, split, selector, env, log=log) for split in SPLITS}


# --- the fast clip --------------------------------------------------------------------------------------------------
def fast_entropy(dataset_seed, split, layout_index, attempt):
    """The fast clip's segment: [dataset_seed, split_id, layout_index, crc32("fast"), attempt]. No tree node is named
    "fast" (branch paths start with a root child: stop0, Kf or B), so no family segment shares it."""
    return segment_entropy(dataset_seed, split, layout_index, FAST, attempt)


# full's events (B K D U R G), each of which may occur once in the fast clip, and nothing else
FAST_EVENTS = ("key_picked", "ball_removed", "at_door_with_key", "door_opened", "entered_room2", "reached_goal",
               "ball_picked", "ball_dropped", "entered_doorway")
_BIT = {e: 1 << i for i, e in enumerate(EVENTS)}
_LOCKED, _CLOSED, _OPEN = "locked", "closed", "open"
_VEC = ((1, 0), (0, 1), (-1, 0), (0, -1))  # MiniGrid's DIR_TO_VEC
_LEFT, _RIGHT, _FORWARD, _PICKUP, _DROP, _TOGGLE = range(6)  # done (6) never changes the state


class FastModel:
    """The layout as a pure state model for the fast clip's search: a state is (x, y, dir, carried ("key", "ball" or
    None), ball cell, key cell (None while carried), door ("locked", "closed", "open"), the events fired so far as a
    bit mask). step() follows MiniGrid's actions (forward into empty floor, an open door or the goal, which ends the
    episode; pickup of the key or ball empty-handed; drop onto empty floor; toggle: the key unlocks and opens the
    locked door, an unlocked door flips) and the events are annotator.step_events on the facts of the two states.
    Replaying a solve through the Agent (generate_fast) checks the model against the env step by step."""

    def __init__(self, base, scene):
        self.scene = scene
        self.walls, ball, key, goal = set(), None, None, None
        for x in range(base.width):
            for y in range(base.height):
                obj = base.grid.get(x, y)
                kind = None if obj is None else obj.type
                if kind == "wall":
                    self.walls.add((x, y))
                elif kind == "ball":
                    ball = (x, y)
                elif kind == "key":
                    key = (x, y)
                elif kind == "goal":
                    goal = (x, y)
                elif kind == "door":
                    if (x, y) != scene.door_pos or not obj.is_locked:
                        raise ValueError(f"unexpected door at {(x, y)}")
                elif kind is not None:
                    raise ValueError(f"unexpected {kind} at {(x, y)}")
        if base.carrying is not None or None in (ball, key, goal) or ball != scene.blocking_cell or \
                goal != tuple(scene.goal_pos):
            raise ValueError("not a freshly reset BlockedUnlockPickup layout")
        self.goal = goal
        self.room = [(x, y) for x in range(1, scene.door_pos[0]) for y in range(1, base.height - 1)]
        x, y, d = agent_pose(base)
        self.start = (x, y, d, None, ball, key, _LOCKED, 0)

    def _kind(self, state, cell):
        if cell in self.walls:
            return "wall"
        if cell == self.scene.door_pos:
            return "door"
        if cell == self.goal:
            return "goal"
        return "ball" if cell == state[4] else ("key" if cell == state[5] else None)

    def facts(self, state):
        """annotator.facts of a state."""
        x, y, d, carried, ball, key, door, _ = state
        front = (x + _VEC[d][0], y + _VEC[d][1])
        block, door_pos = self.scene.blocking_cell, self.scene.door_pos
        locked = door == _LOCKED
        return dict(pos=(x, y), dir=d, front=front, region=region_of(x, door_pos[0]), carrying=carried,
                    carrying_key=carried == "key", carrying_ball=carried == "ball", ball_on_block=ball == block,
                    block_empty=block not in (ball, key) and block not in self.walls, door_locked=locked,
                    door_open=door == _OPEN, at_door=carried == "key" and locked and front == door_pos)

    def step(self, state, action):
        """(state after `action`, terminated)."""
        x, y, d, carried, ball, key, door, fired = state
        front = (x + _VEC[d][0], y + _VEC[d][1])
        kind = self._kind(state, front)
        if action in (_LEFT, _RIGHT):
            return (x, y, (d + (1 if action == _RIGHT else -1)) % 4, carried, ball, key, door, fired), False
        if action == _FORWARD and (kind is None or kind == "goal" or (kind == "door" and door == _OPEN)):
            return (*front, d, carried, ball, key, door, fired), kind == "goal"
        if action == _PICKUP and carried is None and kind in ("ball", "key"):
            return (x, y, d, kind, None if kind == "ball" else ball, None if kind == "key" else key, door,
                    fired), False
        if action == _DROP and carried is not None and kind is None:
            return (x, y, d, None, front if carried == "ball" else ball, front if carried == "key" else key, door,
                    fired), False
        if action == _TOGGLE and kind == "door":
            if door == _LOCKED:
                door = _OPEN if carried == "key" else _LOCKED
            else:
                door = _CLOSED if door == _OPEN else _OPEN
            return (x, y, d, carried, ball, key, door, fired), False
        return state, False

    def events(self, pre, action, post, terminated):
        """The events of pre --action--> post (annotator.step_events)."""
        history = {"visited_room2": bool(pre[7] & _BIT["entered_room2"])}  # the agent starts in the first room
        return step_events(self.facts(pre), action, self.facts(post), terminated, 1.0 if terminated else 0.0,
                           history)

    def drop_cells(self, state):
        """behaviours.drop_cells in `state` (the ball carried)."""
        x, y, _, _, ball, key, _, _ = state
        free = {c for c in self.room if c not in self.walls and c not in (ball, key)}
        return _drop_choice(self.room, free, self.scene.blocking_cell, (x, y))

    def successor(self, state, action):
        """(next state, events, terminated) within full's event structure, or None: every event is one of
        FAST_EVENTS and fires at most once (so at most one ball pickup and drop, one key pickup and no key drop, the
        door toggled only to unlock, the at-door pose and the doorway entered once, never back from the second room),
        no key pickup while the ball blocks the door, the ball dropped only on a drop cell (drop_cells), and the
        state changes."""
        nxt, terminated = self.step(state, action)
        if nxt == state:
            return None
        if action == _PICKUP and nxt[3] == "key" and state[4] == self.scene.blocking_cell:
            return None
        if action == _DROP and state[3] == "ball" and nxt[4] not in self.drop_cells(state):
            return None
        events = self.events(state, action, nxt, terminated)
        mask = state[7]
        for e in events:
            if e not in FAST_EVENTS or mask & _BIT[e]:
                return None
            mask |= _BIT[e]
        return (*nxt[:7], mask), events, terminated

    def shortest_solves(self, max_len):
        """The shortest solves within full's event structure, as a layered BFS: (length, ends, preds, counts), with
        ends the (state, action) pairs whose action reaches the goal at the last layer, preds {state: [(previous
        state, action)]} over the shortest-path edges and counts {state: number of shortest paths to it}; None if no
        solve has at most `max_len` steps."""
        counts, preds, depth = {self.start: 1}, {self.start: []}, {self.start: 0}
        layer = [self.start]
        for n in range(max_len):
            ends, nxt_layer = [], []
            for state in layer:
                for action in range(6):
                    out = self.successor(state, action)
                    if out is None:
                        continue
                    nxt, _, terminated = out
                    if terminated:
                        ends.append((state, action))
                        continue
                    if nxt not in depth:
                        depth[nxt], counts[nxt], preds[nxt] = n + 1, 0, []
                        nxt_layer.append(nxt)
                    if depth[nxt] == n + 1:
                        counts[nxt] += counts[state]
                        preds[nxt].append((state, action))
            if ends:
                return n + 1, ends, preds, counts
            layer = nxt_layer
            if not layer:
                break
        return None


def _weighted(weights, rng):
    """An index drawn with probability proportional to the (integer) weights."""
    total = sum(weights)
    r = int(rng.integers(total)) if total < 2 ** 62 else min(int(rng.random() * total), total - 1)
    for i, w in enumerate(weights):
        if r < w:
            return i
        r -= w
    raise AssertionError("unreachable")


def sample_solve(solves, rng):
    """One of the shortest solves (FastModel.shortest_solves), drawn uniformly among all of them: the last edge with
    weight the number of paths to its state, then backwards each predecessor likewise. Returns the actions."""
    _, ends, preds, counts = solves
    state, action = ends[_weighted([counts[s] for s, _ in ends], rng)]
    actions = [action]
    while preds[state]:
        state, action = preds[state][_weighted([counts[s] for s, _ in preds[state]], rng)]
        actions.append(action)
    return actions[::-1]


def count_solves(solves):
    """The number of shortest solves."""
    _, ends, _, counts = solves
    return sum(counts[s] for s, _ in ends)


def generate_fast(layout, cfg, env=None):
    """The fast clip of `layout`: a shortest solve within full's event structure (B K D U R G, every event of
    FAST_EVENTS at most once, the ball dropped on a drop cell; FastModel.successor), from a joint BFS over the whole
    state (pose, carried object, ball and key cells, door, events fired). One of all shortest solves is drawn
    uniformly by the clip's own generator (fast_entropy) and replayed through an Agent with eps = p = 0, every step
    planned and through the event guard (allowed: FAST_EVENTS), the model's events checked against the annotator's
    at every step. A natural success with every scored event once, as in full. Returns a Family holding the one clip
    (eps 0, p 0, entropy of try 0), or with "fast" in `dropped` after max_attempts failed tries."""
    t0 = time.perf_counter()
    env = make_env() if env is None else env
    family = Family(layout=layout, eps=0.0, waypoint_p=0.0,
                    entropy=fast_entropy(cfg.dataset_seed, layout.split, layout.index, 0))
    plan, node, failures = LeafPlan(mode="natural"), Node(FAST), []
    reset_layout(env, layout.seed)
    model = FastModel(env.unwrapped, scene_from_reset(env.unwrapped))
    solves = model.shortest_solves(cfg.clip_len)
    for attempt in range(cfg.max_attempts):
        entropy = fast_entropy(cfg.dataset_seed, layout.split, layout.index, attempt)
        reset_layout(env, layout.seed)
        rng = rng_from(entropy)
        agent = Agent(env, 0.0, 0.0, cfg.action_model, cfg.clip_len, cfg.points, rng=rng)
        try:
            if solves is None:
                raise Unreachable(f"no solve of at most {cfg.clip_len} steps within full's events")
            state = model.start
            for action in sample_solve(solves, rng):
                state, expected, _ = model.successor(state, action)
                events = agent.step(action, "planned", FAST_EVENTS)
                if events != expected:  # the model disagrees with the env: a bug, never a resample
                    raise AssertionError(f"{layout.split} layout {layout.index} step {agent.t - 1}: the env fired "
                                         f"{events}, the fast clip's model {expected}")
            agent.segments.append(Segment(FAST, FAST, 0, agent.t, attempt, entropy))
            _check_leaf(agent, FAST, plan)
            assert set(agent.tags) == {"planned"} and agent.t == solves[0], (set(agent.tags), agent.t)
        except SegmentFailed as e:
            failures.append(f"{type(e).__name__}: {e}")
            continue
        family.clips.append(_clip(agent, node, FAST, plan, family, attempt + 1))
        break
    family.attempts[FAST] = len(failures) + bool(family.clips)
    if failures:
        family.failures[FAST] = failures
    if not family.clips:
        family.dropped[FAST] = f"{FAST}: {failures[-1]}"
    family.seconds = time.perf_counter() - t0
    return family


def generate_fast_split(cfg, layouts, env=None, log=None):
    """The fast families (generate_fast) of `layouts` (env.Layout), in order."""
    env = make_env() if env is None else env
    families = []
    for layout in layouts:
        family = generate_fast(layout, cfg, env)
        families.append(family)
        if log:
            what = f"{family.clips[0].length} steps" if family.clips else f"dropped ({family.dropped[FAST]})"
            log(f"{layout.split} layout {layout.index}: fast clip of seed {layout.seed}, {what}, "
                f"{family.resamples} resamples, {family.seconds:.2f}s")
    return families


# --- the single pairs: generation -----------------------------------------------------------------------------------
NATURAL = LeafPlan(mode="natural")  # the stages' leaf plan in a pair: rg's 'with' clip is a natural success


def single_entropy(dataset_seed, split, layout_index):
    """The pair draws of a layout: [dataset_seed, split_id, layout_index, crc32("single_pairs")]."""
    return int(dataset_seed), SPLIT_IDS[split], int(layout_index), crc32("single_pairs")


def pair_path(context, part):
    """The branch path of a pair's part (prefix, with, without): "single/<context>/<part>". Tree paths start with a
    root child (stop0, Kf or B) and the fast clip's is "fast", so no other segment shares its generator."""
    return f"single/{context}/{part}"


@dataclass(frozen=True)
class PairPlan:
    """A pair's draws, made once per layout and context (so a resample never changes them)."""
    u: float          # the branch step's position among the eligible steps (single_branch "uniform")
    near_miss: bool   # the 'without' clip runs its near miss before the idle steps


def single_plan(cfg, split, layout_index):
    """{context: PairPlan} from the layout's pair draws: every context draws (u, coin), in PAIR_CONTEXTS order, so a
    dropped pair leaves the others' draws unchanged; the near miss runs if coin < near_miss_p."""
    rng = rng_from(single_entropy(cfg.dataset_seed, split, layout_index))
    plans = {}
    for ctx in PAIR_CONTEXTS:
        u, coin = rng.random(2)
        plans[ctx.name] = PairPlan(u=float(u), near_miss=bool(coin < cfg.near_miss_p))
    return plans


def branch_step(policy, eligible, u):
    """The branch step among the eligible steps (sorted): uniform (by u), the first (start) or the last (event)."""
    if policy == "start":
        return eligible[0]
    if policy == "event":
        return eligible[-1]
    return eligible[min(int(u * len(eligible)), len(eligible) - 1)]


def _replay_steps(agent, source, start, stop):
    """Take `source`'s steps start..stop-1 on `agent` (which is at step `start` in the same state): the recorded
    actions, tags and events, through the guard (it allows exactly the recorded events). Returns the agent's region
    before each step."""
    regions = []
    for t in range(start, stop):
        regions.append(agent.region)
        events = source.ann.events[t]
        agent.step(source.actions[t], source.tags[t], tuple(events), list(events))
    return regions


def _pair_clip(agent, ctx, role, family, b, segments, attempt, near_miss, filler_start):
    layout, ann = family.layout, agent.ann
    success = ann.success
    variant = ctx.with_ if role == "with" else ctx.without
    own = segments[-1]
    return Clip(
        split=layout.split, layout_index=layout.index, memory_seed=layout.memory_seed, seed_index=layout.seed_index,
        env_seed=layout.seed, clip_index=pair_clip_index(variant), variant=variant, branch_path=own.path,
        parent=segments[-2].node, branch_step=b, entropy=own.entropy, attempts=attempt + 1, segments=tuple(segments),
        eps=family.eps, waypoint_p=family.waypoint_p, success_mode="natural" if success else None,
        near_miss=None if success else bool(near_miss), dawdle_target=None, filler_start=filler_start,
        actions=tuple(agent.actions), tags=tuple(agent.tags), inert=tuple(agent.inert), carried=tuple(agent.carried),
        rewards=tuple(agent.rewards), events=tuple(ann.events), first=dict(ann.first), counts=dict(ann.counts),
        score=ann.score, success=success, length=agent.t)


def _single_pair(root, i, plan, family, cfg, attempt):
    """Try `attempt` of context i's pair on the layout of `root` (an Agent on its freshly reset env, never stepped):
    (without clip, with clip), or SegmentFailed (resample)."""
    ctx, layout = PAIR_CONTEXTS[i], family.layout
    entropy = {part: segment_entropy(cfg.dataset_seed, layout.split, layout.index, pair_path(ctx.name, part), attempt)
               for part in ("prefix", "with", "without")}
    prefix = copy.deepcopy(root)
    prefix.rng = rng_from(entropy["prefix"])
    for stage in ctx.prefix:
        stage(prefix, NATURAL)
    s = prefix.t
    # the 'with' clip: the stage from s; it ends on the step of its cut event (any later step is dropped)
    run = copy.deepcopy(prefix)
    run.rng = rng_from(entropy["with"])
    ctx.stage(run, NATURAL)
    hits = [t for t in range(s, run.t) if ctx.cut_event in run.ann.events[t]]
    if not hits:
        raise SegmentFailed(f"{ctx.name}: the stage did not fire {ctx.cut_event}")
    T = hits[0] + 1
    with_ = copy.deepcopy(prefix)
    regions = _replay_steps(with_, run, s, T)
    # the branch step: in [s, e], never in the doorway (an idle step there could only turn in place)
    eligible = [s + k for k, region in enumerate(regions) if region != "doorway"]
    if not eligible:
        raise SegmentFailed(f"{ctx.name}: no branch step outside the doorway in steps {s}-{T - 1}")
    b = branch_step(cfg.single_branch, eligible, plan.u)
    # the 'without' clip: the 'with' clip's steps up to b, its near miss (when drawn), then idle steps up to T
    without = copy.deepcopy(prefix)
    _replay_steps(without, run, s, b)
    without.rng = rng_from(entropy["without"])
    without.clip_len = T
    without.near_miss, outcome = False, "not drawn"
    if plan.near_miss:
        try:
            without.near_miss = ctx.near_miss(without)
            outcome = "ran" if without.near_miss else "could not start"
        except ClipFull:
            without.near_miss, outcome = True, "cut"  # cut short by the end of the clip (counted as run, as a stop's)
    without.filler()
    assert with_.t == without.t == T and with_.actions[:b] == without.actions[:b], (ctx.name, with_.t, without.t)
    assert ctx.cut_event in with_.ann.events[T - 1], (ctx.name, with_.ann.events[T - 1])
    shared = [Segment(f"{ctx.name}/prefix", pair_path(ctx.name, "prefix"), 0, s, attempt, entropy["prefix"]),
              Segment(f"{ctx.name}/shared", pair_path(ctx.name, "with"), s, b, attempt, entropy["with"])]
    with_clip = _pair_clip(with_, ctx, "with", family, b, shared + [
        Segment(f"{ctx.name}/with", pair_path(ctx.name, "with"), b, T, attempt, entropy["with"])], attempt, False, None)
    without_clip = _pair_clip(without, ctx, "without", family, b, shared + [
        Segment(f"{ctx.name}/without", pair_path(ctx.name, "without"), b, T, attempt, entropy["without"])], attempt,
        without.near_miss, without.filler_start)
    # Idle steps fire no event, and the near misses only unscored ones under the default points; a point system that
    # scores one of them (e.g. entered_doorway) gets the pair resampled, then dropped
    scored = set(scored_events(cfg.points))
    late = sorted({e for events in without.ann.events[b:] for e in events if e in scored})
    if late:
        raise SegmentFailed(f"{ctx.name}: the 'without' clip fired the scored events {late} from its branch step")
    if not accepts(CONTRASTS[i], without_clip, with_clip, cfg.points):
        raise SegmentFailed(f"{ctx.name}: the pair fails the acceptance rule")
    assert with_clip.success == (ctx.event == "reached_goal") and not without_clip.success, ctx.name
    # The two clips share the steps before b by construction; the near miss or the idle steps may repeat the 'with'
    # clip's next actions, so their actions first differ at diverge >= b (and they differ from it on)
    diverge = next(t for t in range(b, T) if with_.actions[t] != without.actions[t])
    return without_clip, with_clip, dict(s=s, b=b, diverge=diverge, length=T, near_miss=outcome)


def generate_single(layout, cfg, env=None):
    """The single pairs of `layout` (module docstring; PAIR_CONTEXTS): a Family holding each context's 'without' and
    'with' clips in clip-index order, the layout's eps and waypoint p (family_plan's draws, no other draw), and per
    context path "single/<context>" its tries; a context whose pair fails max_attempts tries is in `dropped`."""
    t0 = time.perf_counter()
    env = make_env() if env is None else env
    reset_layout(env, layout.seed)
    eps, p, _ = family_plan(cfg, layout.split, layout.index)
    plans = single_plan(cfg, layout.split, layout.index)
    family = Family(layout=layout, eps=eps, waypoint_p=p,
                    entropy=single_entropy(cfg.dataset_seed, layout.split, layout.index))
    root = Agent(env, eps, p, cfg.action_model, cfg.clip_len, cfg.points)
    for i, ctx in enumerate(PAIR_CONTEXTS):
        path, pair, failures = f"single/{ctx.name}", None, []
        for attempt in range(cfg.max_attempts):
            try:
                *pair, family.pairs[ctx.name] = _single_pair(root, i, plans[ctx.name], family, cfg, attempt)
            except SegmentFailed as e:
                failures.append(f"{type(e).__name__}: {e}")
                continue
            break
        family.attempts[path] = len(failures) + (pair is not None)
        if failures:
            family.failures[path] = failures
        if pair is None:
            family.dropped[ctx.name] = f"{path}: {failures[-1]}"
            continue
        family.clips.extend(pair)
    family.clips.sort(key=lambda clip: clip.clip_index)
    family.seconds = time.perf_counter() - t0
    return family


def generate_single_split(cfg, layouts, env=None, log=None):
    """The single pair families (generate_single) of `layouts` (env.Layout), in order."""
    env = make_env() if env is None else env
    families = []
    for layout in layouts:
        family = generate_single(layout, cfg, env)
        families.append(family)
        if log:
            log(f"{layout.split} layout {layout.index}: {len(family.clips) // 2} single pairs of seed {layout.seed}, "
                f"{len(family.dropped)} dropped, {family.resamples} resamples, {family.seconds:.2f}s")
    return families
