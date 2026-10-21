"""One dataclass with every knob of the synthetic dataset (SPEC.md, Architecture), and the presets quick and default
(PRESETS, at the bottom). Relative paths are relative to the repo root."""
import dataclasses
import json
import os
from dataclasses import dataclass, field
from typing import Optional

from semantic_prefs.annotator import DEFAULT_POINTS, check_points
from semantic_prefs.env import LAYOUT_FILTERS, SPLITS

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_GROUP_ROOT = "logs/MiniGrid-BlockedUnlockPickup-v0/PPO/AEGIS_C_group"
# A memory seed's pretraining checkpoint: an explicit path, never chosen by mtime, never the trained checkpoint
CHECKPOINT_TEMPLATE = DEFAULT_GROUP_ROOT + "/XAI_EVAL/{seed}/pretrain_model_462848.zip"

# The clips of a family in clip-index order (TT in the file names); behaviours.py builds them
VARIANTS = ("full", "stop0", "stop1_ball", "stop1_key", "stop2", "stop3", "stop4", "stop5", "key_first", "juggle",
            "pb_stop", "pb_resume", "dk_stop", "dk_resume", "dk_control", "cd_stop", "cd_resume", "cd_control",
            "b1_stop", "b1_resume", "b1_control")
RULES = ("single", "arbitrary", "arbitrary_matched", "all")
# The "ultra fast" clip: a shortest noise-free solve of a layout (behaviours.generate_fast), generated outside the
# family tree and its draws, with clip index len(VARIANTS) = 21. Config.include_fast flags its presence in a dataset;
# only then can the *_plus_bfs rules (the pools with the fast clips) be built (SPEC.md, Decisions log, 2026-10-12 fast
# and fast review).
FAST = "fast"
ALL_VARIANTS = VARIANTS + (FAST,)
# The single rule's pair clips (behaviours.PAIR_CONTEXTS: 14 pairs per layout, each a 'without' and a 'with' clip),
# generated outside the family tree with clip indices PAIR_INDEX_BASE + 2 * context + (0 without, 1 with), 22-49
# (SPEC.md, Decisions log, 2026-10-20 pair-first single)
PAIR_INDEX_BASE = len(ALL_VARIANTS)
# How a single pair's branch step b is drawn among the eligible steps of the 'with' clip's stage (from its start s to
# its event e, never in the doorway): uniform, s (start) or the last eligible step (event)
SINGLE_BRANCHES = ("uniform", "start", "event")
PLUS_BFS = "_plus_bfs"
PLUS_BFS_RULES = tuple(rule + PLUS_BFS for rule in ("single", "arbitrary", "arbitrary_matched", "all"))
ALL_RULES = RULES + PLUS_BFS_RULES


def base_rule(rule):
    """The rule without its _plus_bfs suffix (single for single_plus_bfs, single for single)."""
    return rule[:-len(PLUS_BFS)] if rule.endswith(PLUS_BFS) else rule


def is_plus_bfs(rule):
    return rule in PLUS_BFS_RULES
# The action model: a weight per kind (planner.py). It draws the noise of behaviour segments and the eps share of the
# idle steps (filler, dawdle), whose other steps walk. Model actions are event-free and their feasibility depends on
# the cell in front only, never on what is carried: "forward" enters empty floor, "forward_blocked" is a blocked
# (inert) forward, and pickup, drop, toggle and done are always inert.
NOISE_ACTIONS = ("left", "right", "forward", "forward_blocked", "pickup", "drop", "toggle", "done")
# Calibrated against the real pretrain clips (calibration.py; SPEC.md, Decisions log, 2026-10-12 step F). On 100
# unseen calibration layouts: every action within 1.1 points, no-op rate 14.3% (real 13.0), idle steps within 0.8
# points of the other event-free steps (no-op rate 0.7), carrying within 1.1 of empty-handed. Drops weigh most: a
# model drop is feasible only facing a non-empty cell.
ACTION_MODEL = dict(left=0.0441, right=0.0647, forward=0.0604, forward_blocked=0.0879, pickup=0.0905, drop=0.553,
                    toggle=0.0629, done=0.0365)


class OutputRootError(ValueError):
    """The preset's output root is missing or not allowed: the CLIs refuse the run (exit code 1)."""


@dataclass(frozen=True)
class Config:
    preset: str = "default"
    # Output root: the group folder holding XAI_EVAL/<s>/ (per memory seed) and the test/0/ aggregate
    group_root: Optional[str] = DEFAULT_GROUP_ROOT

    # Memories: layout i of a split belongs to memory_seeds[i % n] (0-9) and carries the memories of that seed's
    # pretraining network, computed on CPU with torch_threads threads
    memory_seeds: tuple = tuple(range(10))
    checkpoint_template: str = CHECKPOINT_TEMPLATE
    torch_threads: int = 1

    # Layouts per memory seed per split (EE 00..n-1 in the file names) and the layout filters (env.LAYOUT_FILTERS)
    train_layouts_per_seed: int = 4
    test_layouts_per_seed: int = 10
    layout_filters: tuple = LAYOUT_FILTERS

    # Clips and scoring. include_fast: each layout also gets the fast clip (clip index 21; not one of `variants`)
    variants: tuple = VARIANTS
    include_fast: bool = False
    clip_len: int = 100
    points: dict = field(default_factory=lambda: dict(DEFAULT_POINTS))

    # Noise: eps and the waypoint probability p are drawn uniformly from these ranges once per family. eps is the
    # share of action-model draws among the navigation and idle steps (mean 0.25: the real mix's interactions)
    eps_range: tuple = (0.1, 0.4)
    waypoint_p_range: tuple = (0.0, 0.5)
    action_model: dict = field(default_factory=lambda: dict(ACTION_MODEL))
    near_miss_p: float = 0.5
    late_success_p: float = 0.3  # successes reaching the goal at exactly step clip_len
    dawdle_p: float = 0.5        # of the other successes: dawdle to a goal step drawn up to clip_len
    max_attempts: int = 5        # tries of a failing segment before its leaf variant is dropped

    # The single pairs (pair-first: a shared prefix, then a 'with' and a 'without' clip, both cut at the event step):
    # how the branch step is drawn (SINGLE_BRANCHES). The 'without' clip runs its near miss with near_miss_p.
    single_branch: str = "uniform"

    # Pairs. Train: pairs per rule. Test: None = every accepted single pair, the other rules at single's size
    rules: tuple = RULES
    train_pairs_per_rule: int = 200
    test_pairs_per_rule: Optional[int] = None

    dataset_seed: int = 0
    videos: bool = True
    fps: int = 2

    def __post_init__(self):
        for name in ("memory_seeds", "layout_filters", "variants", "rules", "eps_range", "waypoint_p_range"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        object.__setattr__(self, "points", dict(self.points))
        object.__setattr__(self, "action_model", dict(self.action_model))
        if self.preset not in PRESETS:
            raise ValueError(f"unknown preset {self.preset!r}; available: {sorted(PRESETS)}")
        if not self.group_root:
            raise OutputRootError(f"preset {self.preset!r} needs an explicit group_root (the output root)")
        if self.preset == "quick" and _inside(self.group_dir, REPO_ROOT):
            raise OutputRootError(f"the quick preset's group_root must be outside the repo, got {self.group_dir}")
        seeds = self.memory_seeds
        if not seeds or len(set(seeds)) != len(seeds) or not all(isinstance(s, int) and 0 <= s <= 9 for s in seeds):
            raise ValueError(f"memory_seeds must be distinct seeds in 0-9 (run ids 10+s, 20+s), got {seeds}")
        for split in SPLITS:
            if not 1 <= self.layouts_per_seed(split) <= 100:
                raise ValueError(f"{split}_layouts_per_seed must be in 1..100 (EE has two digits)")
        for name, values, known in (("layout_filters", self.layout_filters, LAYOUT_FILTERS),
                                    ("variants", self.variants, VARIANTS), ("rules", self.rules, ALL_RULES)):
            if set(values) - set(known) or len(set(values)) != len(values):
                raise ValueError(f"{name} must be distinct values of {known}, got {values}")
        if not isinstance(self.include_fast, bool):
            raise ValueError(f"include_fast must be true or false, got {self.include_fast!r}")
        plus = [rule for rule in self.rules if is_plus_bfs(rule)]
        if plus and not self.include_fast:
            raise ValueError(f"the rules {plus} pair the fast clips: they need include_fast (add the fast clips with "
                             f"python3 -m semantic_prefs.generate_clips --add_fast)")
        check_points(self.points)
        if not 0 < self.clip_len <= 100:
            raise ValueError("clip_len must be in 1..100")
        if self.single_branch not in SINGLE_BRANCHES:
            raise ValueError(f"single_branch must be one of {SINGLE_BRANCHES}, got {self.single_branch!r}")
        for name in ("near_miss_p", "late_success_p", "dawdle_p"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be a probability")
        for name in ("eps_range", "waypoint_p_range"):
            lo_hi = getattr(self, name)
            if len(lo_hi) != 2 or not 0 <= lo_hi[0] <= lo_hi[1] <= 1:
                raise ValueError(f"{name} must be (lo, hi) with 0 <= lo <= hi <= 1, got {lo_hi}")
        model = self.action_model
        if set(model) - set(NOISE_ACTIONS) or min(model.values(), default=-1) < 0 or sum(model.values()) <= 0:
            raise ValueError(f"action_model must give non-negative weights to {NOISE_ACTIONS}, some positive; got "
                             f"{model}")
        for name in ("torch_threads", "max_attempts", "train_pairs_per_rule", "fps"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1")
        if self.test_pairs_per_rule is not None and self.test_pairs_per_rule < 1:
            raise ValueError("test_pairs_per_rule must be None or at least 1")

    @classmethod
    def from_preset(cls, name, **overrides):
        """The config of a named preset (see PRESETS); `overrides` replace individual fields."""
        if name not in PRESETS:
            raise ValueError(f"unknown preset {name!r}; available: {sorted(PRESETS)}")
        return cls(**dict(PRESETS[name]["params"], preset=name, **overrides))

    @property
    def group_dir(self):
        return _resolve(self.group_root)

    def layouts_per_seed(self, split):
        return {"train": self.train_layouts_per_seed, "test": self.test_layouts_per_seed}[split]

    def n_layouts(self, split):
        return self.layouts_per_seed(split) * len(self.memory_seeds)

    def pairs_per_rule(self, split):
        return {"train": self.train_pairs_per_rule, "test": self.test_pairs_per_rule}[split]

    def checkpoint_path(self, seed):
        """The memory policy checkpoint of `seed` (absolute)."""
        return _resolve(self.checkpoint_template.format(seed=seed))

    def to_dict(self):
        return dataclasses.asdict(self)

    def to_json(self):
        return json.dumps(self.to_dict(), sort_keys=True)


def parse_overrides(items):
    """{field: value} from "field=value" strings (e.g. CLI arguments). A value is parsed as JSON when it parses
    (numbers, true/false, null, lists, objects) and kept as a string otherwise."""
    names = {f.name for f in dataclasses.fields(Config)}
    overrides = {}
    for item in items:
        name, sep, text = item.partition("=")
        if not sep or name not in names:
            raise ValueError(f"expected field=value with a Config field, got {item!r}")
        try:
            overrides[name] = json.loads(text)
        except json.JSONDecodeError:
            overrides[name] = text
    return overrides


def repo_path(path):
    """`path` relative to the repo root if it lies inside the repo, else absolute (for CSVs and JSON)."""
    path = _resolve(path)
    return os.path.relpath(path, REPO_ROOT) if _inside(path, REPO_ROOT) else path


def _resolve(path):
    return os.path.normpath(path if os.path.isabs(path) else os.path.join(REPO_ROOT, path))


def _inside(path, root):
    path, root = os.path.realpath(path), os.path.realpath(root)
    return os.path.commonpath([path, root]) == root


# Named presets: field overrides on top of the Config defaults. "default" *is* the defaults.
PRESETS = {
    "quick": {
        "description": "Smoke test of about a minute: 2 memory seeds x 1 layout per split (2 train and 2 test "
                       "families, 84 tree clips, and 112 single pair clips) and 10 train pairs per rule. Needs an "
                       "explicit group_root outside the repo.",
        "params": dict(group_root=None, memory_seeds=(0, 1), train_layouts_per_seed=1, test_layouts_per_seed=1,
                       train_pairs_per_rule=10),
    },
    "default": {
        "description": "The dataset of SPEC.md: 10 memory seeds, 40 train and 100 held-out test layouts (840 and "
                       "2,100 tree clips, 1,120 and 2,800 single pair clips), 200 train pairs per rule, every "
                       "accepted single pair on test. Writes under the repo's logs/; the user runs it.",
        "params": {},
    },
}
