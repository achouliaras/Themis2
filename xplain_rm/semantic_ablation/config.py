"""One dataclass holding every knob of a semantic-ablation run (RM and anchor-policy checkpoints, episodes, seeds and seed splits, anchors per phase, top-up, memory provider and modes, scenarios, batch sizes, output dir), plus the named presets quick / medium / full (PRESETS, at the bottom)."""
import dataclasses
import json
import os
from dataclasses import dataclass
from typing import Optional

MEMORY_MODES = ("zero", "stale", "retro")
MEMORY_PROVIDERS = ("policy", "rm")
SCENARIOS = ("A1", "A4", "A5", "D1", "E1", "E2", "F1", "F2")


@dataclass(frozen=True)
class RMSpec:
    """One reward model: a label for its training seed and its checkpoint file."""
    rm_seed: str
    rm_checkpoint: str


@dataclass(frozen=True)
class PolicySpec:
    """One anchor policy: a label and its checkpoint file."""
    anchor_policy: str
    policy_checkpoint: str


@dataclass(frozen=True)
class AblationConfig:
    # Checkpoints: explicit and required. Nothing in this project picks "the latest" checkpoint.
    rms: tuple
    anchor_policies: tuple
    # Which memory the RM is fed; scenarios, analysis and plots never depend on this choice.
    memory_provider: str = "policy"
    env_name: str = "MiniGrid-BlockedUnlockPickup-v0"
    output_dir: str = "logs/semantic_ablation"
    run_name: str = "full"

    # Episodes and seeds (see anchors.heldout_seeds / anchors.rm_train_layouts).
    n_heldout_episodes: int = 200
    n_rm_train_episodes: int = 40
    rm_train_traj_dirs: tuple = ()     # every RM seed's traj_data/ directory; empty disables the split
    max_episode_steps: int = 100
    action_seed: int = 0

    # Anchor sampling and the late-phase top-up (held-out episodes only).
    anchors_per_phase_per_episode: int = 2
    anchor_seed: int = 0
    min_anchors_per_phase: int = 50
    topup_episode_budget: int = 1000   # total held-out episodes, initial ones included
    topup_exempt_phases: tuple = ("door_unlocked",)

    # Scenarios and their knobs.
    memory_modes: tuple = MEMORY_MODES
    scenarios: tuple = SCENARIOS
    a5_max_cells: Optional[int] = None   # None: every valid cell; else a fixed-seed subsample per anchor
    e2_permute_draws: int = 5
    f1_max_cells: Optional[int] = None

    # Evaluation. Every RM call sees exactly eval_batch_frames * 7 rows and every policy forward exactly
    # policy_batch rows (padded): GPU results are only bitwise reproducible at a fixed batch shape.
    eval_batch_frames: int = 64
    policy_batch: int = 64
    stale_replay_atol: float = 1e-6
    saturation_low: float = 0.02
    saturation_high: float = 0.98
    use_cache: bool = True
    part_rows: int = 500_000           # result rows held in memory before being written as a part (bounds memory
                                       # however many RMs and anchors; results don't depend on it)

    # Plots and summary.
    n_boot: int = 1000

    def __post_init__(self):
        object.__setattr__(self, "rms", tuple(self.rms))
        object.__setattr__(self, "anchor_policies", tuple(self.anchor_policies))
        if not self.rms or not all(isinstance(r, RMSpec) and r.rm_checkpoint for r in self.rms):
            raise ValueError("rms must be a non-empty list of RMSpec with explicit checkpoint paths")
        if not self.anchor_policies or not all(isinstance(p, PolicySpec) and p.policy_checkpoint
                                               for p in self.anchor_policies):
            raise ValueError("anchor_policies must be a non-empty list of PolicySpec with explicit checkpoint paths")
        if len({r.rm_seed for r in self.rms}) != len(self.rms):
            raise ValueError("rm_seed labels must be unique")
        if len({p.anchor_policy for p in self.anchor_policies}) != len(self.anchor_policies):
            raise ValueError("anchor_policy labels must be unique")
        if self.memory_provider not in MEMORY_PROVIDERS:
            raise ValueError(f"memory_provider must be one of {MEMORY_PROVIDERS}")
        unknown = set(self.memory_modes) - set(MEMORY_MODES)
        if unknown:
            raise ValueError(f"unknown memory modes {sorted(unknown)}; allowed: {MEMORY_MODES}")
        unknown = set(self.scenarios) - set(SCENARIOS)
        if unknown:
            raise ValueError(f"unknown scenarios {sorted(unknown)}; allowed: {SCENARIOS}")
        if not 0 < self.max_episode_steps <= 100:
            raise ValueError("max_episode_steps must be in (0, 100], the RM's training trajectory length")
        if self.topup_episode_budget < self.n_heldout_episodes:
            raise ValueError("topup_episode_budget counts all held-out episodes, so it can't be below n_heldout_episodes")

    @classmethod
    def quick(cls, rms, anchor_policies, **overrides):
        """Small preset for smoke tests (see PRESETS)."""
        return cls.preset("quick", rms, anchor_policies, **overrides)

    @classmethod
    def preset(cls, name, rms, anchor_policies, **overrides):
        """The config of a named preset (see PRESETS); `overrides` replace individual fields."""
        if name not in PRESETS:
            raise ValueError(f"unknown preset {name!r}; available: {sorted(PRESETS)}")
        params = dict(PRESETS[name]["params"], run_name=name)
        params.update(overrides)
        return cls(rms=rms, anchor_policies=anchor_policies, **params)

    @property
    def run_dir(self):
        return os.path.join(self.output_dir, self.run_name)

    @property
    def eval_batch_rows(self):
        return self.eval_batch_frames * 7

    def to_json(self):
        return json.dumps(dataclasses.asdict(self), sort_keys=True)


# Named presets: field overrides on top of the AblationConfig defaults. "full" *is* the defaults.
PRESETS = {
    "quick": {
        "description": "Smoke test, a few minutes: 8 held-out episodes (top-up to at most 40), 3 RM-training "
                       "layouts, 1 anchor per phase per episode (>= 3 per phase), A5 and F1 subsampled to 4 "
                       "cells per anchor, 2 E2 permutation draws, 200 bootstrap samples. Checks that the "
                       "pipeline runs; too few anchors for conclusions.",
        "params": dict(n_heldout_episodes=8, n_rm_train_episodes=3, anchors_per_phase_per_episode=1,
                       min_anchors_per_phase=3, topup_episode_budget=40, a5_max_cells=4, e2_permute_draws=2,
                       f1_max_cells=4, n_boot=200),
    },
    "medium": {
        "description": "Pilot for figure debugging, roughly 10x quick: 50 held-out episodes (top-up to at most "
                       "200), 10 RM-training layouts, 1 anchor per phase per episode (>= 15 per phase), A5 and "
                       "F1 subsampled to 12 cells per anchor, 3 E2 permutation draws, 500 bootstrap samples.",
        "params": dict(n_heldout_episodes=50, n_rm_train_episodes=10, anchors_per_phase_per_episode=1,
                       min_anchors_per_phase=15, topup_episode_budget=200, a5_max_cells=12, e2_permute_draws=3,
                       f1_max_cells=12, n_boot=500),
    },
    "full": {
        "description": "The study as specified in SPEC.md (the AblationConfig defaults): 200 held-out episodes "
                       "(top-up to at most 1000), 40 RM-training layouts, 2 anchors per phase per episode "
                       "(>= 50 per late phase), every valid A5 / F1 cell, 5 E2 permutation draws, 1000 "
                       "bootstrap samples. About 2000 anchors; ~1 h for the first RM plus a few minutes per "
                       "extra RM on one GPU.",
        "params": {},
    },
}
