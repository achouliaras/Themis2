"""Tool 2 — Synthetic Trajectory Probing (`MiniGrid-BlockedUnlockPickup-v0` only).

Hand-played behavioral archetypes (spinning in place, bumping into walls, spamming
`toggle`/`pickup`, random actions) plus a BFS-scripted "near-optimal solver", each rollable from
the same seeded layout so the RM's reward trace is directly comparable across behaviors.
"""
from tools.xplain_rm.trajectory_probing.archetypes import (
    archetype_pickup_spam,
    archetype_random,
    archetype_spin,
    archetype_toggle_spam,
    archetype_wall_bump,
)
from tools.xplain_rm.trajectory_probing.bfs_solver import bfs_actions_to_adjacent, make_scripted_solver, navigate_and_act
from tools.xplain_rm.trajectory_probing.rollout import rollout_probe

__all__ = [
    "bfs_actions_to_adjacent",
    "navigate_and_act",
    "make_scripted_solver",
    "archetype_spin",
    "archetype_wall_bump",
    "archetype_toggle_spam",
    "archetype_pickup_spam",
    "archetype_random",
    "rollout_probe",
]
