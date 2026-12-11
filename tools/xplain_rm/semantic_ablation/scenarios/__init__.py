"""Declarative scenario definitions built from the edit primitives, one module per family.

A scenario is an id, a builder `(anchor, episode, base_env, cfg) -> list[Edit]` reading the anchor's
state, and the memory modes it supports (None: every configured mode). D1 is not edit-based (it swaps
memories between anchors) and has its own runner in `scenarios.memory`.
"""
from dataclasses import dataclass
from typing import Callable, Optional


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    build: Callable
    modes: Optional[tuple] = None
    description: str = ""

    def edits(self, cfg):
        """The runner's edit callable for this scenario under `cfg`."""
        return lambda anchor, episode, base_env: self.build(anchor, episode, base_env, cfg)

    def memory_modes(self, cfg):
        return tuple(m for m in cfg.memory_modes if self.modes is None or m in self.modes)


def registry():
    """{scenario_id: Scenario} for every edit-based scenario."""
    from tools.xplain_rm.semantic_ablation.scenarios import attributes, invariance, position
    return {s.scenario_id: s for module in (position, attributes, invariance) for s in getattr(module, "SCENARIOS", ())}
