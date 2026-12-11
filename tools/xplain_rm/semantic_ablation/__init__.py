"""Semantic feature-ablation suite for the reward model (BlockedUnlockPickup). See SPEC.md."""
from tools.xplain_rm.semantic_ablation.plots.heatmap import plot_ablation_heatmap
from tools.xplain_rm.semantic_ablation.scenarios.position_heatmap import run_position_ablation

__all__ = ["run_position_ablation", "plot_ablation_heatmap"]
