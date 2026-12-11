"""Deprecated location of the position-heatmap ablation; use `tools.xplain_rm.semantic_ablation` instead."""
import warnings

from tools.xplain_rm.semantic_ablation.plots.heatmap import plot_ablation_heatmap
from tools.xplain_rm.semantic_ablation.scenarios.position_heatmap import run_position_ablation

warnings.warn(
    "tools.xplain_rm.ablation is deprecated; import run_position_ablation from "
    "tools.xplain_rm.semantic_ablation.scenarios.position_heatmap and plot_ablation_heatmap from "
    "tools.xplain_rm.semantic_ablation.plots.heatmap (or both from tools.xplain_rm.semantic_ablation).",
    FutureWarning,
    stacklevel=2,
)

__all__ = ["run_position_ablation", "plot_ablation_heatmap"]
