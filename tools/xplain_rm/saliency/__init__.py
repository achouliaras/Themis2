"""Tool 3 — Visual Saliency (Captum on the Reward Model)."""
from tools.xplain_rm.saliency.rm_saliency import RMNetworkWrapper, rm_forward_with_grad, run_saliency_probe

__all__ = ["rm_forward_with_grad", "RMNetworkWrapper", "run_saliency_probe"]
