"""Multi-seed aggregation with the same RM registered under two rm_seed labels."""
import numpy as np

from tools.xplain_rm.semantic_ablation.analysis.aggregate import (
    anchor_values, cross_seed_agreement, hierarchical_summary, per_seed_curves, select_rows)
from tools.xplain_rm.semantic_ablation.analysis.summary import summary_table


def _a1(study):
    res = study["results"]
    return select_rows(res[(res.scenario_id == "A1") & (res.mem_mode == "stale")], seed_split="heldout")


def test_both_labels_give_identical_rows(study):
    res = study["results"]
    cols = ["anchor_id", "scenario_id", "edit_id", "mem_mode", "action"]
    a = res[res.rm_seed == "rm0"].sort_values(cols).reset_index(drop=True)
    b = res[res.rm_seed == "rm0_copy"].sort_values(cols).reset_index(drop=True)
    assert len(a) == len(b) > 0
    for col in ("r_hat", "delta_r", "delta_logit", "disagreement"):
        assert np.array_equal(a[col].to_numpy(), b[col].to_numpy()), col


def test_per_seed_curves_identical_and_cross_seed_mean_equals_single_seed(study):
    av = anchor_values(_a1(study), "bfs_dist_agent_obj", "delta_r")
    curves = per_seed_curves(av, "bfs_dist_agent_obj", "delta_r").pivot(index="bfs_dist_agent_obj", columns="rm_seed",
                                                                          values="delta_r")
    assert np.array_equal(curves["rm0"].to_numpy(), curves["rm0_copy"].to_numpy())
    both = hierarchical_summary(av, "bfs_dist_agent_obj", "delta_r", n_boot=50)
    single = hierarchical_summary(av[av.rm_seed == "rm0"], "bfs_dist_agent_obj", "delta_r", n_boot=50)
    assert np.allclose(both["mean"].to_numpy(), single["mean"].to_numpy(), atol=1e-12, rtol=0)
    assert (both.n_seeds == 2).all() and (single.n_seeds == 1).all()


def test_cross_seed_agreement_is_one(study):
    av = anchor_values(_a1(study), "bfs_dist_agent_obj", "delta_r")
    assert np.isclose(cross_seed_agreement(av, "bfs_dist_agent_obj", "delta_r"), 1.0)
    table = summary_table(study["results"], study["skips"], study["d1"], study["anchors"])
    agreement = table.cross_seed_agreement.dropna()
    assert len(agreement) > 0 and np.allclose(agreement, 1.0)
