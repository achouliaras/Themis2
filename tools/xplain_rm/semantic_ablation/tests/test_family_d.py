"""Family D: the D1 factorial decomposition and the stale-retro gap on the quick study."""
import numpy as np

from tools.xplain_rm.semantic_ablation.analysis.memory import d1_effects, stale_retro_gap, stale_retro_pairs
from tools.xplain_rm.semantic_ablation.phases import PHASES


def test_d1_pairs_are_same_episode_and_ordered(study):
    d1 = study["d1"]
    assert len(d1) > 0
    assert (d1.anchor_a.str.rsplit("_t", n=1).str[0] == d1.anchor_b.str.rsplit("_t", n=1).str[0]).all()
    assert (d1.step_a < d1.step_b).all()
    assert (d1.phase_a.map(PHASES.index) < d1.phase_b.map(PHASES.index)).all()
    assert d1.groupby(["rm_seed", "anchor_a", "anchor_b"]).size().eq(7).all()


def test_d1_obs_plus_memory_equals_total(study):
    for scale in ("sigmoid", "logit"):
        eff = d1_effects(study["d1"], scale)
        assert np.allclose(eff.obs_effect + eff.memory_effect, eff.total, atol=1e-9)
        assert eff.interaction.notna().all()


def test_stale_retro_gap(study):
    pairs = stale_retro_pairs(study["results"])
    assert len(pairs) > 0 and (pairs.gap >= 0).all()
    gap = stale_retro_gap(study["results"])
    assert "A5" not in set(gap.scenario_id)                 # A5 has no retro mode
    assert {"A1", "A4"} <= set(gap.scenario_id)
    assert gap.stale_retro_gap.notna().all() and (gap.n_pairs > 0).all()
