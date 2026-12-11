"""Late-phase top-up: minimums met (or the shortfall reported), and top-up only feeds short phases."""
import dataclasses

from tools.xplain_rm.semantic_ablation.anchors import heldout_seeds, top_up
from tools.xplain_rm.semantic_ablation.phases import PHASES


def test_phase_minimums_met_or_shortfall_reported(study, study_cfg):
    report = study["reports"]["pretrain"]
    anchors = study["anchors"]
    held = anchors[anchors.seed_split == "heldout"].phase.value_counts()
    required = [p for p in PHASES if p not in study_cfg.topup_exempt_phases]
    short = [p for p in required if held.get(p, 0) < study_cfg.min_anchors_per_phase]
    assert short == report["phases_short"]
    assert report["budget_exhausted"] == bool(short)
    assert report["heldout_episodes_used"] <= study_cfg.topup_episode_budget
    print("\nheld-out anchors per phase after top-up:", dict(held), "| episodes used:", report["heldout_episodes_used"])


def test_topup_only_adds_anchors_to_short_phases(study, study_cfg):
    anchors = study["anchors"]
    held = anchors[anchors.seed_split == "heldout"]
    initial_seeds = set(heldout_seeds(study_cfg.n_heldout_episodes))
    initial = held[held.seed.isin(initial_seeds)].phase.value_counts()
    initially_short = {p for p in PHASES if initial.get(p, 0) < study_cfg.min_anchors_per_phase}
    added = held[~held.seed.isin(initial_seeds)]
    assert set(added.phase) <= initially_short


def test_budget_exhaustion_is_reported(cfg, env, model, loaded, episodes, anchors):
    tight = dataclasses.replace(cfg, min_anchors_per_phase=10_000, topup_episode_budget=cfg.n_heldout_episodes + 2)
    _, _, report = top_up(tight, env, model, loaded[3]["policy"], dict(episodes), list(anchors))
    assert report["budget_exhausted"] and report["heldout_episodes_used"] == tight.topup_episode_budget
    assert set(report["phases_short"]) == {p for p in PHASES if p != "door_unlocked"}
