"""Family F: distractor distance constraint, distractor types, and finite invariance scores."""
import numpy as np

from tools.xplain_rm.common.env_utils import find_object_by_id, restore_state
from tools.xplain_rm.semantic_ablation.analysis.invariance import invariance_scores
from tools.xplain_rm.semantic_ablation.descriptors import cell_distance_map


def _f1(study):
    res = study["results"]
    return res[(res.scenario_id == "F1") & (res.edit_id != "none")]


def test_f1_distance_constraint(study, study_episodes, base_env):
    rows = _f1(study)
    assert len(rows) > 0 and (rows.distractor_min_dist >= 3).all()
    anchors = study["anchors"].set_index("anchor_id")
    for _, row in rows.drop_duplicates(["anchor_id", "edit_id"]).sample(n=40, random_state=0, replace=True).iterrows():
        episode = study_episodes[anchors.loc[row.anchor_id, "episode_key"]]
        restore_state(base_env, episode.snapshots[int(row.episode_step)])
        dmap = cell_distance_map(base_env, (row.target_x, row.target_y))       # recomputed independently
        points = [tuple(base_env.agent_pos)] + [p for oid in (episode.scene.key_id, episode.scene.door_id, episode.scene.goal_id)
                                               for p in [find_object_by_id(base_env, oid)[1]] if isinstance(p, tuple)]
        assert min(dmap[p] for p in points) >= 3


def test_f1_distractor_types(study):
    rows = _f1(study)
    assert set(rows.distractor_type) == {"irrelevant", "confusable"}
    assert set(rows[rows.distractor_type == "irrelevant"].added_type) <= {"ball", "box"}
    assert set(rows[rows.distractor_type == "confusable"].added_type) == {"key"}


def test_invariance_scores_are_finite(study):
    for scale in ("sigmoid", "logit"):
        scores = invariance_scores(study["results"], scale)
        assert {"F1:irrelevant", "F1:confusable", "F2"} <= set(scores.check)
        assert np.isfinite(scores.invariance_score.astype(float)).all()
        assert (scores.pooled_a1_std > 0).all()
