"""Family E: key-colour edits and channel knockouts on the quick study."""
import json

import numpy as np

from tools.xplain_rm.common.env_utils import restore_state
from tools.xplain_rm.semantic_ablation.edits import CHANNELS, edit_from_spec, model_obs_of, object_view_cell


def _rows(study, scenario_id, **eq):
    res = study["results"]
    rows = res[(res.scenario_id == scenario_id) & (res.edit_id != "none")]
    for col, value in eq.items():
        rows = rows[rows[col] == value]
    return rows.drop_duplicates(["anchor_id", "edit_id"])


def _render(row, study, study_episodes, base_env):
    anchors = study["anchors"].set_index("anchor_id")
    episode = study_episodes[anchors.loc[row.anchor_id, "episode_key"]]
    restore_state(base_env, episode.snapshots[int(row.episode_step)])
    edit = edit_from_spec(json.loads(row.edit_params_json))
    return model_obs_of(base_env), edit.render(base_env, episode.scene).model_obs, edit


def test_e1_matching_flag_marks_exactly_the_door_colour(study):
    rows = _rows(study, "E1")
    assert len(rows) > 0 and rows.key_color_matches_door.notna().all()
    per_anchor = rows.groupby("anchor_id").key_color_matches_door.sum()
    assert (per_anchor == 1).all()           # one of the six colours is the door's


def test_e2_permute_preserves_the_channel_multiset(study, study_episodes, base_env):
    rows = _rows(study, "E2", knockout_type="permute", scope="view")
    assert len(rows) > 0
    for _, row in rows.sample(n=min(60, len(rows)), random_state=0).iterrows():
        before, after, edit = _render(row, study, study_episodes, base_env)
        c, visible = CHANNELS[edit.channel], before[0] != 0
        assert np.array_equal(np.sort(before[c][visible]), np.sort(after[c][visible]))
        assert np.array_equal(before[c][~visible], after[c][~visible])


def test_e2_constant_leaves_exactly_one_value_in_scope(study, study_episodes, base_env):
    rows = _rows(study, "E2", knockout_type="constant")
    assert set(rows.scope) == {"view", "object"}
    for _, row in rows.sample(n=min(60, len(rows)), random_state=0).iterrows():
        before, after, edit = _render(row, study, study_episodes, base_env)
        c = CHANNELS[edit.channel]
        if edit.scope == "view":
            in_scope = before[0] != 0
        else:
            in_scope = np.zeros_like(before[0], dtype=bool)
            in_scope[object_view_cell(base_env, edit.obj_id, before)] = True
        assert len(np.unique(after[c][in_scope])) == 1
