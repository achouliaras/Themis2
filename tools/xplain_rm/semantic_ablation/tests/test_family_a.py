"""Family A on the quick study: object placement, sweep completeness, A4 door forcing, A5 descriptors."""
import json

from tools.xplain_rm.common.env_utils import find_object_by_id, free_floor_cells, restore_state
from tools.xplain_rm.semantic_ablation.edits import edit_from_spec
from tools.xplain_rm.semantic_ablation.results import MULTI_OBJECT_COLUMNS
from tools.xplain_rm.semantic_ablation.tests.helpers import apply_in_place, preserved


def _edit_rows(study, scenario_id):
    res = study["results"]
    rows = res[(res.scenario_id == scenario_id) & (res.edit_id != "none")]
    return rows.drop_duplicates(["anchor_id", "edit_id"])


def test_a1_every_row_has_its_object_at_the_recorded_cell(study, study_episodes, base_env):
    rows = _edit_rows(study, "A1")
    assert len(rows) > 0
    anchors = study["anchors"].set_index("anchor_id")
    for _, row in rows.sample(n=min(300, len(rows)), random_state=0).iterrows():
        episode = study_episodes[anchors.loc[row.anchor_id, "episode_key"]]
        restore_state(base_env, episode.snapshots[int(row.episode_step)])
        with preserved(base_env):
            apply_in_place(edit_from_spec(json.loads(row.edit_params_json)), base_env, episode.scene)
            assert find_object_by_id(base_env, row.target_id)[1] == (row.target_x, row.target_y)


def test_a1_placements_equal_valid_free_cells(study, study_episodes, base_env):
    rows = _edit_rows(study, "A1")
    anchors = study["anchors"].set_index("anchor_id")
    for (anchor_id, target_id), group in rows.groupby(["anchor_id", "target_id"]):
        episode = study_episodes[anchors.loc[anchor_id, "episode_key"]]
        restore_state(base_env, episode.snapshots[int(anchors.loc[anchor_id, "step"])])
        free = set(free_floor_cells(base_env))
        assert set(zip(group.target_x, group.target_y)) == free, (anchor_id, target_id)
        assert len(group) == len(free)


def test_a4_rows_carry_the_forced_door_state(study):
    res = study["results"]
    rows = res[(res.scenario_id == "A4") & (res.edit_id != "none")]
    assert set(rows.forced_door_state) == {"open", "locked"}
    assert (rows.door_state == rows.forced_door_state).all()
    skips = study["skips"]
    assert (skips[skips.scenario_id == "A4"].skip_reason == "agent_past_locked_door").any()


def test_a5_pose_rows_have_all_object_columns_and_door_factor(study):
    res = study["results"]
    rows = res[(res.scenario_id == "A5") & (res.edit_id != "none")]
    assert set(rows.mem_mode) == {"zero", "stale"}
    for prefix, target in (("key", "key"), ("ball", "ball"), ("door", "door"), ("goal", "goal")):
        cols = [c for c in MULTI_OBJECT_COLUMNS if c.startswith(f"{prefix}_")]
        # a carried object, or one displaced out of the world by a carrying swap, has no position descriptors
        on_floor = (rows.carrying != target) & (rows.displaced_obj.fillna("") != target)
        assert rows.loc[on_floor, cols].notna().all().all(), prefix
        assert rows.loc[~on_floor, cols].isna().all().all(), prefix
    forced = rows.forced_door_state.notna()
    assert forced.any() and (~forced).any()
    assert (rows.loc[forced, "forced_door_state"] == "open").all() and (rows.loc[forced, "door_state"] == "open").all()
    # per pose: a single edit whose frame is shared by every object's descriptors (no duplicated frames)
    assert not rows.duplicated(["anchor_id", "edit_id", "mem_mode", "action", "rm_seed"]).any()
