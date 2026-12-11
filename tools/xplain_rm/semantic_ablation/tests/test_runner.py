"""Runner: row counts, no-op edits, skip logging, baselines, and results IO."""
import dataclasses

import numpy as np

from tools.xplain_rm.common import load_rl_and_rm
from tools.xplain_rm.common.env_utils import find_object_by_id, free_floor_cells, restore_state
from tools.xplain_rm.semantic_ablation.edits import (
    ChannelKnockout, MoveObject, SetAgentPose, SetCarrying, SetDoorState)
from tools.xplain_rm.semantic_ablation.results import read_parquet
from tools.xplain_rm.semantic_ablation.runner import BASELINE_EDIT_ID, run, save_run

MODES = ("zero", "stale", "retro")


def _pick_anchors(anchors):
    """One step-0 anchor plus a few later ones, from different phases."""
    first = next(a for a in anchors if a.step == 0)
    later = []
    for a in anchors:
        if a.step > 3 and a.phase not in {x.phase for x in later}:
            later.append(a)
    return [first] + later[:3]


def _mixed_edits(anchor, episode, base_env):
    scene = episode.scene
    free = free_floor_cells(base_env)
    return [
        MoveObject(scenario_id="test", obj_id=scene.key_id, target=free[0]),
        MoveObject(scenario_id="test", obj_id=scene.key_id, target=(0, 0)),                 # invalid: wall
        MoveObject(scenario_id="test", obj_id=scene.goal_id, target=free[-1]),
        SetDoorState(scenario_id="test", door_id=scene.door_id, state="open"),
        SetCarrying(scenario_id="test", obj_id=scene.ball_id),                                # no retro
        SetAgentPose(scenario_id="test", pos=free[1], direction=2, descriptor_target_id=scene.key_id),
        ChannelKnockout(scenario_id="test", channel="colour", variant="permute", scope="view", draw=2),
    ]


def _no_op_edits(anchor, episode, base_env):
    scene = episode.scene
    _, goal_pos = find_object_by_id(base_env, scene.goal_id)
    door, _ = find_object_by_id(base_env, scene.door_id)
    state = "open" if door.is_open else ("locked" if door.is_locked else "closed")
    return [MoveObject(scenario_id="noop", obj_id=scene.goal_id, target=goal_pos),
            SetDoorState(scenario_id="noop", door_id=scene.door_id, state=state)]


def test_row_count_is_valid_edits_times_actions_times_valid_modes(anchors, episodes, env, rms):
    picked = _pick_anchors(anchors)
    out = run(picked, episodes, _mixed_edits, MODES, env, rms)
    res, skips = out.results, out.skips
    base_env = env.envs[0].unwrapped
    for a in picked:
        restore_state(base_env, episodes[a.episode_key].snapshots[a.step])
        n_pairs = len(_mixed_edits(a, episodes[a.episode_key], base_env)) * len(MODES)
        n_skipped = (skips.anchor_id == a.anchor_id).sum()
        edit_rows = res[(res.anchor_id == a.anchor_id) & (res.edit_id != BASELINE_EDIT_ID)]
        assert len(edit_rows) == 7 * (n_pairs - n_skipped), a.anchor_id
        assert len(res[(res.anchor_id == a.anchor_id) & (res.edit_id == BASELINE_EDIT_ID)]) == 7 * len(MODES)
    per_group = res.groupby(["anchor_id", "edit_id", "mem_mode"]).action.agg(lambda s: tuple(sorted(s)))
    assert all(v == tuple(range(7)) for v in per_group)


def test_no_op_edit_gives_zero_delta_in_every_mode(anchors, episodes, env, rms):
    out = run(_pick_anchors(anchors), episodes, _no_op_edits, MODES, env, rms)
    rows = out.results[out.results.edit_id != BASELINE_EDIT_ID]
    assert set(rows.mem_mode) == set(MODES)
    assert (rows.delta_r == 0).all() and (rows.delta_logit == 0).all()
    assert (rows.r_hat == rows.r_hat_base).all()


def test_invalid_rows_are_logged_with_a_skip_reason(anchors, episodes, env, rms):
    out = run(_pick_anchors(anchors)[:2], episodes, _mixed_edits, MODES, env, rms)
    skips, res = out.skips, out.results
    wall = skips[skips.edit_id.str.contains(r'"target":\[0,0\]')]
    assert set(wall.mem_mode) == set(MODES) and set(wall.skip_reason) == {"target_occupied"}
    assert not res.edit_id.str.contains(r'"target":\[0,0\]').any()
    pose = skips[skips.edit_id.str.contains("SetAgentPose") & (skips.mem_mode == "retro")]
    assert set(pose.skip_reason) == {"retro_not_supported"}
    assert skips.skip_reason.notna().all() and (skips.skip_reason != "").all()


def test_deltas_use_the_right_baseline(anchors, episodes, env, rms):
    out = run(_pick_anchors(anchors), episodes, _mixed_edits, MODES, env, rms)
    res = out.results
    base = res[res.edit_id == BASELINE_EDIT_ID].set_index(["anchor_id", "mem_mode", "action"])
    for mode, base_mode in (("zero", "zero"), ("stale", "stale"), ("retro", "stale")):
        rows = res[(res.edit_id != BASELINE_EDIT_ID) & (res.mem_mode == mode)]
        expected = base.loc[list(zip(rows.anchor_id, [base_mode] * len(rows), rows.action)), "r_hat"].to_numpy()
        assert np.array_equal(rows.r_hat_base.to_numpy(), expected), mode
        assert np.array_equal(rows.delta_r.to_numpy(),
                              rows.r_hat.to_numpy(np.float64) - rows.r_hat_base.to_numpy(np.float64))
    assert res.baseline_saturated.notna().all()


def test_results_round_trip_with_run_metadata(anchors, episodes, env, rms, cfg, loaded, tmp_path):
    out = run(_pick_anchors(anchors)[:1], episodes, _mixed_edits, MODES, env, rms)
    run_cfg = dataclasses.replace(cfg, output_dir=str(tmp_path))
    save_run(out, run_cfg, loaded[3], rms)
    frame, meta = read_parquet(f"{run_cfg.run_dir}/results.parquet")
    assert frame.equals(out.results)
    assert meta["checkpoints"] == loaded[3]
    assert meta["config"]["anchor_policies"][0]["policy_checkpoint"] == cfg.anchor_policies[0].policy_checkpoint
    assert meta["eval_batch_rows"] == cfg.eval_batch_frames * 7


def test_legacy_loader_call_still_returns_three_values():
    loaded = load_rl_and_rm(env_name="MiniGrid-BlockedUnlockPickup-v0", algo="PPO", exp_folder="AEGIS_test",
                            exp_name="XAI_EVAL", run_id=0)
    assert len(loaded) == 3
