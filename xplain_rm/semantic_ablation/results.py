"""Results-table and skip-log schemas, and their parquet IO."""
import json

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

METADATA_KEY = b"xplain_rm"

RUN_COLUMNS = {"anchor_policy": "string", "rm_seed": "string"}
ANCHOR_COLUMNS = {
    "anchor_id": "string", "seed": "Int64", "seed_split": "string", "episode_step": "Int32",
    "phase": "string", "ball_on_blocking_cell": "boolean", "action_taken": "Int8",
}
EDIT_COLUMNS = {
    "scenario_id": "string", "edit_id": "string", "edit_kind": "string", "edit_params_json": "string",
    "target_id": "string", "target_x": "Int16", "target_y": "Int16", "forced_door_state": "string",
    "carry_request": "string", "color": "string", "added_type": "string",
    "agent_x": "Int16", "agent_y": "Int16", "agent_dir": "Int8",
    "channel": "string", "knockout_type": "string", "scope": "string", "draw": "Int32",
}
EVAL_COLUMNS = {"action": "Int8", "mem_mode": "string"}
DESCRIPTOR_COLUMNS = {
    "target_obj": "string", "bfs_dist_agent_obj": "Int16", "steps_to_interact": "Int16",
    "blocked_by_door": "boolean", "blocked_by_ball": "boolean", "manhattan_dist": "Int16",
    "ego_forward": "Int16", "ego_lateral": "Int16", "bearing": "string", "in_view": "boolean",
    "same_room_as_agent": "boolean", "dist_to_blocking_cell": "Int16", "is_front_cell": "boolean",
    "carrying": "string", "door_state": "string", "key_color_matches_door": "boolean",
    "distractor_type": "string", "displaced_obj": "string", "carried_obj_was_in_view": "boolean",
    "n_cells_changed": "Int16", "front_is_blocking_cell": "boolean", "distractor_min_dist": "Int16",
}
MULTI_OBJECT_COLUMNS = {
    f"{prefix}_{field}": dtype
    for prefix in ("key", "ball", "door", "goal")
    for field, dtype in (("steps_to_interact", "Int16"), ("bfs_dist_agent_obj", "Int16"), ("is_front_cell", "boolean"),
                         ("in_view", "boolean"), ("blocked_by_door", "boolean"), ("blocked_by_ball", "boolean"))
}
OUTPUT_COLUMNS = {
    "r_hat": "float32", "disagreement": "float32", "mean_logit": "float32",
    "r_hat_base": "float32", "mean_logit_base": "float32",
    "delta_r": "float64", "delta_logit": "float64", "baseline_saturated": "boolean",
}
SKIP_COLUMNS = {
    "anchor_policy": "string", "anchor_id": "string", "seed_split": "string", "phase": "string", "scenario_id": "string",
    "edit_id": "string", "mem_mode": "string", "skip_reason": "string",
}


def result_columns(n_members):
    """Ordered {column: pandas dtype} of the results table."""
    members = {f"r_logit_{i}": "float32" for i in range(n_members)}
    return {**RUN_COLUMNS, **ANCHOR_COLUMNS, **EDIT_COLUMNS, **EVAL_COLUMNS, **DESCRIPTOR_COLUMNS,
            **MULTI_OBJECT_COLUMNS, **OUTPUT_COLUMNS, **members}


def _to_frame(rows, columns):
    unknown = {k for row in rows for k in row} - set(columns)
    if unknown:
        raise KeyError(f"row keys not in the schema: {sorted(unknown)}")
    frame = pd.DataFrame(rows, columns=list(columns))
    return frame.astype(columns)


def results_frame(rows, n_members):
    return _to_frame(rows, result_columns(n_members))


def results_from_frames(frames, n_members):
    """Concatenate partial result frames (as built by the runner) and cast them to the schema."""
    columns = result_columns(n_members)
    frames = [f for f in frames if len(f)]
    if not frames:
        return _to_frame([], columns)
    unknown = set().union(*(f.columns for f in frames)) - set(columns)
    if unknown:
        raise KeyError(f"columns not in the schema: {sorted(unknown)}")
    frame = pd.concat(frames, ignore_index=True).reindex(columns=list(columns))
    return frame.astype(columns)


def skips_frame(rows):
    return _to_frame(rows, SKIP_COLUMNS)


def write_parquet(frame, path, metadata=None):
    """Write with the run metadata (config, checkpoint paths, ...) stored in the file's schema metadata."""
    table = pa.Table.from_pandas(frame, preserve_index=False)
    meta = dict(table.schema.metadata or {})
    meta[METADATA_KEY] = json.dumps(metadata or {}).encode()
    pq.write_table(table.replace_schema_metadata(meta), path)


def read_parquet(path):
    """Returns (frame, metadata dict)."""
    table = pq.read_table(path)
    metadata = json.loads((table.schema.metadata or {}).get(METADATA_KEY, b"{}"))
    return table.to_pandas(), metadata
