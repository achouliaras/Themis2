"""Run a whole study from a config: per anchor policy, build anchors (with the late-phase top-up and the
RM-training-layout split), run every configured scenario under every RM, and write the tables.

Output layout under cfg.run_dir:
- results/<anchor_policy>__<scenario>/rm_seed=<rm_seed>/part-<k>.parquet: result rows, written every
  ~`part_rows` rows so memory stays bounded however many RMs and anchors there are;
  results/<anchor_policy>__<scenario>/skips.parquet and _DONE.json (written last: marks the scenario complete)
- d1/<anchor_policy>/rm_seed=<rm_seed>/part-00000.parquet (+ _DONE.json)
- skips.parquet, anchors.parquet, report.json
Every parquet file carries the run metadata (config, checkpoints, fixed evaluation batch size, memory provider).
With `resume=True`, a scenario whose _DONE.json was written by the same config is not recomputed.
"""
import hashlib
import json
import logging
import os
import shutil
import time

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from tools.xplain_rm.common.model_loading import load_policy, load_reward_model, make_vec_env
from tools.xplain_rm.semantic_ablation.anchors import anchors_frame, build_anchor_set
from tools.xplain_rm.semantic_ablation.evaluation import Evaluator
from tools.xplain_rm.semantic_ablation.memory import make_memory_provider
from tools.xplain_rm.semantic_ablation.results import METADATA_KEY, read_parquet, skips_frame, write_parquet
from tools.xplain_rm.semantic_ablation.runner import BASELINE_EDIT_ID, RMBundle, run, run_metadata
from tools.xplain_rm.semantic_ablation.scenarios import registry

log = logging.getLogger("tools.xplain_rm.semantic_ablation")

DONE = "_DONE.json"


def _rm_bundles(cfg, model, r_models):
    return [RMBundle(spec.rm_seed, make_memory_provider(cfg.memory_provider, model, r_model, cfg),
                     Evaluator(model, r_model, cfg.eval_batch_frames)) for spec, r_model in r_models]


def scenario_dir(run_dir, anchor_policy, scenario_id):
    return os.path.join(run_dir, "results", f"{anchor_policy}__{scenario_id}")


def d1_dir(run_dir, anchor_policy):
    return os.path.join(run_dir, "d1", anchor_policy)


def _write_by_rm(frame, directory, part, metadata):
    for rm_seed, rows in frame.groupby("rm_seed", observed=True):
        path = os.path.join(directory, f"rm_seed={rm_seed}", f"part-{part:05d}.parquet")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        write_parquet(rows.reset_index(drop=True), path, metadata)


def _done(directory, cfg):
    """The completion marker of `directory` if it was written by this exact config, else None."""
    path = os.path.join(directory, DONE)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        marker = json.load(f)
    return marker if marker.get("config") == cfg.to_json() else None


def _mark_done(directory, cfg, seconds):
    with open(os.path.join(directory, DONE), "w") as f:
        json.dump({"config": cfg.to_json(), "seconds": seconds}, f)


def _run_scenario(cfg, scenario, scenario_id, anchors, episodes, env, rms, policy, directory, save, keep, meta):
    """Run one scenario anchor by anchor, writing a part per RM seed whenever cfg.part_rows rows have accumulated;
    returns (result frames kept in memory, skips frame)."""
    kept, skips, pending, n_pending, part = [], [], [], 0, 0
    edits, modes = scenario.edits(cfg), scenario.memory_modes(cfg)

    def flush():
        nonlocal pending, n_pending, part
        if not pending:
            return
        res = pd.concat(pending, ignore_index=True)
        res.loc[res["edit_id"] == BASELINE_EDIT_ID, "scenario_id"] = scenario_id   # each scenario keeps its own baselines
        if save:
            _write_by_rm(res, directory, part, meta())
        if keep:
            kept.append(res)
        pending, n_pending, part = [], 0, part + 1

    for i, anchor in enumerate(anchors):
        out = run([anchor], episodes, edits, modes, env, rms, policy, (cfg.saturation_low, cfg.saturation_high))
        pending.append(out.results)
        n_pending += len(out.results)
        skips.append(out.skips)
        if n_pending >= cfg.part_rows:
            flush()
        if (i + 1) % 50 == 0 or i + 1 == len(anchors):
            log.info("%s / %s: %d/%d anchors", policy, scenario_id, i + 1, len(anchors))
    flush()
    skips = pd.concat(skips, ignore_index=True) if skips else skips_frame([])
    if save:
        write_parquet(skips, os.path.join(directory, "skips.parquet"), meta())
    return kept, skips


def run_study(cfg, save=True, keep_results=True, resume=False):
    """Returns {"results", "skips", "d1", "anchors", "reports", "seconds", "episodes"}; written to cfg.run_dir if
    save. keep_results=False keeps no result rows in memory (they are on disk): "results" and "d1" are then empty.
    resume=True (needs save) skips scenarios already completed by the same config."""
    from tools.xplain_rm.semantic_ablation.scenarios.memory import run_d1
    scenarios = registry()
    results, skips, d1, anchors_all, reports, seconds, episodes_all = [], [], [], [], {}, {}, {}
    checkpoints = {"rms": {r.rm_seed: os.path.abspath(r.rm_checkpoint) for r in cfg.rms},
                   "anchor_policies": {p.anchor_policy: os.path.abspath(p.policy_checkpoint) for p in cfg.anchor_policies}}
    r_models = None
    for policy_spec in cfg.anchor_policies:
        policy = policy_spec.anchor_policy
        env = make_vec_env(cfg.env_name)
        model = load_policy(policy_spec.policy_checkpoint, env)
        if r_models is None:     # RMs are loaded once and shared by every anchor policy
            r_models = [(spec, load_reward_model(spec.rm_checkpoint, env, model.policy)) for spec in cfg.rms]
        rms = _rm_bundles(cfg, model, r_models)
        log.info("anchor policy %s: %s; RMs %s", policy, checkpoints["anchor_policies"][policy], checkpoints["rms"])

        def meta():
            return run_metadata(cfg, checkpoints, rms)

        start = time.perf_counter()
        episodes, anchors, report = build_anchor_set(cfg, env, model, policy_spec)
        seconds[(policy, "anchors")] = time.perf_counter() - start
        reports[policy] = report
        episodes_all[policy] = episodes
        anchors_all.append(anchors_frame(anchors))
        log.info("anchor policy %s: %d anchors from %d episodes", policy, len(anchors), len(episodes))

        for scenario_id in cfg.scenarios:
            directory = d1_dir(cfg.run_dir, policy) if scenario_id == "D1" else scenario_dir(cfg.run_dir, policy, scenario_id)
            marker = _done(directory, cfg) if (save and resume) else None
            if marker is not None:
                log.info("%s / %s: already complete in %s, skipped (resume)", policy, scenario_id, directory)
                seconds[(policy, scenario_id)] = marker["seconds"]
                if scenario_id != "D1":
                    skips.append(read_parquet(os.path.join(directory, "skips.parquet"))[0])
                if keep_results:
                    (d1 if scenario_id == "D1" else results).append(_read_parts(directory))
                continue
            if save:
                shutil.rmtree(directory, ignore_errors=True)
                os.makedirs(directory)
            start = time.perf_counter()
            if scenario_id == "D1":     # D1 swaps memories between anchors, so it has its own runner
                cache = {}              # stale memories, shared by RMs with the same memory provider
                for rm in rms:
                    frame = run_d1(anchors, episodes, [rm], policy, cache=cache)
                    if save:
                        _write_by_rm(frame, directory, 0, meta())
                    if keep_results:
                        d1.append(frame)
            else:
                kept, scenario_skips = _run_scenario(cfg, scenarios[scenario_id], scenario_id, anchors, episodes, env,
                                                     rms, policy, directory, save, keep_results, meta)
                results.extend(kept)
                skips.append(scenario_skips)
            seconds[(policy, scenario_id)] = time.perf_counter() - start
            if save:
                _mark_done(directory, cfg, seconds[(policy, scenario_id)])
            log.info("%s / %s done in %.1fs", policy, scenario_id, seconds[(policy, scenario_id)])

    output = {
        "results": pd.concat(results, ignore_index=True) if results else pd.DataFrame(),
        "skips": pd.concat(skips, ignore_index=True) if skips else skips_frame([]),
        "d1": pd.concat(d1, ignore_index=True) if d1 else pd.DataFrame(),
        "anchors": pd.concat(anchors_all, ignore_index=True),
        "reports": reports,
        "seconds": {f"{p}/{s}": v for (p, s), v in seconds.items()},
        "episodes": episodes_all,       # in memory only (they live in the episode cache on disk)
    }
    if save:
        _save(cfg, output, run_metadata(cfg, checkpoints, rms))
    return output


def _save(cfg, output, metadata):
    write_parquet(output["skips"], os.path.join(cfg.run_dir, "skips.parquet"), metadata)
    write_parquet(output["anchors"], os.path.join(cfg.run_dir, "anchors.parquet"), metadata)
    with open(os.path.join(cfg.run_dir, "report.json"), "w") as f:
        json.dump({"reports": output["reports"], "seconds": output["seconds"], "metadata": metadata}, f, indent=2, default=str)
    log.info("study written to %s", cfg.run_dir)


# --- Reading -------------------------------------------------------------------------------------

STRING_TYPES = {pa.string(): pd.StringDtype("pyarrow"), pa.large_string(): pd.StringDtype("pyarrow")}


def short_edit_id(edit_id):
    """A short stable stand-in for a (long, JSON-like) edit id; "none" (the baseline) is kept as is."""
    if edit_id is None or edit_id == BASELINE_EDIT_ID:
        return edit_id
    return "e" + hashlib.blake2b(edit_id.encode(), digest_size=8).hexdigest()


def _compact(table):
    """edit_id -> short_edit_id, via the dictionary of distinct ids (fast on many rows)."""
    if "edit_id" not in table.column_names or table.num_rows == 0:
        return table
    encoded = table.column("edit_id").combine_chunks().dictionary_encode()
    short = pa.array([short_edit_id(v) for v in encoded.dictionary.to_pylist()], pa.string())
    column = pa.DictionaryArray.from_arrays(encoded.indices, short).cast(pa.string())
    return table.set_column(table.column_names.index("edit_id"), "edit_id", column)


def _partition_seed(name):
    return name.split("=", 1)[1] if name.startswith("rm_seed=") else None


def _read_tables(path, rm_seeds, columns, filters):
    """Arrow tables of a partitioned directory (only the rm_seed=<s> subdirectories in rm_seeds) or of a
    single file (rows filtered on rm_seed)."""
    if not os.path.isdir(path):
        seed_filter = [("rm_seed", "in", sorted(rm_seeds))] if rm_seeds is not None else []
        return [pq.read_table(path, columns=columns, filters=(list(filters or []) + seed_filter) or None)]
    tables = []
    for entry in sorted(os.listdir(path)):
        seed = _partition_seed(entry)
        if seed is None or (rm_seeds is not None and seed not in rm_seeds):
            continue
        for part in sorted(os.listdir(os.path.join(path, entry))):
            tables.append(pq.read_table(os.path.join(path, entry, part), columns=columns, filters=filters))
    return tables


def _to_pandas(tables, compact=False):
    """One frame from arrow tables (their schema metadata taken from the first)."""
    if not tables:
        return pd.DataFrame()
    schema_meta = tables[0].schema.metadata
    table = pa.concat_tables([t.replace_schema_metadata(None) for t in tables], promote_options="default")
    table = table.replace_schema_metadata(schema_meta)
    if compact:
        table = _compact(table)
    return table.to_pandas(types_mapper=STRING_TYPES.get if compact else None)


def _read_parts(directory, rm_seeds=None, columns=None, filters=None, compact=False):
    return _to_pandas(_read_tables(directory, rm_seeds, columns, filters), compact)


def result_parts(run_dir):
    """{(anchor_policy, scenario_id): partitioned directory, or single file of an older layout} of a saved study."""
    root = os.path.join(run_dir, "results")
    out = {}
    for entry in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        name = entry[:-len(".parquet")] if entry.endswith(".parquet") else entry
        if "__" in name:
            policy, scenario_id = name.rsplit("__", 1)
            out[(policy, scenario_id)] = os.path.join(root, entry)
    return out


def _first_part(path):
    if not os.path.isdir(path):
        return path
    for root, _, files in sorted(os.walk(path)):
        for f in sorted(files):
            if f.endswith(".parquet") and f != "skips.parquet":
                return os.path.join(root, f)
    return None


def _metadata(path):
    part = _first_part(path)
    if part is None:
        return {}
    return json.loads((pq.read_schema(part).metadata or {}).get(METADATA_KEY, b"{}"))


def rm_seeds_of(run_dir):
    """The RM seed labels of a saved study, in config order."""
    with open(os.path.join(run_dir, "report.json")) as f:
        return list(json.load(f)["metadata"]["checkpoints"]["rms"])


def analysis_columns(path):
    """Every column but those plots and summaries never use (edit_params_json, per-member logits)."""
    part = _first_part(path)
    names = pq.read_schema(part).names if part else []
    return [c for c in names if c != "edit_params_json" and not c.startswith("r_logit_")]


def load_results(run_dir, rm_seeds=None, scenarios=None, columns=None, filters=None, compact=False):
    """Result rows of a saved study, restricted to some RM seeds / scenarios, reading only `columns` and the rows
    matching the pyarrow `filters` (e.g. [("mem_mode", "=", "stale")]). compact=True drops the columns plots and
    summaries never use (see analysis_columns) unless `columns` is given, shortens edit_id with short_edit_id,
    and keeps strings in arrow buffers: several times less memory, for analysing large studies."""
    rm_seeds = None if rm_seeds is None else {str(s) for s in rm_seeds}
    tables = []
    for (_, scenario_id), path in result_parts(run_dir).items():
        if scenarios is not None and scenario_id not in scenarios:
            continue
        cols = columns if (columns is not None or not compact) else analysis_columns(path)
        tables += _read_tables(path, rm_seeds, cols, filters)
    return _to_pandas(tables, compact)


def load_d1(run_dir, rm_seeds=None):
    """The D1 table of a saved study (empty frame if D1 wasn't run)."""
    rm_seeds = None if rm_seeds is None else {str(s) for s in rm_seeds}
    root = os.path.join(run_dir, "d1")
    tables = [t for p in (sorted(os.listdir(root)) if os.path.isdir(root) else [])
              for t in _read_tables(os.path.join(root, p), rm_seeds, None, None)]
    legacy = os.path.join(run_dir, "d1.parquet")
    if os.path.exists(legacy):
        tables += _read_tables(legacy, rm_seeds, None, None)
    return _to_pandas(tables)


def load_study(run_dir, rm_seeds=None, scenarios=None, columns=None, filters=None, compact=False):
    """Read back a saved study: {"results", "skips", "d1", "anchors", "report", "metadata"}. The arguments
    restrict the result rows as in load_results; skips and D1 are restricted to the same scenarios."""
    with open(os.path.join(run_dir, "report.json")) as f:
        report = json.load(f)
    parts = result_parts(run_dir)
    skips = read_parquet(os.path.join(run_dir, "skips.parquet"))[0]
    if scenarios is not None:
        skips = skips[skips.scenario_id.isin(scenarios)].reset_index(drop=True)
    return {
        "results": load_results(run_dir, rm_seeds, scenarios, columns, filters, compact),
        "skips": skips,
        "d1": load_d1(run_dir, rm_seeds) if scenarios is None or "D1" in scenarios else pd.DataFrame(),
        "anchors": read_parquet(os.path.join(run_dir, "anchors.parquet"))[0],
        "report": report,
        "metadata": _metadata(next(iter(parts.values()))) if parts else report.get("metadata", {}),
    }
