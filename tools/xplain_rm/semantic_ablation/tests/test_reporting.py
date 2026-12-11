"""Streamed study IO, resume, and the per-seed analysis / cross-seed aggregation used by run_semantic_ablation.py:
aggregating per-seed files must give what analysing all rows at once gives."""
import dataclasses
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from tools.xplain_rm.semantic_ablation.analysis.contrasts import all_contrast_views
from tools.xplain_rm.semantic_ablation.analysis.summary import summary_table
from tools.xplain_rm.semantic_ablation.plots import curves, figure_data, memory
from tools.xplain_rm.semantic_ablation.reporting import FIGURE_NAMES, aggregate, aggregate_figure, analyze_seed
from tools.xplain_rm.semantic_ablation.study import load_results, run_study, short_edit_id

SEEDS = ["rm0", "rm0_copy"]


@pytest.fixture(scope="module")
def analysed(study, study_cfg):
    tables = {s: analyze_seed(study_cfg.run_dir, s, draw=False, n_boot=20) for s in SEEDS}
    table, pngs = aggregate(study_cfg.run_dir, SEEDS, figures=["A1_key", "D1_obs_memory", "C_toggle_vs_door"], n_boot=20)
    return tables, table, pngs


def test_results_are_partitioned_by_rm_seed(study, study_cfg):
    root = os.path.join(study_cfg.run_dir, "results", "pretrain__A1")
    assert sorted(d for d in os.listdir(root) if d.startswith("rm_seed=")) == ["rm_seed=rm0", "rm_seed=rm0_copy"]
    assert os.path.exists(os.path.join(root, "_DONE.json"))
    one = load_results(study_cfg.run_dir, ["rm0"], ["A1"])
    res = study["results"]
    assert set(one.rm_seed) == {"rm0"} and len(one) == ((res.rm_seed == "rm0") & (res.scenario_id == "A1")).sum()


def test_compact_load_keeps_values_and_shortens_edit_ids(study, study_cfg):
    full = load_results(study_cfg.run_dir, ["rm0"], ["E1"])
    compact = load_results(study_cfg.run_dir, ["rm0"], ["E1"], compact=True,)
    assert "edit_params_json" not in compact and not any(c.startswith("r_logit_") for c in compact)
    assert compact.edit_id.tolist() == [short_edit_id(e) for e in full.edit_id]
    assert (compact.edit_id == "none").sum() == (full.edit_id == "none").sum()
    assert np.array_equal(compact.delta_r.to_numpy(), full.delta_r.to_numpy())
    stale = load_results(study_cfg.run_dir, ["rm0"], ["E1"], filters=[("mem_mode", "=", "stale")])
    assert set(stale.mem_mode) == {"stale"} and len(stale) == (full.mem_mode == "stale").sum()


def test_small_parts_and_resume(study, study_cfg):
    """Rows written in many small parts equal the single-part study; a rerun reads completed scenarios back."""
    cfg = dataclasses.replace(study_cfg, scenarios=("E1",), run_name="resume", part_rows=500)
    first = run_study(cfg, resume=True)
    parts = os.listdir(os.path.join(cfg.run_dir, "results", "pretrain__E1", "rm_seed=rm0"))
    assert len(parts) > 1
    cols = ["rm_seed", "anchor_id", "edit_id", "mem_mode", "action"]
    ref = study["results"][study["results"].scenario_id == "E1"].sort_values(cols).reset_index(drop=True)
    a = first["results"].sort_values(cols).reset_index(drop=True)
    assert a.equals(ref)
    again = run_study(cfg, resume=True)
    assert again["seconds"]["pretrain/E1"] == first["seconds"]["pretrain/E1"]      # read from the marker
    assert again["results"].sort_values(cols).reset_index(drop=True).equals(a)
    assert len(again["skips"]) == len(first["skips"])


def _sorted(frame):
    frame = frame.copy()
    cols = list(frame.columns)
    for c in cols:
        if frame[c].dtype == object or str(frame[c].dtype).startswith("string"):
            frame[c] = frame[c].astype("string")
    return frame.sort_values(cols).reset_index(drop=True)


def _same_figure_data(a, b):
    assert a.kind == b.kind
    x, y = _sorted(a.data), _sorted(b.data)
    assert list(x.columns) == list(y.columns) and len(x) == len(y)
    for c in x.columns:
        if pd.api.types.is_float_dtype(x[c]):
            assert np.allclose(x[c].to_numpy(float), y[c].to_numpy(float), atol=1e-12, equal_nan=True), c
        else:
            assert x[c].astype("string").fillna("<NA>").tolist() == y[c].astype("string").fillna("<NA>").tolist(), c


@pytest.mark.parametrize("name, make", [
    ("A1_key", lambda s: curves.plot_a1(s["results"], "key")),
    ("A4_goal_door", lambda s: curves.plot_a4(s["results"])),
    ("C_toggle_vs_door", lambda s: curves.plot_contrast(all_contrast_views(s["results"])["toggle_vs_door"])),
    ("D1_obs_memory", lambda s: memory.plot_d1(s["d1"])),
    ("D2_stale_retro_gap", lambda s: memory.plot_stale_retro_gap(s["results"])),
])
def test_aggregated_figure_data_equals_all_rows_at_once(study, study_cfg, analysed, name, make):
    with figure_data.collect():
        direct = make(study)
    _same_figure_data(aggregate_figure(study_cfg.run_dir, name, SEEDS), direct)


def test_aggregate_summary_equals_summary_of_all_rows(study, analysed):
    _, table, _ = analysed
    direct = summary_table(study["results"], study["skips"], study["d1"], study["anchors"])
    keys = ["scenario", "scenario_id", "phase", "mem_mode", "seed_split"]
    merged = direct.merge(table, on=keys, how="outer", suffixes=("", "_agg"), indicator=True)
    assert (merged._merge == "both").all()
    for col in ("n_anchors", "n_edits", "n_rm_seeds", "mean_delta_r", "mean_abs_delta_logit", "mean_disagreement",
                "stale_retro_gap_r", "invariance_score_r", "cross_seed_agreement", "d1_memory_effect_r"):
        a, b = merged[col].astype(float).to_numpy(), merged[f"{col}_agg"].astype(float).to_numpy()
        assert np.allclose(a, b, atol=1e-9, equal_nan=True), col


def test_per_seed_outputs_and_aggregate_pngs(study_cfg, analysed):
    tables, _, pngs = analysed
    for seed in SEEDS:
        assert len(tables[seed]) > 0 and os.path.exists(os.path.join(study_cfg.run_dir, "summary", f"{seed}.csv"))
        saved = os.listdir(os.path.join(study_cfg.run_dir, "plot_data", seed))
        assert sorted(f[:-len(".parquet")] for f in saved) == sorted(FIGURE_NAMES)
    assert set(pngs) == {"A1_key", "D1_obs_memory", "C_toggle_vs_door"} and all(os.path.getsize(p) > 0 for p in pngs.values())


def test_figure_data_round_trip_and_redraw(study, tmp_path):
    with figure_data.collect():
        fd = curves.plot_a1(study["results"], "key")
    path = tmp_path / "a1.parquet"
    figure_data.save(fd, str(path))
    back = figure_data.load(str(path))
    _same_figure_data(back, fd)
    assert back.options == fd.options
    plt.close(figure_data.draw(back, n_boot=20))
    with figure_data.collect():
        empty = curves.plot_a1(study["results"], "key", seed_split="no_such_split")
    assert figure_data.combine([empty]).kind in ("empty", "curve")
    plt.close(figure_data.draw(empty))
