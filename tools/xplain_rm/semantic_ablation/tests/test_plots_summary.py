"""Plots and the summary run cleanly on the quick study, including sparse or empty selections."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

from tools.xplain_rm.semantic_ablation.analysis.contrasts import all_contrast_views
from tools.xplain_rm.semantic_ablation.analysis.summary import summary_table, write_summary
from tools.xplain_rm.semantic_ablation.plots import curves, memory, summary


def _plots(study, **kw):
    res, views = study["results"], all_contrast_views(study["results"])
    return [
        lambda: curves.plot_a1(res, "key", **kw), lambda: curves.plot_a1(res, "goal", **kw),
        lambda: curves.plot_a2_forward(res, **kw), lambda: curves.plot_a2_lateral(res, **kw),
        lambda: curves.plot_a3(res, **kw), lambda: curves.plot_a4(res, **kw), lambda: curves.plot_f1(res, **kw),
        lambda: summary.plot_bearing(res, **kw), lambda: summary.plot_e1(res, **kw),
        lambda: summary.plot_e2(res, **kw), lambda: summary.plot_e2(res, scope="object", **kw),
        lambda: summary.plot_f2(res, **kw),
        lambda: memory.plot_mode_overlay(res, **{k: v for k, v in kw.items() if k != "mem_mode"}),
        lambda: memory.plot_stale_retro_gap(res, scale=kw.get("scale", "sigmoid"), seed_split=kw.get("seed_split", "heldout")),
        lambda: memory.plot_d1(study["d1"], scale=kw.get("scale", "sigmoid"), seed_split=kw.get("seed_split", "heldout")),
    ] + [lambda v=v: curves.plot_contrast(v, scale=kw.get("scale", "sigmoid"), seed_split=kw.get("seed_split", "heldout"))
         for v in views.values()] \
      + [lambda v=v: summary.plot_front_cell(v, scale=kw.get("scale", "sigmoid"), seed_split=kw.get("seed_split", "heldout"))
         for v in views.values()]


@pytest.mark.parametrize("kw", [
    {"scale": "sigmoid"}, {"scale": "logit"}, {"scale": "sigmoid", "exclude_saturated": True},
    {"scale": "sigmoid", "seed_split": "rm_train_unverified"},        # sparse: some phases have 0-1 anchors
    {"scale": "logit", "seed_split": "no_such_split"},                  # empty selection
])
def test_every_plot_runs(study, kw):
    extra = {k: v for k, v in kw.items() if k in ("exclude_saturated",)}
    base = {k: v for k, v in kw.items() if k in ("scale", "seed_split")}
    for make in _plots(study, **base, **extra):
        fig = make()
        assert fig is not None
        plt.close(fig)


def test_single_action_selection(study):
    fig = curves.plot_a1(study["results"], "key", action=3)
    plt.close(fig)


def test_summary_table(study, study_cfg, tmp_path):
    table = summary_table(study["results"], study["skips"], study["d1"], study["anchors"])
    for col in ("mean_delta_r", "mean_delta_logit", "stale_retro_gap_r", "invariance_score_r", "cross_seed_agreement",
                "d1_obs_effect_r", "d1_memory_effect_r", "d1_interaction_r", "door_unlocked_anchors"):
        assert col in table.columns, col
    assert any(c.startswith("skip_") for c in table.columns)
    assert {"F1:irrelevant", "F1:confusable", "F2", "D1"} <= set(table.scenario)
    assert set(table.mem_mode.dropna()) <= {"zero", "stale", "retro"}
    assert table[table.scenario.isin(["F1:irrelevant", "F1:confusable", "F2"])].invariance_score_r.notna().any()
    path = write_summary(table, tmp_path / "summary.csv")
    assert path.exists() and path.stat().st_size > 0
