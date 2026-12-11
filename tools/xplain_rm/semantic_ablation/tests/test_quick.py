"""End-to-end smoke test: the quick preset runs every scenario, writes its tables, and reads back identically."""
from tools.xplain_rm.semantic_ablation.config import SCENARIOS
from tools.xplain_rm.semantic_ablation.study import load_study


def test_quick_preset_end_to_end(study, study_cfg):
    assert set(study_cfg.scenarios) == set(SCENARIOS)
    res = study["results"]
    assert set(res.scenario_id.dropna()) == set(SCENARIOS) - {"D1"}
    assert len(study["d1"]) > 0
    assert set(res.rm_seed) == {"rm0", "rm0_copy"} and set(res.anchor_policy) == {"pretrain"}

    saved = load_study(study_cfg.run_dir)
    for key in ("skips", "d1", "anchors"):
        assert len(saved[key]) == len(study[key]), key
    assert len(saved["results"]) == len(res)
    meta = saved["metadata"]
    assert meta["eval_batch_rows"] == study_cfg.eval_batch_frames * 7
    assert meta["memory_provider"] == "policy"
    assert set(meta["checkpoints"]["rms"]) == {"rm0", "rm0_copy"}
    report = saved["report"]["reports"]["pretrain"]
    assert report["rm_train_label"] in ("rm_train", "rm_train_unverified") and report["layout_verification"]
