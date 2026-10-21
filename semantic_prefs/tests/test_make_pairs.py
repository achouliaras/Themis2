"""make_pairs end to end on a quick pool generated in tmp_path (2 memory seeds x 1 layout per split, all 21 variants
and the 14 single pairs of each layout, no videos): the label files at SPEC.md's paths, their sizes, the clips they
pair (single the pair clips, the others the tree clips) and the report; refusal unless overwritten, which replaces
only make_pairs' outputs; identical files from the same config; nothing written when a quota can't be met or the pools
have no pair clips; the checks pass, and catch tampered files; the CLI."""
import json
import os
import shutil

import pandas as pd
import pytest

from semantic_prefs.annotator import MILESTONES, PENALTIES
from semantic_prefs.behaviours import CONTRAST_TYPES
from semantic_prefs.config import Config
from semantic_prefs.env import SPLITS
from semantic_prefs.generate_clips import Refused, generate
from semantic_prefs.make_pairs import check_pairs, main, make_pairs, pairs_config
from semantic_prefs.pairing import (LABEL_DIRS, OUTPUTS, PAIR_COLUMNS, REPORT_JSON, QuotaError, clip_infos,
                                    label_path, make_pair, pair_row, read_labels)
from semantic_prefs.writer import CLIPS_CSV, DATASET_JSON, aggregate_dir, read_clips_csv

pytestmark = pytest.mark.skipif(not all(os.path.isfile(Config().checkpoint_path(s)) for s in (0, 1)),
                                reason="needs the group C pretraining checkpoints")
# single: 1 pair per type on train, and on test every pair of the 2 layouts (14 each); all: the 21 tree clips' pairs
SIZES = dict(train=dict(single=10, arbitrary=10, arbitrary_matched=10, all=420),
             test=dict(single=28, arbitrary=28, arbitrary_matched=28, all=420))


@pytest.fixture(scope="module")
def pools(tmp_path_factory):
    root = tmp_path_factory.mktemp("pools") / "AEGIS_C_group"
    root.mkdir()
    generate(Config.from_preset("quick", group_root=str(root), videos=False), check_sample=2, log=None)
    return root


def copy_of(pools, folder):
    root = folder / "AEGIS_C_group"
    shutil.copytree(pools, root, symlinks=True)
    return root


def tree(root):
    """{relative path: bytes} of the files in test/0 (videos and data folders excluded)."""
    agg, out = aggregate_dir(str(root)), {}
    for base, _, files in os.walk(agg):
        for name in files:
            if name.endswith((".csv", ".json", ".txt")):
                with open(os.path.join(base, name), "rb") as f:
                    out[os.path.relpath(os.path.join(base, name), agg)] = f.read()
    return out


def labels_only(files):
    return {k: v for k, v in files.items() if k.startswith(tuple(LABEL_DIRS.values()))}


def stems(filename):
    """The two clip stems of a label file's <A>__<B>.mp4."""
    return filename[:-len(".mp4")].split("__")


def clip_index(stem):
    """TT of traj{RR}_{EE}_{TT}."""
    return int(stem.rsplit("_", 1)[1])


def test_outputs_and_report(pools, tmp_path):
    root = copy_of(pools, tmp_path)
    cfg, agg = pairs_config(str(root)), aggregate_dir(str(root))
    before = tree(root)
    report = make_pairs(cfg, log=None)
    for split, rules in SIZES.items():
        for rule, n in rules.items():
            path = label_path(cfg.group_dir, split, rule)
            assert path == os.path.join(agg, LABEL_DIRS[split], rule, "labels", "preferences_raw.csv")
            df = read_labels(path)
            assert tuple(df.columns) == PAIR_COLUMNS and len(df) == n and set(df.rule) == {rule}
            assert report["files"][split][rule] == path and report["rules"][split][rule]["pairs"] == n
    assert report["check_failures"] == [] and len(report["checks"]) == 18
    assert all(r.get("status") == "pass" for r in report["checks"].values())
    # single pairs the single pair clips only (TT 22-49), the other rules the tree clips only (TT 00-20). A single
    # pair: equal lengths, its two clips' steps shared up to their branch step b; Equal exactly for the 3 control
    # designs (on test, both layouts' controls)
    for split, rules in SIZES.items():
        table = read_clips_csv(os.path.join(agg, CLIPS_CSV[split]))
        branch = dict(zip(table.file, table.branch_step))
        for rule in rules:
            df = read_labels(label_path(cfg.group_dir, split, rule))
            tt = {clip_index(s) for name in df.filename for s in stems(name)}
            assert tt <= (set(range(22, 50)) if rule == "single" else set(range(21))), (split, rule, sorted(tt))
        df = read_labels(label_path(cfg.group_dir, split, "single"))
        assert df.length_tied.all() and set(df.category) <= {"SF", "FF"} and set(df.type) == set(CONTRAST_TYPES)
        assert df.shared_prefix.tolist() == [branch[a] for a, _ in map(stems, df.filename)] == \
            [branch[b] for _, b in map(stems, df.filename)]
        assert (df.label == "Equal").tolist() == df.control_pair.tolist()
        if split == "test":
            assert df.control_pair.sum() == 6 and set(df.variant_a[df.control_pair]) <= {
                f"{c}_{role}" for c in ("dk_control", "cd_control", "b1_control") for role in ("with", "without")}
    # the pools section holds the tree clips, the single_pools section the pairs
    assert (report["pools"]["test"]["clips"], report["single_pools"]["test"]["pairs"]) == (42, 28)
    with open(os.path.join(agg, REPORT_JSON)) as f:
        saved = json.load(f)
    assert saved == json.loads(json.dumps(report)) and Config(**saved["config"]) == cfg
    assert {"pools", "candidates", "rules", "baselines", "targets", "single_pools", "dataset", "git",
            "seconds"} <= set(saved)
    after = tree(root)
    assert {k: v for k, v in after.items() if k in before} == before  # the clips CSVs and dataset JSON untouched
    assert sorted(set(after) - set(before)) == sorted([REPORT_JSON] + [
        os.path.join(LABEL_DIRS[split], rule, "labels", "preferences_raw.csv") for split in SIZES
        for rule in SIZES[split]])


def test_refusal_overwrite_and_reproducibility(pools, tmp_path):
    root = copy_of(pools, tmp_path / "a")
    cfg, agg = pairs_config(str(root)), aggregate_dir(str(root))
    make_pairs(cfg, log=None)
    files = labels_only(tree(root))
    with pytest.raises(Refused, match="--overwrite"):
        make_pairs(cfg, log=None)
    with open(os.path.join(agg, "synth_notes.txt"), "w") as f:
        f.write("kept")
    make_pairs(cfg, overwrite=True, log=None)
    assert labels_only(tree(root)) == files  # the same config gives identical label files
    other = copy_of(pools, tmp_path / "b")
    make_pairs(pairs_config(str(other)), log=None)
    assert labels_only(tree(other)) == files
    # A subset of the rules: the other rules' old files go too, and nothing outside make_pairs' outputs
    make_pairs(pairs_config(str(root), rules=["single"]), overwrite=True, log=None)
    assert os.listdir(os.path.join(agg, LABEL_DIRS["train"])) == os.listdir(os.path.join(agg, LABEL_DIRS["test"])) \
        == ["single"]
    assert open(os.path.join(agg, "synth_notes.txt")).read() == "kept"
    assert all(os.path.isfile(os.path.join(agg, name)) for name in (DATASET_JSON, *CLIPS_CSV.values()))


def test_quota_failure_writes_nothing(pools, tmp_path):
    root = copy_of(pools, tmp_path)
    agg = aggregate_dir(str(root))
    too_many = pairs_config(str(root), train_pairs_per_rule=30)  # 3 pairs per type from 2 layouts
    with pytest.raises(QuotaError, match="type br needs 3 pairs"):
        make_pairs(too_many, log=None)
    assert not any(os.path.lexists(os.path.join(agg, name)) for name in OUTPUTS)
    make_pairs(pairs_config(str(root)), log=None)
    files = tree(root)
    with pytest.raises(QuotaError):
        make_pairs(too_many, overwrite=True, log=None)
    assert tree(root) == files  # existing outputs are kept
    # A dataset made before the single pair clips (their rows cut from the clips CSVs): refused, naming --add_single,
    # and nothing written (the CLI exits with the message)
    old = copy_of(pools, tmp_path / "old")
    for split in SPLITS:
        csv = os.path.join(aggregate_dir(str(old)), CLIPS_CSV[split])
        clips = pd.read_csv(csv, dtype=str, keep_default_na=False)
        clips[clips.clip_index.astype(int) < 22].to_csv(csv, index=False)
    hint = r"train: the pool has no single pair clips .*python3 -m semantic_prefs.generate_clips --add_single"
    with pytest.raises(QuotaError, match=hint):
        make_pairs(pairs_config(str(old)), log=None)
    assert not any(os.path.lexists(os.path.join(aggregate_dir(str(old)), name)) for name in OUTPUTS)
    with pytest.raises(SystemExit, match="make_pairs: " + hint):
        main(["--group_root", str(old)])


def test_checks_catch_tampering(pools, tmp_path):
    root = copy_of(pools, tmp_path)
    cfg = pairs_config(str(root))
    make_pairs(cfg, log=None)

    def edit(split, rule, column, value, row=0):
        path = label_path(cfg.group_dir, split, rule)
        df = read_labels(path)
        df.loc[row, column] = value
        df.to_csv(path, index=False)
        return df

    df = read_labels(label_path(cfg.group_dir, "train", "single"))
    edit("train", "single", "label", {"Left": "Right", "Right": "Left"}[df.label[0]])  # a flipped label
    edit("train", "arbitrary_matched", "label", "left")                               # a label the trainer can't map
    edit("test", "arbitrary", "filename", "traj20_00_00__traj21_00_01.mp4")             # across layouts
    edit("test", "all", "filename", "traj10_00_00__traj10_00_01.mp4")                   # clips of the train pool
    path = label_path(cfg.group_dir, "train", "all")
    read_labels(path).iloc[1:].to_csv(path, index=False)                                # a pair missing from all
    path = label_path(cfg.group_dir, "train", "arbitrary")
    df = read_labels(path)
    pd.concat([df, df.iloc[[0]]]).to_csv(path, index=False)                             # a pair written twice
    df = edit("test", "arbitrary_matched", "reason", "equal")                           # a wrong reason
    edit("test", "arbitrary_matched", "shared_prefix", df.shared_prefix[1] + 1, row=1)  # a wrong diagnostic
    results, failures = check_pairs(cfg, log=None)
    assert {line.split(":")[0] for line in failures} == {"train/single", "train/arbitrary",
                                                          "train/arbitrary_matched", "train/arbitrary_matched/loader",
                                                          "train/all", "test/arbitrary", "test/arbitrary_matched",
                                                          "test/all", "test/all/loader"}
    assert any("recomputed" in p for p in results["train/single"]["problems"])
    assert any("written twice" in p for p in results["train/arbitrary"]["problems"])
    assert any("(equal), recomputed" in p for p in results["test/arbitrary_matched"]["problems"])
    assert any("columns ['shared_prefix'] differ" in p for p in results["test/arbitrary_matched"]["problems"])
    assert any("crosses layouts" in p for p in results["test/arbitrary"]["problems"])
    assert any("other pool" in p for p in results["test/all"]["problems"])
    assert results["train/all"]["problems"] == ["419 pairs, not the 420 within-layout pairs"]
    assert results["test/single"]["status"] == results["train/clips"]["status"] == "pass"
    # Test pair clips whose key is picked up twice (kp_root), or whose length the clips CSV changes (e2: the pair's
    # lengths differ): their single pairs no longer meet the acceptance rule
    csv = os.path.join(aggregate_dir(cfg.group_dir), CLIPS_CSV["test"])
    clips = pd.read_csv(csv, dtype=str, keep_default_na=False)
    clips.loc[clips.variant == "kp_root_with", "count_key_picked"] = "2"
    longer = clips.variant == "e2_without"
    clips.loc[longer, "length"] = (clips.length[longer].astype(int) + 1).astype(str)
    clips.to_csv(csv, index=False)
    results, _ = check_pairs(cfg, log=None)
    assert results["test/clips"]["status"] == "pass"  # scores count each event once
    problems = results["test/single"]["problems"]
    assert sum("fails the acceptance rule of kp" in p for p in problems) == 2  # both layouts
    assert sum("fails the acceptance rule of e2" in p for p in problems) == 2
    assert sum("'length_tied'] differ from the clips CSV's" in p for p in problems) == 2
    assert "28 pairs, not the 24 accepted pairs" in problems
    # A clips CSV score the event counts don't give: the pool check fails, and so do the labels of its pairs
    csv = os.path.join(aggregate_dir(cfg.group_dir), CLIPS_CSV["train"])
    clips = pd.read_csv(csv, dtype=str, keep_default_na=False)
    clips.loc[clips.variant == "stop0", "score"] = "3"
    clips.to_csv(csv, index=False)
    assert (read_clips_csv(csv).variant == "stop0").sum() == 2
    _, failures = check_pairs(cfg, log=None)
    failed = {line.split(":")[0] for line in failures}
    assert {"train/clips", "train/all"} <= failed and "test/clips" not in failed


def test_checks_keep_each_rule_on_its_clips(pools, tmp_path):
    """single pairs the single pair clips only, and the other rules the tree clips only: the checks fail a single pair
    swapped for the tree clips of the old single's contrast (stop0/stop1_ball, every column recomputed), a single
    file naming a tree clip and an all file naming a pair clip ("not in the pool"), and two designs' clips paired."""
    root = copy_of(pools, tmp_path)
    cfg = pairs_config(str(root))
    make_pairs(cfg, log=None)
    agg = aggregate_dir(cfg.group_dir)
    pool = {split: {c.file: c for c in clip_infos(read_clips_csv(os.path.join(agg, CLIPS_CSV[split])), cfg.points)}
            for split in SPLITS}

    def rows_of(split, rule):
        """The label file's rows, and {variant: clip} of the layout of its first row."""
        rows = read_labels(label_path(cfg.group_dir, split, rule)).to_dict("records")
        return rows, layout_of(split, rows[0])

    def layout_of(split, row):
        layout = pool[split][stems(row["filename"])[0]].layout
        return {c.variant: c for c in pool[split].values() if c.layout == layout}

    def write(split, rule, rows):
        pd.DataFrame(rows, columns=list(PAIR_COLUMNS)).to_csv(label_path(cfg.group_dir, split, rule), index=False)

    rows, _ = rows_of("train", "single")
    br, ad = (next(i for i, r in enumerate(rows) if r["type"] == t) for t in ("br", "ad"))
    v, w = layout_of("train", rows[br]), layout_of("train", rows[ad])
    rows[br] = pair_row("single", make_pair(v["stop0"], v["stop1_ball"], "br"))  # the old single's br contrast
    rows[ad] = pair_row("single", make_pair(w["ad_without"], w["e2_with"], "ad"))  # two designs' pair clips
    tree_pair, mixed = rows[br]["filename"], rows[ad]["filename"]
    write("train", "single", rows)
    rows, v = rows_of("test", "single")
    rows[0]["filename"] = tree_clip = f"{stems(rows[0]['filename'])[0]}__{v['stop0'].file}.mp4"  # B: a tree clip
    write("test", "single", rows)
    rows, v = rows_of("test", "all")
    rows[0]["filename"] = pair_clip = f"{stems(rows[0]['filename'])[0]}__{v['br_with'].file}.mp4"  # B: a pair clip
    write("test", "all", rows)
    results, failures = check_pairs(cfg, log=None)
    # every loader passes; arbitrary and arbitrary_matched fail on the size (and mix) of the single pairs read
    assert {line.split(":")[0] for line in failures} == {f"{split}/{rule}" for split in SPLITS for rule in (
        "single", "arbitrary", "arbitrary_matched")} | {"test/all"}
    for split, n in (("train", 10), ("test", 28)):
        assert results[f"{split}/arbitrary"]["problems"] == [f"{n} pairs, single has {n - 1}"]
        assert results[f"{split}/arbitrary_matched"]["problems"][-1] == f"{n} pairs, single has {n - 1}"
    train = results["train/single"]["problems"]
    assert f"{tree_pair}: a clip not in the pool" in train and f"{mixed[:-4]}: not a ad contrast" in train
    assert any(p.startswith("pairs per type") for p in train)  # the tree pair no longer counts for br
    assert results["test/single"]["problems"] == [f"{tree_clip}: a clip not in the pool",
                                                  "27 pairs, not the 28 accepted pairs"]
    assert results["test/all"]["problems"] == [f"{pair_clip}: a clip not in the pool",
                                               "419 pairs, not the 420 within-layout pairs"]


def test_decimal_point_system(tmp_path):
    """A decimal point system end to end (the spec allows other point systems): unrounded, stop1_ball's and
    cd_stop's scores differ in the 17th digit; rounded at the source they tie and their pairs are Equal, and every
    label file passes the checks (the label CSVs read back exactly)."""
    points = {**{e: 0.1 for e in MILESTONES}, "reached_goal": 1.0, **{e: -0.3 for e in PENALTIES}}
    root = tmp_path / "AEGIS_C_group"
    root.mkdir()
    generate(Config.from_preset("quick", group_root=str(root), videos=False, points=points), check_sample=2, log=None)
    report = make_pairs(pairs_config(str(root)), log=None)
    assert report["check_failures"] == [] and all(r.get("status") == "pass" for r in report["checks"].values())
    df = read_labels(label_path(str(root), "test", "all"))
    tied = df[[{a, b} == {"stop1_ball", "cd_stop"} for a, b in zip(df.variant_a, df.variant_b)]]
    assert len(tied) == 2 and set(tied.label) == {"Equal"} and set(tied.score_a) == {0.1} == set(tied.score_b)
    assert report["pools"]["test"]["scores"]["failure"].keys() >= {0.1, 0.2}


def test_cli(pools, tmp_path, capsys):
    root = copy_of(pools, tmp_path)
    agg = aggregate_dir(str(root))
    main(["--group_root", str(root), 'rules=["single", "all"]'])
    out = capsys.readouterr().out
    assert "pairs per rule: train 10, test every accepted single pair" in out
    assert "train candidates: single br 2, kp 4, ad 2, do 2, e2 2, rg 2, pb 2, dk 4, cd 4, b1 4 (0 generated pairs " \
           "rejected)" in out and "shortcut baselines" in out
    assert "train single pairs: 28 (56 clips" in out and "test single pairs: 28 (56 clips" in out
    assert out.rstrip().endswith("all checks passed") and "checks: 10 of 10 passed" in out
    assert sorted(os.listdir(os.path.join(agg, LABEL_DIRS["test"]))) == ["all", "single"]
    main(["--check_only", "--group_root", str(root)])
    assert capsys.readouterr().out.rstrip().endswith("all checks passed")
    with pytest.raises(SystemExit, match="--overwrite"):
        main(["--group_root", str(root)])
    with pytest.raises(SystemExit, match="type br needs 3 pairs"):
        main(["--group_root", str(root), "--overwrite", "train_pairs_per_rule=30"])
    with pytest.raises(SystemExit, match="generate the clip pools first"):
        main(["--group_root", str(tmp_path / "empty")])
    for argv in (["--group_root", str(root), "fps=4"], ["--group_root", str(root), "no_such_field=1"],
                 ["--check_only", "--group_root", str(root), 'rules=["all"]']):
        with pytest.raises(SystemExit) as e:
            main(argv)
        assert e.value.code == 2  # argparse's usage error
    # A failing check: the files and report are written, the exit code is 1
    csv = os.path.join(agg, CLIPS_CSV["test"])
    clips = pd.read_csv(csv, dtype=str, keep_default_na=False)
    clips.loc[0, "score"] = "4"
    clips.to_csv(csv, index=False)
    with pytest.raises(SystemExit) as e:
        main(["--group_root", str(root), "--overwrite"])
    assert e.value.code == 1 and "CHECKS FAILED" in capsys.readouterr().out
    assert os.path.isfile(os.path.join(agg, REPORT_JSON))
