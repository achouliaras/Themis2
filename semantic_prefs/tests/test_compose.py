import json
import os

import pandas as pd
import pytest

from semantic_prefs import compose
from semantic_prefs.behaviours import PAIR_CONTEXTS, PAIR_VARIANTS, pair_clip_index
from semantic_prefs.config import PAIR_INDEX_BASE


def _write_csv(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pd.DataFrame(rows, columns=compose.LABEL_COLUMNS).to_csv(path, index=False)


@pytest.fixture
def test0(tmp_path):
    # The synthetic train pool holds family clips (00-20) and single pair clips (22-49: here br_without and br_with),
    # and single's label file pairs the pair clips only, as make_pairs writes it
    root = tmp_path / "test0"
    for d, names in (("traj_data", ["traj00_00_00", "traj00_00_01", "traj00_00_03"]),
                     ("synth_traj_data", ["traj10_00_00", "traj10_00_01", "traj10_00_22", "traj10_00_23"])):
        os.makedirs(root / d)
        for n in names:
            (root / d / f"{n}.npz").write_bytes(b"x")
    real = tmp_path / "real.csv"
    _write_csv(str(real), [("traj00_00_00__traj00_00_01.mp4", "Left", 0, 0),
                           ("traj00_00_01__traj00_00_00.mp4", "Right", 0, 0),
                           ("traj00_00_03__traj00_00_00.mp4", "Left", 0, 0)])
    _write_csv(str(root / "synth_labels" / "single" / "labels" / "preferences_raw.csv"),
               [("traj10_00_22__traj10_00_23.mp4", "Right", 0, 0)])
    return root, real


def test_pretrain_only_drops_every_pair_with_an_excluded_try(test0):
    root, real = test0
    out = compose.compose_pretrain_only(str(root), real_path=str(real))
    rows = pd.read_csv(out["labels"])
    assert out["rows"] == 2 and not rows["filename"].str.contains("_03").any()
    assert out["exp_group_name"] == "real_pretrain_only" and out["preference_dir"] == str(root)


def test_mix_links_both_pools_and_concatenates_the_labels(test0):
    root, real = test0
    out = compose.compose_mix(str(root), "single", real_path=str(real))
    traj = root / "mix_real_single" / "traj_data"
    assert sorted(os.listdir(traj)) == sorted(os.listdir(root / "traj_data") + os.listdir(root / "synth_traj_data"))
    assert all(os.path.islink(traj / f) and os.path.exists(traj / f) for f in os.listdir(traj))
    rows = pd.read_csv(out["labels"])
    assert len(rows) == 4 and (out["real_rows"], out["synthetic_rows"]) == (3, 1)


def test_mix_links_the_pair_clips_and_their_labels_resolve(test0):
    # A train layout's clips as generate_clips names them: the family clips (00-20), the fast clip (21) and the 14
    # single pairs (22-49), each npz holding its own name; single's label file names one pair per design, with
    # make_pairs' extra columns. The mix links every clip, and each labelled clip resolves to its own npz.
    root, real = test0
    synth = root / "synth_traj_data"
    stem = lambda tt: f"traj10_00_{tt:02d}"
    clips = [stem(tt) for tt in range(PAIR_INDEX_BASE + len(PAIR_VARIANTS))]
    assert clips[-1] == "traj10_00_49"
    for name in clips:
        (synth / f"{name}.npz").write_bytes(name.encode())
    pairs = [(stem(pair_clip_index(c.with_)), stem(pair_clip_index(c.without))) for c in PAIR_CONTEXTS]
    labels = pd.DataFrame(dict(filename=[f"{a}__{b}.mp4" for a, b in pairs], label="Left", iteration=0, round=0,
                               rule="single", type=[c.type for c in PAIR_CONTEXTS]))
    labels.to_csv(root / "synth_labels" / "single" / "labels" / "preferences_raw.csv", index=False)
    out = compose.compose_mix(str(root), "single", real_path=str(real))
    traj = root / "mix_real_single" / "traj_data"
    assert sorted(os.listdir(traj)) == sorted(os.listdir(root / "traj_data") + [f"{n}.npz" for n in clips])
    assert all(os.path.islink(traj / f) and not os.path.isabs(os.readlink(traj / f)) for f in os.listdir(traj))
    assert all((traj / f"{n}.npz").read_bytes() == n.encode() for n in clips)
    assert out["clips"] == 3 + 50 and (out["real_rows"], out["synthetic_rows"]) == (3, 14)
    rows = pd.read_csv(out["labels"])
    assert list(rows.columns) == compose.LABEL_COLUMNS and rows["filename"].tolist()[3:] == labels["filename"].tolist()
    for f in rows["filename"]:
        for name in compose.pair_names(f):
            source = synth if name.startswith("traj10_") else root / "traj_data"
            assert os.path.samefile(traj / f"{name}.npz", source / f"{name}.npz")
    # A labelled pair clip missing from the pool is refused, before the existing mix is touched
    os.remove(synth / f"{pairs[0][0]}.npz")
    with pytest.raises(ValueError, match="not in the synthetic pool"):
        compose.compose_mix(str(root), "single", real_path=str(real), overwrite=True)
    assert len(os.listdir(traj)) == 3 + 50


def test_refusals(test0):
    root, real = test0
    compose.compose_pretrain_only(str(root), real_path=str(real))
    with pytest.raises(FileExistsError):
        compose.compose_pretrain_only(str(root), real_path=str(real))
    compose.compose_pretrain_only(str(root), real_path=str(real), overwrite=True)
    with pytest.raises(ValueError):
        compose.compose_pretrain_only(str(root), name="synth_x", real_path=str(real))
    _write_csv(str(root / "synth_labels" / "single" / "labels" / "preferences_raw.csv"),
               [("traj10_00_23__traj00_00_00.mp4", "Right", 0, 0)])  # a cross-source pair
    with pytest.raises(ValueError):
        compose.compose_mix(str(root), "single", real_path=str(real))


def test_source_and_staleness(test0, capsys):
    # Each composed folder records the label files it was built from (source.json); a mix is stale once its rule's
    # train label file changes or is gone (make_pairs rewrites it, generate_clips --add_single deletes it); a folder
    # composed before source.json existed is compared on its synthetic rows
    root, real = test0
    test0_dir, synth = str(root), compose.synth_label_path(str(root), "single")
    compose.compose_mix(test0_dir, "single", real_path=str(real))
    compose.compose_pretrain_only(test0_dir, real_path=str(real))
    with open(root / "mix_real_single" / "source.json") as f:
        source = json.load(f)
    assert set(source) == {"real", "synthetic"} and source["synthetic"]["path"] == synth
    assert set(json.load(open(root / "real_pretrain_only" / "source.json"))) == {"real"}
    assert compose.check_folder(test0_dir, "mix_real_single") == [] and compose.stale_mixes(test0_dir) == []
    assert compose.main(["check", "mix_real_single", "--test0", test0_dir]) == 0
    _write_csv(synth, [("traj10_00_23__traj10_00_22.mp4", "Left", 0, 0)])
    assert compose.check_folder(test0_dir, "mix_real_single") == [f"{synth} changed since it was composed"]
    assert compose.stale_mixes(test0_dir) == [("mix_real_single", f"{synth} changed since it was composed")]
    assert compose.check_folder(test0_dir, "real_pretrain_only") == []  # no synthetic rows
    assert compose.main(["check", "mix_real_single", "--test0", test0_dir]) == 1
    assert "mix_real_single is stale" in capsys.readouterr().out
    os.remove(synth)
    assert compose.check_folder(test0_dir, "mix_real_single") == [f"its synthetic label file {synth} is gone"]
    # A mix composed before source.json: current while its synthetic rows are the rule file's, stale otherwise
    os.remove(root / "mix_real_single" / "source.json")
    _write_csv(synth, [("traj10_00_22__traj10_00_23.mp4", "Right", 0, 0)])
    assert compose.check_folder(test0_dir, "mix_real_single") == []
    _write_csv(synth, [("traj10_00_23__traj10_00_22.mp4", "Left", 0, 0)])
    assert compose.check_folder(test0_dir, "mix_real_single") == [
        f"composed before source.json existed, and its synthetic rows differ from {synth}"]
    missing = os.path.join(test0_dir, "missing", "labels", "preferences_raw.csv")
    assert compose.check_folder(test0_dir, "missing") == [f"{missing} not found"]
    with pytest.raises(SystemExit):
        compose.main(["check", "--test0", test0_dir])  # the folder's name is needed
