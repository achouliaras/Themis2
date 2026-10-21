"""generate_clips --add_single (the single rule's pair clips, clip indices 22-49, added to a dataset made before them)
and the single check (_check_single), end to end on the quick preset (2 memory seeds x 1 layout per split, all 21
variants and the 14 pairs of each layout, videos on):

- a dataset whose pair clips are removed (their files, the clips CSV rows after the bytes recorded before them and the
  single_pairs record: a dataset made before them, its label outputs kept) is refused by make_pairs (no pair clips)
  and by add_single without --overwrite (its label outputs); add_single --overwrite gives the npz, videos and clips
  CSVs of a new dataset byte for byte, keeps every other pre-existing file and the dataset JSON's fields, deletes the
  make_pairs outputs, and make_pairs then writes the new dataset's label files;
- refusal when any of pair clip files, their CSV rows, their record or make_pairs outputs exist; --overwrite on a
  dataset with pair clips replaces them with the same bytes and deletes every make_pairs output;
- _check_single catches a pair npz whose action before the branch step differs, a missing pair or clip, and a record
  that disagrees with the pool;
- the CSV cut of --overwrite is refused, and nothing changes, when other clips' rows follow the pair rows (fast clips
  added after them, in one CSV or both);
- the proof that every pre-existing output is unchanged (_unchanged) reports each kind of change;
- the CLI: --add_single on a dataset whose fast clips were added before its pair clips (rows family, fast, pair, as
  the default dataset's), --add_fast --overwrite then refused, the mutual exclusion with --add_fast and the other
  argument errors, a failed check (exit status 1), the rerun with --overwrite (the same bytes), --check_only and
  make_pairs on the result (the label files of a new dataset with fast clips, whose rows are family, pair, fast)."""
import copy
import json
import os
import shutil

import numpy as np
import pandas as pd
import pytest

from semantic_prefs import generate_clips
from semantic_prefs.behaviours import PAIR_VARIANTS
from semantic_prefs.config import ALL_RULES, PAIR_INDEX_BASE, RULES, Config
from semantic_prefs.env import SPLITS, make_env
from semantic_prefs.generate_clips import (Refused, _check_single, _truncate_kind, _unchanged, add_fast, add_single,
                                           check_outputs, generate, main, recorded_config)
from semantic_prefs.make_pairs import make_pairs, pairs_config
from semantic_prefs.pairing import LABEL_DIRS, REPORT_JSON, QuotaError, clip_kind, label_path
from semantic_prefs.writer import (CLIPS_CSV, DATA_DIRS, DATASET_JSON, FAST_RECORD, SINGLE_RECORD, aggregate_dir,
                                   output_files, output_hashes, read_clips_csv, read_npz, seed_dir, sha256_of,
                                   truncate_clips_csv, write_json)

pytestmark = pytest.mark.skipif(not all(os.path.isfile(Config().checkpoint_path(s)) for s in (0, 1)),
                                reason="needs the group C pretraining checkpoints")
AGG = os.path.join("test", "0")
LABEL_OUTPUTS = [os.path.join(AGG, name) for name in (LABEL_DIRS["train"], LABEL_DIRS["test"], REPORT_JSON)]
N_PAIR_FILES = 2 * 56 * 2 * 2  # pools x pair clips x (npz, mp4) x (seed folder, test/0)


def quick(root, **overrides):
    return Config.from_preset("quick", group_root=str(root), **overrides)


def pair_files(root):
    """The pair clips' npz and mp4 files under `root` (seed folders and test/0), relative to it."""
    return [rel for rel in output_files(str(root)) if rel.endswith((".npz", ".mp4"))
            and int(os.path.splitext(rel)[0][-2:]) >= PAIR_INDEX_BASE]


def read_record(root):
    with open(os.path.join(aggregate_dir(str(root)), DATASET_JSON)) as f:
        return json.load(f)


def clips_and_csvs(hashes):
    """{relative path: sha256} of the npz, videos and clips CSVs (no dataset JSON or make_pairs output)."""
    return {rel: d for rel, d in hashes.items() if rel.endswith((".npz", ".mp4")) or os.path.basename(rel) in
            CLIPS_CSV.values()}


def kinds(path):
    """The clip kind (pairing.clip_kind) of every row of a clips CSV, in file order."""
    return [clip_kind(row) for row in read_clips_csv(path).itertuples()]


def remove_pairs(root):
    """Make the dataset under `root` one from before the pair clips: delete their files, cut the clips CSVs back to the
    bytes recorded before the pair rows, drop the single_pairs record and the config's single_branch (a field added
    with them). Returns the removed record."""
    record = read_record(root)
    single = record.pop(SINGLE_RECORD)
    for rel in pair_files(root):
        os.remove(os.path.join(str(root), rel))
    for split in SPLITS:
        truncate_clips_csv(os.path.join(aggregate_dir(str(root)), CLIPS_CSV[split]), single["clips_csv_before"][split])
    del record["config"]["single_branch"]
    write_json(os.path.join(aggregate_dir(str(root)), DATASET_JSON), record)
    return single


def remove(path):
    if os.path.isdir(path):
        shutil.rmtree(path)
    else:
        os.remove(path)


@pytest.fixture(scope="module")
def fresh(tmp_path_factory):
    """A new quick dataset (with its pair clips) and its label files."""
    root = tmp_path_factory.mktemp("fresh") / "AEGIS_C_group"
    root.mkdir()
    generate(quick(root), check_sample=2, log=None)
    make_pairs(pairs_config(str(root)), log=None)
    return root


@pytest.fixture(scope="module")
def pre(fresh, tmp_path_factory):
    """A copy of `fresh` as a dataset made before the pair clips (remove_pairs), with its label outputs."""
    root = tmp_path_factory.mktemp("pre") / "AEGIS_C_group"
    shutil.copytree(fresh, root)
    remove_pairs(root)
    return root


@pytest.fixture(scope="module")
def added(pre, tmp_path_factory):
    """A copy of `pre` with the pair clips added (--overwrite, for its label outputs): (root, hashes before, the
    dataset JSON before, the single_pairs record, the log)."""
    root = tmp_path_factory.mktemp("added") / "AEGIS_C_group"
    shutil.copytree(pre, root)
    before, original, lines = output_hashes(str(root)), read_record(root), []
    record = add_single(str(root), overwrite=True, log=lines.append)
    return root, before, original, record, lines


# --- a dataset made before the pair clips ---------------------------------------------------------------------------
def test_a_dataset_without_pair_clips(fresh, pre, tmp_path):
    """The simulated dataset: the new dataset's family files and rows, its label outputs, no pair clip or record;
    make_pairs can't build single on it (nothing written or deleted) and names --add_single; add_single without
    --overwrite refuses it for its label outputs, changing nothing."""
    pairs = set(pair_files(fresh))
    assert len(pairs) == N_PAIR_FILES and not pair_files(pre)
    new, old = output_hashes(str(fresh)), output_hashes(str(pre))
    same = lambda hashes: {rel: d for rel, d in hashes.items() if rel not in pairs
                           and os.path.basename(rel) not in list(CLIPS_CSV.values()) + [DATASET_JSON]}
    assert same(old) == same(new)
    for split in SPLITS:
        path = os.path.join(aggregate_dir(str(pre)), CLIPS_CSV[split])
        assert kinds(path) == ["tree"] * 42
        df, df_new = read_clips_csv(path), read_clips_csv(os.path.join(aggregate_dir(str(fresh)), CLIPS_CSV[split]))
        assert df.equals(df_new[df_new.clip_index < PAIR_INDEX_BASE])
    record = read_record(pre)
    assert SINGLE_RECORD not in record and "single_branch" not in record["config"]
    assert recorded_config(str(pre)).single_branch == "uniform"  # the default for a config without the field
    root = tmp_path / "AEGIS_C_group"
    shutil.copytree(pre, root)
    with pytest.raises(QuotaError, match="no single pair clips.*--add_single"):
        make_pairs(pairs_config(str(root)), overwrite=True, log=None)
    with pytest.raises(Refused, match=r"\(0 pair clip files, 0 CSV rows, 3 make_pairs outputs\); pass --overwrite"):
        add_single(str(root), log=None)
    assert output_hashes(str(root)) == old


def test_add_single_equals_a_new_dataset(fresh, added):
    """add_single --overwrite on the dataset made before the pair clips: the new dataset's npz, videos and clips CSVs,
    the label outputs deleted, every other file kept; the record's checks pass; synth_dataset.json keeps its fields and
    gets the single_pairs record, whose pairs are the new dataset's."""
    root, before, original, record, lines = added
    after = output_hashes(str(root))
    # npz, videos and clips CSVs byte-identical to the new dataset's: the CSVs' family rows kept, the pair rows
    # appended
    assert clips_and_csvs(after) == clips_and_csvs(output_hashes(str(fresh)))
    assert set(after) - set(before) == set(pair_files(root)) and len(pair_files(root)) == N_PAIR_FILES
    # The label outputs deleted (built from the old pools: single changes, arbitrary and arbitrary_matched take its
    # size and mix); every other pre-existing file byte-identical, the CSVs and the dataset JSON aside
    labels = {rel for rel in before if rel.startswith(tuple(LABEL_OUTPUTS))}
    assert len(labels) == 4 * 2 + 1 and not labels & set(after)
    changed = {rel for rel in set(before) - labels if after[rel] != before[rel]}
    assert changed == {os.path.join(AGG, name) for name in list(CLIPS_CSV.values()) + [DATASET_JSON]}
    for split in SPLITS:
        b = record["clips_csv_before"][split]
        path = os.path.join(aggregate_dir(str(root)), CLIPS_CSV[split])
        assert b["sha256"] == before[os.path.join(AGG, CLIPS_CSV[split])] and sha256_of(path, b["bytes"]) == b["sha256"]
        assert kinds(path) == ["tree"] * 42 + ["pair"] * 56
    assert record["removed_label_outputs"] == LABEL_OUTPUTS
    assert any("rerun python3 -m semantic_prefs.make_pairs" in line for line in lines)
    # The checks: every new clip in the per-clip checks, the whole pools in the others
    assert record["check_failures"] == [] and all(r.get("status") == "pass" for r in record["checks"].values())
    assert record["checks"]["preexisting_unchanged"] == dict(
        status="pass", files=len(before), unchanged=len(before) - len(labels), appended_csvs=2,
        new_pair_files=N_PAIR_FILES, removed_label_outputs=len(labels))
    assert record["checks"]["train/sample"]["clips"] == 56 and record["checks"]["test/single"]["pairs"] == 28
    assert record["checks"]["train/files"]["clips"] == 42 + 56 and "train/fast" not in record["checks"]
    # synth_dataset.json: every original field kept, the record added; its pairs are the new dataset's
    now = read_record(root)
    assert {k: now[k] for k in original} == original and set(now) == set(original) | {SINGLE_RECORD}
    assert now[SINGLE_RECORD] == json.loads(json.dumps(record))
    assert record["mode"] == "added to an existing dataset (generate_clips --add_single)"
    new = read_record(fresh)[SINGLE_RECORD]
    for key in ("clip_indices", "contexts", "branch", "near_miss_p", "definition", "rng", "counts", "clips_csv_before",
                "checkpoints", "torch_threads", "cpu"):
        assert record[key] == new[key], key
    timeless = lambda layouts: {s: [{k: v for k, v in r.items() if k != "seconds"} for r in rs]
                                for s, rs in layouts.items()}
    assert timeless(record["layouts"]) == timeless(new["layouts"])


def test_make_pairs_after_add_single(fresh, added, tmp_path):
    """make_pairs on the dataset with the added pair clips writes the new dataset's label files byte for byte, its
    checks pass, and so do the whole clip checks."""
    root = tmp_path / "AEGIS_C_group"
    shutil.copytree(added[0], root)
    report = make_pairs(pairs_config(str(root)), log=None)
    assert report["check_failures"] == [] and report["rules"]["test"]["single"]["pairs"] == 28
    for split in SPLITS:
        for rule in RULES:
            assert sha256_of(label_path(str(root), split, rule)) == sha256_of(label_path(str(fresh), split, rule))
    results, failures = check_outputs(recorded_config(str(root)), sample=3, log=None)
    assert failures == [] and results["train/single"]["pairs"] == results["test/single"]["pairs"] == 28


# --- refusal and --overwrite ----------------------------------------------------------------------------------------
def test_add_single_refusal(fresh, pre, tmp_path):
    """Refused without --overwrite if any of these exist: make_pairs outputs, a pair clip file, pair rows in the clips
    CSVs, the single_pairs record. Nothing changes."""
    root = tmp_path / "AEGIS_C_group"
    shutil.copytree(pre, root)
    group, agg = str(root), aggregate_dir(str(root))
    for rel in LABEL_OUTPUTS:
        remove(os.path.join(group, rel))
    hashes = output_hashes(group)
    stray = pair_files(fresh)[0]
    os.makedirs(os.path.dirname(os.path.join(group, stray)), exist_ok=True)
    shutil.copyfile(os.path.join(str(fresh), stray), os.path.join(group, stray))
    with pytest.raises(Refused, match=r"\(1 pair clip files, 0 CSV rows, 0 make_pairs outputs\)"):
        add_single(group, log=None)
    os.remove(os.path.join(group, stray))
    for split in SPLITS:  # the new dataset's CSVs: its pair rows
        shutil.copyfile(os.path.join(aggregate_dir(str(fresh)), CLIPS_CSV[split]), os.path.join(agg, CLIPS_CSV[split]))
    with pytest.raises(Refused, match=r"\(0 pair clip files, 112 CSV rows, 0 make_pairs outputs\)"):
        add_single(group, log=None)
    for split in SPLITS:
        shutil.copyfile(os.path.join(aggregate_dir(str(pre)), CLIPS_CSV[split]), os.path.join(agg, CLIPS_CSV[split]))
    record = read_record(root)
    write_json(os.path.join(agg, DATASET_JSON), dict(record, **{SINGLE_RECORD: read_record(fresh)[SINGLE_RECORD]}))
    with pytest.raises(Refused, match=r"\(0 pair clip files, 0 CSV rows, recorded, 0 make_pairs outputs\)"):
        add_single(group, log=None)
    write_json(os.path.join(agg, DATASET_JSON), record)
    assert output_hashes(group) == hashes
    with pytest.raises(Refused, match="not found"):
        add_single(str(tmp_path / "missing"), log=None)


def test_add_single_overwrite(fresh, tmp_path):
    """--overwrite on a dataset with pair clips and label files: refused without it; with it the pair clips are cut and
    regenerated (the same bytes: the same code and RNG) and every make_pairs output is deleted; then refused again,
    for the pair clips."""
    root = tmp_path / "AEGIS_C_group"
    shutil.copytree(fresh, root)
    group = str(root)
    with pytest.raises(Refused, match=r"\(448 pair clip files, 112 CSV rows, recorded, 3 make_pairs outputs\)"):
        add_single(group, log=None)
    before, lines = output_hashes(group), []
    record = add_single(group, overwrite=True, log=lines.append)
    after = output_hashes(group)
    labels = {rel for rel in before if rel.startswith(tuple(LABEL_OUTPUTS))}
    assert len(labels) == 9 and set(after) == set(before) - labels
    assert {rel for rel in after if after[rel] != before[rel]} == {os.path.join(AGG, DATASET_JSON)}
    assert record["removed_label_outputs"] == LABEL_OUTPUTS and record["check_failures"] == []
    assert record["checks"]["preexisting_unchanged"] == dict(
        status="pass", files=len(before), unchanged=len(before) - N_PAIR_FILES - len(labels), appended_csvs=2,
        new_pair_files=N_PAIR_FILES, removed_label_outputs=len(labels))
    assert record["clips_csv_before"] == read_record(fresh)[SINGLE_RECORD]["clips_csv_before"]
    assert f"removed {N_PAIR_FILES} single pair clip files and their CSV rows" in lines
    assert any("rerun python3 -m semantic_prefs.make_pairs" in line for line in lines)
    with pytest.raises(Refused, match=r"\(448 pair clip files, 112 CSV rows, recorded, 0 make_pairs outputs\)"):
        add_single(group, log=None)


def test_unchanged_catches_changes(added, tmp_path):
    """add_single's proof that the pre-existing outputs are unchanged (_unchanged with the single_pairs record) passes
    on the added dataset, and reports a changed file, a clips CSV whose old bytes changed, a changed original field of
    synth_dataset.json, a deleted make_pairs output that is back and a new file that is not a pair clip's (but not a
    change of the single_pairs record, which the addition writes)."""
    root0, before, original, record, _ = added
    root = tmp_path / "AEGIS_C_group"
    shutil.copytree(root0, root)
    group = str(root)
    labels = frozenset(rel for rel in before if rel.startswith(tuple(LABEL_OUTPUTS)))
    pairs = set(pair_files(root))

    def check():
        return _unchanged(group, before, pairs, record["clips_csv_before"], original, labels, SINGLE_RECORD,
                          "single pair clip")
    assert check() == ([], dict(files=len(before), unchanged=len(before) - len(labels), appended_csvs=2,
                                new_pair_files=N_PAIR_FILES, removed_label_outputs=len(labels)))
    video = os.path.join("XAI_EVAL", "1", "synth_test_traj_videos", "traj21_00_00.mp4")
    csv, dataset = os.path.join(AGG, CLIPS_CSV["train"]), os.path.join(AGG, DATASET_JSON)
    report, stray = os.path.join(AGG, REPORT_JSON), os.path.join(AGG, DATA_DIRS["train"], "traj10_00_99.npz")
    with open(os.path.join(group, video), "ab") as f:
        f.write(b"\0")
    with open(os.path.join(group, csv), "r+b") as f:  # a byte of the family rows
        f.seek(record["clips_csv_before"]["train"]["bytes"] - 2)
        last = f.read(1)
        f.seek(-1, os.SEEK_CUR)
        f.write(b"x" if last != b"x" else b"y")
    now = read_record(root)
    now[SINGLE_RECORD]["checks"] = {}
    write_json(os.path.join(group, dataset), now)
    assert check()[0] == [f"{video} changed", f"{csv} changed"]
    write_json(os.path.join(group, dataset), dict(now, counts={}))
    for rel in (report, stray):
        shutil.copyfile(os.path.join(group, AGG, DATA_DIRS["train"], "traj10_00_00.npz"), os.path.join(group, rel))
    assert sorted(check()[0]) == sorted([f"{video} changed", f"{csv} changed", f"{dataset} changed",
                                         f"{report}: built from the old single pair clips, still present",
                                         f"{stray}: a new file that is not a single pair clip's"])


# --- the single check -----------------------------------------------------------------------------------------------
def test_check_single_catches_tampering(fresh, tmp_path):
    """_check_single on the new dataset's pools passes; it reports a 'without' clip whose action before the branch step
    differs (its npz and the regeneration), a missing pair, a missing clip, a pair recorded as dropped that exists, and
    a record without a pool layout; check_outputs reports a pair missing from the outputs."""
    root = tmp_path / "AEGIS_C_group"
    shutil.copytree(fresh, root)
    group, agg = str(root), aggregate_dir(str(root))
    cfg, single, env = recorded_config(group), read_record(root)[SINGLE_RECORD], make_env()
    tables = {split: read_clips_csv(os.path.join(agg, CLIPS_CSV[split])) for split in SPLITS}
    for split in SPLITS:
        problems, stats = _check_single(cfg, split, tables[split], single, env)
        assert problems == [] and (stats["pairs"], stats["dropped"]) == (28, 0)
    # A 'without' clip whose first action (before its branch step) differs, in both copies (so the copies agree)
    train = tables["train"]
    a = train[train.variant.str.endswith("_without") & (train.branch_step > 0)].iloc[0]
    w = train[(train.layout_index == a.layout_index) & (train.variant == a.variant.replace("_without", "_with"))]
    w = w.iloc[0]
    for folder in (agg, seed_dir(group, int(a.memory_seed))):
        path = os.path.join(folder, DATA_DIRS["train"], a.file + ".npz")
        z = read_npz(path)
        z["actions"][0] = (z["actions"][0] + 1) % 7
        np.savez_compressed(path, **z)
    problems, _ = _check_single(cfg, "train", train, single, env)
    assert problems == [f"{a.file}__{w.file}: the npz differ before the branch step",
                        f"{a.file}__{w.file}: regenerating {a.variant} gives other actions"]
    # A missing pair, a missing clip, and the record disagreeing (a pair recorded as dropped must be missing, and
    # regenerating must drop it too)
    test = tables["test"]
    br = test[(test.layout_index == 0) & test.variant.isin(["br_without", "br_with"])]
    kp = test[(test.layout_index == 1) & (test.variant == "kp_with")]
    problems, stats = _check_single(cfg, "test", test.drop(br.index), single, env)
    assert problems == ["test layout 0: no br pair, not recorded as dropped"] and stats["pairs"] == 27
    assert _check_single(cfg, "test", test.drop(kp.index), single, env)[0] == ["test layout 1: only one clip of the kp "
                                                                               "pair"]
    dropped = copy.deepcopy(single)
    dropped["layouts"]["test"][0]["pairs"]["br"] = dict(dropped="single/br: SegmentFailed: ...", attempts=5,
                                                         failures=["SegmentFailed: ..."] * 5)
    problems, stats = _check_single(cfg, "test", test.drop(br.index), dropped, env)
    assert problems == ["test layout 0: the br pair is recorded as dropped, but regenerating gives it"]
    assert (stats["pairs"], stats["dropped"]) == (27, 1)
    assert _check_single(cfg, "test", test, dropped, env)[0] == ["test layout 0: the br pair exists but is recorded as "
                                                                 "dropped"]
    dropped["layouts"]["test"].pop()
    assert "test: the single record's layouts differ from the pool's" in _check_single(cfg, "test", test, dropped,
                                                                                       env)[0]
    # The same pair missing from the outputs (its CSV rows and files): check_outputs fails the pools' single checks
    csv = os.path.join(agg, CLIPS_CSV["test"])
    df = pd.read_csv(csv, dtype=str, keep_default_na=False)
    df[~df.file.isin(br.file)].to_csv(csv, index=False)
    for rel in pair_files(root):
        if os.path.splitext(os.path.basename(rel))[0] in set(br.file):
            os.remove(os.path.join(group, rel))
    results, failures = check_outputs(cfg, sample=1, log=None)
    failed = {line.split(":")[0] for line in failures}
    assert {"train/single", "test/single"} <= failed <= {"train/single", "test/single", "train/sample"}
    assert results["test/single"]["problems"] == ["test layout 0: no br pair, not recorded as dropped"]
    assert results["test/files"]["status"] == results["test/loader"]["status"] == "pass"


# --- the CSV cut of --overwrite -------------------------------------------------------------------------------------
def test_overwrite_refused_when_other_rows_follow(fresh, tmp_path):
    """--add_single --overwrite cuts the clips CSVs back to the bytes before the pair rows, so it is refused when other
    clips' rows follow them (the fast clips, added after the pairs), checking both CSVs before cutting either; nothing
    is deleted. The fast rows are the CSVs' tail, and cutting them gives the new dataset's CSVs back."""
    root = tmp_path / "AEGIS_C_group"
    shutil.copytree(fresh, root)
    group, agg = str(root), aggregate_dir(str(root))
    add_fast(group, log=None)
    for split in SPLITS:
        assert kinds(os.path.join(agg, CLIPS_CSV[split])) == ["tree"] * 42 + ["pair"] * 56 + ["fast"] * 2
    hashes = output_hashes(group)
    with pytest.raises(Refused, match=r"synth_clips.csv: other clips \(\['fast'\]\) were appended after the single "
                                      r"pair clips; regenerate the dataset"):
        add_single(group, overwrite=True, log=None)
    assert output_hashes(group) == hashes
    record = read_record(root)
    fast, single = record[FAST_RECORD], record[SINGLE_RECORD]
    # Only the test CSV with rows after the pairs: refused before the train CSV, whose tail is fine, is cut
    truncate_clips_csv(os.path.join(agg, CLIPS_CSV["train"]), fast["clips_csv_before"]["train"])
    hashes = output_hashes(group)
    with pytest.raises(Refused, match="synth_test_clips.csv: other clips"):
        add_single(group, overwrite=True, log=None)
    assert output_hashes(group) == hashes
    # _truncate_kind directly: a missing record, or CSV bytes that are not the recorded ones
    is_pair = lambda variant: variant in PAIR_VARIANTS
    with pytest.raises(Refused, match="does not record the bytes before them"):
        _truncate_kind(agg, None, "single pair clips", is_pair)
    with pytest.raises(Refused, match="does not record the bytes before them"):
        _truncate_kind(agg, {k: v for k, v in single.items() if k != "clips_csv_before"}, "single pair clips", is_pair)
    bad = copy.deepcopy(single)
    bad["clips_csv_before"]["test"]["sha256"] = "0" * 64
    with pytest.raises(Refused, match="synth_test_clips.csv: its first .* bytes are not the ones recorded before the "
                                      "single pair clips"):
        _truncate_kind(agg, bad, "single pair clips", is_pair)
    assert output_hashes(group) == hashes
    # The fast clips' rows are the test CSV's tail: cut back, both CSVs are the new dataset's again
    _truncate_kind(agg, fast, "fast clips", lambda variant: variant == "fast")
    for split in SPLITS:
        assert sha256_of(os.path.join(agg, CLIPS_CSV[split])) == sha256_of(
            os.path.join(aggregate_dir(str(fresh)), CLIPS_CSV[split]))


# --- the CLI --------------------------------------------------------------------------------------------------------
def test_add_single_cli(fresh, pre, tmp_path, capsys, monkeypatch):
    """--add_single on a dataset whose fast clips were added before its pair clips (the default dataset's history:
    rows family, fast, pair): refused for its label files, then --overwrite; the fast clips can't be replaced
    afterwards (their rows are no longer the CSVs' tail); argument errors exit with 2; a failed check exits with 1 after
    the summary; rerun with --overwrite, only the pair rows are cut and the same bytes come back; --check_only and
    make_pairs (every rule, plus_bfs included) pass, with the label files of a new dataset with fast clips."""
    root = tmp_path / "AEGIS_C_group"
    shutil.copytree(pre, root)
    group, agg = str(root), aggregate_dir(str(root))
    add_fast(group, log=None)
    with pytest.raises(SystemExit, match=r"0 CSV rows, 3 make_pairs outputs\); pass --overwrite") as e:
        main(["--add_single", "--group_root", group])
    assert isinstance(e.value.code, str)  # a refused run: exit status 1
    main(["--add_single", "--overwrite", "--group_root", group])
    out = capsys.readouterr().out
    assert "check train/single: pass, pairs 28" in out and "check test/fast: pass" in out
    assert "check preexisting_unchanged: pass" in out and f"new_pair_files {N_PAIR_FILES}" in out
    assert "train single pairs: 28 over 2 layouts (56 clips" in out and "test single pairs: 28 over 2 layouts" in out
    assert ("removed the make_pairs outputs (test/0/synth_labels, test/0/synth_test_labels, test/0/synth_report.json):"
            " rerun python3 -m semantic_prefs.make_pairs") in out
    assert out.rstrip().endswith("all checks passed")
    for split in SPLITS:
        assert kinds(os.path.join(agg, CLIPS_CSV[split])) == ["tree"] * 42 + ["fast"] * 2 + ["pair"] * 56
    with pytest.raises(SystemExit, match="single pair clips or label outputs exist") as e:
        main(["--add_single", "--group_root", group])
    assert isinstance(e.value.code, str)
    hashes = output_hashes(group)
    with pytest.raises(SystemExit, match="were appended after the fast clips; regenerate the dataset") as e:
        main(["--add_fast", "--overwrite", "--group_root", group])
    assert isinstance(e.value.code, str) and output_hashes(group) == hashes
    for argv in (["--add_single", "--add_fast", "--group_root", group],
                 ["--add_single", "--add_fast", "--overwrite", "--group_root", group],
                 ["--add_single", "--group_root", group, "fps=4"], ["--add_single", "--check_only"],
                 ["--add_single", "--preset", "quick", "--group_root", group]):
        with pytest.raises(SystemExit) as e:
            main(argv)
        assert e.value.code == 2  # argparse's usage error
    assert output_hashes(group) == hashes
    # A failed check (a pre-existing file changes meanwhile; the clip checks are skipped here): exit status 1, after the
    # summary of the record written to synth_dataset.json
    video = os.path.join("XAI_EVAL", "0", "synth_traj_videos", "traj10_00_00.mp4")
    with open(os.path.join(group, video), "rb") as f:
        kept = f.read()
    real = generate_clips.append_clips_csv

    def tamper(path, rows):
        with open(os.path.join(group, video), "ab") as f:
            f.write(b"\0")
        return real(path, rows)
    with monkeypatch.context() as m:
        m.setattr(generate_clips, "append_clips_csv", tamper)
        m.setattr(generate_clips, "check_outputs", lambda *args, **kwargs: ({}, []))
        with pytest.raises(SystemExit) as e:
            main(["--add_single", "--overwrite", "--group_root", group])
    assert e.value.code == 1
    out = capsys.readouterr().out
    failure = f"preexisting_unchanged: 1 problems, e.g. {video} changed"
    assert f"CHECKS FAILED:\n{failure}" in out and "train single pairs: 28 over 2 layouts" in out
    assert read_record(root)[SINGLE_RECORD]["check_failures"] == [failure]
    with open(os.path.join(group, video), "wb") as f:
        f.write(kept)
    # The rerun: the pair rows cut (the fast rows before them stay) and the same pair clips appended again
    main(["--add_single", "--overwrite", "--group_root", group])
    out = capsys.readouterr().out
    assert f"removed {N_PAIR_FILES} single pair clip files and their CSV rows" in out
    assert out.rstrip().endswith("all checks passed")
    after = output_hashes(group)
    assert set(after) == set(hashes) and {rel for rel in after if after[rel] != hashes[rel]} == {
        os.path.join(AGG, DATASET_JSON)}
    main(["--check_only", "--group_root", group, "--check_sample", "3"])
    out = capsys.readouterr().out
    assert "check train/single: pass" in out and "check train/fast: pass" in out
    assert out.rstrip().endswith("all checks passed")
    report = make_pairs(pairs_config(group), log=None)  # the eight rules: single on the pair clips, plus_bfs too
    assert report["check_failures"] == [] and os.path.isfile(label_path(group, "test", "single_plus_bfs"))
    # The label files of a new dataset with the fast clips, whose rows are family, pair, fast: the pairing orders the
    # clips by layout and clip index, never by row
    other = tmp_path / "new" / "AEGIS_C_group"
    shutil.copytree(fresh, other)
    for rel in LABEL_OUTPUTS:
        remove(os.path.join(str(other), rel))
    add_fast(str(other), log=None)
    make_pairs(pairs_config(str(other)), log=None)
    for split in SPLITS:
        for rule in ALL_RULES:
            assert sha256_of(label_path(group, split, rule)) == sha256_of(label_path(str(other), split, rule)), rule


# --- failures during an addition ------------------------------------------------------------------------------------
class _Stop(Exception):
    pass


def test_failed_add_single_leaves_the_dataset(pre, tmp_path, monkeypatch):
    """Everything that can fail without writing (the checkpoints, the recorded layouts, the pair generation) runs
    before add_single deletes anything: a failure there leaves every file as it was, label outputs included."""
    root = tmp_path / "AEGIS_C_group"
    shutil.copytree(pre, root)
    before = output_hashes(str(root))
    for target in ("generate_single_split", "recorded_layouts"):
        with monkeypatch.context() as m:
            m.setattr(generate_clips, target, lambda *a, **k: (_ for _ in ()).throw(_Stop(target)))
            with pytest.raises(_Stop):
                add_single(str(root), overwrite=True, log=None)
        assert output_hashes(str(root)) == before, target
    with monkeypatch.context() as m:
        m.setattr(generate_clips.MemoryModels, "load_all", lambda self: (_ for _ in ()).throw(FileNotFoundError("x")))
        with pytest.raises(FileNotFoundError):
            add_single(str(root), overwrite=True, log=None)
    assert output_hashes(str(root)) == before


def test_interrupted_add_single_can_be_redone(pre, added, tmp_path, monkeypatch):
    """A provisional single_pairs record (the clips CSVs' bytes before the pair rows) is written before any pair clip,
    so an add_single stopped after appending its rows can be redone with --overwrite, giving the bytes of an
    uninterrupted one."""
    root = tmp_path / "AEGIS_C_group"
    shutil.copytree(pre, root)
    with monkeypatch.context() as m:
        m.setattr(generate_clips, "single_record", lambda *a, **k: (_ for _ in ()).throw(_Stop("record")))
        with pytest.raises(_Stop):
            add_single(str(root), overwrite=True, log=None)
    record = read_record(root)
    assert record[SINGLE_RECORD]["status"].startswith("incomplete")
    assert all(kinds(os.path.join(aggregate_dir(str(root)), CLIPS_CSV[split])).count("pair") == 56 for split in SPLITS)
    with pytest.raises(Refused, match="pass --overwrite"):
        add_single(str(root), log=None)
    single = add_single(str(root), overwrite=True, log=None)
    assert single["check_failures"] == []
    assert clips_and_csvs(output_hashes(str(root))) == clips_and_csvs(output_hashes(str(added[0])))
    # an addition stopped before any row: the provisional record alone, redone likewise
    root2 = tmp_path / "second" / "AEGIS_C_group"
    shutil.copytree(pre, root2)
    with monkeypatch.context() as m:
        m.setattr(generate_clips, "write_split", lambda *a, **k: (_ for _ in ()).throw(_Stop("write")))
        with pytest.raises(_Stop):
            add_single(str(root2), overwrite=True, log=None)
    assert read_record(root2)[SINGLE_RECORD]["status"].startswith("incomplete") and not pair_files(root2)
    assert add_single(str(root2), overwrite=True, log=None)["check_failures"] == []
    assert clips_and_csvs(output_hashes(str(root2))) == clips_and_csvs(output_hashes(str(added[0])))


def test_recorded_config_of_an_added_dataset(added, tmp_path):
    """A dataset made before the pair clips keeps its recorded config; recorded_config takes the branch rule from the
    single_pairs record and the train pairs per rule a new dataset of its preset gets (quick: 10; default: 200), so
    make_pairs needs no override."""
    root, _, original, single, _ = added
    assert "single_branch" not in read_record(root)["config"] and single["pairing_defaults"] == dict(
        train_pairs_per_rule=Config.from_preset("quick", group_root=str(root)).train_pairs_per_rule)
    cfg = recorded_config(str(root))
    assert (cfg.single_branch, cfg.train_pairs_per_rule) == ("uniform", 10)
    copy_root = tmp_path / "AEGIS_C_group"
    shutil.copytree(root, copy_root)
    record = read_record(copy_root)
    record[SINGLE_RECORD].update(branch="start", pairing_defaults=dict(train_pairs_per_rule=12))
    write_json(os.path.join(aggregate_dir(str(copy_root)), DATASET_JSON), record)
    cfg = recorded_config(str(copy_root))
    assert (cfg.single_branch, cfg.train_pairs_per_rule) == ("start", 12)
    assert pairs_config(str(copy_root)).train_pairs_per_rule == 12
    assert pairs_config(str(copy_root), train_pairs_per_rule=14).train_pairs_per_rule == 14
