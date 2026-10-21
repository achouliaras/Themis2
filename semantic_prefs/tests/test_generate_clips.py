"""generate_clips end to end on the quick preset (2 memory seeds x 1 layout per split, a variant subset; every layout
also gets its 14 single pairs, 56 pair clips per pool at clip indices 22-49): the folders and names of SPEC.md's
Output layout, the clips CSVs (the family rows, then the pair rows) and the dataset JSON with its single_pairs record;
existing synthetic outputs are refused unless overwritten, and nothing else is touched; the same config gives
byte-identical npz files and identical CSVs; the checks pass, and catch tampered files (a family failure shorter than
the clip length among them: only pair clips are cut); the CLI."""
import io
import json
import os
import shutil

import numpy as np
import pandas as pd
import pytest

from semantic_prefs.behaviours import PAIR_CONTEXTS, PAIR_VARIANTS
from semantic_prefs.config import PAIR_INDEX_BASE, VARIANTS, Config
from semantic_prefs import generate_clips
from semantic_prefs.generate_clips import Refused, bitwise_memories, check_outputs, generate, main, recorded_config
from semantic_prefs.writer import (CLIPS_CSV, DATA_DIRS, DATASET_JSON, FAST_RECORD, NPZ_KEYS, SINGLE_RECORD,
                                   VIDEO_DIRS, aggregate_dir, cpu_record, read_npz, seed_dir, sha256_of)

SUBSET = ("full", "stop0", "stop4", "dk_resume", "b1_stop")
# The pair clips' indices (TT) of a layout: its 14 pairs, each design's 'without' then 'with' clip. The pairs don't
# depend on the variant subset, and none is dropped on these layouts.
PAIR_TT = tuple(range(PAIR_INDEX_BASE, PAIR_INDEX_BASE + len(PAIR_VARIANTS)))
pytestmark = pytest.mark.skipif(not all(os.path.isfile(Config().checkpoint_path(s)) for s in (0, 1)),
                                reason="needs the group C pretraining checkpoints")


def quick(root, **overrides):
    return Config.from_preset("quick", group_root=str(root), **{"variants": SUBSET, **overrides})


def sentinels(root):
    """Non-synthetic files of a group folder, which generation must leave alone."""
    paths = [os.path.join(seed_dir(str(root), 0), "traj_data", "traj00_00_00.npz"),
             os.path.join(seed_dir(str(root), 1), "traj_videos", "traj01_00_00.mp4"),
             os.path.join(aggregate_dir(str(root)), "traj_data", "traj00_00_00.npz"),
             os.path.join(aggregate_dir(str(root)), "synthetic_notes.txt")]
    for path in paths:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(path)
    return paths


def tree(root):
    """{relative path: bytes} of the synthetic data files and CSVs (videos excluded)."""
    out = {}
    for base, _, files in os.walk(root):
        for name in files:
            rel = os.path.relpath(os.path.join(base, name), root)
            if "synth_" in rel and not name.endswith((".mp4", ".json")):
                with open(os.path.join(base, name), "rb") as f:
                    out[rel] = f.read()
    return out


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    root = tmp_path_factory.mktemp("AEGIS_C_group")
    kept = sentinels(root)
    cfg = quick(root)
    return cfg, generate(cfg, log=None), kept


def test_output_layout(generated):
    cfg, record, kept = generated
    group, agg = cfg.group_dir, aggregate_dir(cfg.group_dir)
    tt = sorted(VARIANTS.index(v) for v in SUBSET) + list(PAIR_TT)
    for split, run_base in (("train", 10), ("test", 20)):
        names = set()
        for seed in (0, 1):
            stems = {f"traj{run_base + seed}_00_{t:02d}" for t in tt}
            names |= stems
            for folder, ext in ((DATA_DIRS[split], ".npz"), (VIDEO_DIRS[split], ".mp4")):
                assert set(os.listdir(os.path.join(seed_dir(group, seed), folder))) == {s + ext for s in stems}
        for folder, ext in ((DATA_DIRS[split], ".npz"), (VIDEO_DIRS[split], ".mp4")):
            assert set(os.listdir(os.path.join(agg, folder))) == {s + ext for s in names}
        df = pd.read_csv(os.path.join(agg, CLIPS_CSV[split]), dtype={"checkpoint_md5": str})
        assert sorted(df.file) == sorted(names) and set(df.split) == {split}
        assert set(df.variant) == set(SUBSET) | set(PAIR_VARIANTS) and (df.memory_seed == df.layout_index).all()
        # The family rows, then each layout's pair rows in clip-index order
        n = 2 * len(SUBSET)
        assert (df.clip_index[:n] < PAIR_INDEX_BASE).all() and df.clip_index[n:].tolist() == list(PAIR_TT) * 2
        assert df.variant[n:].tolist() == list(PAIR_VARIANTS) * 2
        assert df.layout_index[n:].tolist() == [0] * len(PAIR_TT) + [1] * len(PAIR_TT)
        assert set(df.checkpoint) == {f"logs/MiniGrid-BlockedUnlockPickup-v0/PPO/AEGIS_C_group/XAI_EVAL/{s}/"
                                      f"pretrain_model_462848.zip" for s in (0, 1)}
        z = read_npz(os.path.join(agg, DATA_DIRS[split], df.file[0] + ".npz"))
        assert tuple(z) == NPZ_KEYS and len(z["actions"]) == df.length[0]
        # A pair's two clips have one length, the 'with' clip's event step + 1: its 'without' clip is a failure cut
        # there, so pair failures may be shorter than the clip length, which every family failure runs
        without, with_ = df.iloc[n::2], df.iloc[n + 1::2]
        assert (without.length.to_numpy() == with_.length.to_numpy()).all() and not without.success.any()
        assert (df.length[n:] <= cfg.clip_len).all() and (without.length < cfg.clip_len).any()
        assert (df.length[:n][~df.success[:n]] == cfg.clip_len).all()
        cut = without[without.length < cfg.clip_len].iloc[0]
        z = read_npz(os.path.join(agg, DATA_DIRS[split], cut.file + ".npz"))
        assert len(z["actions"]) == cut.length and z["rewards"][-1] == 0 and z["dones"][-1] and z["dones"].sum() == 1
    assert sorted(os.listdir(agg)) == sorted(["synth_clips.csv", "synth_test_clips.csv", DATASET_JSON, "traj_data",
                                              "synthetic_notes.txt"] + list(DATA_DIRS.values())
                                             + list(VIDEO_DIRS.values()))
    assert all(open(p).read() == p for p in kept)
    assert record["check_failures"] == [] and all(r.get("status") == "pass" for r in record["checks"].values())


def test_dataset_json(generated):
    cfg, record, _ = generated
    with open(os.path.join(aggregate_dir(cfg.group_dir), DATASET_JSON)) as f:
        saved = json.load(f)
    assert saved == json.loads(json.dumps(record))
    assert Config(**saved["config"]) == cfg == recorded_config(cfg.group_root)
    assert saved["torch_threads"] == cfg.torch_threads == 1 and saved["points"] == cfg.points
    assert saved["cpu"] == cpu_record() and saved["cpu"]["capability"] and bitwise_memories(saved, 1)
    assert set(saved["versions"]) >= {"numpy", "torch", "minigrid", "gymnasium", "imageio", "ffmpeg"}
    assert set(saved["checkpoints"]) == {"0", "1"} and all(len(c["md5"]) == 32 for c in saved["checkpoints"].values())
    assert len(saved["git"]["commit"]) == 40 and len(saved["package_sha1"]) == 40
    for split, base in (("train", 10**6), ("test", 2 * 10**6)):
        layouts = saved["layouts"][split]
        assert [layout["env_seed"] for layout in layouts] == [base, base + 1]  # the first candidates are kept
        assert [layout["memory_seed"] for layout in layouts] == [0, 1] and all(len(layout["entropy"]) == 4
                                                                               for layout in layouts)
        counts = saved["counts"][split]  # the family clips
        assert counts["layouts"] == 2 and counts["clips"] == 2 * len(SUBSET) and counts["replaced_layouts"] == 0
        assert counts["successes"] == 4 and set(counts["variants"]) == set(SUBSET)
        pairs = saved[SINGLE_RECORD]["counts"][split]
        assert (pairs["layouts"], pairs["pairs"], pairs["clips"], pairs["dropped"]) == (2, 28, 56, {})
        assert saved["aggregated"][DATA_DIRS[split]] == counts["clips"] + pairs["clips"]
        assert saved["sizes"][DATA_DIRS[split]]["seeds"] == saved["sizes"][DATA_DIRS[split]]["aggregate"] > 0
    assert FAST_RECORD not in saved  # include_fast is off


def test_single_pairs_record(generated):
    """synth_dataset.json's single_pairs: the pair clips' indices, designs, branch rule and RNG; per layout each
    design's two files with its stage start s, branch step b and length (s <= b < T), as the clips CSV has them; the
    clips CSVs' bytes before the pair rows, which hold exactly the family rows."""
    cfg, _, _ = generated
    agg = aggregate_dir(cfg.group_dir)
    with open(os.path.join(agg, DATASET_JSON)) as f:
        saved = json.load(f)
    single = saved[SINGLE_RECORD]
    assert single["clip_indices"] == dict(zip(PAIR_VARIANTS, PAIR_TT))
    assert [(c["name"], c["type"], c["kind"]) for c in single["contexts"]] == [(c.name, c.type, c.kind)
                                                                               for c in PAIR_CONTEXTS]
    assert (single["branch"], single["near_miss_p"]) == (cfg.single_branch, cfg.near_miss_p) == ("uniform", 0.5)
    assert "crc32('single/<context>/<part>')" in single["rng"] and "crc32('single_pairs')" in single["rng"]
    assert single["cpu"] == saved["cpu"] and single["torch_threads"] == 1
    assert single["checkpoints"] == saved["checkpoints"] and single["versions"] == saved["versions"]
    for split, run_base in (("train", 10), ("test", 20)):
        df = pd.read_csv(os.path.join(agg, CLIPS_CSV[split]), dtype={"checkpoint_md5": str}).set_index("file")
        layouts = single["layouts"][split]
        assert [(r["layout_index"], r["env_seed"]) for r in layouts] == [(r["layout_index"], r["env_seed"])
                                                                         for r in saved["layouts"][split]]
        for r in layouts:
            assert list(r["pairs"]) == [c.name for c in PAIR_CONTEXTS]
            for i, p in enumerate(r["pairs"].values()):
                stems = [f"traj{run_base + r['memory_seed']}_00_{PAIR_INDEX_BASE + 2 * i + k:02d}" for k in (0, 1)]
                assert p["files"] == stems and p["attempts"] >= 1 and 0 <= p["s"] <= p["b"] < p["length"]
                assert df.length[stems].tolist() == [p["length"]] * 2 and df.branch_step[stems].tolist() == [p["b"]] * 2
        before = single["clips_csv_before"][split]
        path = os.path.join(agg, CLIPS_CSV[split])
        assert sha256_of(path, before["bytes"]) == before["sha256"] and before["bytes"] < os.path.getsize(path)
        with open(path, "rb") as f:
            head = pd.read_csv(io.BytesIO(f.read(before["bytes"])))
        assert len(head) == 2 * len(SUBSET) and (head.clip_index < PAIR_INDEX_BASE).all()


def test_refusal_overwrite_and_reproducibility(generated, tmp_path):
    cfg, _, _ = generated
    with pytest.raises(Refused, match="does not exist"):
        generate(quick(tmp_path / "missing"), log=None)
    with pytest.raises(Refused, match="--overwrite"):
        generate(cfg, log=None)
    kept = sentinels(tmp_path)
    again = quick(tmp_path)
    generate(again, log=None)
    assert tree(tmp_path) == {rel: data for rel, data in tree(cfg.group_dir).items()}  # byte-identical npz, CSVs
    stale = os.path.join(aggregate_dir(again.group_dir), "synth_labels", "single", "labels", "preferences_raw.csv")
    os.makedirs(os.path.dirname(stale))
    open(stale, "w").close()
    with pytest.raises(Refused):
        generate(again, log=None)
    generate(quick(tmp_path, variants=("full", "stop0")), overwrite=True, log=None)
    assert not os.path.exists(os.path.dirname(os.path.dirname(os.path.dirname(stale))))
    assert all(open(p).read() == p for p in kept)
    assert len(os.listdir(os.path.join(seed_dir(again.group_dir, 0), DATA_DIRS["train"]))) == 2 + len(PAIR_TT)


def test_checks_catch_tampering(generated, tmp_path):
    cfg, _, _ = generated
    root = tmp_path / "copy"
    shutil.copytree(cfg.group_dir, root)
    copy, agg = quick(root), aggregate_dir(str(root))
    # A flipped done in an aggregated npz: its format breaks and it no longer equals its seed's file
    path = os.path.join(agg, DATA_DIRS["train"], "traj10_00_00.npz")
    z = read_npz(path)
    z["dones"][0] = True
    np.savez_compressed(path, **z)
    # A missing video
    os.remove(os.path.join(agg, VIDEO_DIRS["train"], "traj11_00_01.mp4"))
    # A family failure (stop4) cut to 50 steps, its format otherwise intact: only a pair clip may fail early
    path = os.path.join(agg, DATA_DIRS["train"], "traj11_00_06.npz")
    z = {key: value[:50] for key, value in read_npz(path).items()}
    z["dones"][-1] = True
    np.savez_compressed(path, **z)
    # Memories off by 1e-5 in both copies of a test clip
    for folder in (agg, seed_dir(str(root), 0)):
        path = os.path.join(folder, DATA_DIRS["test"], "traj20_00_01.npz")
        z = read_npz(path)
        z["last_policy_mems"][5:] += 1e-5
        np.savez_compressed(path, **z)
    # A CSV score that the replay doesn't give
    csv = os.path.join(agg, CLIPS_CSV["test"])
    df = pd.read_csv(csv, dtype=str, keep_default_na=False)
    df.loc[df.file == "traj21_00_00", "score"] = "5"
    df.to_csv(csv, index=False)
    results, failures = check_outputs(copy, log=None)
    failed = {line.split(":")[0] for line in failures}
    assert failed == {"train/files", "train/npz", "train/videos", "train/sample", "train/loader", "test/sample"}
    sample = results["test/sample"]["problems"]
    assert "traj20_00_01: recomputed memories differ by 1e-05" in sample[0]
    assert any("traj21_00_00: replayed events differ from the CSV" in p for p in sample)
    # the 56 pair clips, failures shorter than the clip length among them, pass
    assert results["train/npz"]["problems"] == ["traj10_00_00: dones", "traj11_00_06: a failure of 50 steps"]
    assert results["layouts"]["status"] == results["test/files"]["status"] == "pass"
    assert results["train/single"]["status"] == results["test/single"]["status"] == "pass"


def test_memories_on_another_cpu(generated, monkeypatch):
    """Bitwise memories are expected only under the recorded versions, threads and CPU; on another CPU (capability
    or model) the checks allow MEMORY_TOLERANCE, as under other versions."""
    cfg, record, _ = generated
    assert bitwise_memories(record, 1) and not bitwise_memories(record, 2)
    assert not bitwise_memories(dict(record, cpu=dict(record["cpu"], capability="AVX512")), 1)
    assert not bitwise_memories(dict(record, cpu=dict(record["cpu"], model="another CPU")), 1)
    assert not bitwise_memories({k: v for k, v in record.items() if k != "cpu"}, 1)  # older records
    monkeypatch.setattr(generate_clips, "cpu_record", lambda: dict(record["cpu"], capability="DEFAULT"))
    results, failures = check_outputs(cfg, sample=3, log=None)
    assert failures == [] and results["train/sample"]["bitwise_expected"] is False


def test_cli(tmp_path, capsys):
    """The CLI with overrides, here without videos; --check_only; refusals."""
    root = tmp_path / "AEGIS_C_group"
    root.mkdir()
    main(["--preset", "quick", "--group_root", str(root), "--check_sample", "3", 'variants=["full", "stop0"]',
          "videos=false"])
    out = capsys.readouterr().out
    assert "train: 2 layouts, 4 clips (2 successes)" in out and out.rstrip().endswith("all checks passed")
    assert "train single pairs: 28 over 2 layouts (56 clips" in out and "check test/single: pass, pairs 28" in out
    agg = aggregate_dir(str(root))
    assert "check train/videos" not in out and not any("videos" in p for p in os.listdir(agg))
    assert len(os.listdir(os.path.join(agg, DATA_DIRS["test"]))) == 4 + 2 * len(PAIR_TT)
    main(["--check_only", "--group_root", str(root)])
    assert capsys.readouterr().out.rstrip().endswith("all checks passed")
    with pytest.raises(SystemExit, match="--overwrite"):
        main(["--preset", "quick", "--group_root", str(root)])
    # Refused runs exit with code 1 (sys.exit with the message), as a failed check does
    for argv, message in ((["--preset", "quick"], "needs an explicit group_root"),
                          (["--preset", "quick", "--group_root", "semantic_prefs/no_such_dir"], "outside the repo"),
                          (["--preset", "quick", "--group_root", str(tmp_path / "missing")], "does not exist"),
                          (["--check_only", "--group_root", str(tmp_path / "missing")], "generate the clip pools")):
        with pytest.raises(SystemExit, match=message) as e:
            main(argv)
        assert isinstance(e.value.code, str)  # exit status 1
    for argv in (["--check_only", "--group_root", str(root), "fps=4"],
                 ["--preset", "quick", "--group_root", str(root), "no_such_field=1"]):
        with pytest.raises(SystemExit) as e:
            main(argv)
        assert e.value.code == 2  # argparse's usage error
