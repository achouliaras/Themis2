"""Writer: the npz arrays follow the real clips' format and the clip rules, written byte-deterministically; the format
check catches each rule's violation, and excuses only the length of a single pair clip's failure (cut at its pair's
event step); a replay must reproduce the generation; the clips CSV has the spec's columns and round-trips exactly, the
pair rows appended after the family rows; the single pairs' dataset record; outputs are found and removed by their
synth_ prefix only; aggregation copies every seed's folders."""
import dataclasses
import json
import os
import types
from collections import Counter

import numpy as np
import pandas as pd
import pytest

from semantic_prefs.annotator import EVENTS
from semantic_prefs.behaviours import PAIR_CONTEXTS, PAIR_VARIANTS, generate_family, generate_single
from semantic_prefs.calibration import ACTION_LIST
from semantic_prefs.config import PAIR_INDEX_BASE, Config
from semantic_prefs.env import make_env, model_obs, reset_layout
from semantic_prefs import writer
from semantic_prefs.planner import IDLE_TAGS, TAGS
from semantic_prefs.writer import (DATA_DIRS, NPZ_KEYS, VIDEO_DIRS, aggregate, aggregate_dir, append_clips_csv,
                                   clip_arrays, clip_row, cpu_record, existing_outputs, git_state, npz_problems,
                                   read_clips_csv, read_npz, remove_outputs, replay_clip, replay_problems, seed_dir,
                                   single_counts, single_family_record, single_record, write_clips_csv, write_json,
                                   write_npz, file_state, sha256_of)

CFG = Config()
# The clips written as npz below: a success and a failure of the tree, and single pair clips cut at their pair's event
# step (a 'without' failure, a 'with' failure ending on its penalty, rg's 'with' success)
TREE_CLIPS, PAIR_CLIPS = ("full", "stop3"), ("kp_without", "dk_with", "rg_with")


@pytest.fixture(scope="module")
def family(layouts):
    return generate_family(layouts[1], CFG)


@pytest.fixture(scope="module")
def single(layouts):
    """The single pairs of the same layout (generate_single)."""
    return generate_single(layouts[1], CFG)


@pytest.fixture(scope="module")
def clips(family, single):
    """{variant: clip} of the layout's family and single pairs (the pair variants are named <context>_with(out))."""
    assert not set(family.by_variant) & set(single.by_variant)
    return {**family.by_variant, **single.by_variant}


@pytest.fixture(scope="module")
def arrays(clips):
    """{variant: (replay, npz arrays)} of TREE_CLIPS and PAIR_CLIPS, with stand-in memories."""
    env, out = make_env(), {}
    for variant in TREE_CLIPS + PAIR_CLIPS:
        clip = clips[variant]
        rep = replay_clip(env, clip.env_seed, clip.actions, CFG.points)
        assert not replay_problems(clip, rep)
        a = clip_arrays(rep, clip.actions)
        a["last_policy_mems"] = np.zeros((clip.length, 1, 64), np.float32)
        a["last_policy_mems"][1:] = 0.5
        out[variant] = rep, {k: a[k] for k in NPZ_KEYS}
    return out


def test_clip_arrays_follow_the_clip_rules(clips, arrays):
    env = make_env()
    for variant, (rep, a) in arrays.items():
        clip, T = clips[variant], clips[variant].length
        cut = clip.clip_index >= PAIR_INDEX_BASE  # a single pair clip: it ends on its pair's event step
        assert npz_problems(a, CFG.clip_len, cut) == [] and len(a["actions"]) == T
        assert a["last_obs"].flags.c_contiguous and a["next_obs"].flags.c_contiguous
        assert a["episode_starts"].tolist() == [True] + [False] * (T - 1)
        assert a["dones"].tolist() == [False] * (T - 1) + [True]
        assert np.array_equal(a["last_obs"][0], model_obs(reset_layout(env, clip.env_seed)))
        assert np.array_equal(a["next_obs"][:-1], a["last_obs"][1:]) and a["actions"].tolist() == list(clip.actions)
        if clip.success:
            # next_obs[-1] is the next reset's observation (SB3's auto-reset): the seed's third layout
            env.reset(seed=clip.env_seed)
            env.reset()
            assert np.array_equal(a["next_obs"][-1], model_obs(env.reset()[0]))
            assert not np.array_equal(a["next_obs"][-1], model_obs(rep.observations[-1]))
            assert a["rewards"][-1] == np.float32(1 - 0.9 * T / 576) and not a["rewards"][:-1].any()
        else:
            assert np.array_equal(a["next_obs"][-1], model_obs(rep.observations[-1])) and not a["rewards"].any()
            if cut:  # shorter than clip_len: only `cut` lets it pass
                assert T < CFG.clip_len and npz_problems(a, CFG.clip_len) == [f"a failure of {T} steps"]
            else:
                assert T == CFG.clip_len


def test_npz_is_written_in_key_order_and_byte_deterministic(arrays, tmp_path):
    _, a = arrays["full"]
    shuffled = {k: a[k] for k in reversed(NPZ_KEYS)}
    write_npz(str(tmp_path / "a.npz"), shuffled, CFG.clip_len)
    write_npz(str(tmp_path / "b.npz"), {k: v.copy() for k, v in a.items()}, CFG.clip_len)
    assert (tmp_path / "a.npz").read_bytes() == (tmp_path / "b.npz").read_bytes()
    loaded = read_npz(str(tmp_path / "a.npz"))
    assert tuple(loaded) == NPZ_KEYS and all(np.array_equal(loaded[k], a[k]) and loaded[k].dtype == a[k].dtype
                                             for k in NPZ_KEYS)
    bad = dict(a, dones=np.zeros_like(a["dones"]))
    with pytest.raises(ValueError, match="dones"):
        write_npz(str(tmp_path / "c.npz"), bad, CFG.clip_len)
    assert not (tmp_path / "c.npz").exists()


def test_npz_problems_catch_each_rule(arrays):
    _, success = arrays["full"]
    _, failure = arrays["stop3"]

    def problems(a, **changes):
        return npz_problems({k: changes.get(k, a[k]) for k in NPZ_KEYS}, CFG.clip_len)

    mems = success["last_policy_mems"].copy()
    mems[0] = 1
    starts, dones, rewards = success["episode_starts"].copy(), success["dones"].copy(), success["rewards"].copy()
    starts[3] = dones[2] = True
    rewards[1] = 0.5
    obs = success["next_obs"].copy()
    obs[0] += 1
    assert problems(success, last_policy_mems=mems) == ["m[0] != 0"]
    assert problems(success, episode_starts=starts) == ["episode_starts"]
    assert problems(success, dones=dones) == ["dones"]
    assert problems(success, rewards=rewards) == ["rewards before the last step or negative"]
    assert problems(success, next_obs=obs) == ["next_obs[:-1] != last_obs[1:]"]
    assert problems(success, actions=np.where(success["actions"] == 2, 7, success["actions"])) == ["actions"]
    assert problems(success, actions=success["actions"].astype(np.int32))[0].startswith("actions int32")
    assert problems(success, last_obs=success["last_obs"][:-1])[0].startswith("last_obs")
    short = {k: v[:50].copy() for k, v in failure.items()}  # copies: the module's arrays stay as generated
    short["dones"][-1] = True
    assert problems(short) == ["a failure of 50 steps"]
    assert npz_problems({k: failure[k] for k in reversed(NPZ_KEYS)}, CFG.clip_len)[0].startswith("keys")
    assert npz_problems(failure, 99) == ["T = 100"]
    # cut (a single pair clip, ending on its pair's event step) excuses a failure's length and nothing else
    assert npz_problems(short, CFG.clip_len, cut=True) == []
    assert npz_problems(dict(short, dones=np.zeros_like(short["dones"])), CFG.clip_len, cut=True) == ["dones"]
    rewarded = short["rewards"].copy()
    rewarded[3] = 0.5
    assert npz_problems(dict(short, rewards=rewarded), CFG.clip_len, cut=True) == \
        ["rewards before the last step or negative"]
    assert npz_problems(failure, 99, cut=True) == ["T = 100"]
    for variant in PAIR_CLIPS:
        _, a = arrays[variant]
        T, failed = len(a["actions"]), not a["rewards"][-1] > 0
        assert npz_problems(a, CFG.clip_len) == ([f"a failure of {T} steps"] if failed else []), variant
        assert npz_problems(a, CFG.clip_len, cut=True) == [], variant


def test_write_npz_cut(arrays, tmp_path):
    """write_npz writes a single pair clip's short failure only with cut (the format check is npz_problems'), and cut
    still refuses any other violation; a pair's success needs no cut."""
    _, a = arrays["kp_without"]
    path = tmp_path / "pair.npz"
    with pytest.raises(ValueError, match="a failure of"):
        write_npz(str(path), a, CFG.clip_len)
    assert not path.exists()
    write_npz(str(path), a, CFG.clip_len, cut=True)
    loaded = read_npz(str(path))
    assert tuple(loaded) == NPZ_KEYS and all(np.array_equal(loaded[k], a[k]) and loaded[k].dtype == a[k].dtype
                                             for k in NPZ_KEYS)
    with pytest.raises(ValueError, match="dones"):
        write_npz(str(tmp_path / "bad.npz"), dict(a, dones=np.zeros_like(a["dones"])), CFG.clip_len, cut=True)
    assert not (tmp_path / "bad.npz").exists()
    _, success = arrays["rg_with"]
    write_npz(str(tmp_path / "rg.npz"), success, CFG.clip_len)
    write_npz(str(tmp_path / "rg_cut.npz"), success, CFG.clip_len, cut=True)
    assert (tmp_path / "rg.npz").read_bytes() == (tmp_path / "rg_cut.npz").read_bytes()


def test_a_replay_must_reproduce_the_generation(family):
    env, clip = make_env(), family.by_variant["dk_resume"]
    assert replay_problems(clip, replay_clip(env, clip.env_seed, clip.actions, CFG.points)) == []
    i = clip.tags.index("planned")
    other = 1 if clip.actions[i] != 1 else 0
    changed = dataclasses.replace(clip, actions=clip.actions[:i] + (other,) + clip.actions[i + 1:])
    assert replay_problems(clip, replay_clip(env, clip.env_seed, changed.actions, CFG.points))
    miscounted = dataclasses.replace(clip, counts={**clip.counts, "key_picked": 1})
    assert replay_problems(miscounted, replay_clip(env, clip.env_seed, clip.actions, CFG.points)) == \
        ["first steps or counts"]


SPEC_COLUMNS = ["file", "split", "memory_seed", "checkpoint", "checkpoint_md5", "env_seed", "reset_convention",
                "exact_signature", "structural_signature", "family", "variant", "parent", "branch_step", "entropy",
                "attempts", "eps", "waypoint_p", "success_mode", "steps_planned", "steps_noise", "steps_near_miss",
                "steps_dawdle", "steps_filler", "filler_start", "length", "success", "score"]


def test_clip_rows_have_the_spec_columns_and_round_trip(family, single, tmp_path):
    """The family's 21 rows and the layout's 28 single pair rows (clip indices 22-49, appended after the family rows
    as generate writes them) have the same columns and round-trip exactly."""
    clips = family.clips + single.clips
    rows = [clip_row(clip, family.layout, "ckpt.zip", "0" * 32, CFG.points) for clip in clips]
    assert len(rows) == 21 + 2 * len(PAIR_CONTEXTS) and all(list(r) == list(rows[0]) for r in rows)
    assert [r["clip_index"] for r in rows] == list(range(21)) + list(range(PAIR_INDEX_BASE, 50))  # no fast clip (21)
    assert [r["variant"] for r in rows[21:]] == list(PAIR_VARIANTS)
    columns = set(rows[0])
    assert set(SPEC_COLUMNS) <= columns
    assert {f"first_{e}" for e in EVENTS} | {f"count_{e}" for e in EVENTS} <= columns
    assert {f"{t}_{a}" for t in TAGS for a in ACTION_LIST} | {f"{t}_{a}_inert" for t in TAGS for a in ACTION_LIST} \
        | {f"event_{a}" for a in ACTION_LIST} | {f"idle_carrying_{a}" for a in ACTION_LIST} <= columns
    for clip, row in zip(clips, rows):
        assert row["file"] == clip.stem and row["length"] == len(clip.actions)
        assert row["file"].endswith(f"_{row['clip_index']:02d}") and row["family"] == family.clips[0].family_id
        assert sum(row[f"steps_{t}"] for t in TAGS) == row["length"] == sum(row[f"n_{a}"] for a in ACTION_LIST)
        assert row["steps_idle"] == row["steps_dawdle"] + row["steps_filler"]
        for t in TAGS:
            assert sum(row[f"{t}_{a}"] for a in ACTION_LIST) == row[f"steps_{t}"]
            assert all(row[f"{t}_{a}_inert"] <= row[f"{t}_{a}"] for a in ACTION_LIST)
        assert sum(row[f"event_{a}"] for a in ACTION_LIST) == sum(bool(e) for e in clip.events)
        assert row["event_pickup"] == sum(a == 3 and bool(e) for a, e in zip(clip.actions, clip.events))
        assert sum(row[f"idle_carrying_{a}"] for a in ACTION_LIST) == sum(
            t in IDLE_TAGS and c is not None for t, c in zip(clip.tags, clip.carried)) <= row["steps_idle"]
        assert all(row[f"count_{e}"] == clip.counts.get(e, 0) and row[f"first_{e}"] == clip.first.get(e)
                   for e in EVENTS)
        assert row["scored_events"] == ";".join(e for e in EVENTS if e in clip.first and CFG.points.get(e))
    for clip, row in zip(single.clips, rows[21:]):  # a pair clip's segments: prefix 0..s, shared s..b, its own b..T
        segments = json.loads(row["segments"])
        assert [s[1:3] for s in segments] == [[0, segments[0][2]], [segments[0][2], clip.branch_step],
                                              [clip.branch_step, clip.length]]
        assert row["parent"] == segments[1][0] == segments[2][0].rsplit("/", 1)[0] + "/shared"
    path, whole = str(tmp_path / "clips.csv"), str(tmp_path / "whole.csv")
    write_clips_csv(path, rows[:21])
    append_clips_csv(path, rows[21:])
    write_clips_csv(whole, rows)
    assert open(path, "rb").read() == open(whole, "rb").read()
    df = read_clips_csv(path)
    assert list(df.columns) == list(rows[0]) and len(df) == len(rows)
    for row, (_, back) in zip(rows, df.iterrows()):
        for k, v in row.items():
            assert (pd.isna(back[k]) if v is None or v == "" else back[k] == v), (k, v, back[k])


def test_single_records(single):
    """synth_dataset.json's single_pairs: per layout and context the two files, stage start s, branch step b, length,
    near miss and tries, or why the pair was dropped; the counts; the clip indices 22-49 and the 14 designs."""
    rec = single_family_record(single)
    assert list(rec["pairs"]) == [c.name for c in PAIR_CONTEXTS] and rec["family"] == single.clips[0].family_id
    assert rec["entropy"] == list(single.entropy) and (rec["eps"], rec["waypoint_p"]) == (single.eps, single.waypoint_p)
    for ctx in PAIR_CONTEXTS:
        a, w = single.by_variant[ctx.without], single.by_variant[ctx.with_]
        info = single.pairs[ctx.name]
        assert rec["pairs"][ctx.name] == dict(files=[a.stem, w.stem], s=w.segments[0].end, b=w.branch_step,
                                              diverge=info["diverge"], length=w.length, near_miss=a.near_miss,
                                              near_miss_outcome=info["near_miss"], attempts=1, failures=[])
        # the clips' actions first differ at diverge, at or after b; near_miss counts a near miss cut short as run
        d = info["diverge"]
        assert w.branch_step <= d < w.length and a.actions[:d] == w.actions[:d]
        assert a.actions[info["diverge"]] != w.actions[info["diverge"]]
        assert a.near_miss == (info["near_miss"] in ("ran", "cut"))
    pair = {"do_without", "do_with"}
    dropped = dataclasses.replace(single, clips=[c for c in single.clips if c.variant not in pair],
                                  dropped={"do": "single/do: SegmentFailed: test"},
                                  attempts={**single.attempts, "single/do": 5},
                                  failures={"single/do": ["SegmentFailed: test"] * 5},
                                  pairs={k: v for k, v in single.pairs.items() if k != "do"})
    assert single_family_record(dropped)["pairs"]["do"] == dict(dropped="single/do: SegmentFailed: test", attempts=5,
                                                                failures=["SegmentFailed: test"] * 5)
    both = single.clips + dropped.clips
    lengths = [c.length for c in both if c.variant.endswith("_with")]
    info = list(single.pairs.values()) + list(dropped.pairs.values())
    assert single_counts([single, dropped]) == dict(
        layouts=2, pairs=27, clips=54, steps=sum(c.length for c in both), dropped={"do": 1}, resamples=5,
        near_misses_run=sum(bool(c.near_miss) for c in both if c.variant.endswith("_without")),
        near_miss_outcomes=dict(sorted(Counter(p["near_miss"] for p in info).items())),
        diverge_after_branch=round(sum(p["diverge"] > p["b"] for p in info) / len(info), 4),
        length=dict(min=min(lengths), median=float(np.median(lengths)), max=max(lengths)))
    models = types.SimpleNamespace(threads=1, record=lambda: {"0": dict(path="ckpt.zip", md5="0" * 32)})
    record = single_record({"train": [single]}, models, CFG, clips_csv_before={})
    assert record["clip_indices"] == {v: PAIR_INDEX_BASE + i for i, v in enumerate(PAIR_VARIANTS)}
    assert (min(record["clip_indices"].values()), max(record["clip_indices"].values())) == (22, 49)
    assert [c["name"] for c in record["contexts"]] == [c.name for c in PAIR_CONTEXTS]
    assert record["contexts"][2] == dict(name="kp", type="kp", kind="event", event="key_picked",
                                         cut_event="key_picked", prefix=["stage_B"], category="FF")
    assert record["contexts"][9]["kind"] == "control" and record["contexts"][9]["event"] == ""
    assert (record["branch"], record["near_miss_p"]) == (CFG.single_branch, CFG.near_miss_p)
    assert record["layouts"] == {"train": [rec]} and record["counts"]["train"] == single_counts([single])
    assert record["clips_csv_before"] == {} and json.loads(json.dumps(record)) == record  # JSON-safe as it is


def test_outputs_are_found_and_removed_by_prefix_only(tmp_path):
    group = str(tmp_path)
    keep = [os.path.join(seed_dir(group, 0), "traj_data", "traj00_00_00.npz"),
            os.path.join(seed_dir(group, 0), "pretrain_model_462848.zip"),
            os.path.join(aggregate_dir(group), "traj_videos", "traj00_00_00.mp4")]
    synth = [os.path.join(seed_dir(group, 0), DATA_DIRS["train"], "traj10_00_00.npz"),
             os.path.join(seed_dir(group, 3), VIDEO_DIRS["test"], "traj23_00_00.mp4"),
             os.path.join(aggregate_dir(group), "synth_labels", "single", "labels", "preferences_raw.csv"),
             os.path.join(aggregate_dir(group), "synth_report.json")]
    for path in keep + synth:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        open(path, "w").close()
    found = existing_outputs(group)
    assert found == sorted([os.path.dirname(synth[0]), os.path.dirname(synth[1]),
                            os.path.join(aggregate_dir(group), "synth_labels"), synth[3]])
    with pytest.raises(ValueError):
        remove_outputs([os.path.dirname(keep[0])])
    remove_outputs(found)
    assert existing_outputs(group) == [] and all(os.path.exists(p) for p in keep)


def test_aggregate_copies_every_seed_folder(tmp_path):
    group = str(tmp_path)
    for seed in (0, 1):
        for split in ("train", "test"):
            for folder in (DATA_DIRS[split], VIDEO_DIRS[split]):
                os.makedirs(os.path.join(seed_dir(group, seed), folder))
                with open(os.path.join(seed_dir(group, seed), folder, f"traj{seed}{split}.x"), "w") as f:
                    f.write(f"{seed} {folder}")
    assert aggregate(group, (0, 1), videos=True) == {folder: 2 for folder in list(DATA_DIRS.values())
                                                     + list(VIDEO_DIRS.values())}
    copied = os.path.join(aggregate_dir(group), VIDEO_DIRS["test"], "traj1test.x")
    assert open(copied).read() == f"1 {VIDEO_DIRS['test']}"
    with pytest.raises(FileExistsError):
        aggregate(group, (0, 1), videos=False)


def test_git_state_takes_no_lock(monkeypatch):
    """git status runs with --no-optional-locks: it never creates .git/index.lock, which would make a git command
    the user runs meanwhile fail."""
    calls = []
    run = writer.subprocess.run

    def recording(args, **kwargs):
        calls.append(args)
        return run(args, **kwargs)

    monkeypatch.setattr(writer.subprocess, "run", recording)
    state = git_state()
    assert len(state["commit"]) == 40 and isinstance(state["dirty"], bool)
    assert calls and all(args[:2] == ["git", "--no-optional-locks"] for args in calls)


def test_cpu_record():
    cpu = cpu_record()
    assert set(cpu) == {"capability", "model", "machine"} and cpu["capability"] and isinstance(cpu["model"], str)


def test_write_json_replaces_atomically(tmp_path):
    """write_json goes through a temporary file renamed over the target (no half-written JSON), and file_state is
    {bytes, sha256} as append_clips_csv returns them."""
    path = str(tmp_path / "synth_dataset.json")
    write_json(path, dict(a=1))
    write_json(path, dict(b=[1, 2]))
    with open(path) as f:
        assert json.load(f) == dict(b=[1, 2])
    assert os.listdir(tmp_path) == ["synth_dataset.json"]
    assert file_state(path) == dict(bytes=os.path.getsize(path), sha256=sha256_of(path))
