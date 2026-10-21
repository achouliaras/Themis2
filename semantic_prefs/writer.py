"""Clip files, folders and tables (SPEC.md, Output layout). Under the group folder (AEGIS_C_group):

    XAI_EVAL/<s>/synth_traj_data/traj{10+s}_{EE}_{TT}.npz         train pool: the layouts of memory seed s
    XAI_EVAL/<s>/synth_traj_videos/traj{10+s}_{EE}_{TT}.mp4
    XAI_EVAL/<s>/synth_test_traj_data/traj{20+s}_{EE}_{TT}.npz    held-out pool
    XAI_EVAL/<s>/synth_test_traj_videos/traj{20+s}_{EE}_{TT}.mp4
    test/0/synth_traj_data/, synth_traj_videos/, synth_test_traj_data/, synth_test_traj_videos/   all seeds (copies)
    test/0/synth_clips.csv, synth_test_clips.csv, synth_dataset.json

The fast clips (clip index 21, config.include_fast) and the single pair clips (clip indices 22-49,
behaviours.generate_single) live in the same folders: their rows are appended to the clips CSVs (append_clips_csv: the
bytes before are kept) and synth_dataset.json records them under "fast_clips" and "single_pairs". A pair clip is cut at
its pair's event step, so its failures may be shorter than clip_len (npz_problems' `cut`).

Every synthetic output's name starts with synth_, and nothing else in the group folder is touched. An npz holds the
real clips' 7 keys in their order (src/generate_trajectories.py), written with np.savez_compressed, whose bytes depend
only on the arrays."""
import datetime
import glob
import hashlib
import json
import os
import platform
import shutil
import subprocess
from collections import Counter
from dataclasses import dataclass

import gymnasium
import imageio
import imageio_ffmpeg
import minigrid
import numpy as np
import pandas as pd
import stable_baselines3
import torch

from semantic_prefs.annotator import EVENTS, replay, scored_events
from semantic_prefs.behaviours import PAIR_CONTEXTS, PAIR_VARIANTS, SPLIT_IDS
from semantic_prefs.calibration import ACTION_LIST
from semantic_prefs.config import ALL_VARIANTS, FAST, PAIR_INDEX_BASE, PRESETS, REPO_ROOT
from semantic_prefs.env import SPLITS, model_obs
from semantic_prefs.planner import IDLE_TAGS, TAGS

PREFIX = "synth_"
DATA_DIRS = {"train": "synth_traj_data", "test": "synth_test_traj_data"}
VIDEO_DIRS = {"train": "synth_traj_videos", "test": "synth_test_traj_videos"}
CLIPS_CSV = {"train": "synth_clips.csv", "test": "synth_test_clips.csv"}
DATASET_JSON = "synth_dataset.json"
FAST_RECORD = "fast_clips"  # synth_dataset.json's record of the fast clips (the other fields stay as generated)
SINGLE_RECORD = "single_pairs"  # and of the single pair clips

NPZ_KEYS = ("last_obs", "next_obs", "last_policy_mems", "actions", "rewards", "episode_starts", "dones")
NPZ_FORMAT = dict(last_obs=(np.uint8, (3, 7, 7)), next_obs=(np.uint8, (3, 7, 7)),
                  last_policy_mems=(np.float32, (1, 64)), actions=(np.int64, ()), rewards=(np.float32, ()),
                  episode_starts=(np.bool_, ()), dones=(np.bool_, ()))
N_ACTIONS = len(ACTION_LIST)


# --- folders --------------------------------------------------------------------------------------------------------
def seed_dir(group_dir, seed):
    """A memory seed's run folder, XAI_EVAL/<s> (it also holds the seed's real clips and checkpoints)."""
    return os.path.join(group_dir, "XAI_EVAL", str(seed))


def aggregate_dir(group_dir):
    """test/0: the folder the real clips are aggregated into (the log dir's default group name)."""
    return os.path.join(group_dir, "test", "0")


def existing_outputs(group_dir):
    """The synthetic outputs under the group folder: the synth_* entries of XAI_EVAL/<s>/ and test/0/ (make_pairs'
    included), sorted."""
    seeds = os.path.join(glob.escape(group_dir), "XAI_EVAL", "*", PREFIX + "*")
    aggregated = os.path.join(glob.escape(aggregate_dir(group_dir)), PREFIX + "*")
    return sorted(glob.glob(seeds) + glob.glob(aggregated))


def remove_outputs(paths):
    """Delete synth_* files and folders (anything else is refused)."""
    for path in paths:
        if not os.path.basename(path).startswith(PREFIX):
            raise ValueError(f"not a synthetic output: {path}")
        if os.path.isdir(path) and not os.path.islink(path):
            shutil.rmtree(path)
        else:
            os.remove(path)


def folder_bytes(path):
    return sum(os.path.getsize(os.path.join(path, name)) for name in os.listdir(path)) if os.path.isdir(path) else 0


# --- replay and arrays ----------------------------------------------------------------------------------------------
@dataclass
class Replay:
    annotator: object
    observations: list  # HWC: the reset observation, then one per step
    rewards: list
    reset_obs: object   # after a success, the next reset's observation (SB3's auto-reset); else None
    frames: list        # env.render() after each action, if rendered


def replay_clip(env, env_seed, actions, points, render=False):
    """Replay `actions` from the layout's double reset (rendering after each action if `render`), then reset once more
    after a success: next_obs[-1] of a success is that reset's observation, the seed's third layout, as SB3's
    auto-reset gave the real clips."""
    frames = []
    ann, observations, rewards = replay(env, env_seed, actions, points,
                                        (lambda e: frames.append(e.render())) if render else None)
    reset_obs = env.reset()[0] if ann.success else None
    return Replay(ann, observations, rewards, reset_obs, frames)


def replay_problems(clip, rep):
    """Where a replay differs from the clip's generation-time annotation and rewards (empty if nowhere)."""
    ann, problems = rep.annotator, []
    if len(rep.observations) != clip.length + 1:
        problems.append(f"{len(rep.observations) - 1} steps replayed of {clip.length}")
    if ann.events != list(clip.events):
        problems.append("events")
    if ann.first != clip.first or ann.counts != clip.counts:
        problems.append("first steps or counts")
    if ann.score != clip.score or ann.success != clip.success:
        problems.append(f"score {ann.score} / success {ann.success}")
    if rep.rewards != list(clip.rewards):
        problems.append("rewards")
    return problems


def clip_arrays(rep, actions):
    """The npz arrays of a replayed clip without last_policy_mems (computed from last_obs, memories.py). The
    observations are C-contiguous, as they load from the file (a stack of transposed views is channels-last)."""
    obs = [model_obs(img) for img in rep.observations]
    T = len(obs) - 1
    next_obs = obs[1:]
    if rep.reset_obs is not None:
        next_obs[-1] = model_obs(rep.reset_obs)
    starts, dones = np.zeros(T, dtype=bool), np.zeros(T, dtype=bool)
    starts[0] = dones[-1] = True  # a failure's last done is forced, as generate_trajectories.py does at the cut
    return dict(last_obs=np.ascontiguousarray(np.stack(obs[:-1])), next_obs=np.ascontiguousarray(np.stack(next_obs)),
                actions=np.asarray(actions, dtype=np.int64), rewards=np.asarray(rep.rewards, dtype=np.float32),
                episode_starts=starts, dones=dones)


def npz_problems(arrays, clip_len, cut=False):
    """The format problems of a clip's arrays (keys in file order); empty if none. The 7 keys in order with their
    dtypes and shapes, 1 <= T <= clip_len, m[0] = 0, episode_starts only at 0 and dones only at T - 1, a reward only
    at a success's last step (success iff rewards[-1] > 0), a failure of exactly clip_len steps (unless `cut`: a
    single pair clip, cut at its pair's event step), valid actions, and next_obs[t] = last_obs[t + 1]."""
    if tuple(arrays) != NPZ_KEYS:
        return [f"keys {tuple(arrays)}"]
    T = len(arrays["actions"])
    problems = [f"{key} {arrays[key].dtype} {arrays[key].shape}" for key, (dtype, shape) in NPZ_FORMAT.items()
                if arrays[key].dtype != dtype or arrays[key].shape != (T,) + shape]
    if problems:
        return problems
    if not 1 <= T <= clip_len:
        return [f"T = {T}"]
    starts, dones, rewards = arrays["episode_starts"], arrays["dones"], arrays["rewards"]
    checks = {
        "m[0] != 0": np.any(arrays["last_policy_mems"][0] != 0),
        "episode_starts": not starts[0] or starts[1:].any(),
        "dones": not dones[-1] or dones[:-1].any(),
        "rewards before the last step or negative": np.any(rewards[:-1] != 0) or rewards[-1] < 0,
        f"a failure of {T} steps": rewards[-1] <= 0 and T != clip_len and not cut,
        "actions": not np.isin(arrays["actions"], np.arange(N_ACTIONS)).all(),
        "next_obs[:-1] != last_obs[1:]": not np.array_equal(arrays["next_obs"][:-1], arrays["last_obs"][1:]),
    }
    return [name for name, failed in checks.items() if failed]


def write_npz(path, arrays, clip_len, cut=False):
    """Write a clip's arrays in NPZ_KEYS order (np.savez_compressed), after checking their format (npz_problems)."""
    arrays = {key: arrays[key] for key in NPZ_KEYS}
    problems = npz_problems(arrays, clip_len, cut)
    if problems:
        raise ValueError(f"{path}: {problems}")
    np.savez_compressed(path, **arrays)


def read_npz(path):
    """{key: array} in the file's key order."""
    with np.load(path) as z:
        return {key: z[key] for key in z.files}


# --- the clips CSV --------------------------------------------------------------------------------------------------
def event_columns(first, counts):
    """first_<event> (step, or None) and count_<event> of every event, in EVENTS order."""
    return {**{f"first_{e}": first.get(e) for e in EVENTS}, **{f"count_{e}": int(counts.get(e, 0)) for e in EVENTS}}


def action_columns(actions, tags, inert, events, carried):
    """n_<action> per action; <tag>_<action> and <tag>_<action>_inert per step tag (segment kind) and action;
    event_<action>, the steps that fired an event (diagnostics included); idle_carrying_<action>, the idle steps
    taken while carrying an object."""
    n = np.zeros((len(TAGS), N_ACTIONS), dtype=int)
    k = np.zeros_like(n)
    fired, carrying = np.zeros(N_ACTIONS, dtype=int), np.zeros(N_ACTIONS, dtype=int)
    for action, tag, no_op, step_events, obj in zip(actions, tags, inert, events, carried):
        n[TAGS.index(tag), action] += 1
        k[TAGS.index(tag), action] += no_op
        fired[action] += bool(step_events)
        carrying[action] += tag in IDLE_TAGS and obj is not None
    columns = {f"n_{a}": int(n[:, i].sum()) for i, a in enumerate(ACTION_LIST)}
    for j, tag in enumerate(TAGS):
        for i, a in enumerate(ACTION_LIST):
            columns[f"{tag}_{a}"] = int(n[j, i])
            columns[f"{tag}_{a}_inert"] = int(k[j, i])
    columns.update({f"event_{a}": int(fired[i]) for i, a in enumerate(ACTION_LIST)})
    columns.update({f"idle_carrying_{a}": int(carrying[i]) for i, a in enumerate(ACTION_LIST)})
    return columns


def clip_row(clip, layout, checkpoint, md5, points):
    """The clips CSV row of a clip (SPEC.md, Clips CSV). `file` is the npz/mp4 stem used in pair names."""
    record = layout.record()
    assert (record["layout_index"], record["memory_seed"], record["env_seed"]) == \
        (clip.layout_index, clip.memory_seed, clip.env_seed)
    scored = set(scored_events(points))
    row = dict(file=clip.stem, split=clip.split, layout_index=clip.layout_index, memory_seed=clip.memory_seed,
               seed_index=clip.seed_index, clip_index=clip.clip_index, checkpoint=checkpoint, checkpoint_md5=md5,
               env_seed=clip.env_seed, candidate=record["candidate"], reset_convention=record["reset_convention"],
               exact_signature=record["exact_signature"], structural_signature=record["structural_signature"],
               family=clip.family_id, variant=clip.variant, branch_path=clip.branch_path, parent=clip.parent,
               branch_step=clip.branch_step,
               segments=json.dumps([[s.node, s.start, s.end, s.attempt] for s in clip.segments]),
               entropy=json.dumps([int(v) for v in clip.entropy]), attempts=clip.attempts,
               eps=clip.eps, waypoint_p=clip.waypoint_p, success_mode=clip.success_mode, near_miss=clip.near_miss,
               dawdle_target=clip.dawdle_target)
    row.update({f"steps_{tag}": n for tag, n in clip.tag_counts().items()})
    row.update(steps_idle=sum(clip.tags.count(tag) for tag in IDLE_TAGS), filler_start=clip.filler_start,
               length=clip.length, success=clip.success, score=clip.score,
               scored_events=";".join(e for e in EVENTS if e in scored and e in clip.first))
    row.update(event_columns(clip.first, clip.counts))
    row.update(action_columns(clip.actions, clip.tags, clip.inert, clip.events, clip.carried))
    return row


NULLABLE_INTS = ("dawdle_target", "filler_start") + tuple(f"first_{e}" for e in EVENTS)
# Read as strings: a hex digest or signature may look like a number
STRINGS = ("file", "split", "checkpoint", "checkpoint_md5", "reset_convention", "exact_signature",
           "structural_signature", "family", "variant", "branch_path", "parent", "segments", "entropy", "success_mode",
           "scored_events")


def clips_table(rows):
    """The clips CSV as a DataFrame: missing steps stay empty (nullable integers), not floats."""
    df = pd.DataFrame(rows)
    return df.astype({**{c: "Int64" for c in NULLABLE_INTS if c in df}, **({"near_miss": "boolean"}
                                                                          if "near_miss" in df else {})})


def write_clips_csv(path, rows):
    clips_table(rows).to_csv(path, index=False)


def sha256_of(path, size=None):
    """SHA-256 hex digest of the file (of its first `size` bytes if given)."""
    digest, left = hashlib.sha256(), size
    with open(path, "rb") as f:
        while left is None or left > 0:
            block = f.read(1 << 20 if left is None else min(1 << 20, left))
            if not block:
                break
            digest.update(block)
            if left is not None:
                left -= len(block)
    return digest.hexdigest()


def append_clips_csv(path, rows):
    """Append `rows` to an existing clips CSV without rewriting it: the same columns in the same order (checked
    against its header), formatted by the same table code as write_clips_csv. The bytes before stay as they were, so
    write_clips_csv(path, old_rows + rows) gives the same file. Returns {bytes, sha256} of the file before."""
    before = dict(bytes=os.path.getsize(path), sha256=sha256_of(path))
    table = clips_table(rows)
    header = list(pd.read_csv(path, nrows=0).columns)
    if list(table.columns) != header:
        raise ValueError(f"{path}: the rows' columns differ from the CSV's header")
    with open(path, "rb") as f:
        f.seek(-1, os.SEEK_END)
        if f.read(1) != b"\n":
            raise ValueError(f"{path} does not end with a newline")
    with open(path, "a") as f:
        table.to_csv(f, index=False, header=False)
    return before


def truncate_clips_csv(path, before):
    """Undo append_clips_csv: cut the file back to its recorded size, after checking those bytes' digest."""
    if os.path.getsize(path) < before["bytes"] or sha256_of(path, before["bytes"]) != before["sha256"]:
        raise ValueError(f"{path}: its first {before['bytes']} bytes are not the recorded ones")
    os.truncate(path, before["bytes"])


def output_files(group_dir):
    """Every file of the synthetic outputs under the group folder (existing_outputs, folders walked), relative to it,
    sorted."""
    files = []
    for path in existing_outputs(group_dir):
        if os.path.isdir(path):
            files += [os.path.join(base, name) for base, _, names in os.walk(path) for name in names]
        else:
            files.append(path)
    return sorted(os.path.relpath(path, group_dir) for path in files)


def output_hashes(group_dir):
    """{relative path: sha256} of output_files(group_dir)."""
    return {rel: sha256_of(os.path.join(group_dir, rel)) for rel in output_files(group_dir)}


def read_clips_csv(path):
    """The clips CSV with its dtypes (missing steps as <NA>) and floats exactly as written (round trip: score ties
    under a float point system stay ties)."""
    return pd.read_csv(path, dtype={**{c: "Int64" for c in NULLABLE_INTS}, **{c: str for c in STRINGS},
                                    "near_miss": "boolean"},
                       keep_default_na=False, na_values=[""], float_precision="round_trip")


# --- aggregation ----------------------------------------------------------------------------------------------------
def pool_folders(split, videos):
    return (DATA_DIRS[split],) + ((VIDEO_DIRS[split],) if videos else ())


def aggregate(group_dir, memory_seeds, videos):
    """Copy every seed's pool folders into test/0 (flat: the run id in the names keeps them unique), as was done for
    the real clips. Returns {folder: files copied}."""
    copied = {}
    for split in SPLITS:
        for folder in pool_folders(split, videos):
            target = os.path.join(aggregate_dir(group_dir), folder)
            os.makedirs(target, exist_ok=True)
            n = 0
            for seed in memory_seeds:
                source = os.path.join(seed_dir(group_dir, seed), folder)
                for name in sorted(os.listdir(source)):
                    if os.path.exists(os.path.join(target, name)):
                        raise FileExistsError(os.path.join(target, name))
                    shutil.copyfile(os.path.join(source, name), os.path.join(target, name))
                    n += 1
            copied[folder] = n
    return copied


def aggregate_files(group_dir, split, files, videos):
    """Copy the clips `files` ({memory seed: [stem]}) of a pool from their seeds' folders into test/0 (an incremental
    aggregate). Existing targets are refused. Returns {folder: files copied}."""
    copied = {}
    for folder, ext in zip(pool_folders(split, videos), (".npz", ".mp4")):
        target = os.path.join(aggregate_dir(group_dir), folder)
        pairs = [(os.path.join(seed_dir(group_dir, seed), folder, stem + ext), os.path.join(target, stem + ext))
                 for seed, stems in sorted(files.items()) for stem in sorted(stems)]
        clash = [t for _, t in pairs if os.path.exists(t)]
        if clash:
            raise FileExistsError(clash[0])
        for source, dest in pairs:
            shutil.copyfile(source, dest)
        copied[folder] = len(pairs)
    return copied


# --- the dataset JSON -----------------------------------------------------------------------------------------------
def versions():
    return dict(python=platform.python_version(), numpy=np.__version__, torch=torch.__version__,
                gymnasium=gymnasium.__version__, minigrid=minigrid.__version__,
                stable_baselines3=stable_baselines3.__version__, pandas=pd.__version__, imageio=imageio.__version__,
                imageio_ffmpeg=imageio_ffmpeg.__version__, ffmpeg=imageio_ffmpeg.get_ffmpeg_version())


def cpu_record():
    """The CPU the memories were computed on: torch's CPU capability (the kernels ATen dispatches to, e.g. AVX2;
    ATEN_CPU_CAPABILITY overrides it) and the CPU model. Memories are bitwise reproducible only on the same."""
    model = platform.processor()
    try:
        with open("/proc/cpuinfo") as f:
            model = next((line.split(":", 1)[1].strip() for line in f if line.startswith("model name")), model)
    except OSError:
        pass
    return dict(capability=torch.backends.cpu.get_cpu_capability(), model=model, machine=platform.machine())


def git_state():
    """The repo's commit and whether the working tree differs from it. Read-only: --no-optional-locks keeps git
    status from taking .git/index.lock to refresh the index, which a git command run meanwhile would fail on."""
    def git(*args):
        return subprocess.run(["git", "--no-optional-locks", *args], cwd=REPO_ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    try:
        return dict(commit=git("rev-parse", "HEAD"), dirty=bool(git("status", "--porcelain")))
    except (OSError, subprocess.CalledProcessError) as e:
        return dict(commit=None, dirty=None, error=str(e))


def package_sha1():
    """SHA-1 of this package's sources (the generator's code, which a dirty tree's commit doesn't pin)."""
    root = os.path.dirname(os.path.abspath(__file__))
    digest = hashlib.sha1()
    for path in sorted(glob.glob(os.path.join(root, "*.py"))):
        digest.update(os.path.basename(path).encode())
        with open(path, "rb") as f:
            digest.update(f.read())
    return digest.hexdigest()


def family_record(family):
    return dict(**family.layout.record(), family=f"{family.layout.split}_{family.layout.index:03d}",
                eps=family.eps, waypoint_p=family.waypoint_p, entropy=[int(v) for v in family.entropy],
                clips=len(family.clips), dropped=family.dropped, resamples=family.resamples,
                failures=family.failures, ok=family.ok, reason=family.reason, seconds=round(family.seconds, 3))


def pool_counts(families, replaced):
    clips = [clip for family in families for clip in family.clips]
    return dict(layouts=len(families), clips=len(clips), steps=sum(c.length for c in clips),
                successes=sum(c.success for c in clips), replaced_layouts=len(replaced),
                resamples=sum(f.resamples for f in families),
                dropped=dict(sorted(Counter(v for f in families for v in f.dropped).items())),
                variants=dict(sorted(Counter(c.variant for c in clips).items())),
                success_modes=dict(sorted(Counter(c.success_mode for c in clips if c.success).items())),
                near_misses_run=sum(bool(c.near_miss) for c in clips if not c.success))


def dataset_record(cfg, pools, selector, models, **extra):
    """synth_dataset.json: config, code and library versions, the CPU, threads, point system, checkpoints with md5,
    the RNG derivation, every layout with its family draws (and the replaced ones), skipped candidates and counts."""
    return dict(
        created=datetime.datetime.now().isoformat(timespec="seconds"),
        config=cfg.to_dict(), preset_description=PRESETS[cfg.preset]["description"],
        git=git_state(), package_sha1=package_sha1(), versions=versions(), cpu=cpu_record(),
        torch_threads=models.threads,
        points=cfg.points, scored_events=list(scored_events(cfg.points)), checkpoints=models.record(),
        rng=dict(dataset_seed=cfg.dataset_seed, split_ids=SPLIT_IDS,
                 segments="SeedSequence([dataset_seed, split_id, layout_index, crc32(branch_path), attempt])",
                 family="SeedSequence([dataset_seed, split_id, layout_index, crc32('family')])",
                 pairing="SeedSequence([dataset_seed, split_id, crc32(rule)])"),
        layouts={split: [family_record(f) for f in pools[split][0]] for split in SPLITS},
        replaced={split: [family_record(f) for f in pools[split][1]] for split in SPLITS},
        skipped_candidates={split: dict(sorted(selector.skipped[split].items())) for split in SPLITS},
        candidates_checked={split: selector.next_candidate[split] for split in SPLITS},
        counts={split: pool_counts(*pools[split]) for split in SPLITS},
        **extra)


FAST_RNG = "SeedSequence([dataset_seed, split_id, layout_index, crc32('fast'), attempt])"


def fast_family_record(family):
    """A layout's fast clip in synth_dataset.json: its file, length and tries, or why it was dropped."""
    layout, clip = family.layout, (family.clips[0] if family.clips else None)
    return dict(split=layout.split, layout_index=layout.index, memory_seed=layout.memory_seed,
                seed_index=layout.seed_index, env_seed=layout.seed, family=f"{layout.split}_{layout.index:03d}",
                file=clip.stem if clip else None, length=clip.length if clip else None,
                entropy=[int(v) for v in clip.entropy] if clip else None,
                attempts=family.attempts.get(FAST), failures=family.failures, dropped=family.dropped,
                seconds=round(family.seconds, 3))


def fast_counts(families):
    lengths = [f.clips[0].length for f in families if f.clips]
    return dict(layouts=len(families), clips=len(lengths), steps=int(sum(lengths)),
                dropped=sum(not f.clips for f in families), resamples=sum(f.resamples for f in families),
                length=dict(min=min(lengths), median=float(np.median(lengths)), max=max(lengths)) if lengths else None)


def fast_record(fast, models, **extra):
    """synth_dataset.json's "fast_clips": when and with what code, versions, CPU and threads the fast clips were made,
    their RNG and clip index, and per layout its fast clip. `fast`: {split: fast families}."""
    return dict(
        created=datetime.datetime.now().isoformat(timespec="seconds"),
        git=git_state(), package_sha1=package_sha1(), versions=versions(), cpu=cpu_record(),
        torch_threads=models.threads, checkpoints=models.record(), variant=FAST, clip_index=ALL_VARIANTS.index(FAST),
        definition="a shortest solve B K D U R G within full's event structure (each of full's events at most once, "
                   "no key pickup while the ball blocks, the ball dropped on a drop cell), from a joint BFS over the "
                   "whole state, drawn uniformly among all shortest solves by the clip's own generator; no noise, "
                   "waypoints, dawdling or late success (behaviours.generate_fast)",
        rng=FAST_RNG,
        layouts={split: [fast_family_record(f) for f in families] for split, families in fast.items()},
        counts={split: fast_counts(families) for split, families in fast.items()},
        **extra)


def write_json(path, record):
    """Write `record` as JSON through a temporary file in the same folder, renamed over `path` (an interruption never
    leaves a half-written file). The temporary name starts with a dot, so a leftover is never taken for a synth_*
    output."""
    tmp = os.path.join(os.path.dirname(path), f".{os.path.basename(path)}.tmp")
    with open(tmp, "w") as f:
        json.dump(record, f, indent=1)
        f.write("\n")
    os.replace(tmp, path)


def file_state(path):
    """{bytes, sha256} of a file, as append_clips_csv returns for the bytes before an append."""
    return dict(bytes=os.path.getsize(path), sha256=sha256_of(path))


SINGLE_RNG = ("parts: SeedSequence([dataset_seed, split_id, layout_index, crc32('single/<context>/<part>'), attempt]) "
              "for the prefix, with and without parts; pair draws (branch step, near-miss coin): "
              "SeedSequence([dataset_seed, split_id, layout_index, crc32('single_pairs')])")


def single_family_record(family):
    """A layout's single pairs in synth_dataset.json: per context its two files, stage start s, branch step b, length
    T, near miss and tries, or why it was dropped."""
    layout, by_variant = family.layout, family.by_variant
    pairs = {}
    for ctx in PAIR_CONTEXTS:
        without, with_ = by_variant.get(ctx.without), by_variant.get(ctx.with_)
        path = f"single/{ctx.name}"
        if without is None or with_ is None:
            pairs[ctx.name] = dict(dropped=family.dropped.get(ctx.name), attempts=family.attempts.get(path),
                                   failures=family.failures.get(path, []))
            continue
        info = family.pairs.get(ctx.name, {})
        pairs[ctx.name] = dict(files=[without.stem, with_.stem], s=without.segments[0].end, b=without.branch_step,
                               diverge=info.get("diverge"), length=with_.length, near_miss=without.near_miss,
                               near_miss_outcome=info.get("near_miss"), attempts=family.attempts.get(path),
                               failures=family.failures.get(path, []))
    return dict(split=layout.split, layout_index=layout.index, memory_seed=layout.memory_seed,
                seed_index=layout.seed_index, env_seed=layout.seed, family=f"{layout.split}_{layout.index:03d}",
                eps=family.eps, waypoint_p=family.waypoint_p, entropy=[int(v) for v in family.entropy], pairs=pairs,
                seconds=round(family.seconds, 3))


def single_counts(families):
    """A pool's single pairs: counts, drops, resamples, the near misses of the 'without' clips (run: completed or cut
    short by the clip's end, as the clips CSV's near_miss; cut: cut short), lengths, and the share of pairs whose clips
    take the same actions for a while after the branch step (diverge > b)."""
    clips = [c for f in families for c in f.clips]
    with_ = [c for c in clips if c.variant.endswith("_with")]  # one per pair
    lengths = [c.length for c in with_]
    info = [p for f in families for p in f.pairs.values()]
    outcomes = Counter(p["near_miss"] for p in info)
    return dict(layouts=len(families), pairs=len(with_), clips=len(clips), steps=int(sum(c.length for c in clips)),
                dropped=dict(sorted(Counter(k for f in families for k in f.dropped).items())),
                resamples=sum(f.resamples for f in families),
                near_misses_run=sum(bool(c.near_miss) for c in clips if c.variant.endswith("_without")),
                near_miss_outcomes=dict(sorted(outcomes.items())),
                diverge_after_branch=round(sum(p["diverge"] > p["b"] for p in info) / len(info), 4) if info else None,
                length=dict(min=min(lengths), median=float(np.median(lengths)), max=max(lengths)) if lengths else None)


def single_record(single, models, cfg, **extra):
    """synth_dataset.json's "single_pairs": when and with what code, versions, CPU and threads the single pair clips
    were made, their design and RNG, and per layout its pairs. `single`: {split: generate_single families}."""
    return dict(
        created=datetime.datetime.now().isoformat(timespec="seconds"),
        git=git_state(), package_sha1=package_sha1(), versions=versions(), cpu=cpu_record(),
        torch_threads=models.threads, checkpoints=models.record(),
        clip_indices=dict(zip(PAIR_VARIANTS, range(PAIR_INDEX_BASE, PAIR_INDEX_BASE + len(PAIR_VARIANTS)))),
        contexts=[dict(name=c.name, type=c.type, kind=c.kind, event=c.event, cut_event=c.cut_event,
                       prefix=[f.__name__ for f in c.prefix], category=c.category) for c in PAIR_CONTEXTS],
        branch=cfg.single_branch, near_miss_p=cfg.near_miss_p,
        definition="pair-first: a prefix of the main-line stages to the context's stage start s; the 'with' clip runs "
                   "the stage and ends on its cut event's step e (T = e + 1); the 'without' clip shares the 'with' "
                   "clip's steps up to the branch step b in [s, e] (outside the doorway), then runs its near miss "
                   "(when drawn) and event-free idle steps up to T (behaviours.generate_single)",
        rng=SINGLE_RNG,
        layouts={split: [single_family_record(f) for f in families] for split, families in single.items()},
        counts={split: single_counts(families) for split, families in single.items()},
        **extra)
