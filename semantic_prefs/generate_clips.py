"""Generate the synthetic clip pools (SPEC.md, deliverable 1):

    python3 -m semantic_prefs.generate_clips [--preset default|quick] [--group_root DIR] [--overwrite] [field=value ...]

For each split (train, then the held-out test) it selects the layouts and grows each layout's family of clips
(behaviours.py). Every clip is replayed from its layout's double reset for its observations, rewards and video frames;
the replay must reproduce the generation-time annotation. Its memories come from the layout's memory seed's
pretraining policy (memories.py). The npz and mp4 of each clip go to its seed's folders XAI_EVAL/<s>/; all seeds are
then aggregated into test/0 with the clips CSVs and synth_dataset.json (writer.py), and the clip checks run.

The output root is the group folder, by default logs/MiniGrid-BlockedUnlockPickup-v0/PPO/AEGIS_C_group; it must exist.
Existing synth_* outputs are refused unless --overwrite, which deletes all of them (make_pairs' too) once the new
families are generated, and nothing else.

    python3 -m semantic_prefs.generate_clips --check_only [--group_root DIR]

reruns the checks on existing outputs with the config recorded in synth_dataset.json.

    python3 -m semantic_prefs.generate_clips --add_fast [--group_root DIR] [--overwrite]

adds the fast clip (clip index 21: a shortest noise-free solve, behaviours.generate_fast) of every layout of both pools
to an existing dataset, from its recorded config and layouts: their npz and mp4 in the seeds' folders and test/0, their
rows appended to the clips CSVs, and synth_dataset.json's "fast_clips" record. Every other file stays byte-identical
(checked by SHA-256). Refused if fast clips exist, unless --overwrite, which replaces the fast clips and deletes the
make_pairs outputs built from them (the plus_bfs rules' label files and synth_report_plus_bfs.json; rerun make_pairs
--add_missing). A new dataset gets them with include_fast=true.

    python3 -m semantic_prefs.generate_clips --add_single [--group_root DIR] [--overwrite]

adds the single rule's pair clips (clip indices 22-49: 14 pairs per layout, built pair-first,
behaviours.generate_single) of every layout of both pools to an existing dataset made before they existed, from its
recorded config and layouts:
their npz and mp4 in the seeds' folders and test/0, their rows appended to the clips CSVs, and synth_dataset.json's
"single_pairs" record; every other clip file stays byte-identical (checked by SHA-256). Refused if pair clips or
make_pairs outputs exist, unless --overwrite, which replaces the pair clips and deletes every make_pairs output (single
changes, and arbitrary and arbitrary_matched take their size and mix from it): rerun make_pairs afterwards. A new
dataset always gets them."""
import argparse
import dataclasses
import filecmp
import functools
import io
import json
import os
import shutil
import sys
import tempfile
import time
import types
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch as th
from gymnasium import spaces

from semantic_prefs.annotator import MILESTONES, PENALTIES
from semantic_prefs.annotator import EVENTS
from semantic_prefs.behaviours import (CONTRASTS, INTENDED, PAIR_CONTEXTS, PAIR_VARIANTS, RUN_BASE, SPLIT_IDS, accepts,
                                      crc32, generate_fast, generate_fast_split, generate_pools, generate_single,
                                      generate_single_split, intended_score, pair_clip_index, rng_from)
from semantic_prefs.config import (ALL_VARIANTS, DEFAULT_GROUP_ROOT, FAST, PAIR_INDEX_BASE, PLUS_BFS_RULES, PRESETS,
                                   Config, OutputRootError, parse_overrides)
from semantic_prefs.env import (REAL_SEEDS, SEED_BASE, SPLITS, XPLAIN_HELDOUT_SEEDS, Layout, LayoutSelector,
                                exact_signature, goal_behind_door, layout_signatures, make_env, reset_layout,
                                scene_from_reset, structural_signature)
from semantic_prefs.memories import MemoryModels
from semantic_prefs.pairing import LABEL_DIRS, OUTPUTS as PAIR_OUTPUTS, REPORT_PLUS_JSON
from semantic_prefs.videos import FRAME_SHAPE, clip_frames, count_frames, read_frames, write_video
from semantic_prefs.writer import (CLIPS_CSV, DATA_DIRS, DATASET_JSON, FAST_RECORD, SINGLE_RECORD, VIDEO_DIRS,
                                   aggregate, aggregate_dir, aggregate_files, append_clips_csv, clip_arrays, clip_row,
                                   cpu_record, dataset_record, event_columns, existing_outputs, fast_record,
                                   folder_bytes, npz_problems, output_hashes, pool_folders, read_clips_csv, read_npz,
                                   remove_outputs, replay_clip, replay_problems, seed_dir, sha256_of, single_record,
                                   file_state, truncate_clips_csv, write_clips_csv, write_json, write_npz)
from semantic_prefs.compose import stale_mixes
from src.algo.buffers.preference_buffer import PreferenceBuffer
from src.algo.reward_models.rm_trainer import RewardModelTrainer

CHECK_SAMPLE = 100      # clips per pool whose replay, video frames and memories the checks recompute
FRAME_TOLERANCE = 2.0   # mean absolute pixel difference of a decoded frame from its render (real videos: 0.4-0.5)
MEMORY_TOLERANCE = 1e-6  # recomputed memories under other versions or threads; otherwise bitwise
MAX_LISTED = 10         # problems listed per check
FAST_INDEX = ALL_VARIANTS.index(FAST)  # 21


class ChecksFailed(Exception):
    pass


class Refused(Exception):
    """The output root is missing, synthetic outputs exist there without --overwrite, or (--check_only) there are no
    outputs to check. The CLI exits with code 1, as for a refused output root (config.OutputRootError)."""


def _quiet(*args):
    pass


# --- generation -----------------------------------------------------------------------------------------------------
def write_split(cfg, split, families, models, env, log=None):
    """Replay, memories, npz and video of every clip of the split's families, in each memory seed's folders. Returns
    the clips CSV rows."""
    for seed in cfg.memory_seeds:
        for folder in pool_folders(split, cfg.videos):
            os.makedirs(os.path.join(seed_dir(cfg.group_dir, seed), folder), exist_ok=True)
    rows = []
    for i, family in enumerate(families):
        t0 = time.perf_counter()
        seed = family.layout.memory_seed
        folder = seed_dir(cfg.group_dir, seed)
        checkpoint, md5 = models.checkpoint(seed)
        for clip in family.clips:
            rep = replay_clip(env, clip.env_seed, clip.actions, cfg.points, render=cfg.videos)
            problems = replay_problems(clip, rep)
            if problems:
                raise RuntimeError(f"{split} {clip.stem}: the replay differs from the generation: {problems}")
            arrays = clip_arrays(rep, clip.actions)
            arrays["last_policy_mems"] = models.memories(seed, arrays["last_obs"])
            write_npz(os.path.join(folder, DATA_DIRS[split], clip.stem + ".npz"), arrays, cfg.clip_len,
                      cut=clip.clip_index >= PAIR_INDEX_BASE)
            if cfg.videos:
                write_video(os.path.join(folder, VIDEO_DIRS[split], clip.stem + ".mp4"),
                            clip_frames(rep.frames, clip.success), cfg.fps)
            rows.append(clip_row(clip, family.layout, checkpoint, md5, cfg.points))
        if log:
            log(f"{split} {i + 1}/{len(families)}: wrote {len(family.clips)} clips of seed {family.layout.seed} "
                f"(memory seed {seed}) in {time.perf_counter() - t0:.1f}s")
    return rows


def output_sizes(cfg):
    """Bytes per pool folder, over the seeds' folders and in test/0."""
    group = cfg.group_dir
    return {folder: dict(seeds=sum(folder_bytes(os.path.join(seed_dir(group, s), folder)) for s in cfg.memory_seeds),
                         aggregate=folder_bytes(os.path.join(aggregate_dir(group), folder)))
            for split in SPLITS for folder in pool_folders(split, cfg.videos)}


def outputs_to_replace(cfg, overwrite):
    """The existing synth_* outputs under the output root, which must exist; Refused if there are any without
    `overwrite`."""
    group = cfg.group_dir
    if not os.path.isdir(group):
        raise Refused(f"the output root {group} does not exist")
    existing = existing_outputs(group)
    if existing and not overwrite:
        raise Refused(f"{len(existing)} synthetic outputs exist under {group} (e.g. {existing[0]}); pass --overwrite "
                      f"to replace them")
    return existing


def generate(cfg, overwrite=False, check_sample=CHECK_SAMPLE, log=print):
    """Generate, write, aggregate and check both pools under cfg.group_dir. Returns the dataset record (also written
    as synth_dataset.json); raises ChecksFailed after recording the failures if a check fails. The existing synth_*
    outputs are only deleted once the new families are generated."""
    group, log = cfg.group_dir, log or _quiet
    existing = outputs_to_replace(cfg, overwrite)
    seconds, t0 = {}, time.perf_counter()
    models = MemoryModels(cfg)
    selector, env = LayoutSelector(cfg.layout_filters), make_env()
    pools = generate_pools(cfg, selector, env, log)
    seconds["families"] = time.perf_counter() - t0
    fast = {}
    if cfg.include_fast:  # after the families, from their layouts: its own generators, no family draw
        t0 = time.perf_counter()
        fast = {split: generate_fast_split(cfg, [f.layout for f in pools[split][0]], env, log) for split in SPLITS}
        seconds["fast"] = time.perf_counter() - t0
    t0 = time.perf_counter()  # the single pairs, likewise
    single = {split: generate_single_split(cfg, [f.layout for f in pools[split][0]], env, log) for split in SPLITS}
    seconds["single"] = time.perf_counter() - t0
    if existing:
        remove_outputs(existing)
        log(f"removed {len(existing)} existing synthetic outputs under {group}")
    t0 = time.perf_counter()
    rows = {split: write_split(cfg, split, pools[split][0], models, env, log) for split in SPLITS}
    fast_rows = {split: write_split(cfg, split, fast[split], models, env, log) for split in fast}
    single_rows = {split: write_split(cfg, split, single[split], models, env, log) for split in SPLITS}
    seconds["clips"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    copied = aggregate(group, cfg.memory_seeds, cfg.videos)
    agg = aggregate_dir(group)
    csv_before, single_before = {}, {}
    for split in SPLITS:  # the family rows, then the pair rows, then the fast rows (appended last, as --add_fast
        # appends them to a dataset: the same bytes either way)
        write_clips_csv(os.path.join(agg, CLIPS_CSV[split]), rows[split])
        single_before[split] = append_clips_csv(os.path.join(agg, CLIPS_CSV[split]), single_rows[split])
        if split in fast:
            csv_before[split] = append_clips_csv(os.path.join(agg, CLIPS_CSV[split]), fast_rows[split])
    seconds["aggregate"] = time.perf_counter() - t0
    extra = {FAST_RECORD: fast_record(fast, models, clips_csv_before=csv_before)} if fast else {}
    extra[SINGLE_RECORD] = single_record(single, models, cfg, clips_csv_before=single_before)
    record = dataset_record(cfg, pools, selector, models, aggregated=copied, sizes=output_sizes(cfg),
                            seconds=seconds, **extra)
    path = os.path.join(agg, DATASET_JSON)
    write_json(path, record)
    t0 = time.perf_counter()
    results, failures = check_outputs(cfg, check_sample, log)
    seconds["checks"] = time.perf_counter() - t0
    record.update(checks=results, check_failures=failures)
    write_json(path, record)
    if failures:
        raise ChecksFailed("; ".join(failures))
    return record


# --- checks ---------------------------------------------------------------------------------------------------------
def _listed(problems):
    return problems[:MAX_LISTED] + ([f"... {len(problems) - MAX_LISTED} more"] if len(problems) > MAX_LISTED else [])


def _expected_stem(row, split):
    return f"traj{RUN_BASE[split] + row.memory_seed:02d}_{row.seed_index:02d}_{row.clip_index:02d}"


def _check_files(cfg, split, df, models):
    """Names follow the run id rule and are unique; every seed's folders hold exactly its clips, test/0 holds all of
    them as byte-identical copies; checkpoints and md5s are the memory seeds'."""
    group, agg, problems = cfg.group_dir, aggregate_dir(cfg.group_dir), []
    if df.file.duplicated().any():
        problems.append("duplicate files")
    problems += [f"{row.file}: expected {_expected_stem(row, split)}" for row in df.itertuples()
                 if row.file != _expected_stem(row, split)]
    for seed, rows in df.groupby("memory_seed"):
        seed = int(seed)
        if seed not in models.paths:
            continue
        if (rows.checkpoint != models.checkpoint(seed)[0]).any() or (rows.checkpoint_md5 != models.md5[seed]).any():
            problems.append(f"memory seed {seed}: checkpoint or md5 differs from {models.checkpoint(seed)}")
    if set(df.memory_seed) - set(cfg.memory_seeds):
        problems.append(f"memory seeds {sorted(set(df.memory_seed))}")
    for folder, ext in zip(pool_folders(split, cfg.videos), (".npz", ".mp4")):
        names = set(df.file + ext)
        for seed in cfg.memory_seeds:
            path = os.path.join(seed_dir(group, seed), folder)
            found = set(os.listdir(path)) if os.path.isdir(path) else set()
            if found != set(df.file[df.memory_seed == seed] + ext):
                problems.append(f"{path}: {len(found)} files, not the CSV's")
        path = os.path.join(agg, folder)
        found = set(os.listdir(path)) if os.path.isdir(path) else set()
        if found != names:
            problems.append(f"{path}: {len(found)} files, not the CSV's {len(names)}")
            continue
        problems += [f"{folder}/{row.file}{ext}: the copy differs" for row in df.itertuples()
                     if not filecmp.cmp(os.path.join(path, row.file + ext),
                                        os.path.join(seed_dir(group, row.memory_seed), folder, row.file + ext),
                                        shallow=False)]
    return problems


def _check_npz(cfg, split, df):
    """Every npz: the format and clip rules; its length and success are the CSV's."""
    data, problems = os.path.join(aggregate_dir(cfg.group_dir), DATA_DIRS[split]), []
    for row in df.itertuples():
        arrays = read_npz(os.path.join(data, row.file + ".npz"))
        found = npz_problems(arrays, cfg.clip_len, cut=row.clip_index >= PAIR_INDEX_BASE)
        if not found and (len(arrays["actions"]) != row.length or (arrays["rewards"][-1] > 0) != row.success):
            found = [f"T {len(arrays['actions'])} / success {arrays['rewards'][-1] > 0} differ from the CSV"]
        problems += [f"{row.file}: {p}" for p in found]
    return problems


def _check_videos(cfg, split, df):
    """One video per clip, with T frames."""
    videos = os.path.join(aggregate_dir(cfg.group_dir), VIDEO_DIRS[split])
    with ThreadPoolExecutor(8) as pool:
        frames = list(pool.map(count_frames, [os.path.join(videos, f + ".mp4") for f in df.file]))
    return [f"{row.file}: {n} frames, {row.length} steps" for row, n in zip(df.itertuples(), frames)
            if n != row.length]


def _mad(a, b):
    return float(np.abs(a.astype(np.float32) - b.astype(np.float32)).mean())


def bitwise_memories(record, threads):
    """Whether recomputed memories must equal the stored ones bitwise: the same torch and numpy versions, thread
    count and CPU (capability and model) as recorded in synth_dataset.json; otherwise they need only be within
    MEMORY_TOLERANCE (another CPU capability changes the kernels, e.g. about 5e-7 with ATEN_CPU_CAPABILITY=default)."""
    return (record["versions"]["torch"], record["versions"]["numpy"], record["torch_threads"], record.get("cpu")) == \
        (th.__version__, np.__version__, threads, cpu_record())


def _check_sample(cfg, split, df, env, models, bitwise, sample):
    """A sample of clips: the replay from (env seed, double reset) reproduces the npz observations, rewards, starts
    and dones and the CSV's events, score and success; each video frame t is the render after action t (the last
    black on a success); recomputed memories are bitwise equal (within MEMORY_TOLERANCE under other versions,
    threads or CPU: bitwise_memories). Returns (problems, {max_memory_diff})."""
    rng = rng_from((cfg.dataset_seed, SPLIT_IDS[split], crc32("check")))
    picked = df.iloc[np.sort(rng.choice(len(df), min(sample, len(df)), replace=False))]
    agg, problems, max_diff = aggregate_dir(cfg.group_dir), [], 0.0
    for row in picked.itertuples(index=False):
        arrays = read_npz(os.path.join(agg, DATA_DIRS[split], row.file + ".npz"))
        rep = replay_clip(env, int(row.env_seed), arrays["actions"], cfg.points, render=cfg.videos)
        expected = clip_arrays(rep, arrays["actions"])
        problems += [f"{row.file}: replayed {key} differs" for key, value in expected.items()
                     if value.shape != arrays[key].shape or not np.array_equal(value, arrays[key])]
        ann, csv_row = rep.annotator, row._asdict()
        events = event_columns(ann.first, ann.counts)
        if any((None if pd.isna(csv_row[k]) else int(csv_row[k])) != v for k, v in events.items()) \
                or ann.score != row.score or ann.success != row.success:
            problems.append(f"{row.file}: replayed events differ from the CSV")
        memories = models.memories(int(row.memory_seed), arrays["last_obs"])
        diff = float(np.abs(memories - arrays["last_policy_mems"]).max())
        max_diff = max(max_diff, diff)
        if (bitwise and not np.array_equal(memories, arrays["last_policy_mems"])) or diff > MEMORY_TOLERANCE:
            problems.append(f"{row.file}: recomputed memories differ by {diff:.3g}")
        if cfg.videos:
            frames = read_frames(os.path.join(agg, VIDEO_DIRS[split], row.file + ".mp4"))
            renders = clip_frames(rep.frames, ann.success)
            if len(frames) != len(renders) or any(f.shape != FRAME_SHAPE for f in frames):
                problems.append(f"{row.file}: {len(frames)} frames of shape {frames[0].shape if frames else None}")
            elif max(_mad(f, r) for f, r in zip(frames, renders)) > FRAME_TOLERANCE:
                problems.append(f"{row.file}: a frame differs from the render after its action")
    return problems, dict(max_memory_diff=max_diff)


def _check_loader(cfg, split, df):
    """The pool loads through RewardModelTrainer.load_preference_data, as RM training reads it (--traj_data_dir=test/0
    --traj_data_subdir=<the pool's folder>): one episode per file with the CSV's lengths, and a few within-layout pairs
    with every label kind (written to a temporary folder)."""
    df = df.sort_values("file").reset_index(drop=True)
    index = {name: i for i, name in enumerate(df.file)}
    pairs = [(a, b) for _, rows in df.groupby("layout_index")
             for a, b in zip(rows.file.iloc[:-1].tolist(), rows.file.iloc[1:].tolist())]
    labels = [("Left", "Right", "Equal")[i % 3] for i in range(len(pairs))]
    if not pairs:
        return ["no within-layout pair to load"]
    buffer = PreferenceBuffer(int(df.length.sum()), spaces.Box(0, 255, (3, 7, 7), np.uint8), spaces.Discrete(7),
                              "cpu", n_envs=1, dim_policy_traj=64, gru_layers=1, synthetic_teacher=False)
    trainer = types.SimpleNamespace(preference_buffer=buffer)
    with tempfile.TemporaryDirectory() as tmp:
        os.makedirs(os.path.join(tmp, "labels"))
        pd.DataFrame(dict(filename=[f"{a}__{b}.mp4" for a, b in pairs], label=labels, iteration=0, round=0)).to_csv(
            os.path.join(tmp, "labels", "preferences_raw.csv"), index=False)
        train, val, episodes, n_pairs = RewardModelTrainer.load_preference_data(
            trainer, aggregate_dir(cfg.group_dir), tmp, traj_data_subdir=DATA_DIRS[split])
    problems = []
    lengths = (buffer.episode_index[:, 1] - buffer.episode_index[:, 0]).tolist()
    if episodes != len(df) or lengths != df.length.tolist():
        problems.append(f"{episodes} episodes loaded, lengths differ from the CSV's")
    loaded = sorted((int(i), int(j), float(y)) for d in (train, val)
                    for (i, j), y in zip(d["pair_indices"], d["pair_labels"]))
    mapped = sorted((index[a], index[b], dict(Left=0.0, Right=1.0, Equal=0.5)[y]) for (a, b), y in zip(pairs, labels))
    if n_pairs != len(pairs) or loaded != mapped:
        problems.append("the loaded pairs or labels differ from the written ones")
    return problems


def layout_of(env, split, index, memory_seed, seed_index, candidate, seed):
    """The env.Layout of a recorded layout, its scene and signatures re-derived from the double reset of `seed`."""
    reset_layout(env, seed)
    base = env.unwrapped
    return Layout(split, int(index), int(memory_seed), int(seed_index), int(candidate), int(seed),
                  scene_from_reset(base), exact_signature(base), structural_signature(base))


LAYOUT_FIELDS = ("split", "layout_index", "memory_seed", "seed_index", "candidate", "env_seed", "reset_convention",
                 "exact_signature", "structural_signature")


def recorded_layouts(record, split, env):
    """The layouts of a pool from synth_dataset.json's "layouts" (index order), each checked against its recorded
    signatures."""
    layouts = []
    for r in record["layouts"][split]:
        layout = layout_of(env, split, r["layout_index"], r["memory_seed"], r["seed_index"], r["candidate"],
                           r["env_seed"])
        if layout.record() != {k: r[k] for k in LAYOUT_FIELDS}:
            raise ValueError(f"{split} layout {r['layout_index']}: the double reset of seed {r['env_seed']} does not "
                             f"give the recorded signatures")
        layouts.append(layout)
    if [layout.index for layout in layouts] != list(range(len(layouts))):
        raise ValueError(f"{split}: recorded layout indices are not 0..{len(layouts) - 1}")
    return layouts


def _check_fast(cfg, split, df, fast_rec, env):
    """The fast clips of a pool: one per layout (clip index 21) unless recorded as dropped, each a natural success
    with every scored event once (score 6 by default), only planned steps (no noise, waypoint, near miss, dawdle or
    filler), eps and p 0; regenerated from the recorded config and layout, each gives the same actions as its npz.
    Returns (problems, {clips, shortest success of its layout, length stats})."""
    problems, agg = [], aggregate_dir(cfg.group_dir)
    fast = df[df.variant == FAST]
    if (df.clip_index == FAST_INDEX).sum() != len(fast) or (fast.clip_index != FAST_INDEX).any():
        problems.append(f"variant {FAST} is not exactly clip index {FAST_INDEX}")
    recorded = {r["layout_index"]: r for r in (fast_rec or {}).get("layouts", {}).get(split, [])}
    dropped = {i for i, r in recorded.items() if r["dropped"]}
    layouts = sorted(set(df.layout_index))
    per_layout = fast.layout_index.value_counts()
    for i in layouts:
        expected = 0 if i in dropped else 1
        if per_layout.get(i, 0) != expected:
            problems.append(f"{split} layout {i}: {per_layout.get(i, 0)} fast clips, expected {expected}")
    if fast_rec is not None and set(recorded) != set(layouts):
        problems.append(f"{split}: the fast record's layouts differ from the pool's")
    _, intended = INTENDED[FAST]
    score = intended_score(FAST, cfg.points)
    idle = ["steps_noise", "steps_near_miss", "steps_dawdle", "steps_filler"]
    shortest, margins = 0, []
    for row in fast.itertuples(index=False):
        counts = {c[len("count_"):]: int(getattr(row, c)) for c in df.columns if c.startswith("count_")}
        bad = [name for name, failed in (
            ("not a success", not row.success), (f"score {row.score} != {score}", row.score != score),
            ("success mode", row.success_mode != "natural"), ("eps or p", row.eps != 0 or row.waypoint_p != 0),
            ("non-planned steps", any(getattr(row, c) for c in idle)),
            ("milestone and penalty counts", any(counts[e] != intended.get(e, 0) for e in MILESTONES + PENALTIES)),
            ("branch", (row.branch_path, row.parent, row.branch_step) != (FAST, "root", 0))) if failed]
        problems += [f"{row.file}: {b}" for b in bad]
        others = df[(df.layout_index == row.layout_index) & df.success & (df.clip_index < FAST_INDEX)].length
        shortest += bool(len(others)) and row.length < others.min()
        if len(others):
            margins.append(int(others.min() - row.length))
        layout = layout_of(env, split, row.layout_index, row.memory_seed, row.seed_index, row.candidate,
                           row.env_seed)
        family = generate_fast(layout, cfg, env)
        actions = read_npz(os.path.join(agg, DATA_DIRS[split], row.file + ".npz"))["actions"]
        if not family.clips or list(family.clips[0].actions) != actions.tolist():
            problems.append(f"{row.file}: regenerating the fast clip gives other actions")
    lengths = fast.length.tolist()
    return problems, dict(clips=len(fast), dropped=len(dropped), shortest_success=int(shortest),
                          length=dict(min=min(lengths), median=float(np.median(lengths)), max=max(lengths))
                          if lengths else None,
                          margin_to_next_success=dict(min=min(margins), median=float(np.median(margins)))
                          if margins else None)


def _csv_clip(row):
    """A clips CSV row (itertuples) as the acceptance rule reads a clip: counts, length, success."""
    return types.SimpleNamespace(counts={e: int(getattr(row, f"count_{e}")) for e in EVENTS}, length=int(row.length),
                                 success=bool(row.success))


def _norm(value):
    """A clips CSV value as clip_row writes it, for comparison: missing (or an empty string, which reads back as
    missing) as None, numbers and booleans as floats."""
    if value is None or (not isinstance(value, str) and pd.isna(value)) or value == "":
        return None
    if isinstance(value, (bool, int, float, np.bool_, np.integer, np.floating)):
        return float(value)
    return value


def _check_single(cfg, split, df, single_rec, env):
    """The single pair clips of a pool (clip indices from 22): each variant at its clip index; per layout each
    context's 'without' and 'with' clips unless recorded as dropped; per pair: equal lengths and branch steps b, the
    same prefix and shared segments (ending at s and b), the npz actions equal before b and the observations and
    memories up to b, every 'without' step from b a near-miss or filler step and no 'with' step one, the acceptance
    rule, and a natural success only for rg's 'with' clip; regenerated from the recorded config and layout, every pair
    gives the same actions as its npz and the same clips CSV rows, and the same designs are dropped. Returns
    (problems, {pairs, dropped, near misses, length and branch stats})."""
    problems, data = [], os.path.join(aggregate_dir(cfg.group_dir), DATA_DIRS[split])
    pairs = df[df.clip_index >= PAIR_INDEX_BASE]
    problems += [f"{row.file}: variant {row.variant} at clip index {row.clip_index}" for row in pairs.itertuples()
                 if row.variant not in PAIR_VARIANTS or pair_clip_index(row.variant) != row.clip_index]
    recorded = {r["layout_index"]: r for r in (single_rec or {}).get("layouts", {}).get(split, [])}
    layouts = sorted(set(df.layout_index))
    if single_rec is not None and set(recorded) != set(layouts):
        problems.append(f"{split}: the single record's layouts differ from the pool's")
    by_key = {(int(row.layout_index), row.variant): row for row in pairs.itertuples(index=False)}
    n_pairs, dropped, near, lengths, from_start, shares = 0, 0, 0, [], 0, []
    for i in layouts:
        rec = recorded.get(i, {}).get("pairs", {})
        first = df[df.layout_index == i].iloc[0]
        layout = layout_of(env, split, int(i), int(first.memory_seed), int(first.seed_index), int(first.candidate),
                           int(first.env_seed))
        family = generate_single(layout, cfg, env)
        regenerated = family.by_variant
        for ctx, contrast in zip(PAIR_CONTEXTS, CONTRASTS):
            a, w = by_key.get((i, ctx.without)), by_key.get((i, ctx.with_))
            was_dropped = bool(rec.get(ctx.name, {}).get("dropped"))
            if ctx.name in family.dropped and (a is not None or w is not None):
                problems.append(f"{split} layout {i}: regenerating the {ctx.name} pair drops it")
            elif was_dropped and ctx.name not in family.dropped and a is None and w is None:
                problems.append(f"{split} layout {i}: the {ctx.name} pair is recorded as dropped, but regenerating "
                                f"gives it")
            if a is None or w is None:
                if a is not None or w is not None:
                    problems.append(f"{split} layout {i}: only one clip of the {ctx.name} pair")
                elif not was_dropped:
                    problems.append(f"{split} layout {i}: no {ctx.name} pair, not recorded as dropped")
                dropped += was_dropped
                continue
            if was_dropped:
                problems.append(f"{split} layout {i}: the {ctx.name} pair exists but is recorded as dropped")
            n_pairs += 1
            T, b = int(w.length), int(w.branch_step)
            seg_a, seg_w = json.loads(a.segments), json.loads(w.segments)
            s0 = seg_w[0][2]
            name = f"{a.file}__{w.file}"
            bad = [what for what, failed in (
                ("lengths differ", int(a.length) != T), ("branch steps differ", int(a.branch_step) != b),
                ("shared segments differ", [x[:3] for x in seg_a[:2]] != [x[:3] for x in seg_w[:2]]
                 or len(seg_a) != 3 or len(seg_w) != 3 or seg_w[1][1:3] != [s0, b]),
                ("branch step outside [s, T)", not s0 <= b < T),
                ("'without' steps from b not near-miss or filler steps",
                 int(a.steps_near_miss) + int(a.steps_filler) != T - b or int(a.steps_dawdle) != 0),
                ("'with' clip has idle or near-miss steps",
                 int(w.steps_near_miss) + int(w.steps_filler) + int(w.steps_dawdle) != 0),
                ("fails the acceptance rule", not accepts(contrast, _csv_clip(a), _csv_clip(w), cfg.points)),
                ("outcome", bool(a.success) or bool(w.success) != (ctx.event == "reached_goal")
                 or (bool(w.success) and w.success_mode != "natural"))) if failed]
            arrays = {r.file: read_npz(os.path.join(data, r.file + ".npz")) for r in (a, w)}
            xa, xw = arrays[a.file], arrays[w.file]
            if not (np.array_equal(xa["actions"][:b], xw["actions"][:b])
                    and np.array_equal(xa["last_obs"][:b + 1], xw["last_obs"][:b + 1])
                    and np.array_equal(xa["last_policy_mems"][:b + 1], xw["last_policy_mems"][:b + 1])):
                bad.append("the npz differ before the branch step")
            for r, x in ((a, xa), (w, xw)):
                clip = regenerated.get(r.variant)
                if clip is None or list(clip.actions) != x["actions"].tolist():
                    bad.append(f"regenerating {r.variant} gives other actions")
                elif clip is not None:
                    expected = clip_row(clip, layout, r.checkpoint, r.checkpoint_md5, cfg.points)
                    wrong = [k for k, v in expected.items() if _norm(v) != _norm(getattr(r, k))]
                    if wrong:
                        bad.append(f"regenerating {r.variant} gives other clips CSV columns {wrong[:5]}")
            problems += [f"{name}: {what}" for what in bad]
            near += bool(a.near_miss)
            lengths.append(T)
            from_start += b == s0
            shares.append((T - b) / max(T - s0, 1))
    stats = dict(pairs=n_pairs, dropped=dropped, near_misses_run=near,
                 length=dict(min=min(lengths), median=float(np.median(lengths)), max=max(lengths)) if lengths else None,
                 branch_at_stage_start=from_start,
                 differing_share_of_stage=round(float(np.mean(shares)), 3) if shares else None)
    return problems, stats


def _check_layouts(cfg, tables, env):
    """Each split has its cfg.n_layouts layouts, with memory seed memory_seeds[i % n] and EE i // n, one env seed
    SEED_BASE[split] + candidate each, and the CSV's signatures (re-derived from a double reset). No two layouts share
    a structural signature, within or across splits, and none fails a layout filter."""
    excluded = {"real": layout_signatures(REAL_SEEDS) if "real" in cfg.layout_filters else frozenset(),
                "heldout": layout_signatures(XPLAIN_HELDOUT_SEEDS) if "heldout" in cfg.layout_filters
                else frozenset()}
    problems, seen, n = [], {}, len(cfg.memory_seeds)
    columns = ["split", "layout_index", "memory_seed", "seed_index", "candidate", "env_seed", "reset_convention",
               "exact_signature", "structural_signature"]
    for split in SPLITS:
        df = tables[split]
        if (df.groupby("layout_index")[columns[2:]].nunique() > 1).any(axis=None) or (df.split != split).any():
            problems.append(f"{split}: a layout's clips disagree on its seeds or signatures")
        layouts = df.drop_duplicates("layout_index").sort_values("layout_index")
        if layouts.layout_index.tolist() != list(range(cfg.n_layouts(split))):
            problems.append(f"{split}: layout indices {layouts.layout_index.tolist()}")
        for row in layouts.itertuples(index=False):
            i, memory_seed, seed_index, candidate, seed = (int(getattr(row, k)) for k in columns[1:6])
            if (memory_seed, seed_index) != (cfg.memory_seeds[i % n], i // n) or seed != SEED_BASE[split] + candidate:
                problems.append(f"{split} layout {i}: memory seed, EE or env seed off the rules")
            reset_layout(env, seed)
            base = env.unwrapped
            scene, structural = scene_from_reset(base), structural_signature(base)
            layout = Layout(split, i, memory_seed, seed_index, candidate, seed, scene, exact_signature(base),
                            structural)
            if layout.record() != {k: getattr(row, k) for k in columns}:
                problems.append(f"{split} layout {i}: signatures differ from the CSV")
            failed = [name for name in ("real", "heldout") if structural in excluded[name]]
            if "goal_behind_door" in cfg.layout_filters and goal_behind_door(scene):
                failed.append("goal_behind_door")
            if structural in seen:
                failed.append(f"repeats {seen[structural]}")
            if failed:
                problems.append(f"{split} layout {i} (seed {seed}): {failed}")
            seen[structural] = f"{split} layout {i}"
    return problems


def check_outputs(cfg, sample=CHECK_SAMPLE, log=print, only=None, only_record=FAST_RECORD):
    """The clip checks of SPEC.md (Checks, generate_clips) on the outputs under cfg.group_dir, with cfg.include_fast
    the fast clips' (_check_fast) and the single pair clips' (_check_single). `only` ({split: clip files}) restricts
    the per-clip checks (npz, videos, and the replay, frame and memory sample, which then takes all of them) to those
    clips, e.g. the fast clips just added (their record in synth_dataset.json: `only_record`); the folder, loader,
    layout, fast and single checks always cover the whole pool. Returns (results, failures): per pool and check "pass"
    or the problems found, and one line per failed check."""
    agg, log = aggregate_dir(cfg.group_dir), log or _quiet
    with open(os.path.join(agg, DATASET_JSON)) as f:
        record = json.load(f)
    fast_rec, single_rec = record.get(FAST_RECORD), record.get(SINGLE_RECORD)
    tables = {split: read_clips_csv(os.path.join(agg, CLIPS_CSV[split])) for split in SPLITS}
    env, models = make_env(), MemoryModels(cfg)
    # bitwise only under the versions, threads and CPU of every clip checked (fast and pair clips may have come later)
    sources = [record[only_record]] if only is not None else [record] + [r for r in (fast_rec, single_rec)
                                                                          if r is not None]
    bitwise = all(bitwise_memories(r, models.threads) for r in sources)
    results, failures = {}, []

    def run(name, check, *args, **extra):
        """Record a check's problems (a crash counts as one), extra numbers and its time."""
        t0 = time.perf_counter()
        try:
            problems = check(*args)
        except Exception as e:  # noqa: BLE001 (a crashing check fails, the others still run)
            problems = [f"{type(e).__name__}: {e}"]
        if isinstance(problems, tuple):
            problems, more = problems
            extra.update(more)
        extra["seconds"] = round(time.perf_counter() - t0, 2)
        results[name] = dict(problems=_listed(problems), **extra) if problems else dict(status="pass", **extra)
        if problems:
            failures.append(f"{name}: {len(problems)} problems, e.g. {problems[0]}")
        log(f"check {name}: {'pass' if not problems else f'FAIL ({len(problems)}): {problems[:3]}'}"
            + "".join(f", {k} {v}" for k, v in extra.items()))

    for split in SPLITS:
        df = tables[split]
        sub = df if only is None else df[df.file.isin(set(only[split]))]
        n = min(sample, len(sub)) if only is None else len(sub)
        run(f"{split}/files", _check_files, cfg, split, df, models, clips=len(df))
        run(f"{split}/npz", _check_npz, cfg, split, sub, steps=int(sub.length.sum()))
        if cfg.videos:
            run(f"{split}/videos", _check_videos, cfg, split, sub)
        run(f"{split}/sample", _check_sample, cfg, split, sub, env, models, bitwise, n, clips=n,
            bitwise_expected=bitwise)
        run(f"{split}/loader", _check_loader, cfg, split, df)
        if cfg.include_fast or (df.variant == FAST).any():
            run(f"{split}/fast", _check_fast, cfg, split, df, fast_rec, env)
        if single_rec is not None or (df.clip_index >= PAIR_INDEX_BASE).any():
            run(f"{split}/single", _check_single, cfg, split, df, single_rec, env)
    run("layouts", _check_layouts, cfg, tables, env)
    return results, failures


# --- adding the fast clips to a dataset -----------------------------------------------------------------------------
def _fast_stems(record, split):
    """{memory seed: [fast clip stem]} of every recorded layout of the pool (whether or not its clip exists)."""
    stems = {}
    for r in record["layouts"][split]:
        stems.setdefault(int(r["memory_seed"]), []).append(
            f"traj{RUN_BASE[split] + int(r['memory_seed']):02d}_{int(r['seed_index']):02d}_{FAST_INDEX:02d}")
    return stems


def _fast_paths(cfg, record):
    """Every path a pool's fast clip may occupy: the npz and mp4 in its seed's folders and in test/0."""
    paths, agg = [], aggregate_dir(cfg.group_dir)
    for split in SPLITS:
        for seed, stems in _fast_stems(record, split).items():
            for folder, ext in zip(pool_folders(split, cfg.videos), (".npz", ".mp4")):
                for stem in stems:
                    paths += [os.path.join(seed_dir(cfg.group_dir, seed), folder, stem + ext),
                              os.path.join(agg, folder, stem + ext)]
    return paths


def _tail_rows(path, before):
    """The rows of a clips CSV after its first before["bytes"] bytes (the rows appended since), as strings."""
    with open(path, "rb") as f:
        header = f.readline()
        f.seek(before["bytes"])
        tail = f.read()
    return pd.read_csv(io.BytesIO(header + tail), dtype=str, keep_default_na=False)


def _truncate_kind(agg, rec, kind, is_kind):
    """Cut both clips CSVs back to the bytes recorded before a kind of clips was appended (rec["clips_csv_before"]),
    after checking that every row after them is of that kind (is_kind(variant)): clips appended later (another kind)
    would be cut too. Refused otherwise."""
    if rec is None or set(rec.get("clips_csv_before", {})) != set(SPLITS):
        raise Refused(f"{kind} are in the clips CSVs but synth_dataset.json does not record the bytes before them; "
                      f"regenerate the dataset (generate_clips --overwrite)")
    for split in SPLITS:
        path = os.path.join(agg, CLIPS_CSV[split])
        before = rec["clips_csv_before"][split]
        if os.path.getsize(path) < before["bytes"] or sha256_of(path, before["bytes"]) != before["sha256"]:
            raise Refused(f"{path}: its first {before['bytes']} bytes are not the ones recorded before the {kind}")
        other = [v for v in _tail_rows(path, before).variant if not is_kind(v)]
        if other:
            raise Refused(f"{path}: other clips ({sorted(set(other))[:3]}) were appended after the {kind}; regenerate "
                          f"the dataset (generate_clips --overwrite) to replace them")
    for split in SPLITS:
        truncate_clips_csv(os.path.join(agg, CLIPS_CSV[split]), rec["clips_csv_before"][split])


def _remove_fast(cfg, record, log):
    """Undo an earlier addition of the fast clips: delete their files, cut the clips CSVs back to their recorded
    bytes and drop the record (which add_fast then writes again)."""
    agg, fast_rec = aggregate_dir(cfg.group_dir), record.get(FAST_RECORD)
    tables = {split: read_clips_csv(os.path.join(agg, CLIPS_CSV[split])) for split in SPLITS}
    if any((t.variant == FAST).any() for t in tables.values()):
        _truncate_kind(agg, fast_rec, "fast clips", lambda v: v == FAST)
    removed = [p for p in _fast_paths(cfg, record) if os.path.exists(p)]
    for path in removed:
        os.remove(path)
    record.pop(FAST_RECORD, None)
    log(f"removed {len(removed)} fast clip files and their CSV rows")


def _plus_bfs_outputs(group):
    """make_pairs' outputs built from the fast clips that exist under `group`: the plus_bfs rules' label folders
    (both pools) and synth_report_plus_bfs.json."""
    agg = aggregate_dir(group)
    paths = [os.path.join(agg, LABEL_DIRS[split], rule) for split in SPLITS for rule in PLUS_BFS_RULES]
    return [p for p in paths + [os.path.join(agg, REPORT_PLUS_JSON)] if os.path.lexists(p)]


def _unchanged(group, before, fast_files, csv_before, original, removed=frozenset(), record_key=FAST_RECORD,
               kind="fast clip"):
    """The pre-existing outputs after an addition (of fast clips, or with record_key SINGLE_RECORD of single pair
    clips: `kind`): every file other than an added clip's (`fast_files`), the clips CSVs and the dataset JSON has its
    old SHA-256; the clips CSVs start with their old bytes; the dataset JSON keeps every original field but the
    addition's record; the `removed` files (make_pairs outputs built from earlier clips) are gone; nothing but added
    clip files is new. Returns (problems, counts)."""
    agg = os.path.relpath(aggregate_dir(group), group)
    csvs = {os.path.join(agg, CLIPS_CSV[split]): split for split in SPLITS}
    dataset = os.path.join(agg, DATASET_JSON)
    after = output_hashes(group)
    problems, same = [], 0
    for rel, digest in before.items():
        if rel in fast_files:
            continue
        if rel in removed:
            if rel in after:
                problems.append(f"{rel}: built from the old {kind}s, still present")
            continue
        if rel in csvs:
            b = csv_before[csvs[rel]]
            ok = sha256_of(os.path.join(group, rel), b["bytes"]) == b["sha256"]
        elif rel == dataset:
            with open(os.path.join(group, rel)) as f:
                now = json.load(f)
            ok = all(now.get(k) == v for k, v in original.items() if k != record_key)
        else:
            ok = after.get(rel) == digest
        same += ok
        if not ok:
            problems.append(f"{rel} changed")
    new = sorted(set(after) - set(before) - set(fast_files))
    problems += [f"{rel}: a new file that is not a {kind}'s" for rel in new]
    added = len([rel for rel in after if rel in fast_files])
    return problems, dict(files=len(before), unchanged=same, appended_csvs=len(csvs),
                          **({"new_fast_files": added, "removed_plus_bfs": len(removed)} if record_key == FAST_RECORD
                             else {"new_pair_files": added, "removed_label_outputs": len(removed)}))


def _remove_paths(paths):
    """Delete files and folders (make_pairs outputs built from clips being replaced)."""
    for path in paths:
        if os.path.isdir(path) and not os.path.islink(path):
            shutil.rmtree(path)
        else:
            os.remove(path)


def _provisional_record(path, record, key, flag):
    """Before an addition writes any clip: the clips CSVs' {bytes, sha256}, recorded under `key` in synth_dataset.json
    (status incomplete), so that if the addition is interrupted, `flag` --overwrite can cut the CSVs back. Returns
    them."""
    agg = os.path.dirname(path)
    csv_before = {split: file_state(os.path.join(agg, CLIPS_CSV[split])) for split in SPLITS}
    record[key] = dict(status=f"incomplete: being added by generate_clips {flag} (rerun it with --overwrite if it "
                              f"stopped)", clips_csv_before=csv_before)
    write_json(path, record)
    return csv_before


def add_fast(group_root=DEFAULT_GROUP_ROOT, overwrite=False, log=print):
    """Add the fast clip of every recorded layout of both pools to the dataset under `group_root` (module docstring):
    generated from the recorded config, their memories from each layout's memory seed checkpoint (the same recipe),
    npz and mp4 written to the seeds' folders and copied into test/0, rows appended to the clips CSVs, and
    synth_dataset.json's "fast_clips" record; then the clip checks on the new clips (the folder, loader and layout
    checks on the whole pools) and a check that every other output is unchanged (SHA-256 before and after). Refused
    if fast clips exist, unless `overwrite`: the fast clips are replaced, and the make_pairs outputs built from them
    (_plus_bfs_outputs) are deleted (recorded as "removed_plus_bfs"; make_pairs --add_missing writes them again).
    Nothing is deleted before the new clips are generated (and every checkpoint loaded), and a provisional record of
    the clips CSVs' bytes is written before any clip, so an interrupted addition can be redone with `overwrite`.
    Returns the fast record; ChecksFailed after recording the failures if a check fails."""
    log, t_start, seconds = log or _quiet, time.perf_counter(), {}
    cfg0 = recorded_config(group_root)
    group, agg = cfg0.group_dir, aggregate_dir(cfg0.group_dir)
    path = os.path.join(agg, DATASET_JSON)
    with open(path) as f:
        record = json.load(f)
    original = json.loads(json.dumps(record))
    present = [p for p in _fast_paths(cfg0, record) if os.path.exists(p)]
    tables = {split: read_clips_csv(os.path.join(agg, CLIPS_CSV[split])) for split in SPLITS}
    in_csv = sum(int((t.variant == FAST).sum()) for t in tables.values())
    stale = _plus_bfs_outputs(group)
    if (present or in_csv or FAST_RECORD in record or stale) and not overwrite:
        raise Refused(f"fast clips exist under {group} ({len(present)} files, {in_csv} CSV rows"
                      f"{', recorded' if FAST_RECORD in record else ''}, {len(stale)} plus_bfs label outputs); pass "
                      f"--overwrite to replace them")
    t0 = time.perf_counter()
    before = output_hashes(group)
    fast_files = {os.path.relpath(p, group) for p in _fast_paths(cfg0, record)}
    stale_rel = [os.path.relpath(p, group) for p in stale]
    removed = frozenset(rel for rel in before if any(rel == r or rel.startswith(r + os.sep) for r in stale_rel))
    seconds["hash_before"] = time.perf_counter() - t0
    # Everything that can fail without touching a file first (the checkpoints, the layouts, the clips): nothing is
    # removed before the new clips exist
    cfg = dataclasses.replace(cfg0, include_fast=True)
    t0 = time.perf_counter()
    env, models = make_env(), MemoryModels(cfg).load_all()
    layouts = {split: recorded_layouts(record, split, env) for split in SPLITS}
    fast = {split: generate_fast_split(cfg, layouts[split], env, log) for split in SPLITS}
    seconds["fast"] = time.perf_counter() - t0
    if present or in_csv or FAST_RECORD in record:
        _remove_fast(cfg0, record, log)
    _remove_paths(stale)  # built from the old fast clips: make_pairs --add_missing writes them again
    if stale:
        log(f"removed the plus_bfs label outputs built from the old fast clips ({len(removed)} files: "
            f"{', '.join(stale_rel)}); rerun python3 -m semantic_prefs.make_pairs --add_missing")
    csv_before = _provisional_record(path, record, FAST_RECORD, "--add_fast")
    t0 = time.perf_counter()
    rows = {split: write_split(cfg, split, fast[split], models, env, log) for split in SPLITS}
    seconds["clips"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    copied = {}
    for split in SPLITS:
        stems = {}
        for family in fast[split]:
            for clip in family.clips:
                stems.setdefault(clip.memory_seed, []).append(clip.stem)
        copied.update(aggregate_files(group, split, stems, cfg.videos))
        assert append_clips_csv(os.path.join(agg, CLIPS_CSV[split]), rows[split]) == csv_before[split]
    seconds["aggregate"] = time.perf_counter() - t0
    fast_rec = fast_record(fast, models, mode="added to an existing dataset (generate_clips --add_fast)",
                           clips_csv_before=csv_before, aggregated=copied, sizes=output_sizes(cfg),
                           removed_plus_bfs=stale_rel)
    record[FAST_RECORD] = fast_rec
    write_json(path, record)
    t0 = time.perf_counter()
    only = {split: [clip.stem for family in fast[split] for clip in family.clips] for split in SPLITS}
    results, failures = check_outputs(cfg, log=log, only=only)
    problems, counts = _unchanged(group, before, fast_files, csv_before, original, removed)
    results["preexisting_unchanged"] = dict(problems=problems[:MAX_LISTED], **counts) if problems else dict(
        status="pass", **counts)
    if problems:
        failures.append(f"preexisting_unchanged: {len(problems)} problems, e.g. {problems[0]}")
    log(f"check preexisting_unchanged: {'pass' if not problems else f'FAIL: {problems[:3]}'}, "
        + ", ".join(f"{k} {v}" for k, v in counts.items()))
    seconds["checks"] = time.perf_counter() - t0
    seconds["total"] = time.perf_counter() - t_start
    fast_rec.update(checks=results, check_failures=failures, seconds={k: round(v, 2) for k, v in seconds.items()})
    write_json(path, record)
    if failures:
        raise ChecksFailed("; ".join(failures))
    return fast_rec


# --- adding the single pair clips to a dataset ----------------------------------------------------------------------
def _single_paths(cfg, record):
    """Every path a pool's pair clips may occupy: per recorded layout and pair variant, the npz and mp4 in its seed's
    folders and in test/0."""
    paths, agg = [], aggregate_dir(cfg.group_dir)
    for split in SPLITS:
        for r in record["layouts"][split]:
            seed = int(r["memory_seed"])
            for variant in PAIR_VARIANTS:
                stem = f"traj{RUN_BASE[split] + seed:02d}_{int(r['seed_index']):02d}_{pair_clip_index(variant):02d}"
                for folder, ext in zip(pool_folders(split, cfg.videos), (".npz", ".mp4")):
                    paths += [os.path.join(seed_dir(cfg.group_dir, seed), folder, stem + ext),
                              os.path.join(agg, folder, stem + ext)]
    return paths


def _remove_single(cfg, record, log):
    """Undo an earlier addition of the single pair clips: delete their files, cut the clips CSVs back to their
    recorded bytes (refused if other clips were appended after them) and drop the record."""
    agg, rec = aggregate_dir(cfg.group_dir), record.get(SINGLE_RECORD)
    tables = {split: read_clips_csv(os.path.join(agg, CLIPS_CSV[split])) for split in SPLITS}
    if any((t.clip_index >= PAIR_INDEX_BASE).any() for t in tables.values()):
        _truncate_kind(agg, rec, "single pair clips", lambda v: v in PAIR_VARIANTS)
    removed = [p for p in _single_paths(cfg, record) if os.path.exists(p)]
    for path in removed:
        os.remove(path)
    record.pop(SINGLE_RECORD, None)
    log(f"removed {len(removed)} single pair clip files and their CSV rows")


def _label_outputs(group):
    """make_pairs' outputs that exist under `group` (every label folder and report: single's pairs change with the
    pair clips, and arbitrary and arbitrary_matched take their size and category mix from single)."""
    agg = aggregate_dir(group)
    return [os.path.join(agg, name) for name in PAIR_OUTPUTS if os.path.lexists(os.path.join(agg, name))]


def add_single(group_root=DEFAULT_GROUP_ROOT, overwrite=False, log=print):
    """Add the single pair clips (behaviours.generate_single) of every recorded layout of both pools to the dataset
    under `group_root` (module docstring): generated from the recorded config, their memories from each layout's
    memory seed checkpoint, npz and mp4 written to the seeds' folders and copied into test/0, rows appended to the
    clips CSVs, and synth_dataset.json's "single_pairs" record; then the clip checks on the new clips (the folder,
    loader, layout, fast and single checks on the whole pools) and a check that every other output is unchanged
    (SHA-256 before and after). Refused if pair clips or make_pairs outputs exist, unless `overwrite`: the pair clips
    are replaced and every make_pairs output is deleted (recorded as "removed_label_outputs"; rerun make_pairs).
    Nothing is deleted before the new pair clips are generated (and every checkpoint loaded), and a provisional record
    of the clips CSVs' bytes is written before any clip, so an interrupted addition can be redone with `overwrite`.
    On a dataset made before the pair clips, the record also keeps the pairing defaults of this addition (200 train
    pairs per rule), which recorded_config, and so make_pairs, then use. Composed folders built from the deleted label
    files (compose.stale_mixes) are reported. Returns the single record; ChecksFailed after recording the failures if
    a check fails."""
    log, t_start, seconds = log or _quiet, time.perf_counter(), {}
    cfg = recorded_config(group_root)
    group, agg = cfg.group_dir, aggregate_dir(cfg.group_dir)
    path = os.path.join(agg, DATASET_JSON)
    with open(path) as f:
        record = json.load(f)
    original = json.loads(json.dumps(record))
    present = [p for p in _single_paths(cfg, record) if os.path.exists(p)]
    tables = {split: read_clips_csv(os.path.join(agg, CLIPS_CSV[split])) for split in SPLITS}
    in_csv = sum(int((t.clip_index >= PAIR_INDEX_BASE).sum()) for t in tables.values())
    stale = _label_outputs(group)
    if (present or in_csv or SINGLE_RECORD in record or stale) and not overwrite:
        raise Refused(f"single pair clips or label outputs exist under {group} ({len(present)} pair clip files, "
                      f"{in_csv} CSV rows{', recorded' if SINGLE_RECORD in record else ''}, {len(stale)} make_pairs "
                      f"outputs); pass --overwrite to replace the pair clips and delete the make_pairs outputs")
    t0 = time.perf_counter()
    before = output_hashes(group)
    new_files = {os.path.relpath(p, group) for p in _single_paths(cfg, record)}
    stale_rel = [os.path.relpath(p, group) for p in stale]
    removed = frozenset(rel for rel in before if any(rel == r or rel.startswith(r + os.sep) for r in stale_rel))
    seconds["hash_before"] = time.perf_counter() - t0
    # Everything that can fail without touching a file first (the checkpoints, the layouts, the pairs): nothing is
    # removed before the new pair clips exist
    t0 = time.perf_counter()
    env, models = make_env(), MemoryModels(cfg).load_all()
    layouts = {split: recorded_layouts(record, split, env) for split in SPLITS}
    single = {split: generate_single_split(cfg, layouts[split], env, log) for split in SPLITS}
    seconds["single"] = time.perf_counter() - t0
    predates = "single_branch" not in record["config"]  # a dataset made before the pair clips
    if present or in_csv or SINGLE_RECORD in record:
        _remove_single(cfg, record, log)
    _remove_paths(stale)  # built from the old single: make_pairs writes them again
    if stale:
        log(f"removed the make_pairs outputs ({len(removed)} files: {', '.join(stale_rel)}); rerun python3 -m "
            f"semantic_prefs.make_pairs")
    csv_before = _provisional_record(path, record, SINGLE_RECORD, "--add_single")
    t0 = time.perf_counter()
    rows = {split: write_split(cfg, split, single[split], models, env, log) for split in SPLITS}
    seconds["clips"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    copied = {}
    for split in SPLITS:
        stems = {}
        for family in single[split]:
            for clip in family.clips:
                stems.setdefault(clip.memory_seed, []).append(clip.stem)
        copied.update(aggregate_files(group, split, stems, cfg.videos))
        assert append_clips_csv(os.path.join(agg, CLIPS_CSV[split]), rows[split]) == csv_before[split]
    seconds["aggregate"] = time.perf_counter() - t0
    # On a dataset made before the pair clips the recorded config (kept as generated) lacks the pair fields:
    # recorded_config then takes the branch rule from this record, and the pairing defaults a new dataset of its
    # preset gets now (default: 200 train pairs per rule)
    default = PRESETS[cfg.preset]["params"].get("train_pairs_per_rule",
                                                Config.__dataclass_fields__["train_pairs_per_rule"].default)
    extra = dict(pairing_defaults=dict(train_pairs_per_rule=default)) if predates else {}
    single_rec = single_record(single, models, cfg, mode="added to an existing dataset (generate_clips --add_single)",
                               clips_csv_before=csv_before, aggregated=copied, sizes=output_sizes(cfg),
                               removed_label_outputs=stale_rel, **extra)
    record[SINGLE_RECORD] = single_rec
    write_json(path, record)
    t0 = time.perf_counter()
    only = {split: [clip.stem for family in single[split] for clip in family.clips] for split in SPLITS}
    results, failures = check_outputs(cfg, log=log, only=only, only_record=SINGLE_RECORD)
    problems, counts = _unchanged(group, before, new_files, csv_before, original, removed, SINGLE_RECORD,
                                  "single pair clip")
    results["preexisting_unchanged"] = dict(problems=problems[:MAX_LISTED], **counts) if problems else dict(
        status="pass", **counts)
    if problems:
        failures.append(f"preexisting_unchanged: {len(problems)} problems, e.g. {problems[0]}")
    log(f"check preexisting_unchanged: {'pass' if not problems else f'FAIL: {problems[:3]}'}, "
        + ", ".join(f"{k} {v}" for k, v in counts.items()))
    seconds["checks"] = time.perf_counter() - t0
    seconds["total"] = time.perf_counter() - t_start
    single_rec.update(checks=results, check_failures=failures, seconds={k: round(v, 2) for k, v in seconds.items()})
    write_json(path, record)
    for name, problem in stale_mixes(agg):
        log(f"warning: {name} was composed from label files this addition deleted ({problem}): rerun python3 -m "
            f"semantic_prefs.compose mix --rule single --overwrite after make_pairs, and set aside the reward models "
            f"trained on it")
    if failures:
        raise ChecksFailed("; ".join(failures))
    return single_rec


def single_summary(single_rec):
    lines = []
    for split, c in single_rec["counts"].items():
        lengths = c["length"] or {}
        lines.append(f"{split} single pairs: {c['pairs']} over {c['layouts']} layouts ({c['clips']} clips, "
                     f"{c['steps']} steps; dropped {c['dropped']}, {c['resamples']} resamples, near misses run in "
                     f"{c['near_misses_run']}), length min {lengths.get('min')} median {lengths.get('median')} max "
                     f"{lengths.get('max')}")
    if "seconds" in single_rec:
        lines.append("seconds: " + ", ".join(f"{k} {v:.1f}" for k, v in single_rec["seconds"].items()))
    if single_rec.get("removed_label_outputs"):
        lines.append(f"removed the make_pairs outputs ({', '.join(single_rec['removed_label_outputs'])}): rerun "
                     f"python3 -m semantic_prefs.make_pairs")
    return "\n".join(lines)


def fast_summary(fast_rec):
    lines = []
    for split, c in fast_rec["counts"].items():
        lengths = c["length"] or {}
        lines.append(f"{split} fast clips: {c['clips']} of {c['layouts']} layouts ({c['dropped']} dropped, "
                     f"{c['resamples']} resamples), {c['steps']} steps, length min {lengths.get('min')} median "
                     f"{lengths.get('median')} max {lengths.get('max')}")
    if "seconds" in fast_rec:
        lines.append("seconds: " + ", ".join(f"{k} {v:.1f}" for k, v in fast_rec["seconds"].items()))
    if fast_rec.get("removed_plus_bfs"):
        removed = ", ".join(fast_rec["removed_plus_bfs"])
        lines.append(f"removed the plus_bfs label outputs of the old fast clips ({removed}): rerun python3 -m "
                     f"semantic_prefs.make_pairs --add_missing")
    return "\n".join(lines)


# --- CLI ------------------------------------------------------------------------------------------------------------
def recorded_config(group_root=DEFAULT_GROUP_ROOT):
    """The config recorded in synth_dataset.json under `group_root`, with that root. Refused if there is none."""
    path = os.path.join(aggregate_dir(Config(group_root=group_root).group_dir), DATASET_JSON)
    if not os.path.isfile(path):
        raise Refused(f"{path} not found: generate the clip pools first (python3 -m semantic_prefs.generate_clips)")
    with open(path) as f:
        record = json.load(f)
    recorded = dict(record["config"])
    include_fast = bool(recorded.get("include_fast", False)) or FAST_RECORD in record
    single = record.get(SINGLE_RECORD)
    if "single_branch" not in recorded and single is not None:
        # A dataset made before the pair clips, which --add_single added (the recorded config is kept as generated):
        # their branch rule and the pairing defaults of that addition
        recorded["single_branch"] = single.get("branch", "uniform")
        recorded.update(single.get("pairing_defaults", {}))
    return Config(**{**recorded, "group_root": group_root, "include_fast": include_fast})


def summary(record):
    lines = []
    for split in SPLITS:
        c = record["counts"][split]
        lines.append(f"{split}: {c['layouts']} layouts, {c['clips']} clips ({c['successes']} successes), "
                     f"{c['steps']} steps; {c['replaced_layouts']} layouts replaced, {c['resamples']} resamples, "
                     f"dropped {c['dropped']}")
    lines.append("sizes (MB, seed folders / test/0): " + ", ".join(
        f"{k} {v['seeds'] / 1e6:.1f}/{v['aggregate'] / 1e6:.1f}" for k, v in record["sizes"].items()))
    lines.append("seconds: " + ", ".join(f"{k} {v:.1f}" for k, v in record["seconds"].items()))
    if FAST_RECORD in record:
        lines.append(fast_summary(record[FAST_RECORD]))
    if SINGLE_RECORD in record:
        lines.append(single_summary(record[SINGLE_RECORD]))
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python3 -m semantic_prefs.generate_clips",
                                     description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--preset", default="default", choices=sorted(PRESETS))
    parser.add_argument("--group_root", help="output root, the group folder (default: the preset's; the default "
                                             "preset writes to logs/MiniGrid-BlockedUnlockPickup-v0/PPO/AEGIS_C_group)")
    parser.add_argument("--overwrite", action="store_true",
                        help="delete every existing synth_* output under the group folder (make_pairs' included); "
                             "nothing else is touched")
    parser.add_argument("--check_sample", type=int, default=CHECK_SAMPLE,
                        help="clips per pool whose replay, video frames and memories the checks recompute")
    parser.add_argument("--check_only", action="store_true",
                        help="only rerun the checks on existing outputs, with the recorded config")
    parser.add_argument("--add_fast", action="store_true",
                        help="add the fast clips (clip index 21) to an existing dataset, nothing else changed; with "
                             "--overwrite, replace earlier fast clips (only those) and delete the plus_bfs label "
                             "outputs built from them (rerun make_pairs --add_missing)")
    parser.add_argument("--add_single", action="store_true",
                        help="add the single pair clips (clip indices 22-49) to an existing dataset made before them; "
                             "with --overwrite, replace earlier pair clips and delete every make_pairs output (rerun "
                             "make_pairs)")
    parser.add_argument("overrides", nargs="*", metavar="field=value", help="Config field overrides (config.py)")
    args = parser.parse_args(argv)
    log = functools.partial(print, flush=True)
    try:
        if args.add_fast and args.add_single:
            parser.error("--add_fast and --add_single are separate runs")
        if args.add_single:
            if args.overrides or args.check_only or args.preset != "default":
                parser.error("--add_single uses the recorded config: no overrides, --preset or --check_only")
            try:
                single_rec = add_single(args.group_root or DEFAULT_GROUP_ROOT, args.overwrite, log)
                failures = []
            except ChecksFailed as e:
                failures = [str(e)]
                with open(os.path.join(aggregate_dir(recorded_config(args.group_root or DEFAULT_GROUP_ROOT)
                                                     .group_dir), DATASET_JSON)) as f:
                    single_rec = json.load(f)[SINGLE_RECORD]
            log(single_summary(single_rec))
        elif args.add_fast:
            if args.overrides or args.check_only or args.preset != "default":
                parser.error("--add_fast uses the recorded config: no overrides, --preset or --check_only")
            try:
                fast_rec = add_fast(args.group_root or DEFAULT_GROUP_ROOT, args.overwrite, log)
                failures = []
            except ChecksFailed as e:
                failures = [str(e)]
                with open(os.path.join(aggregate_dir(recorded_config(args.group_root or DEFAULT_GROUP_ROOT)
                                                     .group_dir), DATASET_JSON)) as f:
                    fast_rec = json.load(f)[FAST_RECORD]
            log(fast_summary(fast_rec))
        elif args.check_only:
            if args.overrides or args.overwrite:
                parser.error("--check_only uses the recorded config: no overrides or --overwrite")
            cfg = recorded_config(args.group_root or DEFAULT_GROUP_ROOT)
            results, failures = check_outputs(cfg, args.check_sample, log)
        else:
            try:
                overrides = parse_overrides(args.overrides)
                if args.group_root is not None:
                    overrides["group_root"] = args.group_root
                cfg = Config.from_preset(args.preset, **overrides)
            except OutputRootError:
                raise
            except (TypeError, ValueError) as e:
                parser.error(str(e))
            log(f"preset {cfg.preset}: {PRESETS[cfg.preset]['description']}\noutput root {cfg.group_dir}")
            try:
                record = generate(cfg, args.overwrite, args.check_sample, log)
                failures = []
            except ChecksFailed as e:
                failures = [str(e)]
                with open(os.path.join(aggregate_dir(cfg.group_dir), DATASET_JSON)) as f:
                    record = json.load(f)
            log(summary(record))
    except (Refused, OutputRootError) as e:  # a refused run: exit code 1
        sys.exit(f"generate_clips: {e}")
    if failures:
        log("CHECKS FAILED:\n" + "\n".join(failures))
        sys.exit(1)
    log("all checks passed")


if __name__ == "__main__":
    main()
