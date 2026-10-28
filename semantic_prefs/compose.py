"""Compose RM training data from group C's labelled real clips, for train_rm.py:

  pretrain_only: group C's labels without the pairs that involve a clip of the excluded tries (default try 03, the
                 trained checkpoint's demonstration-like clips). The clips stay in test/0/traj_data.
  all_pairs:     group C's labels (optionally pretrain_only's) plus a scorer label (labels.label on the annotator's
                 default points) for every within-layout pair of the real clips that has none, one row per pair
                 (--mirror: both orders, as the real rows). Every clip is first replayed from its layout's seed and
                 must reproduce its stored observations and rewards. The clips stay in test/0/traj_data;
                 scored_clips.csv and scored_pairs.csv in the folder record what was scored.
  check:         exits with 1 unless <folder> is a composed folder in --test0 (run_RM_test.sh checks before training on
                 one).

Both write <out_dir>/<name>/labels/preferences_raw.csv, so an RM trains with --preference_dir=<out_dir>
--exp_group_name=<name>, and <out_dir>/<name>/source.json, the SHA-256 of the label file it was built from. Examples,
from the repo root:
  PYTHONPATH=./ python3 -m semantic_prefs.compose pretrain_only
  PYTHONPATH=./ python3 -m semantic_prefs.compose all_pairs
  PYTHONPATH=./ python3 -m semantic_prefs.compose all_pairs --exclude_tries 3
  PYTHONPATH=./ python3 -m semantic_prefs.compose all_pairs --scorer_only --mirror --name scorer_all_mirror
  PYTHONPATH=./ python3 -m semantic_prefs.compose check real_all
"""
import argparse
import hashlib
import itertools
import json
import os
import re
import shutil
import sys
from collections import Counter
from typing import NamedTuple

import numpy as np
import pandas as pd

GROUP_TEST0 = "logs/MiniGrid-BlockedUnlockPickup-v0/PPO/AEGIS_C_group/test/0"
REAL_LABELS = "/home/achouliaras/crowdsourcing-platform/label-studio/data/cgroup/labels/preferences_raw.csv"
LABEL_COLUMNS = ["filename", "label", "iteration", "round"]
REAL_CLIP = re.compile(r"^traj(\d{2})_(\d{2})_(\d{2})\.npz$")  # traj{RR}_{EE}_{TT}.npz: run, env, try
# all_pairs' default names, by (scorer_only, the excluded tries)
ALL_PAIRS_NAMES = {(False, ()): "real_all", (False, (3,)): "real_pretrain_all", (True, ()): "scorer_all",
                   (True, (3,)): "scorer_pretrain_all"}
MIRRORED = {"Left": "Right", "Right": "Left", "Equal": "Equal"}


def pair_names(filename):
    """The two clip stems of a label row's filename ('<A>__<B>.mp4')."""
    stem = filename[:-len(".mp4")] if filename.endswith(".mp4") else filename
    a, sep, b = stem.partition("__")
    if not sep:
        raise ValueError(f"not a '<A>__<B>' pair name: {filename!r}")
    return a, b


def try_of(name):
    """The try index of a real clip name traj{RR}_{EE}_{TT}."""
    return int(name.rsplit("_", 1)[1])


def real_labels(path=REAL_LABELS, exclude_tries=()):
    """Group C's label rows, without the rows that involve a clip of `exclude_tries`."""
    rows = pd.read_csv(path)
    keep = [not ({try_of(n) for n in pair_names(f)} & set(exclude_tries)) for f in rows["filename"]]
    return rows.loc[keep, LABEL_COLUMNS].reset_index(drop=True)


def _sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _write_source(target, **sources):
    """<target>/source.json: {name: {path, sha256}} of the files the folder was built from."""
    record = {name: dict(path=path, sha256=_sha256(path)) for name, path in sources.items()}
    with open(os.path.join(target, "source.json"), "w") as f:
        json.dump(record, f, indent=1)
        f.write("\n")


def check_folder(test0, name):
    """Problems of a composed folder (empty if an RM can train on it): its label file is missing."""
    labels = os.path.join(test0, name, "labels", "preferences_raw.csv")
    return [] if os.path.isfile(labels) else [f"{labels} not found"]


def _check_target(out_dir, name, overwrite):
    """The output folder, after refusing a name that is not one plain folder name, an existing folder without
    `overwrite`, and (even with it) an existing folder that is not a composed one: --overwrite deletes it, so an input
    folder such as traj_data/ must never qualify."""
    if not name or name in (".", "..") or os.sep in name or "/" in name:
        raise ValueError(f"the name must be one plain folder name, got {name!r}")
    target = os.path.join(out_dir, name)
    if os.path.exists(target):
        if not overwrite:
            raise FileExistsError(f"{target} exists (use --overwrite)")
        if not os.path.isfile(os.path.join(target, "labels", "preferences_raw.csv")):
            raise ValueError(f"{target} is not a composed folder (no labels/preferences_raw.csv): not overwriting it")
    return target


def _prepare(out_dir, name, overwrite):
    target = _check_target(out_dir, name, overwrite)
    if os.path.exists(target):
        shutil.rmtree(target)
    os.makedirs(os.path.join(target, "labels"))
    return target


def _write_labels(target, rows):
    path = os.path.join(target, "labels", "preferences_raw.csv")
    rows.to_csv(path, index=False)
    return path


def compose_pretrain_only(test0=GROUP_TEST0, name="real_pretrain_only", exclude_tries=(3,), real_path=REAL_LABELS,
                          overwrite=False):
    rows = real_labels(real_path, exclude_tries)
    target = _prepare(test0, name, overwrite)
    path = _write_labels(target, rows)
    _write_source(target, real=real_path)
    return {"labels": path, "rows": len(rows), "traj_data_dir": test0, "traj_data_subdir": "traj_data",
            "preference_dir": test0, "exp_group_name": name}


class RealClip(NamedTuple):
    """A real clip as the scorer sees it (labels.label reads success, score and length)."""
    file: str      # traj{RR}_{EE}_{TT}
    layout: tuple  # (RR, EE): its 4 tries share the layout
    try_: int
    seed: int
    length: int    # its first done + 1
    success: bool
    score: float
    scored: tuple  # the scored events that occurred, in EVENTS order


def replay_real_clip(env, path):
    """Replay a real clip from its layout's seed and annotate it with the default points. Raises ValueError unless
    the replay takes the clip's n steps (n = its first done + 1) and reproduces its last_obs, next_obs and rewards;
    the last next_obs of a success is not compared: it is the observation the VecEnv's auto-reset stored."""
    # Imported here, so that `check` (run before every RM line of run_RM_test.sh) stays without the env
    from semantic_prefs.annotator import replay
    from semantic_prefs.env import model_obs, real_seed

    file = os.path.basename(path)
    m = REAL_CLIP.match(file)
    if not m:
        raise ValueError(f"not a real clip name traj{{RR}}_{{EE}}_{{TT}}.npz: {file}")
    run, env_id, tt = map(int, m.groups())
    seed = real_seed(run, env_id)
    with np.load(path) as z:
        clip = {key: z[key] for key in ("last_obs", "next_obs", "actions", "rewards", "dones")}
    done = np.flatnonzero(clip["dones"])
    if not len(done):
        raise ValueError(f"{file} has no done, so no length")
    n = int(done[0]) + 1
    ann, observations, rewards = replay(env, seed, clip["actions"][:n])
    if len(rewards) != n:
        raise ValueError(f"{file} does not replay from seed {seed}: the episode ended after {len(rewards)} of its "
                         f"{n} steps")
    obs = [model_obs(img) for img in observations]
    compared = n - 1 if ann.success else n
    differing = {"last_obs": [t for t in range(n) if not np.array_equal(obs[t], clip["last_obs"][t])],
                 "next_obs": [t for t in range(compared) if not np.array_equal(obs[t + 1], clip["next_obs"][t])],
                 "rewards": [t for t in range(n) if np.float32(rewards[t]) != clip["rewards"][t]]}
    problems = [f"{key} differs on {len(steps)} of {n} steps, the first {steps[0]}" for key, steps in differing.items()
                if steps]
    if problems:
        raise ValueError(f"{file} does not replay from seed {seed}: {'; '.join(problems)}")
    return RealClip(file=file[:-len(".npz")], layout=(run, env_id), try_=tt, seed=seed, length=n,
                    success=ann.success, score=ann.score, scored=ann.scored)


def real_clips(traj_dir, exclude_tries=()):
    """RealClip of every real clip in `traj_dir` whose try is not excluded, in name order (replay_real_clip)."""
    from semantic_prefs.env import make_env

    files = sorted(f for f in os.listdir(traj_dir)
                   if REAL_CLIP.match(f) and try_of(f[:-len(".npz")]) not in exclude_tries)
    env = make_env()
    try:
        return [replay_real_clip(env, os.path.join(traj_dir, f)) for f in files]
    finally:
        env.close()


def _rate(k, n):
    return round(k / n, 4) if n else None


def compose_all_pairs(test0=GROUP_TEST0, name=None, exclude_tries=(), real_path=REAL_LABELS, mirror=False,
                      overwrite=False, scorer_only=False):
    """Group C's label rows (without those of `exclude_tries`, both orders as labelled) followed by a scorer label
    for every within-layout pair of the real clips that has none: one row <A>__<B>.mp4 per pair, A the lower try,
    labelled by labels.label on the clips' replayed annotation (with `mirror` also B__A). With `scorer_only` the
    scorer labels every within-layout pair and group C's rows are left out (their labels only measure the scorer's
    agreement). A clip that does not replay is refused, and nothing is written."""
    from semantic_prefs.labels import CATEGORIES, LABELS, REASONS, category, label

    exclude_tries = tuple(sorted(set(exclude_tries)))
    if not name:  # (as pretrain_only: an empty name means the default)
        name = ALL_PAIRS_NAMES.get((bool(scorer_only), exclude_tries))
        if name is None:
            raise ValueError(f"no default name when excluding tries {list(exclude_tries)}: pass --name")
    _check_target(test0, name, overwrite)  # refused before the replay (a few seconds for group C's 400 clips)
    real = real_labels(real_path, exclude_tries)
    traj_dir = os.path.join(test0, "traj_data")
    clips = real_clips(traj_dir, exclude_tries)
    known = {clip.file for clip in clips}
    rows_of = {}  # unordered pair -> [(its A, label)] of its real rows
    for f, lab in zip(real["filename"], real["label"]):
        a, b = pair_names(f)
        if not {a, b} <= known:
            raise ValueError(f"real label {f} names a clip that is not in {traj_dir}")
        rows_of.setdefault(frozenset((a, b)), []).append((a, lab))
    layouts = {}
    for clip in clips:
        layouts.setdefault(clip.layout, []).append(clip)
    scored, agreement = [], []  # agreement: (category, the scorer agrees with every real row of the pair)
    for layout in sorted(layouts):
        for a, b in itertools.combinations(sorted(layouts[layout], key=lambda c: c.try_), 2):
            lab, reason = label(a, b)
            existing = rows_of.get(frozenset((a.file, b.file)))
            if existing is not None:  # already labelled: its rows stay as they are (scorer_only: scored too)
                agreement.append((category(a, b), all(real_label == (lab if first == a.file else MIRRORED[lab])
                                                      for first, real_label in existing)))
                if not scorer_only:
                    continue
            scored.append(dict(filename=f"{a.file}__{b.file}.mp4", label=lab, reason=reason, category=category(a, b),
                               score_a=a.score, score_b=b.score, success_a=a.success, success_b=b.success,
                               length_a=a.length, length_b=b.length))
    rows = [(p["filename"], p["label"], p["reason"]) for p in scored]
    if mirror:
        rows += [("__".join(pair_names(f)[::-1]) + ".mp4", MIRRORED[lab], reason) for f, lab, reason in rows]
    rows = sorted(rows)  # by layout, then tries (the real rows' order)
    scored_rows = pd.DataFrame(dict(filename=[r[0] for r in rows], label=[r[1] for r in rows], iteration=0, round=0),
                               columns=LABEL_COLUMNS)
    if scorer_only:
        real = real.iloc[:0]
    target = _prepare(test0, name, overwrite)
    path = _write_labels(target, pd.concat([real, scored_rows], ignore_index=True))
    _write_source(target, real=real_path)
    pd.DataFrame([dict(file=c.file, seed=c.seed, length=c.length, success=c.success, score=c.score,
                       scored_events=";".join(c.scored)) for c in clips],
                 columns=["file", "seed", "length", "success", "score", "scored_events"]).to_csv(
        os.path.join(target, "scored_clips.csv"), index=False)
    pd.DataFrame(scored, columns=["filename", "label", "reason", "category", "score_a", "score_b", "success_a",
                                  "success_b", "length_a", "length_b"]).to_csv(
        os.path.join(target, "scored_pairs.csv"), index=False)
    labels, reasons = Counter(r[1] for r in rows), Counter(r[2] for r in rows)
    agree = sum(ok for _, ok in agreement)
    by_category = {}
    for cat in CATEGORIES:
        oks = [ok for c, ok in agreement if c == cat]
        by_category[cat] = dict(pairs=len(oks), agree=sum(oks), rate=_rate(sum(oks), len(oks)))
    return {"labels": path, "rows": len(real) + len(rows), "real_rows": len(real), "clips": len(clips),
            "scored_pairs": len(scored), "scored_rows": len(rows),
            "scored_labels": {lab: labels[lab] for lab in LABELS},
            "scored_reasons": {reason: reasons[reason] for reason in REASONS},
            "labelled_pairs": len(agreement), "agreement": agree, "agreement_rate": _rate(agree, len(agreement)),
            "agreement_by_category": by_category, "traj_data_dir": test0, "traj_data_subdir": "traj_data",
            "preference_dir": test0, "exp_group_name": name}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("what", choices=["pretrain_only", "all_pairs", "check"])
    parser.add_argument("folder", nargs="?", help="check: the composed folder in --test0 (e.g. real_all)")
    parser.add_argument("--test0", default=GROUP_TEST0, help="the folder holding traj_data/")
    parser.add_argument("--name", default=None, help="output folder name (default real_pretrain_only, and for "
                        "all_pairs real_all, or real_pretrain_all with --exclude_tries 3)")
    parser.add_argument("--exclude_tries", type=int, nargs="*", default=None,
                        help="real tries to leave out (default: 3 for pretrain_only, none for all_pairs)")
    parser.add_argument("--mirror", action="store_true", help="all_pairs: also write each scored pair as B__A")
    parser.add_argument("--scorer_only", action="store_true",
                        help="all_pairs: the scorer labels every within-layout pair, without group C's rows")
    parser.add_argument("--real_labels", default=REAL_LABELS)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.what == "check":
        if not args.folder:
            parser.error("check needs the composed folder's name")
        problems = check_folder(args.test0, args.folder)
        for problem in problems:
            print(f"{args.folder} is not a composed folder: {problem}; compose it first")
        return 1 if problems else 0
    try:
        if args.what == "pretrain_only":
            tries = (3,) if args.exclude_tries is None else tuple(args.exclude_tries)
            out = compose_pretrain_only(args.test0, args.name or "real_pretrain_only", tries, args.real_labels,
                                        args.overwrite)
        else:
            tries = () if args.exclude_tries is None else tuple(args.exclude_tries)
            out = compose_all_pairs(args.test0, args.name, tries, args.real_labels, args.mirror, args.overwrite, args.scorer_only)
    except (ValueError, FileExistsError, FileNotFoundError) as e:
        print(f"refused: {e}")
        return 1
    for key, value in out.items():
        print(f"{key}: {value}")
    print(f"train_rm.py: --traj_data_dir={out['traj_data_dir']} --traj_data_subdir={out['traj_data_subdir']} "
          f"--preference_dir={out['preference_dir']} --exp_group_name={out['exp_group_name']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
