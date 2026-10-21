"""Compose RM training data from the real (group C) and synthetic preference data, for train_rm.py:

  pretrain_only: group C's labels without the pairs that involve a clip of the excluded tries (default try 03, the
                 trained checkpoint's demonstration-like clips). The clips stay in test/0/traj_data.
  mix:           one folder whose traj_data/ links the real clips (test/0/traj_data) and the synthetic train pool
                 (test/0/synth_traj_data), with one label file: the real rows (optionally pretrain_only's) plus a
                 synthetic rule's train rows. Real and synthetic clips are never paired with each other.

Both write <out_dir>/<name>/labels/preferences_raw.csv (and the mix its <out_dir>/<name>/traj_data/), so an RM trains
with --preference_dir=<out_dir> --exp_group_name=<name> (and, for the mix, --traj_data_dir=<out_dir>/<name>), and
<out_dir>/<name>/source.json, the SHA-256 of the label files it was built from. Names must not start with 'synth_'
(generate_clips --overwrite deletes those). A mix is stale once its rule's train label file changes (make_pairs, or
generate_clips --add_single, which deletes it): `check` exits with 1 for a stale folder (run_RM_test.sh checks before
training on a mix). Examples, from the repo root:
  PYTHONPATH=./ python3 -m semantic_prefs.compose pretrain_only
  PYTHONPATH=./ python3 -m semantic_prefs.compose mix --rule single
  PYTHONPATH=./ python3 -m semantic_prefs.compose check mix_real_single
"""
import argparse
import hashlib
import json
import os
import shutil
import sys

import pandas as pd

GROUP_TEST0 = "logs/MiniGrid-BlockedUnlockPickup-v0/PPO/AEGIS_C_group/test/0"
REAL_LABELS = "/home/achouliaras/crowdsourcing-platform/label-studio/data/cgroup/labels/preferences_raw.csv"
LABEL_COLUMNS = ["filename", "label", "iteration", "round"]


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


def synth_label_path(test0, rule):
    return os.path.join(test0, "synth_labels", rule, "labels", "preferences_raw.csv")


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
    """Problems of a composed folder (empty if it is current): its synthetic train label file is missing, or differs
    from the one it was built from (source.json's SHA-256; a folder composed before source.json existed is compared
    on its synthetic rows)."""
    target = os.path.join(test0, name)
    labels = os.path.join(target, "labels", "preferences_raw.csv")
    if not os.path.isfile(labels):
        return [f"{labels} not found"]
    source = os.path.join(target, "source.json")
    if os.path.isfile(source):
        with open(source) as f:
            record = json.load(f)
        synth = record.get("synthetic")
        if synth is None:
            return []  # no synthetic rows (pretrain_only)
        if not os.path.isfile(synth["path"]):
            return [f"its synthetic label file {synth['path']} is gone"]
        return [] if _sha256(synth["path"]) == synth["sha256"] else [f"{synth['path']} changed since it was composed"]
    rows = pd.read_csv(labels)
    synthetic = rows[[_is_synthetic(f) for f in rows["filename"]]]
    if not len(synthetic):
        return []
    rule = name[len("mix_real_"):] if name.startswith("mix_real_") else None
    path = synth_label_path(test0, rule) if rule else None
    if path is None or not os.path.isfile(path):
        return [f"composed before source.json existed, and its rule's label file {path} is missing"]
    current = pd.read_csv(path, usecols=LABEL_COLUMNS)
    same = synthetic[LABEL_COLUMNS].reset_index(drop=True).equals(current.reset_index(drop=True))
    return [] if same else [f"composed before source.json existed, and its synthetic rows differ from {path}"]


def _is_synthetic(filename):
    """A label row pairing synthetic clips (run ids 10-39: traj1x, traj2x, traj3x)."""
    return all(name[4] in "123" for name in pair_names(filename))


def stale_mixes(test0):
    """[(folder, problem)] of the composed folders in test/0 (those with a labels/ file and not synth_*) that are no
    longer current (check_folder)."""
    if not os.path.isdir(test0):
        return []
    out = []
    for name in sorted(os.listdir(test0)):
        if name.startswith("synth_") or not os.path.isfile(os.path.join(test0, name, "labels", "preferences_raw.csv")):
            continue
        out += [(name, p) for p in check_folder(test0, name)]
    return out


def synth_labels(test0, rule):
    """A synthetic rule's train rows (the four columns the real CSV has)."""
    path = synth_label_path(test0, rule)
    if not os.path.exists(path):
        raise FileNotFoundError(f"no train label file for rule {rule!r}: {path} (run make_pairs first)")
    return pd.read_csv(path, usecols=LABEL_COLUMNS)


def _prepare(out_dir, name, overwrite):
    if name.startswith("synth_"):
        raise ValueError("names starting with 'synth_' are deleted by generate_clips --overwrite: choose another")
    target = os.path.join(out_dir, name)
    if os.path.exists(target):
        if not overwrite:
            raise FileExistsError(f"{target} exists (use --overwrite)")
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


def compose_mix(test0=GROUP_TEST0, rule="single", name=None, exclude_tries=(), real_path=REAL_LABELS,
                overwrite=False):
    name = name or f"mix_real_{rule}"
    real = real_labels(real_path, exclude_tries)
    synth = synth_labels(test0, rule)
    real_dir, synth_dir = os.path.join(test0, "traj_data"), os.path.join(test0, "synth_traj_data")
    real_files = sorted(f for f in os.listdir(real_dir) if f.endswith(".npz"))
    synth_files = sorted(f for f in os.listdir(synth_dir) if f.endswith(".npz"))
    clash = set(real_files) & set(synth_files)
    if clash:
        raise ValueError(f"real and synthetic clip names collide: {sorted(clash)[:5]}")
    # Every labelled clip must exist in its own source (a pair never mixes the two)
    for rows, files, source in ((real, real_files, "real"), (synth, synth_files, "synthetic")):
        known = {f[:-len(".npz")] for f in files}
        for f in rows["filename"]:
            if not set(pair_names(f)) <= known:
                raise ValueError(f"{source} label {f} names a clip that is not in the {source} pool")
    target = _prepare(test0, name, overwrite)
    traj_dir = os.path.join(target, "traj_data")
    os.makedirs(traj_dir)
    for src_dir, files in ((real_dir, real_files), (synth_dir, synth_files)):
        for f in files:  # relative links, so the folder can move with test/0
            os.symlink(os.path.relpath(os.path.join(src_dir, f), traj_dir), os.path.join(traj_dir, f))
    path = _write_labels(target, pd.concat([real, synth], ignore_index=True))
    _write_source(target, real=real_path, synthetic=synth_label_path(test0, rule))
    return {"labels": path, "rows": len(real) + len(synth), "real_rows": len(real), "synthetic_rows": len(synth),
            "clips": len(real_files) + len(synth_files), "traj_data_dir": target, "traj_data_subdir": "traj_data",
            "preference_dir": test0, "exp_group_name": name}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("what", choices=["pretrain_only", "mix", "check"])
    parser.add_argument("folder", nargs="?", help="check: the composed folder in --test0 (e.g. mix_real_single)")
    parser.add_argument("--test0", default=GROUP_TEST0, help="the folder holding traj_data/ and the synthetic pools")
    parser.add_argument("--name", default=None, help="output folder name (default real_pretrain_only / mix_real_<rule>)")
    parser.add_argument("--rule", default="single", help="mix: the synthetic rule whose train rows are added")
    parser.add_argument("--exclude_tries", type=int, nargs="*", default=None,
                        help="real tries to leave out (default: 3 for pretrain_only, none for mix)")
    parser.add_argument("--real_labels", default=REAL_LABELS)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.what == "check":
        if not args.folder:
            parser.error("check needs the composed folder's name")
        problems = check_folder(args.test0, args.folder)
        for problem in problems:
            print(f"{args.folder} is stale: {problem}; recompose it with --overwrite")
        return 1 if problems else 0
    try:
        if args.what == "pretrain_only":
            tries = (3,) if args.exclude_tries is None else tuple(args.exclude_tries)
            out = compose_pretrain_only(args.test0, args.name or "real_pretrain_only", tries, args.real_labels,
                                        args.overwrite)
        else:
            tries = () if args.exclude_tries is None else tuple(args.exclude_tries)
            out = compose_mix(args.test0, args.rule, args.name, tries, args.real_labels, args.overwrite)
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
