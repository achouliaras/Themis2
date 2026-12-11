"""compose: pretrain_only, check, and all_pairs on real-format clips that replay (labels, audit files, mirror,
names, refusals and the replay verification)."""
import json
import os

import numpy as np
import pandas as pd
import pytest

from tools.semantic_prefs import compose
from tools.semantic_prefs.annotator import ACTIONS, replay
from tools.semantic_prefs.env import make_env, model_obs, real_seed, reset_layout


def _write_csv(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pd.DataFrame(rows, columns=compose.LABEL_COLUMNS).to_csv(path, index=False)


@pytest.fixture
def test0(tmp_path):
    root = tmp_path / "test0"
    os.makedirs(root / "traj_data")
    for n in ("traj00_00_00", "traj00_00_01", "traj00_00_03"):
        (root / "traj_data" / f"{n}.npz").write_bytes(b"x")
    real = tmp_path / "real.csv"
    _write_csv(str(real), [("traj00_00_00__traj00_00_01.mp4", "Left", 0, 0),
                           ("traj00_00_01__traj00_00_00.mp4", "Right", 0, 0),
                           ("traj00_00_03__traj00_00_00.mp4", "Left", 0, 0)])
    return root, real


def test_pretrain_only_drops_every_pair_with_an_excluded_try(test0):
    root, real = test0
    out = compose.compose_pretrain_only(str(root), real_path=str(real))
    rows = pd.read_csv(out["labels"])
    assert out["rows"] == 2 and not rows["filename"].str.contains("_03").any()
    assert out["exp_group_name"] == "real_pretrain_only" and out["preference_dir"] == str(root)


def test_refusals(test0):
    root, real = test0
    compose.compose_pretrain_only(str(root), real_path=str(real))
    with pytest.raises(FileExistsError):
        compose.compose_pretrain_only(str(root), real_path=str(real))
    compose.compose_pretrain_only(str(root), real_path=str(real), overwrite=True)


def test_source_and_check(test0, capsys):
    # Each composed folder records the label file it was built from (source.json); check exits with 0 on a composed
    # folder and with 1 on a folder without a label file
    root, real = test0
    test0_dir = str(root)
    compose.compose_pretrain_only(test0_dir, real_path=str(real))
    with open(root / "real_pretrain_only" / "source.json") as f:
        source = json.load(f)
    assert set(source) == {"real"} and source["real"]["path"] == str(real) and len(source["real"]["sha256"]) == 64
    assert compose.check_folder(test0_dir, "real_pretrain_only") == []
    assert compose.main(["check", "real_pretrain_only", "--test0", test0_dir]) == 0
    os.remove(root / "real_pretrain_only" / "source.json")  # a folder composed before source.json existed
    assert compose.main(["check", "real_pretrain_only", "--test0", test0_dir]) == 0
    missing = os.path.join(test0_dir, "missing", "labels", "preferences_raw.csv")
    assert compose.check_folder(test0_dir, "missing") == [f"{missing} not found"]
    capsys.readouterr()
    assert compose.main(["check", "missing", "--test0", test0_dir]) == 1
    assert f"missing is not a composed folder: {missing} not found" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        compose.main(["check", "--test0", test0_dir])  # the folder's name is needed


# --- all_pairs ------------------------------------------------------------------------------------------------------
# Two real layouts (traj00_00, traj00_01) of 4 and 3 tries: (actions, length; None for a success, which ends on its
# own). Failures run to the 100-step cut, padded with left turns, which fire no event. The successes walk the main
# line (ball, key, at door, unlock, second room, goal) on shortest paths.
SOLVE_00 = [2, 3, 1, 2, 2, 1, 2, 4, 1, 2, 2, 0, 3, 0, 0, 2, 2, 5, 2, 2, 2, 2, 2, 1, 2, 2]
SOLVE_01 = [0, 0, 2, 0, 3, 2, 2, 2, 0, 2, 2, 4, 0, 2, 2, 0, 3, 2, 2, 5, 2, 2, 0, 2, 2]
REAL_ACTIONS = {"traj00_00_00": ([], 100),                                       # score 0
                "traj00_00_01": (SOLVE_00[:8], 100),                             # score 1 (ball_removed)
                "traj00_00_02": ([ACTIONS["right"]] * 100, 100),                 # score 0
                "traj00_00_03": (SOLVE_00, None),                                # success, score 6
                "traj00_01_00": (SOLVE_01, None),
                "traj00_01_01": ([ACTIONS["left"]] * 4 + SOLVE_01, None),        # a full turn first: 4 steps longer
                "traj00_01_02": ([], 100)}
# Both orders, as group C's rows; traj00_00_01 vs traj00_00_03 is labelled against the scorer (a disagreement)
REAL_ROWS = [("traj00_00_00__traj00_00_03.mp4", "Right"), ("traj00_00_03__traj00_00_00.mp4", "Left"),
             ("traj00_00_01__traj00_00_03.mp4", "Left"), ("traj00_00_03__traj00_00_01.mp4", "Right"),
             ("traj00_00_02__traj00_00_03.mp4", "Right"), ("traj00_00_03__traj00_00_02.mp4", "Left"),
             ("traj00_01_00__traj00_01_01.mp4", "Left"), ("traj00_01_01__traj00_01_00.mp4", "Right"),
             ("traj00_01_00__traj00_01_02.mp4", "Left"), ("traj00_01_02__traj00_01_00.mp4", "Right")]
# The unlabelled within-layout pairs and their scorer labels (labels.label)
SCORED = [("traj00_00_00__traj00_00_01.mp4", "Right", "score", "FF"),
          ("traj00_00_00__traj00_00_02.mp4", "Equal", "equal", "FF"),
          ("traj00_00_01__traj00_00_02.mp4", "Left", "score", "FF"),
          ("traj00_01_01__traj00_01_02.mp4", "Left", "score", "SF")]


def _real_clip(env, name, actions, length):
    """A clip in the real npz format, played from its layout's seed: n rows, episode_starts and dones on the first
    and last, and a success's last next_obs another observation (here the layout's reset), as the VecEnv's auto-reset
    stores it."""
    run, env_id = int(name[4:6]), int(name[7:9])
    seed = real_seed(run, env_id)
    actions = actions + [ACTIONS["left"]] * ((length or len(actions)) - len(actions))
    ann, observations, rewards = replay(env, seed, actions)
    assert ann.success == (length is None) and len(rewards) == len(actions) <= 100
    n, obs = len(actions), [model_obs(img) for img in observations]
    next_obs = obs[1:]
    if ann.success:
        next_obs[-1] = model_obs(reset_layout(env, seed))
        assert not np.array_equal(next_obs[-1], obs[-1])
    starts, dones = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    starts[0] = dones[-1] = True
    return dict(last_obs=np.stack(obs[:-1]), next_obs=np.stack(next_obs),
                last_policy_mems=np.zeros((n, 1, 64), dtype=np.float32), actions=np.asarray(actions, dtype=np.int64),
                rewards=np.asarray(rewards, dtype=np.float32), episode_starts=starts, dones=dones)


@pytest.fixture(scope="module")
def real_clip_arrays():
    env = make_env()
    clips = {name: _real_clip(env, name, *spec) for name, spec in REAL_ACTIONS.items()}
    env.close()
    return clips


@pytest.fixture
def real_test0(tmp_path, real_clip_arrays):
    """A test/0 holding real-like clips that replay, and their label file."""
    root = tmp_path / "test0"
    os.makedirs(root / "traj_data")
    for name, arrays in real_clip_arrays.items():
        np.savez_compressed(root / "traj_data" / f"{name}.npz", **arrays)
    real = tmp_path / "real.csv"
    _write_csv(str(real), [(f, label, 0, 0) for f, label in REAL_ROWS])
    return root, real


def test_all_pairs_scores_the_unlabelled_pairs_and_keeps_the_labelled_rows(real_test0):
    root, real = real_test0
    out = compose.compose_all_pairs(str(root), real_path=str(real))
    target = root / "real_all"
    assert out["exp_group_name"] == "real_all" and out["labels"] == str(target / "labels" / "preferences_raw.csv")
    assert (out["traj_data_dir"], out["traj_data_subdir"], out["preference_dir"]) == (str(root), "traj_data", str(root))
    rows = pd.read_csv(out["labels"])
    assert list(rows.columns) == compose.LABEL_COLUMNS and (rows["iteration"] == 0).all() and (rows["round"] == 0).all()
    expected = [list(r) for r in REAL_ROWS] + [[f, label] for f, label, _, _ in SCORED]
    assert rows[["filename", "label"]].values.tolist() == expected
    assert (out["rows"], out["real_rows"], out["clips"], out["scored_pairs"], out["scored_rows"]) == (14, 10, 7, 4, 4)
    assert out["scored_labels"] == dict(Left=2, Right=1, Equal=1)
    assert out["scored_reasons"] == dict(score=3, goal=0, length=0, equal=1)
    # Of the 5 labelled pairs, the scorer agrees with all but the one labelled against it (an SF pair)
    assert (out["labelled_pairs"], out["agreement"], out["agreement_rate"]) == (5, 4, 0.8)
    assert out["agreement_by_category"] == dict(SS=dict(pairs=1, agree=1, rate=1.0),
                                                SF=dict(pairs=4, agree=3, rate=0.75),
                                                FF=dict(pairs=0, agree=0, rate=None))
    # The audit files, and source.json, as pretrain_only's
    clips = pd.read_csv(target / "scored_clips.csv", keep_default_na=False).set_index("file")
    assert list(clips.index) == sorted(REAL_ACTIONS) and set(clips["seed"]) == {0, 100}
    assert clips.loc["traj00_00_01", ["length", "success", "score", "scored_events"]].tolist() == [100, False, 1,
                                                                                                    "ball_removed"]
    assert clips.loc["traj00_00_00", "scored_events"] == "" and clips.loc["traj00_01_00", "score"] == 6
    assert clips.loc["traj00_01_01", "length"] == clips.loc["traj00_01_00", "length"] + 4
    pairs = pd.read_csv(target / "scored_pairs.csv")
    assert pairs[["filename", "label", "reason", "category"]].values.tolist() == [list(p) for p in SCORED]
    assert pairs.loc[0, ["score_a", "score_b", "success_a", "success_b", "length_a", "length_b"]].tolist() == [
        0, 1, False, False, 100, 100]
    with open(target / "source.json") as f:
        assert set(json.load(f)) == {"real"}
    assert sorted(os.listdir(target)) == ["labels", "scored_clips.csv", "scored_pairs.csv", "source.json"]
    assert compose.check_folder(str(root), "real_all") == []
    # Every labelled clip resolves to its npz in test/0/traj_data, where the trainer finds it
    for f in rows["filename"]:
        assert all((root / "traj_data" / f"{n}.npz").is_file() for n in compose.pair_names(f))


def test_all_pairs_exclude_tries_and_mirror(real_test0):
    root, real = real_test0
    out = compose.compose_all_pairs(str(root), exclude_tries=[3], real_path=str(real))
    rows = pd.read_csv(out["labels"])
    assert out["exp_group_name"] == "real_pretrain_all" and not rows["filename"].str.contains("_03").any()
    assert (out["real_rows"], out["clips"], out["scored_pairs"], out["labelled_pairs"], out["agreement"]) == (
        4, 6, 4, 2, 2)
    assert rows["filename"].tolist()[4:] == [f for f, _, _, _ in SCORED]
    # mirror: each scored pair in both orders, Left and Right swapped, sorted as the real rows
    out = compose.compose_all_pairs(str(root), name="real_all_mirror", real_path=str(real), mirror=True)
    scored = pd.read_csv(out["labels"]).iloc[len(REAL_ROWS):]
    assert (out["scored_pairs"], out["scored_rows"]) == (4, 8)
    assert out["scored_labels"] == dict(Left=3, Right=3, Equal=2)
    assert scored["filename"].tolist() == sorted(scored["filename"])
    labels = dict(zip(scored["filename"], scored["label"]))
    for f, label, _, _ in SCORED:
        a, b = compose.pair_names(f)
        assert labels[f] == label and labels[f"{b}__{a}.mp4"] == compose.MIRRORED[label]
    assert len(pd.read_csv(root / "real_all_mirror" / "scored_pairs.csv")) == 4  # one audit row per pair


def test_all_pairs_scorer_only_labels_every_pair_without_group_cs_rows(real_test0):
    # scorer_only: every within-layout pair gets the scorer's label, the labelled ones included (here one against group
    # C's: traj00_00_01 vs the success traj00_00_03), and no row of group C is written; the agreement is still measured
    root, real = real_test0
    out = compose.compose_all_pairs(str(root), real_path=str(real), scorer_only=True)
    rows = pd.read_csv(out["labels"])
    assert out["exp_group_name"] == "scorer_all" and (out["real_rows"], out["scored_pairs"]) == (0, 9)
    assert (out["labelled_pairs"], out["agreement"]) == (5, 4)
    assert len(rows) == 9 and rows["filename"].tolist() == sorted(rows["filename"])
    labels = dict(zip(rows["filename"], rows["label"]))
    assert labels["traj00_00_01__traj00_00_03.mp4"] == "Right"  # group C says Left
    for f, label, _, _ in SCORED:
        assert labels[f] == label
    out = compose.compose_all_pairs(str(root), name="scorer_all_mirror", real_path=str(real), scorer_only=True,
                                    mirror=True)
    assert (out["scored_rows"], len(pd.read_csv(out["labels"]))) == (18, 18)
    assert compose.compose_all_pairs(str(root), exclude_tries=[3], real_path=str(real),
                                     scorer_only=True)["exp_group_name"] == "scorer_pretrain_all"
    assert compose.main(["all_pairs", "--test0", str(root), "--real_labels", str(real), "--scorer_only", "--mirror",
                         "--name", "scorer_cli"]) == 0
    assert len(pd.read_csv(root / "scorer_cli" / "labels" / "preferences_raw.csv")) == 18


def test_all_pairs_names_and_refusals(real_test0, capsys):
    root, real = real_test0
    with pytest.raises(ValueError, match="no default name"):
        compose.compose_all_pairs(str(root), exclude_tries=(1,), real_path=str(real))
    assert compose.compose_all_pairs(str(root), name="no_try1", exclude_tries=(1,), real_path=str(real))["clips"] == 5
    compose.compose_all_pairs(str(root), real_path=str(real))
    with pytest.raises(FileExistsError):
        compose.compose_all_pairs(str(root), real_path=str(real))
    compose.compose_all_pairs(str(root), real_path=str(real), overwrite=True)
    # An empty name means the default (as for pretrain_only); a name that is not one plain folder name, or an
    # existing folder that is not a composed one, is refused even with --overwrite, and is left as it was
    assert compose.compose_all_pairs(str(root), name="", real_path=str(real), overwrite=True)["exp_group_name"] == \
        "real_all"
    clips = sorted(os.listdir(root / "traj_data"))
    for name in ("traj_data", ".", "..", "a/b"):
        with pytest.raises(ValueError):
            compose.compose_all_pairs(str(root), name=name, real_path=str(real), overwrite=True)
        with pytest.raises(ValueError):
            compose.compose_pretrain_only(str(root), name=name, real_path=str(real), overwrite=True)
    assert sorted(os.listdir(root / "traj_data")) == clips
    # The CLI: all_pairs with --mirror prints the trainer options; a refusal exits with 1
    capsys.readouterr()
    assert compose.main(["all_pairs", "--test0", str(root), "--real_labels", str(real), "--mirror",
                         "--overwrite"]) == 0
    printed = capsys.readouterr().out
    assert "scored_rows: 8" in printed and f"--preference_dir={root} --exp_group_name=real_all" in printed
    assert compose.main(["all_pairs", "--test0", str(root), "--real_labels", str(real)]) == 1
    assert "refused:" in capsys.readouterr().out


def test_all_pairs_refuses_a_clip_that_does_not_replay(real_test0):
    # A changed action, observation or reward, or a clip without a done, is refused, and an existing folder is
    # kept; so is a real label naming a clip that is not in traj_data
    root, real = real_test0
    compose.compose_all_pairs(str(root), real_path=str(real))
    path = root / "traj_data" / "traj00_00_00.npz"
    with np.load(path) as z:
        clip = {key: z[key] for key in z.files}
    for key, step, value, match in (
            ("actions", 10, 1, "does not replay from seed 0: last_obs differs on 89 of 100 steps, the first 11"),
            ("next_obs", 50, 0, "does not replay from seed 0: next_obs differs on 1 of 100 steps, the first 50"),
            ("rewards", 99, 0.5, "does not replay from seed 0: rewards differs on 1 of 100 steps, the first 99"),
            ("dones", 99, False, "has no done")):
        tampered = {k: v.copy() for k, v in clip.items()}
        tampered[key][step] = value
        np.savez_compressed(path, **tampered)
        with pytest.raises(ValueError, match=f"traj00_00_00.npz {match}"):
            compose.compose_all_pairs(str(root), real_path=str(real), overwrite=True)
        assert (root / "real_all" / "labels" / "preferences_raw.csv").is_file()
    np.savez_compressed(path, **clip)
    # The last step: a failure's next_obs is compared (the clip was cut, the episode went on), a success's is not
    # (the VecEnv stored the next episode's reset); a success whose done comes after the episode ended is refused
    tampered = {k: v.copy() for k, v in clip.items()}
    tampered["next_obs"][99] = 0
    np.savez_compressed(path, **tampered)
    with pytest.raises(ValueError, match="traj00_00_00.npz does not replay from seed 0: next_obs differs on 1 of 100 "
                                         "steps, the first 99"):
        compose.compose_all_pairs(str(root), real_path=str(real), overwrite=True)
    np.savez_compressed(path, **clip)
    success = root / "traj_data" / "traj00_00_03.npz"
    with np.load(success) as z:
        won = {key: z[key] for key in z.files}
    n = len(won["actions"])
    tampered = {k: v.copy() for k, v in won.items()}
    tampered["next_obs"][-1] = 0
    np.savez_compressed(success, **tampered)
    compose.compose_all_pairs(str(root), real_path=str(real), overwrite=True)
    tampered = {k: np.concatenate([v, v[-1:]]) for k, v in won.items()}
    tampered["dones"][-2] = False
    np.savez_compressed(success, **tampered)
    with pytest.raises(ValueError, match=f"traj00_00_03.npz does not replay from seed 0: the episode ended after {n} "
                                         f"of its {n + 1} steps"):
        compose.compose_all_pairs(str(root), real_path=str(real), overwrite=True)
    np.savez_compressed(success, **won)
    os.remove(root / "traj_data" / "traj00_01_02.npz")
    with pytest.raises(ValueError, match="names a clip that is not in"):
        compose.compose_all_pairs(str(root), real_path=str(real), overwrite=True)
