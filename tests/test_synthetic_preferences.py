"""Tests of the synthetic annotator (src/synthetic_preferences.py), which stands in for the human step of the pipeline."""
import os
import pathlib
import random
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch as th
from click.testing import CliRunner

from tools.semantic_prefs.env import make_env
from tools.semantic_prefs.tests.test_compose import REAL_ACTIONS, SCORED, _real_clip
from src import synthetic_preferences as annotator
from src.algo.buffers.preference_buffer import PreferenceBuffer, teacher_labels
from src.algo.reward_models.rm_trainer import TEACHER_DEFAULTS, synthetic_teacher
from src.algo.reward_models.sampling_strategies import CustomSampling
from src.utils.configs import TrainingConfig
from tests.common import FEATURES_DIM
from tests.test_pipeline import load_pairs, make_reward_trainer

COLUMNS = ['filename', 'label', 'iteration', 'round']
MIRROR = {"Left": "Right", "Right": "Left", "Equal": "Equal"}
ORACLE = dict(teacher_thres_equal=0.0)  # B-Pref's Oracle: the fixed equal threshold is off


def write_clip(traj_dir, name, length, rewards=None, obs_value=0):
    """A clip in the format of `generate_trajectories.py`; its rewards default to zeros, or `rewards` per step."""
    traj_dir.mkdir(parents=True, exist_ok=True)
    episode_starts, dones = np.zeros(length, dtype=bool), np.zeros(length, dtype=bool)
    episode_starts[0] = dones[-1] = True
    rewards = np.zeros(length) if rewards is None else np.asarray(rewards, dtype=float)
    assert len(rewards) == length
    np.savez_compressed(
        traj_dir / f"{name}.npz",
        last_obs=np.full((length, 3, 7, 7), obs_value, dtype=np.uint8),
        next_obs=np.full((length, 3, 7, 7), obs_value, dtype=np.uint8),
        last_policy_mems=np.zeros((length, 1, FEATURES_DIM), dtype=np.float32),
        actions=np.zeros(length, dtype=np.int64),
        rewards=rewards.astype(np.float32),
        episode_starts=episode_starts,
        dones=dones,
    )


def clip_with_return(length, total):
    # A clip whose return is `total`, reached at its last step (as MiniGrid's successes)
    return [0.0] * (length - 1) + [total]


def read_rows(csv_path):
    return pd.read_csv(csv_path)


def labels_of(csv_path):
    rows = read_rows(csv_path)
    return dict(zip(rows['filename'], rows['label']))


@pytest.fixture
def clips(tmp_path):
    """Three layouts: tries of a layout may pair, layouts and runs may not."""
    traj_dir = tmp_path / "traj_data"
    for name, length in [("traj00_00_00", 5), ("traj00_00_01", 3), ("traj00_00_02", 5),
                         ("traj00_01_00", 4), ("traj00_01_01", 6),
                         ("traj01_00_00", 7), ("traj01_00_01", 7)]:
        write_clip(traj_dir, name, length)
    return traj_dir, tmp_path / "labels" / "preferences_raw.csv"


# --- The pairs -------------------------------------------------------------------------------------------------------

def real_pipeline_pairs(traj_dir, tmp_path, symmetric):
    """What `CustomSampling.get_all_pairs` makes on the clips: the rows it writes, and the pairs it leaves to label."""
    names = sorted(path.stem for path in traj_dir.glob("*.npz"))
    csv_path = tmp_path / "custom_preferences_raw.csv"
    sampler = CustomSampling(names, preferences_csv=str(csv_path), curr_iter=0)
    to_label = sampler.get_all_pairs(input_dir=str(traj_dir.parent / "traj_videos"), traj_ids=names, new_episodes=[],
                                     symmetric=symmetric)
    return read_rows(csv_path), to_label


@pytest.mark.parametrize("mirror", [True, False])
def test_the_pairs_and_length_labels_are_the_real_pipelines(clips, tmp_path, mirror):
    traj_dir, csv_path = clips
    real_rows, to_label = real_pipeline_pairs(traj_dir, tmp_path, symmetric=mirror)
    annotator.synthetic_preferences(traj_dir, csv_path, mirror=mirror)
    rows = read_rows(csv_path)
    decided = rows[rows['filename'].isin(real_rows['filename'])].sort_values('filename').reset_index(drop=True)
    assert decided.equals(real_rows.sort_values('filename').reset_index(drop=True))  # with iteration and round
    assert set(rows['filename']) == set(real_rows['filename']) | {f"{a}__{b}.mp4" for a, b in to_label}


def test_the_listing_by_hand(clips):
    traj_dir, csv_path = clips
    summary = annotator.synthetic_preferences(traj_dir, csv_path, mirror=False)
    assert list(read_rows(csv_path)['filename']) == [
        "traj00_00_00__traj00_00_01.mp4", "traj00_00_00__traj00_00_02.mp4", "traj00_00_01__traj00_00_02.mp4",
        "traj00_01_00__traj00_01_01.mp4", "traj01_00_00__traj01_00_01.mp4"]
    assert (summary['clips'], summary['pairs']) == (7, 5)


def test_get_all_pairs_keeps_its_behaviour(clips, tmp_path, capsys):
    # Pinned by hand: its pairs left to label, and the rows it writes, in its order
    traj_dir, _ = clips
    rows, to_label = real_pipeline_pairs(traj_dir, tmp_path, symmetric=True)
    assert to_label == [("traj00_00_00", "traj00_00_02"), ("traj00_00_02", "traj00_00_00"),
                        ("traj01_00_00", "traj01_00_01"), ("traj01_00_01", "traj01_00_00")]
    assert rows.values.tolist() == [["traj00_00_00__traj00_00_01.mp4", "Right", 0, 0],
                                    ["traj00_00_01__traj00_00_00.mp4", "Left", 0, 0],
                                    ["traj00_00_01__traj00_00_02.mp4", "Left", 0, 0],
                                    ["traj00_00_02__traj00_00_01.mp4", "Right", 0, 0],
                                    ["traj00_01_00__traj00_01_01.mp4", "Left", 0, 0],
                                    ["traj00_01_01__traj00_01_00.mp4", "Right", 0, 0]]
    out = capsys.readouterr().out
    assert "Generating all pairs with symmetric=True" in out and "6/10 = 60.00%" in out and "4/10 = 40.00%" in out


def test_list_pairs_writes_nothing_and_keeps_the_sampler(clips, tmp_path, monkeypatch):
    traj_dir, _ = clips
    monkeypatch.chdir(tmp_path)
    sampler, _ = annotator.read_clips(traj_dir)
    before = sampler.traj_df.copy()
    pairs = sampler.list_pairs()
    assert len(pairs) == 10 and not os.path.exists("preferences_raw.csv")
    assert sampler.traj_df.equals(before)


def test_old_clip_names_are_not_pairs_and_no_clip_is_an_error(tmp_path):
    traj_dir = tmp_path / "traj_data"
    write_clip(traj_dir, "traj00012", 4)  # the older naming scheme, which the real pipeline's sampler ignores
    with pytest.raises(FileNotFoundError, match="No trajectory data"):
        annotator.synthetic_preferences(traj_dir, tmp_path / "labels" / "preferences_raw.csv")
    write_clip(traj_dir, "traj00_00_00", 4)
    summary = annotator.synthetic_preferences(traj_dir, tmp_path / "labels" / "preferences_raw.csv")
    assert (summary['clips'], summary['pairs'], summary['rows_written']) == (1, 0, 0)
    assert not (tmp_path / "labels").exists()


# --- Pairs of different length ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("lengths, label", [((4, 5), "Left"), ((5, 4), "Right"), ((3, 100), "Left")])
def test_the_shorter_clip_wins_whatever_the_returns(tmp_path, lengths, label):
    traj_dir, csv_path = tmp_path / "traj_data", tmp_path / "labels" / "preferences_raw.csv"
    a, b = "traj00_00_00", "traj00_00_01"
    # The shorter clip has the lower return, and one step of difference decides (the threshold of custom.py is 0)
    write_clip(traj_dir, a, lengths[0], clip_with_return(lengths[0], 0.1 if lengths[0] < lengths[1] else 0.9))
    write_clip(traj_dir, b, lengths[1], clip_with_return(lengths[1], 0.1 if lengths[1] < lengths[0] else 0.9))
    summary = annotator.synthetic_preferences(traj_dir, csv_path, ORACLE)
    assert labels_of(csv_path) == {f"{a}__{b}.mp4": label, f"{b}__{a}.mp4": MIRROR[label]}
    assert (summary['by_length'], summary['by_tie_rule'], summary['equal']) == (1, 0, 0)


# --- Ties: the teacher -----------------------------------------------------------------------------------------------

def tie_pair(tmp_path, return_a, return_b, length=4):
    traj_dir, csv_path = tmp_path / "traj_data", tmp_path / "labels" / "preferences_raw.csv"
    write_clip(traj_dir, "traj00_00_00", length, clip_with_return(length, return_a))
    write_clip(traj_dir, "traj00_00_01", length, clip_with_return(length, return_b))
    return traj_dir, csv_path, "traj00_00_00__traj00_00_01.mp4", "traj00_00_01__traj00_00_00.mp4"


@pytest.mark.parametrize("returns, label", [((0.9, 0.2), "Left"), ((0.2, 0.9), "Right")])
def test_teacher_prefers_the_higher_return_of_a_tie(tmp_path, returns, label):
    traj_dir, csv_path, row, mirror = tie_pair(tmp_path, *returns)
    summary = annotator.synthetic_preferences(traj_dir, csv_path, ORACLE)
    assert labels_of(csv_path) == {row: label, mirror: MIRROR[label]}
    assert (summary['by_length'], summary['by_tie_rule'], summary['equal']) == (0, 1, 0)


def test_teacher_equal_threshold(tmp_path):
    traj_dir, csv_path, row, _ = tie_pair(tmp_path, 0.900, 0.905)
    summary = annotator.synthetic_preferences(traj_dir, csv_path)  # the default fixed threshold of 0.01
    assert labels_of(csv_path)[row] == "Equal" and (summary['by_tie_rule'], summary['equal']) == (0, 1)


@pytest.mark.parametrize("tie, label", [("equal", "Equal"), ("first", "Left"), ("second", "Right")])
def test_teacher_tie_option_on_exact_ties(tmp_path, tie, label):
    traj_dir, csv_path, row, mirror = tie_pair(tmp_path, 0.0, 0.0)
    annotator.synthetic_preferences(traj_dir, csv_path, dict(ORACLE, teacher_tie=tie))
    # One decision: the mirror row is the same preference, not 'first' again
    assert labels_of(csv_path) == {row: label, mirror: MIRROR[label]}


def test_teacher_mistakes_flip_the_preference(tmp_path):
    traj_dir, csv_path, row, _ = tie_pair(tmp_path, 0.9, 0.2)
    annotator.synthetic_preferences(traj_dir, csv_path, dict(ORACLE, teacher_eps_mistake=1.0))
    assert labels_of(csv_path)[row] == "Right"


@pytest.mark.parametrize("rewards_a, rewards_b, label", [([1.0, 0.0, 0.0], [0.0, 0.0, 0.6], "Right"),
                                                         ([0.0, 0.0, 0.6], [1.0, 0.0, 0.0], "Left")])
def test_teacher_gamma_reads_the_myopic_returns(tmp_path, rewards_a, rewards_b, label):
    traj_dir, csv_path = tmp_path / "traj_data", tmp_path / "labels" / "preferences_raw.csv"
    write_clip(traj_dir, "traj00_00_00", 3, rewards_a)
    write_clip(traj_dir, "traj00_00_01", 3, rewards_b)
    annotator.synthetic_preferences(traj_dir, csv_path, dict(ORACLE, teacher_gamma=0.5))  # 1 x 0.25 against 0.6
    assert labels_of(csv_path)["traj00_00_00__traj00_00_01.mp4"] == label


@pytest.mark.parametrize("rewards_a, rewards_b, label", [([0.0, 0.5, 0.0, 0.0], [0.0, 0.0, 0.0, 0.9], "Left"),
                                                         ([0.0, 0.0, 0.0, 0.9], [0.0, 0.5, 0.0, 0.0], "Right")])
def test_teacher_episode_length_compares_the_common_start(tmp_path, rewards_a, rewards_b, label):
    traj_dir, csv_path = tmp_path / "traj_data", tmp_path / "labels" / "preferences_raw.csv"
    write_clip(traj_dir, "traj00_00_00", 4, rewards_a)
    write_clip(traj_dir, "traj00_00_01", 4, rewards_b)
    annotator.synthetic_preferences(traj_dir, csv_path, dict(ORACLE, teacher_episode_length=2))
    assert labels_of(csv_path)["traj00_00_00__traj00_00_01.mp4"] == label


def test_teacher_answers_as_the_loops_teacher(tmp_path):
    # The same clips through the buffer's teacher: the same answers, and the same skips
    traj_dir, csv_path = tmp_path / "traj_data", tmp_path / "labels" / "preferences_raw.csv"
    returns = [0.0, 0.8, 0.805, 0.2, 0.0, 0.6]
    names = [f"traj00_00_{i:02}" for i in range(len(returns))]
    for name, total in zip(names, returns):
        write_clip(traj_dir, name, 5, clip_with_return(5, total))
    config = dict(teacher_gamma=0.9, teacher_thres_equal=0.05)
    annotator.synthetic_preferences(traj_dir, csv_path, config, mirror=False)
    sampler, rewards = annotator.read_clips(traj_dir)
    pairs = sampler.list_pairs(symmetric=False)
    r1, m1 = np.stack([rewards[a] for a in pairs['VideoA']]), np.ones((len(pairs), 5), dtype=bool)
    r2, m2 = np.stack([rewards[b] for b in pairs['VideoB']]), m1
    teacher = synthetic_teacher(config)
    keep, answers = PreferenceBuffer._generate_synthetic_preferences(None, np.arange(len(pairs)), r1, r2, m1, m2,
                                                                     np.full(len(pairs), -1.0), teacher)
    assert keep.all()
    expected = {f"{a}__{b}.mp4": annotator.TEACHER_ANSWERS[float(x)]
                for a, b, x in zip(pairs['VideoA'], pairs['VideoB'], answers)}
    assert labels_of(csv_path) == expected
    assert len(set(expected.values())) == 3  # (the fixture reaches every answer)


def round_of_returns(tmp_path, returns, length=4):
    traj_dir, csv_path = tmp_path / "traj_data", tmp_path / "labels" / "preferences_raw.csv"
    for i, total in enumerate(returns):
        write_clip(traj_dir, f"traj00_00_{i:02}", length, clip_with_return(length, total))
    return traj_dir, csv_path


def test_teacher_skip_leaves_the_pair_without_a_row(tmp_path):
    # Eq. 9: R_avg = 0.4, so eps 0.5 skips the pairs whose returns are both below 0.2
    traj_dir, csv_path = round_of_returns(tmp_path, [0.1, 0.15, 0.95])
    summary = annotator.synthetic_preferences(traj_dir, csv_path, dict(ORACLE, teacher_eps_skip=0.5))
    assert summary['no_answer'] == 1 and summary['pairs'] == 3 and summary['by_tie_rule'] == 2
    assert not any("traj00_00_00" in name and "traj00_00_01" in name for name in labels_of(csv_path))


def test_teacher_adaptive_equal_threshold_uses_the_mean_return(tmp_path):
    # R_avg = 0.5, so eps 0.1 is a threshold of 0.05: 0.46 and 0.5 are Equal, 0.5 and 0.54 too, 0.46 and 0.54 not
    traj_dir, csv_path = round_of_returns(tmp_path, [0.46, 0.5, 0.54])
    annotator.synthetic_preferences(traj_dir, csv_path, dict(teacher_eps_equal=0.1), mirror=False)
    assert labels_of(csv_path) == {"traj00_00_00__traj00_00_01.mp4": "Equal", "traj00_00_00__traj00_00_02.mp4": "Right",
                                   "traj00_00_01__traj00_00_02.mp4": "Equal"}


def test_adaptive_thresholds_scale_with_the_compared_part_of_the_longest_clip():
    teacher = synthetic_teacher(dict(teacher_eps_equal=0.1, teacher_eps_skip=0.5, teacher_episode_length=5))
    rewards = {"traj00_00_00": np.ones(20) / 10, "traj00_00_01": np.zeros(10)}  # R_avg = 1, H / T = 5 / 20
    annotator.adapt_teacher(teacher, rewards, set())
    assert teacher["thres_equal"] == pytest.approx(0.025) and teacher["thres_skip"] == pytest.approx(0.125)
    # Whole clips: H / T = 1, as `_length_scale`; and the mean return is of the clips of this round
    teacher = synthetic_teacher(dict(teacher_eps_equal=0.1))
    annotator.adapt_teacher(teacher, rewards, {frozenset(("traj00_00_00", "traj00_00_02"))})
    assert teacher["thres_equal"] == 0.0
    teacher = synthetic_teacher(dict(teacher_eps_equal=0.1))
    annotator.adapt_teacher(teacher, rewards, {frozenset(("traj00_00_00", "traj00_00_01"))})  # all labelled: all count
    assert teacher["thres_equal"] == pytest.approx(0.1 * 1.0)


def test_teacher_segments_are_refused(clips):
    traj_dir, csv_path = clips
    with pytest.raises(ValueError, match="random windows"):
        annotator.synthetic_preferences(traj_dir, csv_path, dict(teacher_segment_length=5))
    assert not csv_path.exists()


def test_bad_teacher_options_are_refused(clips):
    traj_dir, csv_path = clips
    with pytest.raises(ValueError, match="teacher_gamma"):
        annotator.synthetic_preferences(traj_dir, csv_path, dict(teacher_gamma=2.0))
    with pytest.raises(ValueError, match="teacher_tie"):
        annotator.synthetic_preferences(traj_dir, csv_path, dict(teacher_tie="never"))
    assert not csv_path.exists()


# --- Ties: the scorer ------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def replayable_clips():
    env = make_env()
    arrays = {name: _real_clip(env, name, *spec) for name, spec in REAL_ACTIONS.items()}
    env.close()
    return arrays


@pytest.fixture
def real_clips(tmp_path, replayable_clips):
    """Real-format clips that replay: traj00_00 (three failures at the 100-step cut, one success), traj00_01."""
    traj_dir = tmp_path / "traj_data"
    traj_dir.mkdir()
    for name, arrays in replayable_clips.items():
        np.savez_compressed(traj_dir / f"{name}.npz", **arrays)
    return traj_dir, tmp_path / "labels" / "preferences_raw.csv"


def test_scorer_labels_the_ties_and_length_the_rest(real_clips):
    traj_dir, csv_path = real_clips
    summary = annotator.synthetic_preferences(traj_dir, csv_path, tie_rule="scorer")
    labels = labels_of(csv_path)
    assert len(labels) == 2 * summary['pairs']
    # Pinned by compose's tests. The pair of a success and a failure of different lengths is length's, as for humans
    ties = {("traj00_00_00__traj00_00_01.mp4", "Right"), ("traj00_00_00__traj00_00_02.mp4", "Equal"),
            ("traj00_00_01__traj00_00_02.mp4", "Left")}
    assert ties <= {tuple(row[:2]) for row in SCORED} and ties <= set(labels.items())
    assert labels["traj00_00_03__traj00_00_00.mp4"] == "Left" and labels["traj00_01_00__traj00_01_02.mp4"] == "Left"
    for name, label in labels.items():
        a, b = name.removesuffix(".mp4").split("__")
        assert labels[f"{b}__{a}.mp4"] == MIRROR[label]
    assert (summary['by_length'], summary['by_tie_rule'], summary['equal']) == (6, 2, 1)
    assert summary['failed_clips'] == {} and summary['no_answer'] == 0


def test_a_clip_that_does_not_replay_is_reported_and_counted(real_clips, replayable_clips, capsys):
    traj_dir, csv_path = real_clips
    broken = dict(replayable_clips["traj00_00_01"])
    broken["rewards"] = broken["rewards"].copy()
    broken["rewards"][3] = 0.5
    np.savez_compressed(traj_dir / "traj00_00_01.npz", **broken)
    summary = annotator.synthetic_preferences(traj_dir, csv_path, tie_rule="scorer")
    assert list(summary['failed_clips']) == ["traj00_00_01"] and "does not replay" in summary['failed_clips']["traj00_00_01"]
    assert summary['no_answer'] == 2  # its two ties, which get no row
    labels = labels_of(csv_path)
    assert "traj00_00_00__traj00_00_01.mp4" not in labels and "traj00_00_01__traj00_00_00.mp4" not in labels
    # Its other pair is decided by length, and the other ties by the scorer
    assert labels["traj00_00_01__traj00_00_03.mp4"] == "Right" and labels["traj00_00_00__traj00_00_02.mp4"] == "Equal"
    assert summary['clips'] == 7 and summary['pairs'] == sum(summary[key] for key in (
        'by_length', 'by_tie_rule', 'equal', 'already_labelled', 'no_answer'))


def test_scorer_replays_only_the_clips_it_needs(real_clips):
    traj_dir, csv_path = real_clips
    annotator.synthetic_preferences(traj_dir, csv_path, tie_rule="scorer")
    write_clip(traj_dir, "traj00_00_00", 100)  # no longer replays, but it has no tie left to label
    summary = annotator.synthetic_preferences(traj_dir, csv_path, tie_rule="scorer")
    assert summary['failed_clips'] == {} and summary['rows_written'] == 0


def test_a_clip_without_ties_does_not_go_to_the_scorer(real_clips):
    traj_dir, csv_path = real_clips
    write_clip(traj_dir, "traj00_00_03", 26)  # does not replay; all its pairs differ in length
    summary = annotator.synthetic_preferences(traj_dir, csv_path, tie_rule="scorer")
    assert summary['failed_clips'] == {} and summary['by_length'] == 6


@pytest.mark.parametrize("game", [[], ["--env_source=atari", "--game_name=Pong"]])
def test_scorer_is_only_for_blocked_unlock_pickup(clips, tmp_path, game):
    traj_dir, csv_path = clips
    result = CliRunner().invoke(annotator.main, [f"--traj_data_dir={tmp_path}", "--tie_rule=scorer",
                                                 f"--preference_dir={tmp_path}"] + game)
    assert result.exit_code != 0 and "--tie_rule=scorer is only for MiniGrid-BlockedUnlockPickup-v0" in result.output
    assert not csv_path.exists()


def test_the_teacher_is_for_any_env(clips, tmp_path):
    result = CliRunner().invoke(annotator.main, [f"--traj_data_dir={tmp_path}", f"--preference_dir={tmp_path}",
                                                 "--env_source=atari", "--game_name=Pong"])
    assert result.exit_code == 0, result.output
    assert len(labels_of(tmp_path / "labels" / "preferences_raw.csv")) == 10


# --- --label_all_pairs -----------------------------------------------------------------------------------------------

def test_label_all_pairs_has_the_teacher_decide_by_return(tmp_path):
    traj_dir, csv_path = tmp_path / "traj_data", tmp_path / "labels" / "preferences_raw.csv"
    write_clip(traj_dir, "traj00_00_00", 3, clip_with_return(3, 0.1))
    write_clip(traj_dir, "traj00_00_01", 9, clip_with_return(9, 0.9))  # longer, and preferred
    summary = annotator.synthetic_preferences(traj_dir, csv_path, ORACLE, label_all_pairs=True)
    assert labels_of(csv_path)["traj00_00_00__traj00_00_01.mp4"] == "Right"
    assert (summary['by_length'], summary['by_tie_rule']) == (0, 1)


def test_label_all_pairs_is_the_teachers(clips):
    traj_dir, csv_path = clips
    with pytest.raises(ValueError, match="needs --tie_rule=teacher"):
        annotator.synthetic_preferences(traj_dir, csv_path, tie_rule="scorer", label_all_pairs=True)


def test_label_all_pairs_help_warns_of_the_equal_threshold():
    text = next(option.help for option in annotator.main.params if option.name == "label_all_pairs")
    assert "--teacher_thres_equal=0.01" in text and "3 to 6 of 60 pairs decided" in text
    assert "--teacher_thres_equal=0 " in text


# --- The label file --------------------------------------------------------------------------------------------------

def test_rows_look_like_the_real_pipelines(clips):
    traj_dir, csv_path = clips
    annotator.synthetic_preferences(traj_dir, csv_path, curr_iter=3)
    assert csv_path.read_text().splitlines()[:2] == ["filename,label,iteration,round",
                                                     "traj00_00_00__traj00_00_01.mp4,Right,3,0"]
    rows = read_rows(csv_path)
    assert list(rows.columns) == COLUMNS and list(rows['filename']) == sorted(rows['filename'])
    assert rows['filename'].str.fullmatch(r"traj\d{2}_\d{2}_\d{2}__traj\d{2}_\d{2}_\d{2}\.mp4").all()
    assert set(rows['label']) <= {"Left", "Right", "Equal"} and (rows['round'] == 0).all()


def test_mirror_writes_both_orders_by_default_and_off_one(clips, tmp_path):
    traj_dir, csv_path = clips
    summary = annotator.synthetic_preferences(traj_dir, csv_path)
    labels = labels_of(csv_path)
    assert summary['rows_written'] == len(labels) == 10
    for name, label in labels.items():
        a, b = name.removesuffix(".mp4").split("__")
        assert labels[f"{b}__{a}.mp4"] == MIRROR[label]
    one_order = tmp_path / "one" / "labels" / "preferences_raw.csv"
    summary = annotator.synthetic_preferences(traj_dir, one_order, mirror=False)
    assert summary['rows_written'] == 5
    single = labels_of(one_order)
    assert all(a < b for a, b in (name.removesuffix(".mp4").split("__") for name in single))
    assert single.items() <= labels.items()


HUMAN_ROWS = ["filename,label,iteration,round",
              "traj00_00_00__traj00_00_01.mp4,Left,0,4",  # against the length rule, and in one order only
              "traj77_00_00__traj77_00_01.mp4,Equal,0,2"]  # clips that are not here


def test_existing_rows_stay_byte_for_byte_and_their_pairs_are_skipped(clips):
    traj_dir, csv_path = clips
    csv_path.parent.mkdir()
    existing = "\n".join(HUMAN_ROWS) + "\n"
    csv_path.write_text(existing)
    summary = annotator.synthetic_preferences(traj_dir, csv_path, curr_iter=1)
    text = csv_path.read_text()
    assert text.startswith(existing)
    labels = labels_of(csv_path)
    assert labels["traj00_00_00__traj00_00_01.mp4"] == "Left"
    # A pair labelled in one order is labelled: its other order would contradict the human row
    assert "traj00_00_01__traj00_00_00.mp4" not in labels
    assert summary['already_labelled'] == 1 and summary['rows_written'] == 8
    assert (read_rows(csv_path).iloc[2:]['iteration'] == 1).all()


def test_a_file_without_a_final_newline_keeps_its_last_row(clips):
    traj_dir, csv_path = clips
    csv_path.parent.mkdir()
    csv_path.write_text("\n".join(HUMAN_ROWS))
    annotator.synthetic_preferences(traj_dir, csv_path)
    assert len(read_rows(csv_path)) == 2 + 8 and read_rows(csv_path)['round'].tolist()[:2] == [4, 2]


def test_a_second_run_changes_nothing(clips):
    traj_dir, csv_path = clips
    annotator.synthetic_preferences(traj_dir, csv_path, curr_iter=2)
    before, stamp = csv_path.read_bytes(), os.stat(csv_path).st_mtime_ns
    summary = annotator.synthetic_preferences(traj_dir, csv_path, curr_iter=2)
    assert summary['rows_written'] == 0 and summary['already_labelled'] == summary['pairs'] == 5
    assert csv_path.read_bytes() == before and os.stat(csv_path).st_mtime_ns == stamp


def test_new_clips_join_and_old_rows_stay(clips):
    traj_dir, csv_path = clips
    annotator.synthetic_preferences(traj_dir, csv_path, curr_iter=0)
    old = read_rows(csv_path)
    write_clip(traj_dir, "traj00_02_00", 3)  # iteration 1's new layout
    write_clip(traj_dir, "traj00_02_01", 8)
    write_clip(traj_dir, "traj00_00_03", 2)  # and a new try of an old layout
    summary = annotator.synthetic_preferences(traj_dir, csv_path, curr_iter=1)
    rows = read_rows(csv_path)
    assert rows.iloc[:len(old)].equals(old)
    new = rows.iloc[len(old):]
    assert (new['iteration'] == 1).all() and len(new) == 2 + 6
    assert summary['already_labelled'] == 5 and summary['by_length'] == 4
    assert labels_of(csv_path)["traj00_02_00__traj00_02_01.mp4"] == "Left"


# --- Clip names used again ----------------------------------------------------------------------------------------

def record_again(traj_dir, lengths):
    # What the recorder does at its default --traj_overwrite=True: the same names, on other clips
    for name, length in lengths.items():
        write_clip(traj_dir, name, length)


def test_a_later_iteration_with_no_new_clip_stops(clips):
    traj_dir, csv_path = clips
    annotator.synthetic_preferences(traj_dir, csv_path, curr_iter=1)
    before = csv_path.read_bytes()
    with pytest.raises(ValueError, match="traj_overwrite=False"):
        annotator.synthetic_preferences(traj_dir, csv_path, curr_iter=2)
    assert csv_path.read_bytes() == before


def test_rows_of_the_length_rule_that_the_lengths_contradict_stop(clips):
    traj_dir, csv_path = clips
    annotator.synthetic_preferences(traj_dir, csv_path, curr_iter=0)
    before = csv_path.read_bytes()
    record_again(traj_dir, dict(traj00_00_00=3, traj00_00_01=5))  # Their pair was Right: it is Left now
    write_clip(traj_dir, "traj00_02_00", 3)  # so that a new clip does not settle it
    write_clip(traj_dir, "traj00_02_01", 4)
    with pytest.raises(ValueError, match="traj00_00_00__traj00_00_01.mp4 says Right, the lengths Left") as error:
        annotator.synthetic_preferences(traj_dir, csv_path, curr_iter=1)
    assert "traj_overwrite=False" in str(error.value) and csv_path.read_bytes() == before


def test_the_script_stops_on_reused_names_with_a_message(clips, tmp_path):
    traj_dir, csv_path = clips
    annotator.synthetic_preferences(traj_dir, csv_path, curr_iter=0)
    result = CliRunner().invoke(annotator.main, [f"--traj_data_dir={tmp_path}", f"--preference_dir={tmp_path}",
                                                 "--curr_iter=1"])
    assert result.exit_code == 1 and "traj_overwrite=False" in result.output and "Traceback" not in result.output


def test_human_rows_may_go_against_the_length_rule(clips):
    # Rounds after the first are people's: nothing says that they follow the length rule
    traj_dir, csv_path = clips
    csv_path.parent.mkdir()
    csv_path.write_text("filename,label,iteration,round\ntraj00_00_00__traj00_00_01.mp4,Left,0,3\n")
    assert annotator.synthetic_preferences(traj_dir, csv_path, curr_iter=0)['already_labelled'] == 1


def test_a_tied_row_says_nothing_of_reused_names(clips):
    # A decided row on a pair that is tied now can be a human's or the teacher's: this is the limit of the check
    traj_dir, csv_path = clips
    annotator.synthetic_preferences(traj_dir, csv_path, curr_iter=0)
    record_again(traj_dir, dict(traj00_00_01=5))
    assert annotator.synthetic_preferences(traj_dir, csv_path, curr_iter=0)['rows_written'] == 0


def test_rows_of_label_all_pairs_are_not_read_by_the_length_rule(tmp_path):
    traj_dir, csv_path = tmp_path / "traj_data", tmp_path / "labels" / "preferences_raw.csv"
    write_clip(traj_dir, "traj00_00_00", 3, clip_with_return(3, 0.1))
    write_clip(traj_dir, "traj00_00_01", 9, clip_with_return(9, 0.9))
    annotator.synthetic_preferences(traj_dir, csv_path, ORACLE, label_all_pairs=True)
    summary = annotator.synthetic_preferences(traj_dir, csv_path, ORACLE, label_all_pairs=True)
    assert summary['already_labelled'] == 1
    with pytest.raises(ValueError, match="pass it again"):
        annotator.synthetic_preferences(traj_dir, csv_path, ORACLE)


def test_a_later_iteration_of_label_all_pairs_with_no_new_clip_stops_too(tmp_path):
    traj_dir, csv_path = tmp_path / "traj_data", tmp_path / "labels" / "preferences_raw.csv"
    write_clip(traj_dir, "traj00_00_00", 3, clip_with_return(3, 0.1))
    write_clip(traj_dir, "traj00_00_01", 9, clip_with_return(9, 0.9))
    annotator.synthetic_preferences(traj_dir, csv_path, ORACLE, label_all_pairs=True)
    with pytest.raises(ValueError, match="traj_overwrite=False"):
        annotator.synthetic_preferences(traj_dir, csv_path, ORACLE, label_all_pairs=True, curr_iter=1)


# --- The teacher's skips ---------------------------------------------------------------------------------------------

SKIPPING = dict(ORACLE, teacher_eps_skip=0.5)


def skip_round(tmp_path, returns=(0.1, 0.15, 0.95), layout=0):
    # R_avg = 0.4: the first two clips of each layout pair only with each other below 0.2, and the third has answers
    traj_dir = tmp_path / "traj_data"
    for i, value in enumerate(returns):
        write_clip(traj_dir, f"traj00_{layout:02}_{i:02}", 4, clip_with_return(4, value))
    return traj_dir, tmp_path / "labels" / "preferences_raw.csv"


def test_a_second_run_with_a_skipping_teacher_changes_nothing(tmp_path):
    traj_dir, csv_path = skip_round(tmp_path)
    first = annotator.synthetic_preferences(traj_dir, csv_path, SKIPPING)
    assert first['no_answer'] == 1 and first['skips_written'] == 1
    before = csv_path.read_bytes()
    summary = annotator.synthetic_preferences(traj_dir, csv_path, SKIPPING)
    assert summary['rows_written'] == 0 and summary['skips_written'] == 0
    assert summary['no_answer'] == 1 and summary['already_labelled'] == 2
    assert csv_path.read_bytes() == before


def test_a_clip_seen_only_in_skipped_pairs_does_not_turn_the_skipping_off(tmp_path):
    # Its two clips are in no row after the first run: taken for the round, their R_avg would be 0.125, not 0.4
    traj_dir = tmp_path / "traj_data"
    for name, value in [("traj00_00_00", 0.1), ("traj00_00_01", 0.15), ("traj00_01_00", 0.95), ("traj00_01_01", 0.9)]:
        write_clip(traj_dir, name, 4, clip_with_return(4, value))
    csv_path = tmp_path / "labels" / "preferences_raw.csv"
    summary = annotator.synthetic_preferences(traj_dir, csv_path, SKIPPING)
    assert summary['no_answer'] == 1
    (csv_path.parent / annotator.SKIP_FILE).unlink()  # Even without the record of the skip
    summary = annotator.synthetic_preferences(traj_dir, csv_path, SKIPPING)
    assert summary['no_answer'] == 1 and summary['rows_written'] == 0


def test_the_mean_return_of_a_later_round_comes_from_its_new_clips(tmp_path):
    traj_dir, csv_path = skip_round(tmp_path)
    annotator.synthetic_preferences(traj_dir, csv_path, SKIPPING)
    teachers = []
    adapt = annotator.adapt_teacher

    def spy(teacher, rewards, labelled):
        adapt(teacher, rewards, labelled)
        teachers.append(teacher["thres_skip"])
    write_clip(traj_dir, "traj00_01_00", 4, clip_with_return(4, 0.3))
    write_clip(traj_dir, "traj00_01_01", 4, clip_with_return(4, 0.5))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(annotator, "adapt_teacher", spy)
        annotator.synthetic_preferences(traj_dir, csv_path, SKIPPING, curr_iter=1)
    assert teachers == [pytest.approx(0.5 * 0.4)]


def test_a_skipped_pair_does_not_return_at_a_later_iteration(tmp_path):
    traj_dir, csv_path = skip_round(tmp_path)
    annotator.synthetic_preferences(traj_dir, csv_path, SKIPPING)
    old_rows = len(read_rows(csv_path))
    write_clip(traj_dir, "traj00_01_00", 4, clip_with_return(4, 0.01))  # R_avg falls, which would answer the old pair
    write_clip(traj_dir, "traj00_01_01", 4, clip_with_return(4, 0.03))
    summary = annotator.synthetic_preferences(traj_dir, csv_path, SKIPPING, curr_iter=1)
    assert summary['no_answer'] == 1 and summary['by_tie_rule'] == 1
    new = read_rows(csv_path).iloc[old_rows:]
    assert set(new['filename']) == {"traj00_01_00__traj00_01_01.mp4", "traj00_01_01__traj00_01_00.mp4"}


def test_the_skips_are_kept_next_to_the_label_file(tmp_path):
    traj_dir, csv_path = skip_round(tmp_path)
    annotator.synthetic_preferences(traj_dir, csv_path, SKIPPING, curr_iter=3)
    assert (csv_path.parent / "skipped_pairs.csv").read_text() == \
        "filename,iteration\ntraj00_00_00__traj00_00_01.mp4,3\n"


def test_a_clip_that_failed_replay_is_no_skip(real_clips, replayable_clips):
    traj_dir, csv_path = real_clips
    broken = dict(replayable_clips["traj00_00_00"], rewards=np.ones(100, dtype=np.float32))
    np.savez_compressed(traj_dir / "traj00_00_00.npz", **broken)
    annotator.synthetic_preferences(traj_dir, csv_path, tie_rule="scorer")
    assert not (csv_path.parent / annotator.SKIP_FILE).exists()


def test_a_run_without_skips_writes_no_skip_file(clips):
    traj_dir, csv_path = clips
    annotator.synthetic_preferences(traj_dir, csv_path)
    assert sorted(os.listdir(csv_path.parent)) == ["preferences_raw.csv"]


def test_a_skipped_pair_counts_as_known_for_reused_names(tmp_path):
    traj_dir, csv_path = skip_round(tmp_path, returns=(0.1, 0.1))
    write_clip(traj_dir, "traj00_01_00", 4, clip_with_return(4, 0.9))
    write_clip(traj_dir, "traj00_01_01", 4, clip_with_return(4, 0.8))
    annotator.synthetic_preferences(traj_dir, csv_path, SKIPPING)
    assert not read_rows(csv_path)['filename'].str.contains("traj00_00").any()  # Those two clips are in no row
    with pytest.raises(ValueError, match="traj_overwrite=False"):
        annotator.synthetic_preferences(traj_dir, csv_path, SKIPPING, curr_iter=1)


# --- What the teacher reads, and the limits of the length rule ---------------------------------------------------------

def test_the_help_says_that_episode_length_only_cuts_what_the_teacher_compares():
    text = next(option.help for option in annotator.main.params if option.name == "teacher_episode_length")
    assert "whole clips" in text and "src/train.py" in text and text != "As in src/train.py"


def test_the_refusal_of_segments_does_not_promise_episode_length_more_than_it_gives(clips):
    traj_dir, csv_path = clips
    with pytest.raises(ValueError, match="still trains on the whole clips"):
        annotator.synthetic_preferences(traj_dir, csv_path, dict(teacher_segment_length=5))


def test_the_pairs_that_length_gives_to_the_lower_return_are_counted(tmp_path):
    traj_dir, csv_path = tmp_path / "traj_data", tmp_path / "labels" / "preferences_raw.csv"
    write_clip(traj_dir, "traj00_00_00", 900, clip_with_return(900, -17.0))
    write_clip(traj_dir, "traj00_00_01", 865, clip_with_return(865, -21.0))  # A lost game ends first
    write_clip(traj_dir, "traj00_01_00", 3, clip_with_return(3, 0.9))
    write_clip(traj_dir, "traj00_01_01", 8, clip_with_return(8, 0.5))
    summary = annotator.synthetic_preferences(traj_dir, csv_path)
    assert summary['by_length'] == 2 and summary['length_against_return'] == 1


def test_the_script_warns_when_length_goes_against_the_returns(tmp_path):
    traj_dir = tmp_path / "traj_data"
    write_clip(traj_dir, "traj00_00_00", 9, clip_with_return(9, 2.0))
    write_clip(traj_dir, "traj00_00_01", 5, clip_with_return(5, 1.0))
    result = CliRunner().invoke(annotator.main, [f"--traj_data_dir={tmp_path}", f"--preference_dir={tmp_path}"])
    assert result.exit_code == 0 and "WARNING: 1 of those went to the clip of the lower return" in result.output


def test_on_the_length_rules_tasks_it_stays_quiet(tmp_path):
    traj_dir = tmp_path / "traj_data"
    write_clip(traj_dir, "traj00_00_00", 9, clip_with_return(9, 0.5))
    write_clip(traj_dir, "traj00_00_01", 5, clip_with_return(5, 0.9))
    result = CliRunner().invoke(annotator.main, [f"--traj_data_dir={tmp_path}", f"--preference_dir={tmp_path}"])
    assert result.exit_code == 0 and "WARNING" not in result.output


def test_the_help_gives_the_way_out_of_the_length_rule():
    text = next(option.help for option in annotator.main.params if option.name == "label_all_pairs")
    assert "only a success ends a clip early" in text


def test_the_help_says_that_a_clip_at_the_time_limit_gets_no_row():
    text = next(option.help for option in annotator.main.params if option.name == "tie_rule")
    assert "time limit" in text


def test_a_file_with_other_columns_is_refused(clips):
    traj_dir, csv_path = clips
    csv_path.parent.mkdir()
    csv_path.write_text("filename,label,round\ntraj00_00_00__traj00_00_01.mp4,Left,0\n")
    before = csv_path.read_bytes()
    with pytest.raises(ValueError, match="not appending"):
        annotator.synthetic_preferences(traj_dir, csv_path)
    assert csv_path.read_bytes() == before


def test_an_empty_file_counts_as_no_file(clips):
    traj_dir, csv_path = clips
    csv_path.parent.mkdir()
    csv_path.write_text("")
    annotator.synthetic_preferences(traj_dir, csv_path)
    assert csv_path.read_text().startswith("filename,label,iteration,round\n")


@pytest.mark.parametrize("failing", ["fsync", "replace"])
def test_a_failed_write_leaves_the_file_as_it_was(clips, monkeypatch, failing):
    traj_dir, csv_path = clips
    csv_path.parent.mkdir()
    csv_path.write_text("\n".join(HUMAN_ROWS) + "\n")
    before = csv_path.read_bytes()

    def fail(*args, **kwargs):
        raise OSError("disk full")
    monkeypatch.setattr(annotator.os, failing, fail)
    with pytest.raises(OSError, match="disk full"):
        annotator.synthetic_preferences(traj_dir, csv_path)
    assert csv_path.read_bytes() == before
    assert sorted(path.name for path in csv_path.parent.iterdir()) == [csv_path.name]


def test_the_write_is_a_rename_within_the_folder(clips, monkeypatch):
    traj_dir, csv_path = clips
    renames, replace = [], os.replace

    def spy(source, target):
        assert os.path.dirname(source) == str(csv_path.parent) and str(target) == str(csv_path)
        assert not csv_path.exists() and len(read_rows(source)) == 10  # the complete file, before the rename
        renames.append(source)
        replace(source, target)
    monkeypatch.setattr(annotator.os, "replace", spy)
    annotator.synthetic_preferences(traj_dir, csv_path)
    assert len(renames) == 1 and len(labels_of(csv_path)) == 10


# --- Reproducibility -------------------------------------------------------------------------------------------------

NOISY = dict(teacher_beta=2.0, teacher_eps_mistake=0.3, teacher_thres_equal=0.0)


def noisy_clips(tmp_path, tries=12):
    traj_dir = tmp_path / "traj_data"
    returns = np.linspace(0.0, 1.0, tries)
    for i, total in enumerate(returns):
        write_clip(traj_dir, f"traj00_00_{i:02}", 4, clip_with_return(4, float(total)))
    return traj_dir


def noisy_labels(traj_dir, tmp_path, name, **kwargs):
    csv_path = tmp_path / name / "labels" / "preferences_raw.csv"
    annotator.synthetic_preferences(traj_dir, csv_path, NOISY, **kwargs)
    return labels_of(csv_path)


def test_labels_depend_only_on_run_and_iteration(tmp_path):
    traj_dir = noisy_clips(tmp_path)
    first = noisy_labels(traj_dir, tmp_path, "first", run_id=2, curr_iter=1)
    np.random.seed(123)  # the global state has no say
    assert noisy_labels(traj_dir, tmp_path, "again", run_id=2, curr_iter=1) == first
    assert noisy_labels(traj_dir, tmp_path, "other_iter", run_id=2, curr_iter=2) != first
    assert noisy_labels(traj_dir, tmp_path, "other_run", run_id=3, curr_iter=1) != first


def test_labels_touch_no_global_random_state(tmp_path, real_clips):
    traj_dir = noisy_clips(tmp_path / "noisy")
    states = random.getstate(), np.random.get_state(), th.random.get_rng_state()
    annotator.synthetic_preferences(traj_dir, tmp_path / "noisy" / "labels" / "preferences_raw.csv", NOISY)
    annotator.synthetic_preferences(*real_clips, tie_rule="scorer")
    assert random.getstate() == states[0]
    after = np.random.get_state()
    assert after[0] == states[1][0] and (after[1] == states[1][1]).all() and after[2:] == states[1][2:]
    assert th.equal(th.random.get_rng_state(), states[2])


def test_a_pairs_noise_does_not_depend_on_what_is_labelled_already(tmp_path):
    traj_dir = noisy_clips(tmp_path)
    labels = noisy_labels(traj_dir, tmp_path, "all", mirror=False)
    partly = tmp_path / "partly" / "labels" / "preferences_raw.csv"
    partly.parent.mkdir(parents=True)
    done = sorted(labels)[::3]
    pd.DataFrame([(name, labels[name], 0, 0) for name in done], columns=COLUMNS).to_csv(partly, index=False)
    # (the labelled clips must not change the teacher: nothing here depends on the mean return)
    annotator.synthetic_preferences(traj_dir, partly, NOISY, mirror=False)
    assert labels_of(partly) == labels


def test_mirror_does_not_change_the_decisions(tmp_path):
    traj_dir = noisy_clips(tmp_path)
    both, one = noisy_labels(traj_dir, tmp_path, "both"), noisy_labels(traj_dir, tmp_path, "one", mirror=False)
    assert one.items() <= both.items()


def test_a_generator_gives_the_teacher_its_noise_and_the_global_one_stays_the_default():
    returns1, returns2 = np.zeros(200), np.linspace(-1, 1, 200)
    teacher = synthetic_teacher(dict(teacher_beta=1.0, teacher_eps_mistake=0.2, teacher_thres_equal=0.0))
    np.random.seed(3)
    by_default = teacher_labels(returns1, returns2, returns1, returns2, teacher)[1]
    # The same stream through `rng`: the default still draws what it drew, np.random.rand
    explicit = teacher_labels(returns1, returns2, returns1, returns2, teacher, rng=np.random.RandomState(3))[1]
    assert np.array_equal(by_default, explicit)
    np.random.seed(3)
    p_second = 0.5 * (1.0 + np.tanh(0.5 * (returns2 - returns1)))
    expected = (np.random.rand(200) < p_second).astype(float)
    mistake = np.random.rand(200) < 0.2
    expected[mistake] = 1.0 - expected[mistake]
    assert np.array_equal(by_default, expected)


# --- The label file, as train_rm.py reads it --------------------------------------------------------------------------

@pytest.fixture
def reward_trainer():
    trainer = make_reward_trainer()
    yield trainer
    trainer.env.close()


def test_load_preference_data_reads_the_shorter_clip_as_preferred(reward_trainer, tmp_path):
    traj_dir = tmp_path / "traj_data"
    lengths = {"traj00_00_00": 6, "traj00_00_01": 3, "traj00_01_00": 4, "traj00_01_01": 7, "traj00_01_02": 5}
    for name, length in lengths.items():
        write_clip(traj_dir, name, length)
    annotator.synthetic_preferences(traj_dir, tmp_path / "labels" / "preferences_raw.csv")
    pairs, episode_num, pair_num = load_pairs(reward_trainer, tmp_path, tmp_path)
    assert episode_num == 5 and pair_num == 8 == len(pairs)
    order = sorted(lengths)
    for (left, right), label in pairs.items():
        shorter_is_left = lengths[order[left]] < lengths[order[right]]
        assert label == (0.0 if shorter_is_left else 1.0)  # the probability that the second clip is preferred
    assert pairs[(0, 1)] == 1.0 and pairs[(1, 0)] == 0.0  # by hand: traj00_00_01 is the shorter clip


def test_a_reward_model_trained_on_the_file_prefers_the_shorter_clips(reward_trainer, tmp_path):
    # The whole way: the shorter clips look different, so a model reading the labels the wrong way round learns to
    # rank them lower
    traj_dir = tmp_path / "traj_data"
    short, long_ = [], []
    for layout in range(12):
        short.append(f"traj00_{layout:02}_00")
        long_.append(f"traj00_{layout:02}_01")
        write_clip(traj_dir, short[-1], 3, obs_value=200)
        write_clip(traj_dir, long_[-1], 5, obs_value=10)
    annotator.synthetic_preferences(traj_dir, tmp_path / "labels" / "preferences_raw.csv")
    trainer = reward_trainer
    train, val, _, _ = trainer.load_preference_data(str(tmp_path), str(tmp_path))
    trainer.preference_buffer.prepare_pair_data(pair_indices=train['pair_indices'], pair_mask=train['pair_mask'],
                                                pair_labels=train['pair_labels'])
    trainer.val_buffer.prepare_pair_data(pair_indices=val['pair_indices'], pair_mask=val['pair_mask'],
                                         pair_labels=val['pair_labels'])
    buffer = trainer.preference_buffer
    assert set(buffer.labels_array) == {0.0, 1.0}
    assert (buffer.mask1_array.sum(axis=1) < buffer.mask2_array.sum(axis=1))[buffer.labels_array == 0.0].all()
    assert (buffer.mask1_array.sum(axis=1) > buffer.mask2_array.sum(axis=1))[buffer.labels_array == 1.0].all()
    trainer.reward_epochs, trainer.reward_batch_size = 25, 8
    trainer.train(timestep_log=0)
    order = sorted(short + long_)
    slices = np.array([buffer._episode_slice(order.index(name)) for name in short + long_], dtype=np.int64)
    returns = trainer._slice_member_returns(buffer, slices).mean(axis=0)
    assert returns[:len(short)].min() > returns[len(short):].max()


# --- The script ------------------------------------------------------------------------------------------------------

def test_the_script_finds_the_run_as_train_rm_and_prints_its_flags(tmp_path):
    run_dir = tmp_path / "MiniGrid-DoorKey-8x8-v0" / "PPO" / "AEGIS" / "test" / "3"
    write_clip(run_dir / "traj_data", "traj03_00_00", 5)
    write_clip(run_dir / "traj_data", "traj03_00_01", 4)
    result = CliRunner().invoke(annotator.main, [f"--log_dir={tmp_path}", "--int_rew_source=AEGIS", "--run_id=3"])
    assert result.exit_code == 0, result.output
    assert labels_of(run_dir / "labels" / "preferences_raw.csv") == {"traj03_00_00__traj03_00_01.mp4": "Right",
                                                                     "traj03_00_01__traj03_00_00.mp4": "Left"}
    assert sorted(os.listdir(run_dir)) == ["labels", "traj_data"]  # no logger, no run files
    assert f"train_rm.py: --traj_data_dir={run_dir} --traj_data_subdir=traj_data --preference_dir={run_dir} " \
           f"--exp_group_name=\n" in result.output


def test_summary_lines(clips, tmp_path):
    result = CliRunner().invoke(annotator.main, [f"--traj_data_dir={tmp_path}", f"--preference_dir={tmp_path}"])
    assert result.exit_code == 0, result.output
    for line in ["Clips: 7", "Pairs: 5", "Decided by length: 3", "Decided by the tie rule (teacher): 0", "Equal: 2",
                 "Skipped, already labelled: 0", "Clips that failed replay: 0", "Rows written: 10"]:
        assert line in result.output


def test_the_script_reports_the_clips_that_fail_replay(real_clips, tmp_path, replayable_clips):
    traj_dir, _ = real_clips
    broken = dict(replayable_clips["traj00_00_00"], rewards=np.ones(100, dtype=np.float32))
    np.savez_compressed(traj_dir / "traj00_00_00.npz", **broken)
    result = CliRunner().invoke(annotator.main, [f"--traj_data_dir={tmp_path}", f"--preference_dir={tmp_path}",
                                                 "--game_name=BlockedUnlockPickup", "--tie_rule=scorer"])
    assert result.exit_code == 0, result.output
    assert "Clips that failed replay: 1\n  traj00_00_00: traj00_00_00.npz does not replay" in result.output


def test_preference_dir_and_exp_group_name_are_as_in_train_rm(clips, tmp_path):
    other = tmp_path / "elsewhere"
    result = CliRunner().invoke(annotator.main, [f"--traj_data_dir={tmp_path}", f"--preference_dir={other}",
                                                 "--exp_group_name=synthetic"])
    assert result.exit_code == 0, result.output
    assert (other / "synthetic" / "labels" / "preferences_raw.csv").is_file()
    assert not (tmp_path / "labels").exists()


def test_a_run_without_clips_stops_as_train_rm_does(tmp_path):
    result = CliRunner().invoke(annotator.main, [f"--traj_data_dir={tmp_path}"])
    assert isinstance(result.exception, FileNotFoundError) and "No traj_data/ directory" in str(result.exception)


@pytest.mark.parametrize("args, message", [
    (["--curr_iter=-1"], "--curr_iter"),
    (["--run_id=-1"], "--run_id"),
    (["--teacher_segment_length=5"], "random windows"),
    (["--label_all_pairs=1", "--tie_rule=scorer", "--game_name=BlockedUnlockPickup"], "needs --tie_rule=teacher"),
])
def test_refusals_of_the_script(clips, tmp_path, args, message):
    result = CliRunner().invoke(annotator.main, [f"--traj_data_dir={tmp_path}", f"--preference_dir={tmp_path}"] + args)
    assert result.exit_code != 0 and message in result.output
    assert not (tmp_path / "labels").exists()


def test_the_script_has_every_teacher_option_with_trains_default():
    options = {option.name: option.default for option in annotator.main.params}
    assert {name: options[name] for name in TEACHER_DEFAULTS} == TEACHER_DEFAULTS


def test_the_teacher_options_reach_the_labels(clips, tmp_path):
    result = CliRunner().invoke(annotator.main, [f"--traj_data_dir={tmp_path}", f"--preference_dir={tmp_path}",
                                                 "--teacher_thres_equal=0", "--teacher_tie=second", "--mirror=0"])
    assert result.exit_code == 0, result.output
    labels = labels_of(tmp_path / "labels" / "preferences_raw.csv")
    assert labels["traj00_00_00__traj00_00_02.mp4"] == "Right" and "traj00_00_02__traj00_00_00.mp4" not in labels


def test_the_run_folder_is_the_loggers(tmp_path):
    config = TrainingConfig()
    config.log_dir, config.group_name, config.algo = str(tmp_path), None, 'sac'
    config.env_source, config.int_rew_source, config.run_id, config.write_local_logs = 'minigrid', 'AEGIS', 2, 0
    config.init_env_name('DoorKey-8x8', None)
    expected = config.get_run_log_dir()
    assert expected == str(tmp_path / "MiniGrid-DoorKey-8x8-v0" / "SAC" / "AEGIS" / "test" / "2")
    assert not os.path.exists(expected)  # only a path, unlike `init_logger`
    config.init_logger()
    assert config.log_dir == expected and os.path.isdir(expected)
    config = TrainingConfig()
    config.log_dir, config.group_name, config.int_rew_source, config.run_id = "logs", "XAI", "NoModel", 1
    config.env_log_name = "MiniGrid-X-v0"
    assert config.get_run_log_dir() == os.path.join("logs", "MiniGrid-X-v0", "PPO", "NoModel", "XAI", "1")


def test_nothing_of_the_labelling_service_is_loaded():
    repo = pathlib.Path(__file__).resolve().parents[1]
    source = (repo / "src" / "synthetic_preferences.py").read_text()
    for name in ("video_pipeline", "label_studio", "requests", "socket", "6009", "get_all_pairs", "moviepy"):
        assert name not in source
    code = ("import sys; import src.synthetic_preferences; "
            "sys.exit(any(m.endswith(('video_pipeline', 'label_studio_io')) for m in sys.modules))")
    done = subprocess.run([sys.executable, "-c", code], cwd=repo, env=dict(os.environ, PYTHONPATH="./"),
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
