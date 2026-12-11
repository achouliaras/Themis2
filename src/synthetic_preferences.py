"""
The synthetic annotator: stands in for the human step of the real pipeline, between src/generate_trajectories.py and
src/train_rm.py. It reads a run's traj_data and writes the label file the human path writes; it renders nothing and
contacts no labelling service. (The B-Pref-style loop of src/train.py is the other route: it queries its own episodes.)

The pairs are `CustomSampling`'s, within a run and env. Each pair gets one decision, written in both orders by default
as the real pipeline does (--mirror):
  different lengths: the shorter clip wins, the rule of the real pipeline's auto-labelled rows;
  equal lengths:     --tie_rule. teacher: B-Pref's simulated teacher on the recorded clip, with train.py's --teacher_*
                     options. scorer: the semantic evaluator (BlockedUnlockPickup only), and a pair with a clip that
                     does not replay gets no row: such clips are reported and counted.
New rows are appended to <preference_dir>/<exp_group_name>/labels/preferences_raw.csv, by default under the run; the
script ends by printing the flags that make train_rm.py read that file. A pair the teacher skips has no row: it goes to
skipped_pairs.csv next to that file, so that later runs do not ask again. The length rule assumes that only a success
ends a clip early: where a loss ends it (Pong, lava) the shorter clip can be the worse one, and the summary counts the
pairs it gave to the lower return.
"""
import os
import warnings

# Suppress warnings before importing libraries that trigger them
warnings.filterwarnings("ignore", message=".*attribute with value.*was provided to the.*Field.*function.*")
warnings.filterwarnings("ignore", message=".*Overriding environment.*already in registry.*")

from collections import Counter
from types import SimpleNamespace

import click
import numpy as np
import pandas as pd

from tools.semantic_prefs.compose import LABEL_COLUMNS, MIRRORED, replay_real_clip
from tools.semantic_prefs.env import ENV_NAME, make_env
from tools.semantic_prefs.labels import label as scorer_label
from src.algo.algo_utils import algo_option
from src.algo.buffers.preference_buffer import myopic_returns, pad_to_max_length, teacher_labels
from src.algo.reward_models.rm_trainer import TEACHER_DEFAULTS, RewardModelTrainer, synthetic_teacher
from src.algo.reward_models.sampling_strategies import CustomSampling
from src.utils.configs import TrainingConfig

# The preference of a teacher's answer (`teacher_labels`): the inverse of the label mapping of `load_preference_data`
TEACHER_ANSWERS = {0.0: "Left", 1.0: "Right", 0.5: "Equal"}
# The pairs the teacher skipped have no row in the label file, so their decisions are kept in a file of their own
SKIP_FILE = "skipped_pairs.csv"
SKIP_COLUMNS = ["filename", "iteration"]


def read_clips(traj_dir):
    """The `CustomSampling` of the clips in `traj_dir`, lengths included, and each clip's rewards by name."""
    sampler = CustomSampling(sorted(f.removesuffix(".npz") for f in os.listdir(traj_dir) if f.endswith(".npz")))
    if sampler.traj_df.empty:
        raise FileNotFoundError(f"No trajectory data found in {traj_dir}")
    rewards, lengths = {}, {}
    for name in sampler.traj_df["filename"]:
        with np.load(os.path.join(traj_dir, f"{name}.npz")) as clip:
            rewards[name], lengths[name] = clip["rewards"], len(clip["actions"])
    sampler.traj_df["length"] = sampler.traj_df["filename"].map(lengths)
    return sampler, rewards


def read_rows(path, columns):
    """The rows of a label or skip file (none without it, or when it is empty), which must have `columns`."""
    if not os.path.isfile(path) or not os.path.getsize(path):
        return pd.DataFrame(columns=columns)
    rows = pd.read_csv(path)
    if list(rows.columns) != columns:
        raise ValueError(f"{path} has the columns {list(rows.columns)}, not {columns}: not appending to it")
    return rows


def pair_of(filename):
    """The unordered pair of a row: a row in either order counts, so that no new row can contradict an existing one."""
    return frozenset(filename.removesuffix(".mp4").split("__"))


def check_names_not_reused(sampler, rows, skips, csv_path, curr_iter, label_all_pairs):
    """
    Stops before the rows of a label file are taken for other clips: the recorder writes over its names at its default
    --traj_overwrite=True, and the names alone do not show it. There are two signs, a later iteration without a clip the
    files do not know, and rows of the length rule that the lengths on disk contradict; a reused pair that is tied now
    shows neither. Those rows are round 0's: human rows have later rounds and can go against the rule, and so can the
    teacher's with --label_all_pairs=1.
    """
    reused = ("so the clip names look reused: those labels are of older clips. Record with --traj_overwrite=False, or "
              "label these clips in another --preference_dir or --exp_group_name")
    names, iterations = [*rows["filename"], *skips["filename"]], [*rows["iteration"], *skips["iteration"]]
    if iterations and curr_iter > max(iterations):
        known = set().union(*map(pair_of, names))
        if known.issuperset(sampler.traj_df["filename"]):
            raise ValueError(f"--curr_iter={curr_iter} comes after the last iteration of {csv_path} "
                             f"({max(iterations)}), yet it has every clip here, {reused}")
    if not label_all_pairs:
        decided = sampler.list_pairs(symmetric=True).dropna(subset=["label"])
        rule = dict(zip(decided["VideoA"] + "__" + decided["VideoB"] + ".mp4", decided["label"]))
        length_rows = rows[rows["round"] == 0]
        stale = [(name, label) for name, label in zip(length_rows["filename"], length_rows["label"])
                 if rule.get(name, label) != label]
        if stale:
            name, label = stale[0]
            raise ValueError(f"{len(stale)} rows of {csv_path} contradict the lengths of the clips here (the first: "
                             f"{name} says {label}, the lengths {rule[name]}), {reused} (rows of a --label_all_pairs=1 "
                             f"run do this too: pass it again)")


def adapt_teacher(teacher, rewards, labelled):
    """
    B-Pref's adaptive thresholds (Eq. 9, `RewardModelTrainer.set_teacher_thresholds`, whose only state is the teacher)
    from what the clips hold. R_avg, the mean return of the current policy, comes from the round's clips: those of no
    pair in `labelled`, the pairs decided at earlier iterations, or all when every clip has one. So a run at the same
    iteration sees the same R_avg again. In H / T (`RewardModelTrainer._length_scale`) T is the longest clip: the teacher
    compares clips, which the recorder caps below the env's limit, and the script does not build the env.
    """
    seen = set().union(*labelled)
    round_clips = [name for name in rewards if name not in seen] or list(rewards)
    longest = max(len(clip) for clip in rewards.values())
    scale = min(teacher["episode_length"], longest) / longest if teacher["episode_length"] else 1.0
    margin = float(np.mean([rewards[name].sum() for name in round_clips])) * scale
    RewardModelTrainer.set_teacher_thresholds(SimpleNamespace(teacher=teacher), margin)


def teacher_answers(pairs, rewards, teacher, rng):
    """{(A, B): label, None when the teacher skips the pair} of B-Pref's teacher, on the recorded clips (their first
    teacher_episode_length steps, if set: only the label reads those, as train_rm.py trains on the whole clips)."""
    length = teacher["episode_length"] or None
    r1, mask1 = pad_to_max_length([rewards[name][:length] for name in pairs["VideoA"]])
    r2, mask2 = pad_to_max_length([rewards[name][:length] for name in pairs["VideoB"]])
    keep, labels = teacher_labels(r1.sum(axis=1), r2.sum(axis=1), myopic_returns(r1, mask1, teacher["gamma"]),
                                  myopic_returns(r2, mask2, teacher["gamma"]), teacher, rng=rng)
    return {pair: TEACHER_ANSWERS[float(label)] if kept else None
            for pair, kept, label in zip(zip(pairs["VideoA"], pairs["VideoB"]), keep, labels)}


def scorer_answers(pairs, traj_dir):
    """({(A, B): label, None when a clip does not replay}, {clip that does not replay: why}) of the semantic scorer.
    Only the clips of `pairs` are replayed."""
    clips, failed = {}, {}
    env = make_env()
    try:
        for name in sorted({*pairs["VideoA"], *pairs["VideoB"]}):
            try:
                clips[name] = replay_real_clip(env, os.path.join(traj_dir, f"{name}.npz"))
            except (ValueError, KeyError) as error:
                failed[name] = str(error)
    finally:
        env.close()
    answers = {(a, b): None if a in failed or b in failed else scorer_label(clips[a], clips[b])[0]
               for a, b in zip(pairs["VideoA"], pairs["VideoB"])}
    return answers, failed


def append_rows(csv_path, rows, columns=LABEL_COLUMNS):
    """Appends `rows` to a label or skip file, whose existing bytes stay as they are, by writing a temporary file next
    to it and renaming that over it: a crash leaves the old file or the new one, never a part of one."""
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    existing = ",".join(columns).encode() + b"\n"
    if os.path.isfile(csv_path) and os.path.getsize(csv_path):
        with open(csv_path, "rb") as file:
            existing = file.read()
        if not existing.endswith(b"\n"):
            existing += b"\n"
    new = pd.DataFrame(rows, columns=columns).to_csv(index=False, header=False).encode()
    temporary = f"{csv_path}.{os.getpid()}.tmp"
    try:
        with open(temporary, "wb") as file:
            file.write(existing + new)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, csv_path)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


def synthetic_preferences(traj_dir, csv_path, teacher_config=None, tie_rule="teacher", label_all_pairs=False,
                          mirror=True, run_id=0, curr_iter=0):
    """Labels the pairs of the clips in `traj_dir` that have no row in `csv_path` and were not skipped, and appends
    their rows. Returns the summary: every pair is in exactly one of by_length, by_tie_rule, equal, already_labelled and
    no_answer; length_against_return counts the pairs of by_length that went to the clip of the lower return."""
    teacher = synthetic_teacher(teacher_config)
    if teacher["segment_length"]:
        raise ValueError("--teacher_segment_length compares random windows: a label file names whole clips, and the "
                         "reward model trains on those (--teacher_episode_length compares a common start, but "
                         "train_rm.py still trains on the whole clips)")
    if label_all_pairs and tie_rule != "teacher":
        raise ValueError("--label_all_pairs=1 has the teacher label every pair: it needs --tie_rule=teacher")
    sampler, rewards = read_clips(traj_dir)
    # One decision per pair, in name order, whatever --mirror
    pairs = sampler.list_pairs(symmetric=False).sort_values(["VideoA", "VideoB"]).reset_index(drop=True)
    skip_path = os.path.join(os.path.dirname(csv_path), SKIP_FILE)
    labels, skips = read_rows(csv_path, LABEL_COLUMNS), read_rows(skip_path, SKIP_COLUMNS)
    check_names_not_reused(sampler, labels, skips, csv_path, curr_iter, label_all_pairs)
    labelled = set(map(pair_of, labels["filename"]))
    decided = labelled | set(map(pair_of, skips["filename"]))
    by_length = pairs["label"].notna().to_numpy() & (not label_all_pairs)
    is_new = np.array([frozenset(pair) not in decided for pair in zip(pairs["VideoA"], pairs["VideoB"])], dtype=bool)
    answers, failed = {}, {}
    if tie_rule == "scorer":
        answers, failed = scorer_answers(pairs[~by_length & is_new], traj_dir)
    elif len(pairs):
        earlier = [pair_of(name) for table in (labels, skips)
                   for name in table.loc[table["iteration"] < curr_iter, "filename"]]
        adapt_teacher(teacher, rewards, earlier)
        # Drawn for every pair before the labelled ones are left out, so that a pair's noise does not depend on them
        answers = teacher_answers(pairs, rewards, teacher, np.random.default_rng([run_id, curr_iter]))

    returns = {name: clip.sum() for name, clip in rewards.items()}
    counts, rows, new_skips = Counter(), [], []
    for a, b, length_label, decided_by_length, new in zip(pairs["VideoA"], pairs["VideoB"], pairs["label"], by_length,
                                                           is_new):
        label = length_label if decided_by_length else answers.get((a, b))
        if frozenset((a, b)) in labelled:
            counts["already_labelled"] += 1
        elif not new:
            counts["no_answer"] += 1
        elif label is None:
            counts["no_answer"] += 1
            if tie_rule == "teacher":
                new_skips.append((f"{a}__{b}.mp4", curr_iter))
        else:
            counts["by_length" if decided_by_length else "equal" if label == "Equal" else "by_tie_rule"] += 1
            winner, loser = (a, b) if label == "Left" else (b, a)
            counts["length_against_return"] += bool(decided_by_length and returns[winner] < returns[loser])
            rows.append((f"{a}__{b}.mp4", label, curr_iter, 0))
            if mirror:
                rows.append((f"{b}__{a}.mp4", MIRRORED[label], curr_iter, 0))
    if rows:
        append_rows(csv_path, sorted(rows))
    if new_skips:
        append_rows(skip_path, sorted(new_skips), SKIP_COLUMNS)
    return dict(clips=len(rewards), pairs=len(pairs), by_length=counts["by_length"], by_tie_rule=counts["by_tie_rule"],
                equal=counts["equal"], already_labelled=counts["already_labelled"], no_answer=counts["no_answer"],
                failed_clips=failed, rows_written=len(rows), skips_written=len(new_skips),
                length_against_return=counts["length_against_return"])


def teacher_options(function):
    """train.py's --teacher_* options: the same defaults, and `synthetic_teacher` checks them."""
    texts = dict(teacher_segment_length="Refused here: a label file names whole clips",
                 teacher_episode_length="The teacher compares only the first X steps of each clip (0: whole clips). "
                                        "Unlike src/train.py\'s loop, whose reward model trains on those steps too, "
                                        "train_rm.py still trains on the whole clips that a label file names")
    for name, default in reversed(TEACHER_DEFAULTS.items()):
        text = texts.get(name, "As in src/train.py")
        function = click.option(f"--{name}", default=default, type=type(default), show_default=True, help=text)(function)
    return function


@click.command()
@algo_option
@click.option('--run_id', default=0, type=click.IntRange(min=0), help='Index of the run. With --curr_iter it seeds the generator of the labels, which touches no global random state')
@click.option('--group_name', type=str, help='Group name of the run (as train_rm.py), leave blank if not logging with wandb')
@click.option('--exp_group_name', default='', type=str, help='The label file is <preference_dir>/<exp_group_name>/labels/preferences_raw.csv, as in train_rm.py. Empty by default: the file is then directly under the run')
@click.option('--log_dir', default='./logs', type=str, help='Directory of the training logs (as train_rm.py)')
@click.option('--env_source', default='minigrid', type=str, help='minigrid, atari, procgen, box2d, mujoco or classic_control')
@click.option('--game_name', default="DoorKey-8x8", type=str, help='e.g. DoorKey-8x8, BabyAI-GoToRedBall-v0 (minigrid), Pong (atari)')
@click.option('--int_rew_source', default='NoModel', type=str, help='Source of IRs of the run (as train_rm.py)')
@click.option('--preference_dir', default=None, type=str, help='Directory of the label file (default: the directory of the clips, so under the run). train_rm.py needs this folder too: its own default is the real annotators\' folder')
@click.option('--traj_data_dir', default=None, type=str, help='Directory whose traj_data/ (--traj_data_subdir) holds the clips (default: this run\'s log dir)')
@click.option('--traj_data_subdir', default='traj_data', type=str, help='Subdirectory of --traj_data_dir with the clips (default traj_data)')
@click.option('--curr_iter', default=0, type=click.IntRange(min=0), help='Current iteration: the iteration column of the new rows')
@click.option('--tie_rule', default='teacher', type=click.Choice(['teacher', 'scorer']), help='Who labels the pairs of equal length: the --teacher_* teacher, or the semantic scorer (BlockedUnlockPickup only; the --teacher_* options have no effect then, and a clip that does not replay leaves its pairs without a row, as does a clip that reaches the env\'s own time limit, whose last observation is the auto-reset\'s)')
@click.option('--label_all_pairs', default=0, type=int, help='Whether the teacher labels every pair instead of the shorter clip winning (needs --tie_rule=teacher). On a trained policy the default --teacher_thres_equal=0.01 then turns almost all pairs into Equal (measured: 3 to 6 of 60 pairs decided), so use --teacher_thres_equal=0 there. The default length rule assumes that only a success ends a clip early: where a loss ends it (Pong, lava) the shorter clip can be the worse one, and this option is the way out')
@click.option('--mirror', default=1, type=int, help='Whether each pair gets a row in both orders, the mirror row with Left and Right swapped, as the real pipeline writes (1), or one row with the clips in name order (0)')
@teacher_options
def main(algo, run_id, group_name, exp_group_name, log_dir, env_source, game_name, int_rew_source, preference_dir,
         traj_data_dir, traj_data_subdir, curr_iter, tie_rule, label_all_pairs, mirror, **teacher_config):
    args = locals().items()
    config = TrainingConfig()
    for k, v in args: setattr(config, k, v)
    config.init_env_name(game_name, None)
    if tie_rule == 'scorer' and config.env_name != ENV_NAME:
        raise click.UsageError(f"--tie_rule=scorer is only for {ENV_NAME}, not {config.env_name}")

    data_path = traj_data_dir or config.get_run_log_dir()
    traj_dir = os.path.join(data_path, traj_data_subdir)
    if not os.path.isdir(traj_dir):
        raise FileNotFoundError(f"No {traj_data_subdir}/ directory in {data_path} (set --traj_data_dir and --traj_data_subdir)")
    preference_dir = preference_dir or data_path
    csv_path = os.path.join(preference_dir, exp_group_name, "labels", "preferences_raw.csv")
    try:
        summary = synthetic_preferences(traj_dir, csv_path, teacher_config, tie_rule, bool(label_all_pairs), bool(mirror),
                                        run_id, curr_iter)
    except ValueError as error:
        raise click.ClickException(str(error))

    print(f"Clips: {summary['clips']}")
    print(f"Pairs: {summary['pairs']}")
    print(f"Decided by length: {summary['by_length']}")
    if summary['length_against_return']:
        print(f"WARNING: {summary['length_against_return']} of those went to the clip of the lower return: the length "
              f"rule assumes that only a success ends a clip early (see --label_all_pairs)")
    print(f"Decided by the tie rule ({tie_rule}): {summary['by_tie_rule']}")
    print(f"Equal: {summary['equal']}")
    print(f"Skipped, already labelled: {summary['already_labelled']}")
    print(f"Without an answer (teacher skips, or a clip that failed replay): {summary['no_answer']}")
    print(f"Clips that failed replay: {len(summary['failed_clips'])}")
    for name, reason in summary['failed_clips'].items():
        print(f"  {name}: {reason}")
    print(f"Rows written: {summary['rows_written']} to {csv_path}")
    if summary['skips_written']:
        print(f"Skipped pairs written: {summary['skips_written']} to {os.path.join(os.path.dirname(csv_path), SKIP_FILE)}")
    print(f"train_rm.py: --traj_data_dir={data_path} --traj_data_subdir={traj_data_subdir} "
          f"--preference_dir={preference_dir} --exp_group_name={exp_group_name}")


if __name__ == '__main__':
    main()
