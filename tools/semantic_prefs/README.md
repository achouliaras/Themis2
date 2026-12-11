# semantic_prefs: a point-based evaluator of BlockedUnlockPickup clips

`semantic_prefs` scores a clip of MiniGrid BlockedUnlockPickup by the task progress in it, and labels a pair of clips by comparing their scores. It gives preference labels that do not need a person or the environment's reward.

It offers:
- **A scorer** that replays a clip and records its events: six milestones (+1 each), four penalties (−1 each) and seven unscored diagnostics. The points can be changed.
- **A label rule** that turns two scored clips into a preference (`Left`, `Right` or `Equal`) with its reason.
- **A composer** (`compose`) that builds preference folders for `src/train_rm.py` from recorded clips and a file of human labels: the human labels alone, the human labels completed by the scorer, or the scorer's labels alone.
- **A replay check**: a recorded clip is scored only if replaying its actions reproduces its stored observations and rewards.

The synthetic annotator of the framework uses the scorer too (`src/synthetic_preferences.py --tie_rule=scorer`, see below).

## Requirements
- Commands run from the repository root with `PYTHONPATH=./`.
- The environment is the repository's `MiniGrid-BlockedUnlockPickup-v0`, the task with a goal square (MiniGrid 3.0.0). `make_env` builds it and fails if it gets MiniGrid's own task of the same name.
- Recorded clips are the `traj{RR}_{EE}_{TT}.npz` files that `src/generate_trajectories.py` writes to a run's `traj_data/` (run, env and try). The tries of one run and env play the same layout, and only clips of one layout are compared.

## Compose a preference folder
```
PYTHONPATH=./ python3 -m tools.semantic_prefs.compose pretrain_only
PYTHONPATH=./ python3 -m tools.semantic_prefs.compose all_pairs
PYTHONPATH=./ python3 -m tools.semantic_prefs.compose all_pairs --exclude_tries 3
PYTHONPATH=./ python3 -m tools.semantic_prefs.compose all_pairs --scorer_only --mirror --name scorer_all_mirror
PYTHONPATH=./ python3 -m tools.semantic_prefs.compose check real_all
```

| Command | What it writes |
|---|---|
| `pretrain_only` | The human label rows, without the pairs that involve a clip of the excluded tries. |
| `all_pairs` | The human label rows (without those of the excluded tries), followed by a scorer label for every pair of clips of one layout that has no human label. |
| `all_pairs --scorer_only` | A scorer label for every pair of clips of one layout; the human rows are left out and only measure the scorer's agreement. |
| `check <folder>` | Nothing. It exits with 1 unless `<folder>` in `--test0` holds `labels/preferences_raw.csv`. It does not need the environment. |

Options:

| Option | Meaning | Default |
|---|---|---|
| `--test0` | The folder that holds `traj_data/`; the composed folder is written next to it. | `logs/MiniGrid-BlockedUnlockPickup-v0/PPO/AEGIS_C_group/test/0` |
| `--real_labels` | The file of human labels (columns `filename, label, iteration, round`; a row's filename is `<A>__<B>.mp4`). | A path on the authors' machine: pass your own. |
| `--exclude_tries` | The tries to leave out, e.g. `--exclude_tries 3`. | `3` for `pretrain_only`, none for `all_pairs` |
| `--name` | The name of the composed folder, one plain folder name. | `real_pretrain_only`; for `all_pairs`: `real_all`, or `real_pretrain_all` with `--exclude_tries 3` (`scorer_all` and `scorer_pretrain_all` with `--scorer_only`). Other exclusions need `--name`. |
| `--mirror` | `all_pairs`: also write each scored pair in the other order, with Left and Right swapped. | off |
| `--overwrite` | Replace an existing composed folder. A folder without `labels/preferences_raw.csv` is never replaced. | off |

A scored pair gets one row `<A>__<B>.mp4`, with A the lower try and `iteration=0, round=0`. The human rows are kept as they are.

A command that cannot do its work prints `refused: ...`, exits with 1 and writes nothing. `all_pairs` refuses when a clip does not pass the replay check, and when a human label names a clip that is not in `traj_data/`.

### Output
`<test0>/<name>/` holds:
- `labels/preferences_raw.csv`: the label rows (`filename, label, iteration, round`).
- `source.json`: the path and SHA-256 of the file of human labels.
- `scored_clips.csv` (`all_pairs`): per clip its file, seed, length, success, score and scored events.
- `scored_pairs.csv` (`all_pairs`): per scored pair its filename, label, reason and category, and the score, success and length of both clips.

`all_pairs` also prints the number of rows by label and by reason, and the scorer's agreement with the human labels, overall and per category.

### Train a reward model on it
The clips stay in `<test0>/traj_data`. Each command ends by printing the options that make `src/train_rm.py` read the composed folder:
```
--traj_data_dir=<test0> --traj_data_subdir=traj_data --preference_dir=<test0> --exp_group_name=<name>
```

## Label the clips of a run with the scorer
The synthetic annotator labels the pairs of a run's clips: the shorter clip wins, and `--tie_rule=scorer` gives the pairs of equal length to the scorer:
```
PYTHONPATH=./ python3 src/synthetic_preferences.py --env_source=minigrid --game_name=BlockedUnlockPickup \
  --log_dir=<log dir> --group_name=<group> --run_id=<seed> --int_rew_source=<source> --tie_rule=scorer
```
A pair with a clip that does not pass the replay check gets no row; such clips are reported.

## Use it from Python
```python
from tools.semantic_prefs.annotator import Annotator, replay
from tools.semantic_prefs.compose import replay_real_clip
from tools.semantic_prefs.env import ACTIONS, make_env, reset_layout
from tools.semantic_prefs.labels import category, label

env = make_env()

# Score a sequence of actions played from the layout of a seed
annotator, observations, rewards = replay(env, seed=0, actions=[ACTIONS["forward"], ACTIONS["pickup"]])
print(annotator.score, annotator.success, annotator.scored)   # also .occurred, .first, .counts, .events

# Score and compare two recorded clips of one layout
a = replay_real_clip(env, "<traj_data>/traj00_00_00.npz")
b = replay_real_clip(env, "<traj_data>/traj00_00_03.npz")
print(a.score, a.success, a.length, a.scored)
print(label(a, b), category(a, b))                            # e.g. ('Right', 'score') SF

# Step by step, with another point system
reset_layout(env, 0)
annotator = Annotator(env.unwrapped, points={"key_picked": 1, "door_opened": 2, "reached_goal": 5})
annotator.predict(env.unwrapped, ACTIONS["forward"])          # the events the action would give; the env is untouched
_, reward, terminated, truncated, _ = env.step(ACTIONS["forward"])
annotator.observe(env.unwrapped, ACTIONS["forward"], terminated, reward)   # the events of the step just taken
```
- `replay(env, seed, actions, points=None)` plays the actions from the layout of the seed until the episode ends, and returns the annotator, the observations (the reset one and one per step) and the rewards.
- `replay_real_clip(env, path)` returns a `RealClip` (file, layout, try, seed, length, success, score, scored events), or raises `ValueError` when the clip does not pass the replay check.
- `Annotator` records per event its first step (`first`) and its number of occurrences (`counts`), and per step its events (`events`). It holds no reference to the environment, so a deep copy of both branches a clip.
- `label(a, b)` and `category(a, b)` read the `success`, `score` and `length` of each clip.

## The environment
- **Grid:** 11×6. The first room's interior is x = 1..4, the second room's x = 6..9, and the wall between them is x = 5.
  - The door is at (5, dy) with dy in 1..4. It is locked and has the key's colour.
  - The ball stands on the blocking cell (4, dy), the only cell of the first room next to the door.
  - The key lies on a free cell of the first room, the goal is in the second room, and the agent starts in the first room.
  - The ball's colour can equal the door's, so objects are identified by type.
- **Actions:** 0 left, 1 right, 2 forward, 3 pickup, 4 drop, 5 toggle, 6 done. Toggling the locked door while carrying its key unlocks and opens it. Toggling an unlocked door opens or closes it without the key; a door is never locked again. `done` does nothing, and neither does toggling another object.
- **Layouts:** a layout depends only on the seed and the number of resets. Trajectory generation resets with the seed and then once more without it, and `reset_layout(env, seed)` does the same. The clips `traj{RR}_{EE}_{TT}` play the layout of the seed `real_seed(RR, EE)` = RR × 1000 + EE × 100.

## The scorer
Step t of a clip is the transition from the state of `last_obs[t]`. The scene is read once at reset: the door's cell (dx, dy), the blocking cell (dx − 1, dy) and the goal's cell.

**State facts** (`facts` in `annotator.py`): `carrying_key`, `carrying_ball`, `ball_on_block`, `block_empty`, `door_locked`, `door_open`, `region` (`room1` for x < dx, `doorway` for x = dx, `room2` for x > dx) and `at_door` (carrying the key, the door locked, and facing the door from the blocking cell: the position from which a toggle unlocks it).

**Milestones**, +1 each:

| Event | Fires when |
|---|---|
| `key_picked` | the agent picks up the key |
| `ball_removed` | the ball leaves the blocking cell (at the pickup) |
| `at_door_with_key` | `at_door` becomes true (on the turn or the step forward that completes it) |
| `door_opened` | the door is unlocked |
| `entered_room2` | the agent enters the second room |
| `reached_goal` | the episode ends with a positive reward |

**Penalties**, −1 each:

| Event | Fires when |
|---|---|
| `back_to_room1` | the agent returns to the first room after visiting the second |
| `dropped_key_locked_unblocked` | the agent drops the key while the door is locked and the blocking cell is empty (also when it drops the key onto that cell) |
| `closed_door_in_room1` | the agent closes the open door from the first room (closing it from the second room is not penalised) |
| `ball_put_back` | the ball returns to the blocking cell |

**Diagnostics**, 0 points: `ball_picked`, `ball_dropped`, `key_dropped`, `door_closed`, `door_reopened`, `entered_doorway`, `left_room2`. Every change of an object's state fires at least one event.

**The score** is the sum of the points of the events that occurred. An event counts once, however often it occurs; every occurrence is still recorded. With the default points (`DEFAULT_POINTS`) the scores are 0 to 6, and every clip that reaches the goal has all six milestones.

**Other points:** `Annotator(points=...)` and `replay(..., points=...)` take a mapping from event names to numbers; an unknown event or a value that is not a number raises `ValueError`. The scored events are those with non-zero points. Scores are rounded to 9 decimals, so sums of decimal points that are equal in exact arithmetic compare equal. `compose` and the synthetic annotator use the default points.

## The label rule
`label(a, b)` returns the label and its reason for the pair A = a, B = b. The rules apply in order:

| # | Case | Label | Reason |
|---|---|---|---|
| 1 | One clip reaches the goal and the other does not | the clip that reaches it | `score` if it also scores higher, else `goal` |
| 2 | Different scores | the higher score | `score` |
| 3 | Equal scores, neither reaches the goal | `Equal` | `equal` |
| 4 | Equal scores, both reach the goal | the shorter clip; `Equal` for equal lengths | `length`; `equal` |

`Left` prefers A and `Right` prefers B; the reward model trainer maps `Left`, `Right` and `Equal` to 0, 1 and 0.5. `category(a, b)` is `SS`, `SF` or `FF`, by the number of clips that reach the goal.

## The replay check
`replay_real_clip` replays a recorded clip from the seed of its layout with the clip's actions and scores the replay with the default points. A clip's length n is the index of its first `done` plus one. The check fails unless the replay takes n steps and reproduces the clip's `last_obs`, `next_obs` and rewards. The last `next_obs` of a clip that reaches the goal is not compared: it is the first observation of the next episode.

## Modules
- `env.py`: `make_env`, `reset_layout`, `real_seed`, `model_obs` (an observation as stored in a clip, CHW), `agent_pose`, `scene_from_reset`.
- `annotator.py`: the state facts, the events of a step, the `Annotator`, `score_of` and `replay`.
- `labels.py`: `label` and `category`.
- `compose.py`: `replay_real_clip`, `real_clips`, the composers (`compose_pretrain_only`, `compose_all_pairs`) and the command line.
- `report/`: a report on the evaluator and its application to the study's data (`evaluator.pdf` and its LaTeX sources).

## Tests
```
WANDB_MODE=disabled CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 python3 -m pytest -q tools/semantic_prefs/tests -p no:cacheprovider
```
- `test_env.py`: the environment, the double reset, the scene, and the seeds of recorded clips (skipped when the clips are not in `logs/`).
- `test_annotator.py`: the events of hand-made action sequences, random walks and point systems, and the rule-based solver of `tools/xplain_rm` (skipped when that package is not there).
- `test_labels.py`: the label rule.
- `test_compose.py`: the three commands, on clips built in the recorded format from fixed action lists.
