# semantic_ablation: how a reward model responds to the objects of BlockedUnlockPickup

`semantic_ablation` measures how a learned reward model's reward changes with the key, the ball, the door and the goal of MiniGrid BlockedUnlockPickup: their position, their attributes, the agent's action and the memory the model is given.

The method is a controlled edit. At many states taken from real rollouts (the anchors), one thing is changed, the reward model is evaluated for all seven actions, and the change Δr̂ = r̂(edited) − r̂(unedited anchor) is recorded against a semantic variable such as the distance to the moved object. The results are curves and small bar plots, per task phase, with a bootstrap interval and the ensemble's disagreement.

It offers:
- **Eight scenarios** in five families: object and agent position sweeps (A), action contrasts (C), memory (D), colour and channel ablations (E) and invariance checks (F).
- **Studies over several reward models**: every model is evaluated on the same anchors, so differences between models are not differences between anchor sets.
- **Three memory modes** per edit (zeroed, real, and recomputed from an edited past) and two memory sources (the agent's memories or the reward model's own).
- **A runner script** with three presets, resumable runs, and results streamed to disk so memory stays bounded.
- **27 figures and a summary table**, per reward model and aggregated over them, and a notebook that shows them.
- **A single-anchor position heatmap** for quick looks in a notebook.

## Requirements
- Commands run from the repository root. `pyarrow` is needed (see the root `requirements.txt`).
- The environment is the repository's `MiniGrid-BlockedUnlockPickup-v0`, the task with a goal square (MiniGrid 3.0.0).
- A study needs the checkpoint of a PPO policy (it rolls out the anchors) and of one or more reward models. Checkpoints are always named explicitly; nothing picks "the latest".
- The reward models must be the plain kind, which score an observation and an action. A transition-aware model (`--rm_transition=1`) is not supported: it needs the next observation of a step, which an edited frame does not have.

## Run a study
```
python tools/xplain_rm/run_semantic_ablation.py --preset quick --num_seeds 2          # smoke test, a few minutes
python tools/xplain_rm/run_semantic_ablation.py --preset full --num_seeds 10          # the full study
python tools/xplain_rm/run_semantic_ablation.py --preset full --num_seeds 10 --stages analyze aggregate
python tools/xplain_rm/run_semantic_ablation.py --list_presets
```
The script studies the reward models of seeds `0..num_seeds-1` of one experiment: `<log_root>/<env>/<algo>/<group>/<exp_name>/<seed>/reward_models/reward_model_step_<rm_step>.zip`. The anchors come from one policy, `<...>/<anchor_seed>/pretrain_model_<policy_step>.zip`. It stops before doing anything if a checkpoint is missing.

It has three stages, all run by default:

| Stage | What it does |
|---|---|
| `run` | Builds the anchors and evaluates every scenario under every reward model. Rows are written as they are produced, and a scenario that a run with the same configuration finished is skipped. |
| `analyze` | Per reward model: the data of every figure, the figures and a summary table. |
| `aggregate` | Over the reward models: the figures and the summary table. It reads only the per-model figure data, so it is fast. |

Options:

| Option | Meaning | Default |
|---|---|---|
| `--num_seeds` | Reward models of seeds 0..num_seeds−1 (1 to 10). | `10` |
| `--preset` | The size of the study (below). | `quick` |
| `--stages` | Any of `run`, `analyze`, `aggregate`. | all three |
| `--group`, `--exp_name` | The experiment of the reward models (`--int_rew_source` and `--group_name` of the runs). | `AEGIS_C_group`, `XAI_EVAL` |
| `--env`, `--algo`, `--log_root` | The rest of the run path. | `MiniGrid-BlockedUnlockPickup-v0`, `PPO`, `logs` |
| `--rm_step`, `--policy_step` | The step in the checkpoint file names. | `462848` |
| `--anchor_seed` | The seed whose policy rolls out the anchors. | `0` |
| `--memory_provider` | `policy`: the reward models read the agent's memories. `rm`: they have their own (trained with `--rm_own_memories=1`). A model must be studied with the memories it was trained with; the other choice is refused. | `policy` |
| `--scenarios` | Any of `A1 A4 A5 D1 E1 E2 F1 F2`. | all |
| `--output_dir` | The study is written to `<output_dir>/<group>/<preset>/`. | `logs/semantic_ablation` |
| `--no_resume` | Recompute scenarios that are already complete. | off |
| `--no_seed_figures` | `analyze`: write the per-model figure data but no per-model PNGs. | off |
| `--n_boot` | Bootstrap samples for the figures. | the preset's |

Presets:

| Preset | Held-out episodes (top-up limit) | Layouts of the training clips | Anchors per phase per episode (minimum per phase) | A5 and F1 cells per anchor | E2 permutation draws | Bootstrap samples |
|---|---|---|---|---|---|---|
| `quick` | 8 (40) | 3 | 1 (3) | 4 | 2 | 200 |
| `medium` | 50 (200) | 10 | 1 (15) | 12 | 3 | 500 |
| `full` | 200 (1000) | 40 | 2 (50) | all | 5 | 1000 |

`quick` checks that everything runs and has too few anchors for conclusions. `full` has about 2,000 anchors and takes about an hour for the first reward model plus a few minutes for each further one, on one GPU.

## Output
Under `<output_dir>/<group>/<preset>/`:

| Path | Content |
|---|---|
| `results/<policy>__<scenario>/rm_seed=<s>/part-<k>.parquet` | The result rows, one folder per scenario and reward model. `_DONE.json` marks a complete scenario. |
| `d1/<policy>/rm_seed=<s>/` | The table of scenario D1. |
| `anchors.parquet` | The anchors: seed, split, step, phase. |
| `skips.parquet` | The cases that were skipped, with the reason. |
| `report.json` | Per anchor policy: episodes used, top-up, anchors per phase and split, the check of the training layouts; and the run times. |
| `plot_data/rm<s>/<figure>.parquet` | The data behind each figure, one value per anchor. |
| `figures/rm<s>/<figure>.png`, `figures/aggregate/<figure>.png` | The figures per reward model and over all of them. |
| `summary/rm<s>.csv`, `summary/aggregate.csv` | The summary tables. |
| `run.log` | The log of the script. |

Every parquet file of the study carries the configuration, the checkpoint paths, the evaluation batch size and the memory provider in its metadata.

### Figures
Each figure has thin lines per anchor where that helps, a mean line with a 95% bootstrap interval (drawn where at least 5 anchors contribute), and by default the real-memory mode and the held-out split, one panel per phase. The aggregate figures resample the reward models first and the anchors within each.

| Figures | Show |
|---|---|
| `A1_key`, `A1_ball`, `A1_goal`, `A1_key_logit_unsaturated` | Δr̂ against the distance from the agent to the moved object. |
| `A2_key_forward`, `A2_key_lateral`, `A2_key_bearing` | Δr̂ against the key's position relative to the agent: ahead, sideways, and by bearing. |
| `A3_ball_blocking_cell` | Δr̂ against the ball's distance to the blocking cell. |
| `A4_goal_door` | The goal sweep with the door forced open and forced locked. |
| `C_pickup_vs_key`, `C_pickup_vs_ball`, `C_toggle_vs_door`, `C_forward_vs_goal` | How much an action stands out from the other actions, against the distance to its object. |
| `C_front_*` (five figures) | The same contrast with the object in the cell in front of the agent and elsewhere; one is dropping the ball on the blocking cell. |
| `D1_obs_memory` | The effect of the observation, of the memory and their interaction across phase transitions. |
| `D2_A1_key_memory_modes`, `D2_A4_memory_modes`, `D2_stale_retro_gap` | The three memory modes overlaid, and the mean gap between the real and the recomputed memory per scenario and phase. |
| `E1_key_color` | Δr̂ for a key of the door's colour and of another colour. |
| `E2_channels_view`, `E2_channels_object` | Δr̂ when a channel of the observation is knocked out, over the whole view or on one object. |
| `F1_distractors`, `F2_ball_color` | Δr̂ for an added distractor against its distance, and for a recoloured ball. |

### Summary table
One row per scenario, phase, memory mode and seed split, with: the numbers of anchors, edits and reward models; the mean Δ and mean |Δ| over the actions, and the mean Δ of the action taken at the anchor; the mean disagreement; the gap between the real and the recomputed memory; the invariance score (F rows); the agreement between reward models (the mean pairwise correlation of their mean curves); the skip counts by reason; and for D1 the three effects and the number of pairs. The columns are defined at the top of `analysis/summary.py`.

### Notebook
`tools/xplain_rm/semantic_ablation.ipynb` shows a finished study: the presets, the anchors report, the summary table and a selection of the aggregate figures. Set `NUM_SEEDS`, `PRESET`, `GROUP` and `OUTPUT_DIR` in its first code cell. It can aggregate again over a subset of the analysed reward models; it never reads the result rows.

## Use it from Python
```python
from tools.xplain_rm.semantic_ablation import reporting
from tools.xplain_rm.semantic_ablation.config import AblationConfig, PolicySpec, RMSpec
from tools.xplain_rm.semantic_ablation.study import load_d1, load_results, load_study, run_study

run = "logs/MiniGrid-BlockedUnlockPickup-v0/PPO/<group>/<exp_name>/0"
cfg = AblationConfig.preset(
    "quick",
    rms=[RMSpec("rm0", f"{run}/reward_models/reward_model_step_462848.zip")],
    anchor_policies=[PolicySpec("pretrain0", f"{run}/pretrain_model_462848.zip")],
    rm_train_traj_dirs=(f"{run}/traj_data",),     # optional: adds the split on the layouts of the training clips
    scenarios=("A1", "E1"), output_dir="logs/semantic_ablation", run_name="my_study")
run_study(cfg, save=True, keep_results=False, resume=True)    # writes to cfg.run_dir

rows = load_results(cfg.run_dir, rm_seeds=["rm0"], scenarios=["A1"],
                    filters=[("mem_mode", "=", "stale")], compact=True)
table = reporting.analyze_seed(cfg.run_dir, "rm0")            # figure data, figures and summary of one model
table, pngs = reporting.aggregate(cfg.run_dir)                # over every analysed model
```
- `AblationConfig` holds every setting; `AblationConfig.preset(name, rms, anchor_policies, **overrides)` starts from a preset. Several reward models go in `rms`, each with its own label.
- `run_study` returns the tables too when `keep_results=True`. `load_results` reads a subset of the rows (`compact=True` uses several times less memory), `load_d1` the D1 table, and `load_study` everything.
- `reporting.FIGURES` lists the figures; `analyze_seed(..., figures=[...])` and `aggregate(..., figures=[...])` take a subset of their names.
- The plot functions in `plots/` take a results frame directly, with options for the scale, the memory mode, the seed split, a single action and the exclusion of saturated baselines.

### A single position heatmap
```python
from tools.xplain_rm.common import get_base_env, load_rl_and_rm
from tools.xplain_rm.semantic_ablation import plot_ablation_heatmap, run_position_ablation

env, model, r_model = load_rl_and_rm(policy_path="<policy zip>", rm_path="<reward model zip>")
env.reset()
base = get_base_env(env)
reward, disagreement, frame = run_position_ablation(
    env, r_model, "Key", tuple(int(v) for v in base.agent_pos), int(base.agent_dir), fixed_action=3)   # 3: pickup
plot_ablation_heatmap(reward, frame, "reward for pickup, by key position")
```
`run_position_ablation` moves one object (`Key`, `Ball` or `Goal`) over every free cell with the agent and the action fixed, with zeroed memory unless `last_mems` is given. It returns the reward and the disagreement as arrays in the shape of the grid, and the rendered frame.

## How a study works

### Anchors and phases
The anchor policy is rolled out with sampled actions, as trajectory generation does, for at most 100 steps per episode. Every step stores the state of the environment, the observation, the action and the memory entering the step. Each step gets a phase from the state; when several match, the one later in the task wins:

| Phase | State |
|---|---|
| `ball_blocking` | the ball is on the blocking cell and the agent carries nothing |
| `carrying_ball` | the agent carries the ball |
| `ball_moved` | the ball is on the floor, off the blocking cell |
| `carrying_key` | the agent carries the key and the door is locked |
| `door_w_key` | as `carrying_key`, with the door in the cell in front |
| `door_unlocked` | the door is unlocked and closed (only after the agent closes it again; excluded from the plots) |
| `door_open` | the door is open and the agent is in the first room or the doorway |
| `goal_room` | the agent is in the second room |
| `goal_adjacent` | as `goal_room`, with the goal in the cell in front |

Anchors are drawn per phase and episode with a fixed generator. Late phases are rare under a weak policy, so held-out episodes keep being added until every phase except `door_unlocked` has its minimum of anchors, or the top-up limit is reached. Episodes are cached under `<output_dir>/episode_cache/`.

### Seed splits
- `heldout`: seeds that trajectory generation cannot produce, so their layouts are not in the reward model's training clips.
- `rm_train`: the layouts of the training clips, rebuilt from the `traj_data/` folders of the experiment's seeds. Each rebuilt layout is compared with the first observation of the stored clips; if any differs the split is named `rm_train_unverified`.

### Memory
The reward model is recurrent, so every evaluation needs the memory entering the step. Each edit is evaluated in up to three modes:

| Mode | Memory |
|---|---|
| `zero` | zeroed |
| `stale` | the real memory of the unedited past; only the anchor's frame is edited |
| `retro` | recomputed from a past in which every frame has the same edit |

`retro` is valid only if the edited object kept its place and state through the past and the target cell never held the agent or another object; other cases go to the skip log. Edits of the agent's pose or of what it carries have no `retro` mode. The baseline of Δr̂ is the unedited anchor in the same mode, and for `retro` the `stale` baseline.

The memory comes from a provider: `policy` replays the past through the anchor policy, and `rm` runs the reward model's own recurrent layer over it. Memories that do not depend on the reward model are computed once and shared.

### Evaluation
Every frame is evaluated for all seven actions without gradients. `r_hat` is the mean of the ensemble members' outputs, the reward the agent would receive, and `disagreement` is their variance. The code checks that the models are in evaluation mode, that its `r_hat` equals the reward model's own, and that a frame's result does not depend on its batch. For that, every batch is padded to a fixed size (`eval_batch_frames`, `policy_batch`); changing those sizes changes results at the 1e-7 level, so keep them fixed within a study.

## Scenarios

| Id | Edit | Memory modes |
|---|---|---|
| A1 | Each of the key, ball and goal that is on the floor, moved to every free cell. | all |
| A4 | The goal sweep with the door forced open, and forced locked. | all |
| A5 | The agent placed on every valid cell, in the 4 directions, carrying nothing, the ball or the key, with the door as it is or forced open. | zero, stale |
| D1 | No edit: for two anchors A and B of one episode, the frames of A and B are evaluated with the memories of A and B. | — |
| E1 | The key set to each colour; the door keeps its colour. | all |
| E2 | A channel of the observation (type, colour or state) set to its most frequent value, or shuffled, over the whole view or on one object's cell. | all |
| F1 | An object added at least 3 cells from the agent, key, door and goal: a ball or a box of a colour that is not in the scene, or a key that does not match the door. | all |
| F2 | The ball set to every other colour. | all |

Computed from those rows, without further evaluation:
- **A2, A3:** other views of the A1 rows (position relative to the agent; the ball's distance to the blocking cell).
- **C, action contrasts:** contrast(s, a) = r̂(s, a) − the mean of r̂(s, a′) over the other actions, from the A1, A4 and A5 rows. Five views: pickup against the key, pickup against the ball, toggle against the door, forward against the goal, and dropping the ball with the blocking cell in front.
- **D1 effects:** observation effect = ½[(r(B,h_A) − r(A,h_A)) + (r(B,h_B) − r(A,h_B))], memory effect = ½[(r(A,h_B) − r(A,h_A)) + (r(B,h_B) − r(B,h_A))], interaction = r(B,h_B) − r(B,h_A) − r(A,h_B) + r(A,h_A). The first two sum to the total change r(B,h_B) − r(A,h_A).
- **D2:** the gap between `stale` and `retro` on the rows of A, E and F.
- **Invariance score** (F): the mean |Δr̂| divided by the pooled standard deviation of Δr̂ over the A1 sweeps. A value near 0 means the reward does not respond.

In A5, when the requested object is on the floor it moves into the agent's hand, and an object the agent held is removed from the world (`displaced_obj`). In E2 only visible cells are used or changed.

## The results table
One row per anchor, edit, action and memory mode. The unedited anchor has rows with `edit_id = "none"`.

| Columns | Content |
|---|---|
| `anchor_policy`, `rm_seed` | The labels of the anchor policy and the reward model. |
| `anchor_id`, `seed`, `seed_split`, `episode_step`, `phase`, `ball_on_blocking_cell`, `action_taken` | The anchor. |
| `scenario_id`, `edit_id`, `edit_kind`, `edit_params_json`, `target_id`, `target_x`, `target_y`, `forced_door_state`, `carry_request`, `color`, `added_type`, `agent_x`, `agent_y`, `agent_dir`, `channel`, `knockout_type`, `scope`, `draw` | The edit. |
| `action`, `mem_mode` | The evaluated action (0 left, 1 right, 2 forward, 3 pickup, 4 drop, 5 toggle, 6 done) and the memory mode. |
| `bfs_dist_agent_obj`, `steps_to_interact`, `manhattan_dist`, `ego_forward`, `ego_lateral`, `bearing`, `in_view`, `same_room_as_agent`, `dist_to_blocking_cell`, `is_front_cell`, `blocked_by_door`, `blocked_by_ball` | Where the edit's object is relative to the agent. |
| `target_obj`, `carrying`, `door_state`, `key_color_matches_door`, `distractor_type`, `distractor_min_dist`, `displaced_obj`, `carried_obj_was_in_view`, `n_cells_changed`, `front_is_blocking_cell` | Other descriptors of the edited state. |
| `key_*`, `ball_*`, `door_*`, `goal_*` | A5 rows: `steps_to_interact`, `bfs_dist_agent_obj`, `is_front_cell`, `in_view`, `blocked_by_door` and `blocked_by_ball` for each task object. |
| `r_hat`, `disagreement`, `mean_logit`, `r_logit_<i>` | The reward, the disagreement and each member's output. |
| `r_hat_base`, `mean_logit_base`, `delta_r`, `delta_logit`, `baseline_saturated` | The baseline and the change from it. |

- **Distances** ignore doors and movable objects (walls only). `bfs_dist_agent_obj` is the number of cells to the object's own cell, so an adjacent object is 1. `steps_to_interact` is the number of actions until the interaction, the interaction itself included, so an object directly behind the agent is 3.
- **`blocked_by_door`, `blocked_by_ball`:** the path gets longer or disappears when that obstacle is made real.
- **Scales:** `r_hat` is the mean member output without a sigmoid, so `delta_r` and `delta_logit` hold the same numbers, and so do the `sigmoid` and `logit` options of the plots and the `_r` and `_logit` columns of the summary.
- **`baseline_saturated`:** the sigmoid of the anchor's baseline is below 0.02 or above 0.98.

The skip log has `anchor_policy`, `anchor_id`, `seed_split`, `phase`, `scenario_id`, `edit_id`, `mem_mode` and `skip_reason`.

## The observation encoding
- The observation is indexed `[x, y, channel]` and the model's input `(N, channel, x, y)`, with a view of 7×7: x is sideways (0 is the agent's left edge) and y is depth (6 is the agent's row, 0 the farthest).
- Channels: 0 object type, 1 colour, 2 state.
  - Types: unseen 0, empty 1, wall 2, floor 3, door 4, key 5, ball 6, box 7, goal 8, lava 9, agent 10.
  - Colours: red 0, green 1, blue 2, purple 3, yellow 4, grey 5.
  - Door state: open 0, closed 1, locked 2.
- The agent's cell is `(x=3, y=6)`. It holds `[1, 0, 0]` when the agent carries nothing, and the carried object otherwise (`[6, colour, 0]` for a ball, `[5, colour, 0]` for a key). This cell is the only sign of what is carried.
- Seen from the blocking cell, the door is at `(x=3, y=5)` as `[4, colour, state]`.

## Limits
- Plain reward models only (see Requirements), and PPO anchor policies only.
- The script takes one anchor policy, a pretraining checkpoint. `AblationConfig` accepts several.
- A study is written to `<output_dir>/<group>/<preset>/`, so two experiments of one group with the same preset share a folder: give them different `--output_dir`.
- Resuming compares the configuration, which names the checkpoint files but not their content. After retraining a checkpoint under the same name, use `--no_resume` and clear `<output_dir>/episode_cache/`.
- The `rm_train` split needs `traj_data/` folders in the experiment's seed folders; without them the study has the held-out split only.

## Modules
- `config.py`: `AblationConfig`, `RMSpec`, `PolicySpec` and the presets.
- `phases.py`: the phase of a state. `anchors.py`: rollouts, seeds, anchors and the episode cache.
- `memory.py`: the memory providers and modes. `evaluation.py`: batched evaluation and its checks.
- `edits.py`: the edits (each applies itself, checks its validity and describes itself). `descriptors.py`: distances, relative coordinates, visibility.
- `scenarios/`: the scenario definitions (`position.py`, `attributes.py`, `invariance.py`, `memory.py`) and the single-anchor heatmap (`position_heatmap.py`).
- `runner.py`: anchors × edits × memory modes × reward models. `study.py`: a whole study from a configuration, and the loaders.
- `results.py`: the table schemas and parquet reading and writing.
- `analysis/`: contrasts, D1 effects, the gap between memory modes, invariance scores, aggregation over reward models and the summary table.
- `plots/`: the figures, drawn from result frames only. `reporting.py`: the figure registry, `analyze_seed` and `aggregate`.
- Shared helpers are in `tools/xplain_rm/common/`: loading (`model_loading.py`), environment state (`env_utils.py`) and search over agent poses (`navigation.py`).

## Tests
```
python3 -m pytest -q tools/xplain_rm -p no:cacheprovider
```
The tests load a real policy and reward model, by default from `logs/MiniGrid-BlockedUnlockPickup-v0/PPO/AEGIS_test/XAI_EVAL/0`, or from the files named in `XRM_POLICY_CHECKPOINT` and `XRM_RM_CHECKPOINT`. Without them the tests that need a model are skipped. They cover the encoding, phases, anchors, memory, edits, descriptors, evaluation, the runner, each scenario family, the top-up, studies of several reward models, the figures and summary, and a `quick` study from start to end.
