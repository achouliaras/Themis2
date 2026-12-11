"""The share of the pretraining's episodes that reach the goal (the coverage of the pretraining clips), per line and seed:
AEGIS's pretraining against PPO's without an exploration objective (scripts/replication/minigrid_reward_model.sh, line ppo_pretrain).

An episode reaches the goal when its reward is positive (MiniGrid's only reward is at the goal). The episodes come from
each run's monitor files, which hold every episode of the process that wrote them. They must start at the run's first
step: a pretraining-only run (the PPO line) or one that pretrained and trained in one process (the RL Oracle's earlier
single run, AEGIS_Pure_RL_single_run, whose pretraining is the RL Oracle's). The RL Oracle's own folders cannot be read:
its training phase rewrote their monitor files. Its envs step in lockstep, so an env's episode ends at the global step
n_envs x (that env's steps so far); the pretraining's episodes are those that end by its last step (the step of the
run's pretrain_model_<step>.zip, 462,848). Seed 7 is the redrawn one in both lines (as every thesis RM run).
  share        the share of the pretraining's episodes that reach the goal
  last fifth   ... of those that end in the last fifth of the pretraining
Summaries over the seeds: the mean of the seeds' shares, their median and range, and the pooled share (all episodes).
Run from the repo root: python3 scripts/replication/pretrain_goal_share.py [--groups GROUP ...] [--mode RM_TEST]"""
import argparse
import glob
import os
import re
import numpy as np, pandas as pd

B = "logs/MiniGrid-BlockedUnlockPickup-v0/PPO"
LINES = {"AEGIS_Pure_RL_single_run": "AEGIS", "NoModel_pretrain": "PPO (no exploration objective)"}
SEEDS = range(10)
LAST = 0.2  # the last fifth of the pretraining


def pretraining_episodes(run):
    """The pretraining's episodes of a run (reward, end step), or None if its monitor files do not hold them."""
    checkpoints = glob.glob(f"{run}/pretrain_model_*.zip")
    monitors = sorted(glob.glob(f"{run}/*.monitor.csv"))
    if not checkpoints or not monitors:
        return None
    pretrain_end = int(re.search(r"pretrain_model_(\d+)", os.path.basename(checkpoints[0])).group(1))
    n_envs = len(monitors)
    episodes = pd.concat([pd.read_csv(m, skiprows=1).assign(end=lambda e: e["l"].cumsum() * n_envs) for m in monitors])
    # The monitor files must start at the run's first step: they then cover its last logged step, less at most the
    # episodes still running at its end (with a training phase written by another process, they cover only that phase)
    last_step = int(pd.read_csv(f"{run}/rollout.csv")["time/total_timesteps"].iloc[-1])
    longest = int(episodes["l"].max())
    if episodes["end"].max() < last_step - n_envs * longest:
        raise ValueError(f"{run}: its monitor files cover {int(episodes['end'].max()):,} of its {last_step:,} steps, so "
                         f"they do not start at its first step (a later process rewrote them)")
    return episodes.loc[episodes["end"] <= pretrain_end, ["r", "end"]].assign(pretrain_end=pretrain_end)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--groups", nargs="+", default=list(LINES))
    parser.add_argument("--mode", default="RM_TEST")
    args = parser.parse_args()
    rows = []
    for group in args.groups:
        for seed in SEEDS:
            episodes = pretraining_episodes(f"{B}/{group}/{args.mode}/{seed}")
            if episodes is None:
                continue
            goal = episodes["r"] > 0
            last = episodes["end"] > (1 - LAST) * episodes["pretrain_end"]
            rows.append(dict(line=LINES.get(group, group), seed=seed, episodes=len(episodes), goal=int(goal.sum()),
                             share=goal.mean(), last_fifth=goal[last].mean()))
    if not rows:
        raise SystemExit("No run with pretraining episodes in its monitor files")
    table = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(table.to_string(index=False, formatters={"share": "{:.1%}".format, "last_fifth": "{:.1%}".format}))
    print()
    for line, t in table.groupby("line", sort=False):
        print(f"{line}: {len(t)} seeds, share mean {t.share.mean():.1%}, median {t.share.median():.1%}, "
              f"range {t.share.min():.1%}-{t.share.max():.1%}, pooled {t.goal.sum() / t.episodes.sum():.1%}; "
              f"last fifth mean {t.last_fifth.mean():.1%}")


if __name__ == "__main__":
    main()
