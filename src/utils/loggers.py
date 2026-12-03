import os
import numpy as np
from typing import Any, Optional
from torch import Tensor


def episode_mean(total, episodes):
    """A sum over the episodes that ended in a rollout, per episode; NaN if none ended (not 0: a rollout of episodes
    that all run on says nothing about them). With time limits longer than a rollout, this is every few rollouts."""
    return total / episodes if episodes else float('nan')


def _fixed_width(value: float, width: int, decimals: Optional[int] = None) -> str:
    # Six decimals below 10 (rewards of MiniGrid's size), two below 1000 and one above, unless `decimals` is given:
    # larger values keep the field's width instead of pushing the rest of the line
    if decimals is None:
        decimals = 6 if abs(value) < 10 else 2 if abs(value) < 1000 else 1
    return f'{value: {width}.{decimals}f}'


def progress_line(run_id, iteration, frames, rew, int_rew, true_rew, rollout_time, train_time, score=None) -> str:
    """The `--RL--` console line: fixed-width fields with a reserved sign position, so that neither negative nor
    large values shift the rest of the line. With a `score` (Atari: the game score of the last whole games, where
    `rew` and `true_rew` count clipped rewards per life), it comes first and every value gets two decimals, in
    fields only as wide as those need."""
    if score is not None:
        return (f'--RL-- run: {run_id:2d}, iters: {iteration:4d}, frames: {frames:8d}, '
                f'score: {_fixed_width(score, 8, 2)}, rew: {_fixed_width(rew, 7, 2)}, '
                f'int_rew: {_fixed_width(int_rew, 7, 2)}, true_rew: {_fixed_width(true_rew, 7, 2)}, '
                f'rollout: {rollout_time:6.2f} sec, train: {train_time:6.2f} sec')
    return (f'--RL-- run: {run_id:2d}, iters: {iteration:4d}, frames: {frames:8d}, '
            f'rew: {_fixed_width(rew, 11)}, int_rew: {_fixed_width(int_rew, 10)}, '
            f'true_rew: {_fixed_width(true_rew, 9)}, '
            f'rollout: {rollout_time:7.3f} sec, train: {train_time:7.3f} sec')


class StatisticsLogger:

    def __init__(self, mode: str = ""):
        self.mode = mode
        self.data = dict()

    def _add(self, key: str, value: Any):
        if value is None:
            return
        if isinstance(value, Tensor):
            value = value.item()
        if key not in self.data:
            self.data[key] = list()
        self.data[key].append(value)

    def add(self, **kwargs):
        for key, value in kwargs.items():
            self._add(key, value)

    def to_dict(self):
        log_dict = dict()
        for key, value in self.data.items():
            log_dict.update({
                f"{self.mode}/{key}_mean": np.mean(value)
            })
        return log_dict


class LocalLogger(object):

    def __init__(self, path: str):
        self.path = path
        self.created = set()
        os.makedirs(self.path, exist_ok=True)

    def flush_all(self, prefix: str = None):
        """Explicitly erases only rollout.csv, train.csv, drift.csv, drift_quantiles.csv and eval.csv in the logger's directory."""
        prefix = prefix + '_' if prefix else ''
        files_to_flush = [f'{prefix}rollout.csv', f'{prefix}train.csv', f'{prefix}drift.csv',
                          f'{prefix}drift_quantiles.csv', f'{prefix}eval.csv']
        
        for filename in files_to_flush:
            file_path = os.path.join(self.path, filename)
            if os.path.exists(file_path):
                os.remove(file_path)
                
        # Reset the in-memory set so headers get rewritten if these files are recreated
        self.created.clear()
        print(f"Flushed target logs in {self.path}")
    
    def truncate(self, target_value: float, prefix: str = None, keep_target: bool = True):
        """
        Truncates rollout.csv, train.csv, drift.csv, drift_quantiles.csv and eval.csv in the logger's directory based on the
        time/total_timesteps column. Keeps the rows up to the first one at (or past) `target_value`, or, without
        `keep_target`, only the rows before `target_value` (to replace everything logged at that step). The drift and
        eval files have no row at most checkpoints' steps, so they keep exactly the rows at or before `target_value`
        (before it without `keep_target`).
        """
        prefix = prefix + '_' if prefix else ''
        files_to_truncate = [f'{prefix}rollout.csv', f'{prefix}train.csv', f'{prefix}drift.csv',
                             f'{prefix}drift_quantiles.csv', f'{prefix}eval.csv']
        
        for filename in files_to_truncate:
            log_path = os.path.join(self.path, filename)
            if not os.path.exists(log_path): 
                continue
                
            with open(log_path, 'r') as f:
                lines = f.readlines()
                
            # Skip if file is empty or missing our target column
            if not lines or "time/total_timesteps" not in lines[0]: 
                continue
                
            col_idx = lines[0].strip().split(',').index("time/total_timesteps")

            if filename.endswith(('drift.csv', 'drift_quantiles.csv', 'eval.csv')):
                with open(log_path, 'w') as f:
                    f.write(lines[0])
                    for line in lines[1:]:
                        step = float(line.strip().split(',')[col_idx])
                        if step < target_value or (keep_target and step == target_value):
                            f.write(line)
                continue
            
            with open(log_path, 'w') as f:
                for i, line in enumerate(lines):
                    if not keep_target and i > 0 and float(line.strip().split(',')[col_idx]) >= target_value:
                        print(f"Truncated {filename} before timestep {target_value}")
                        break
                    f.write(line)
                    # Stop writing if we hit or pass the target timestep
                    if i > 0 and float(line.strip().split(',')[col_idx]) >= target_value:
                        print(f"Truncated {filename} at timestep {target_value}")
                        break


    def write(self, log_data: dict, log_type: str):
        log_path = os.path.join(self.path, log_type + '.csv')
        header = None
        if os.path.exists(log_path):
            with open(log_path, 'r') as log_file:
                first_line = log_file.readline().strip()
            header = first_line.split(',') if first_line else None
        if header is None:
            header = list(log_data.keys())
            with open(log_path, 'w') as log_file:
                log_file.write(','.join(header) + '\n')
        else:
            # Columns that are new to this file (e.g. a metric of the training phase only) extend its header; the
            # earlier rows get empty values for them
            new_keys = [k for k in log_data.keys() if k not in header]
            if new_keys:
                with open(log_path, 'r') as log_file:
                    lines = log_file.read().splitlines()
                header = header + new_keys
                with open(log_path, 'w') as log_file:
                    log_file.write(','.join(header) + '\n')
                    for line in lines[1:]:
                        log_file.write(line + ',' * len(new_keys) + '\n')
        self.created.add(log_type)

        # Values in the order of the file's columns (empty for the columns this row does not have)
        with open(log_path, 'a') as log_file:
            log_file.write(','.join(str(log_data[k]) if k in log_data else '' for k in header) + '\n')
