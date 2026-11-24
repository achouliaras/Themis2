"""
Keeps the options of a run in a readable YAML file of its log dir (the pickled trainer_kwargs.pkl and r_model_kwargs.pkl
have only what the models are built with, and need the code to be read).
"""
import enum
import os

import yaml


def yaml_safe(value):
    """`value` in the plain types that `yaml.safe_dump` writes: anything else (enums, paths, functions) becomes a string."""
    if isinstance(value, enum.Enum):
        return value.name
    if hasattr(value, '__qualname__'):
        return f'{value.__module__}.{value.__qualname__}'
    # NumPy and PyTorch values (np.float64 is a float, but safe_dump only takes exact types)
    if hasattr(value, 'tolist'):
        return yaml_safe(value.tolist())
    if value is None or type(value) in (bool, int, float, str):
        return value
    if isinstance(value, dict):
        return {str(key): yaml_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [yaml_safe(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted((yaml_safe(item) for item in value), key=str)
    return str(value)


def write_run_config(config, options: dict, script: str) -> str:
    """
    Writes `options` (the arguments of a script's `main`) to <log_dir>/run_config_<script>_iter<curr_iter>.yaml: one file
    per script and iteration, as the human teacher's loop runs the scripts several times in one log dir (a run without
    iterations has --curr_iter=-1). The name stays out of the `pretrain_model_*` / `train_model_*` checkpoint searches.
    """
    options = dict(options)
    options.update(options.pop('algo_options', {}))
    path = os.path.join(config.log_dir, f'run_config_{script}_iter{config.curr_iter}.yaml')
    with open(path, 'w') as file:
        yaml.safe_dump(yaml_safe(options), file, sort_keys=False)
    print(f'Options of the run saved to {path}')
    return path
