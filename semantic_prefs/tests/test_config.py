"""Config: the defaults of SPEC.md, the presets, validation and overrides."""
import dataclasses
import json
import os

import pytest

from semantic_prefs.annotator import DEFAULT_POINTS
from semantic_prefs.behaviours import PAIR_CONTEXTS
from semantic_prefs.config import (ACTION_MODEL, ALL_VARIANTS, NOISE_ACTIONS, PAIR_INDEX_BASE, PRESETS, REPO_ROOT,
                                   RULES, SINGLE_BRANCHES, VARIANTS, Config, OutputRootError, parse_overrides)
from semantic_prefs.env import LAYOUT_FILTERS

GROUP = os.path.join(REPO_ROOT, "logs/MiniGrid-BlockedUnlockPickup-v0/PPO/AEGIS_C_group")


def test_defaults_are_the_spec():
    cfg = Config()
    assert cfg.preset == "default" and cfg.group_dir == GROUP
    assert cfg.memory_seeds == tuple(range(10)) and cfg.torch_threads == 1
    assert (cfg.n_layouts("train"), cfg.n_layouts("test")) == (40, 100)
    # 200 train pairs per rule since the pair-first single (the user's choice, 2026-10-20)
    assert (cfg.pairs_per_rule("train"), cfg.pairs_per_rule("test")) == (200, None) and cfg.rules == RULES
    # The single pairs: the branch step drawn uniformly over the stage; their clip indices follow the fast clip's
    assert cfg.single_branch == "uniform" and SINGLE_BRANCHES == ("uniform", "start", "event")
    assert PAIR_INDEX_BASE == len(ALL_VARIANTS) == 22
    assert cfg.points == DEFAULT_POINTS and cfg.clip_len == 100 and cfg.max_attempts == 5
    assert len(cfg.variants) == 21 == len(set(VARIANTS)) and cfg.variants[0] == "full"
    assert (cfg.eps_range, cfg.waypoint_p_range) == ((0.1, 0.4), (0.0, 0.5))
    assert (cfg.near_miss_p, cfg.late_success_p, cfg.dawdle_p) == (0.5, 0.3, 0.5)
    assert cfg.layout_filters == LAYOUT_FILTERS and cfg.action_model == ACTION_MODEL
    assert sum(ACTION_MODEL.values()) == pytest.approx(1.0) and set(ACTION_MODEL) == set(NOISE_ACTIONS)
    assert len(NOISE_ACTIONS) == 8 and "walk" not in NOISE_ACTIONS  # idle steps walk outside the model
    assert cfg.videos and cfg.fps == 2 and cfg.dataset_seed == 0
    assert cfg.checkpoint_path(3) == os.path.join(GROUP, "XAI_EVAL/3/pretrain_model_462848.zip")
    assert Config.from_preset("default") == cfg and set(PRESETS) == {"quick", "default"}


def test_quick_needs_an_output_root_outside_the_repo(tmp_path):
    with pytest.raises(OutputRootError, match="group_root"):  # a ValueError the CLIs refuse with exit code 1
        Config.from_preset("quick")
    for inside in ("scratch/quick", os.path.join(REPO_ROOT, "logs/quick")):
        with pytest.raises(OutputRootError, match="outside the repo"):
            Config.from_preset("quick", group_root=inside)
    assert issubclass(OutputRootError, ValueError)
    cfg = Config.from_preset("quick", group_root=str(tmp_path))
    assert cfg.preset == "quick" and cfg.group_dir == str(tmp_path) and cfg.memory_seeds == (0, 1)
    assert (cfg.n_layouts("train"), cfg.n_layouts("test")) == (2, 2) and cfg.pairs_per_rule("train") == 10
    assert cfg.single_branch == "uniform"
    assert cfg.checkpoint_path(1) == os.path.join(GROUP, "XAI_EVAL/1/pretrain_model_462848.zip")  # read, not written


def test_preset_descriptions_give_their_sizes(tmp_path):
    """The descriptions (printed by generate_clips and kept in synth_dataset.json) state the presets' sizes: tree clips
    (21 per layout), single pair clips (2 per pair design per layout) and train pairs per rule."""
    for name, root in (("quick", str(tmp_path)), ("default", None)):
        cfg = Config.from_preset(name, **({"group_root": root} if root else {}))
        text = PRESETS[name]["description"]
        assert f"{cfg.train_pairs_per_rule} train pairs per rule" in text, name
        tree = [cfg.n_layouts(split) * len(VARIANTS) for split in ("train", "test")]
        pairs = [cfg.n_layouts(split) * 2 * len(PAIR_CONTEXTS) for split in ("train", "test")]
        if name == "quick":
            assert f"{sum(tree)} tree clips" in text and f"{sum(pairs)} single pair clips" in text
        else:
            assert f"{tree[0]:,} and {tree[1]:,} tree clips" in text
            assert f"{pairs[0]:,} and {pairs[1]:,} single pair clips" in text


@pytest.mark.parametrize("overrides", [
    dict(preset="bogus"), dict(group_root=""), dict(memory_seeds=()), dict(memory_seeds=(0, 0)),
    dict(memory_seeds=(10,)), dict(train_layouts_per_seed=0), dict(test_layouts_per_seed=101),
    dict(layout_filters=("bogus",)), dict(variants=("full", "bogus")), dict(rules=("single", "single")),
    dict(points={"bogus": 1}), dict(clip_len=101), dict(near_miss_p=1.5), dict(eps_range=(0.3, 0.2)),
    dict(waypoint_p_range=(0.1,)), dict(action_model={"left": -1}), dict(action_model={"jump": 1}),
    dict(action_model={"walk": 1.0}), dict(action_model={"done": 0.0}),
    dict(torch_threads=0), dict(train_pairs_per_rule=0), dict(test_pairs_per_rule=0), dict(fps=0),
    dict(single_branch="bogus"), dict(single_branch="Start"), dict(single_branch=None),
])
def test_invalid_configs_raise(overrides):
    with pytest.raises(ValueError):
        Config(**overrides)


def test_single_branch_choices(tmp_path):
    """single_branch takes each of SINGLE_BRANCHES, from a CLI string too, and survives the JSON round trip; anything
    else is refused with the choices named."""
    for choice in SINGLE_BRANCHES:
        assert Config(single_branch=choice).single_branch == choice
    overrides = parse_overrides(["single_branch=event"])
    assert overrides == {"single_branch": "event"}  # not JSON: kept as the string
    cfg = Config.from_preset("quick", group_root=str(tmp_path), **overrides)
    assert cfg.single_branch == "event" and Config(**json.loads(cfg.to_json())) == cfg
    with pytest.raises(ValueError, match="single_branch must be one of"):
        Config(single_branch="last")


def test_unknown_preset_raises():
    with pytest.raises(ValueError, match="unknown preset"):
        Config.from_preset("full")


def test_overrides_from_strings(tmp_path):
    overrides = parse_overrides([f"group_root={tmp_path}", "memory_seeds=[2, 4]", "videos=false",
                                 "points={\"key_picked\": 2}", "test_pairs_per_rule=null", "eps_range=[0, 0.1]"])
    cfg = Config.from_preset("quick", **overrides)
    assert cfg.group_dir == str(tmp_path) and cfg.memory_seeds == (2, 4) and cfg.videos is False
    assert cfg.points == {"key_picked": 2} and cfg.test_pairs_per_rule is None and cfg.eps_range == (0, 0.1)
    for bad in (["nofield=1"], ["memory_seeds"]):
        with pytest.raises(ValueError):
            parse_overrides(bad)


def test_json_round_trip(tmp_path):
    cfg = Config.from_preset("quick", group_root=str(tmp_path), memory_seeds=[0, 3])
    data = json.loads(cfg.to_json())
    assert data["preset"] == "quick" and data["memory_seeds"] == [0, 3] and data["points"] == DEFAULT_POINTS
    assert Config(**data) == cfg  # lists come back as tuples
    assert dataclasses.replace(cfg, fps=5).fps == 5
