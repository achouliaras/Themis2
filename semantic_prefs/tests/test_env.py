"""Env helpers: env identity, the double reset, scenes, signatures (as ints), layout filters, selection and its
determinism."""
import glob
import json
import os

import numpy as np
import pytest
from minigrid.core.world_object import Ball

from semantic_prefs.config import REPO_ROOT, Config
from semantic_prefs.env import (REAL_SEEDS, SEED_BASE, SPLITS, XPLAIN_HELDOUT_SEEDS, LayoutSelector, agent_pose,
                                exact_signature, goal_behind_door, layout_signatures, make_env, model_obs,
                                reset_layout, scene_from_reset, select_layouts, structural_signature)

REAL_TRAJ_DATA = os.path.join(REPO_ROOT, "logs/MiniGrid-BlockedUnlockPickup-v0/PPO/AEGIS_C_group/test/0/traj_data")


@pytest.fixture(scope="module")
def env():
    return make_env()


def test_env_is_the_repo_env(env):
    assert type(env.unwrapped).__module__ == "src.env.minigrid_envs"
    img = reset_layout(env, 0)
    assert img.shape == (7, 7, 3) and img.dtype == np.uint8
    row = model_obs(img)
    assert row.shape == (3, 7, 7) and row.dtype == np.uint8 and np.array_equal(row, img.transpose(2, 0, 1))
    assert env.unwrapped.render().shape == (192, 352, 3)


def test_double_reset_plays_the_second_layout(env):
    base = env.unwrapped
    reset_layout(env, 123)
    layout = exact_signature(base)
    env.reset(seed=123)
    first = exact_signature(base)
    env.step(2)  # steps never use the env's RNG, so they don't change the next layout
    env.step(0)
    env.reset()
    assert exact_signature(base) == layout != first
    reset_layout(env, 123)
    assert exact_signature(base) == layout


def test_scenes_and_signatures_are_ints(env):
    base = env.unwrapped
    for k in range(200):
        reset_layout(env, SEED_BASE["train"] + k)
        scene = scene_from_reset(base)
        dx, dy = scene.door_pos
        assert dx == 5 and 1 <= dy <= 4 and scene.blocking_cell == (4, dy)
        assert isinstance(base.grid.get(*scene.blocking_cell), Ball)
        assert 6 <= scene.goal_pos[0] <= 9 and 1 <= scene.goal_pos[1] <= 4
        assert all(type(v) is int for v in scene.door_pos + scene.blocking_cell + scene.goal_pos)
        structural = structural_signature(base)
        assert len(structural) == 9 and all(type(v) is int for v in structural)
        assert structural[:2] == scene.door_pos and structural[4:6] == scene.goal_pos
        exact = exact_signature(base)
        assert type(exact[0]) is bytes and all(type(v) is int for v in exact[1:]) and exact[1:] == agent_pose(base)


def test_layout_records_are_json_safe():
    selector = LayoutSelector()
    layout = selector.take("test", 0, (0, 1))
    record = layout.record()
    assert all(type(v) in (int, str) for v in record.values())
    assert json.loads(json.dumps(record)) == record
    assert record["env_seed"] == SEED_BASE["test"] + record["candidate"] and record["reset_convention"] == "double"
    assert len(record["exact_signature"]) == 40 and record["structural_signature"].startswith("door=5,")


def test_real_and_heldout_seed_lists():
    assert len(REAL_SEEDS) == len(set(REAL_SEEDS)) == 100 and REAL_SEEDS[:3] == (0, 100, 200)
    assert REAL_SEEDS[-1] == 9900 and len(XPLAIN_HELDOUT_SEEDS) == 1000 and XPLAIN_HELDOUT_SEEDS[:2] == (50, 51)
    assert len(layout_signatures(REAL_SEEDS)) == 100  # the 100 real layouts are distinct


@pytest.mark.skipif(not os.path.isdir(REAL_TRAJ_DATA), reason="real group C clips not available")
def test_real_seeds_reproduce_the_real_clips(env):
    """The first observation of each real clip is that of its seed's layout (seed run * 1000 + env * 100)."""
    files = sorted(glob.glob(os.path.join(REAL_TRAJ_DATA, "traj??_??_00.npz")))
    assert len(files) == 100
    for path in files:
        run, env_id = int(os.path.basename(path)[4:6]), int(os.path.basename(path)[7:9])
        with np.load(path) as data:
            assert np.array_equal(model_obs(reset_layout(env, run * 1000 + env_id * 100)), data["last_obs"][0])


def test_collisions_match_the_spec(env):
    """For train candidates k < 5000: 1 exact and 12 structural collisions with the real layouts, 6 and 135 with
    the xplain_rm held-out layouts (SPEC.md), and 4,989 distinct exact layouts."""
    base = env.unwrapped
    exact = {}
    for name, seeds in (("real", REAL_SEEDS), ("heldout", XPLAIN_HELDOUT_SEEDS)):
        exact[name] = set()
        for seed in seeds:
            reset_layout(env, seed)
            exact[name].add(exact_signature(base))
    structural = {"real": layout_signatures(REAL_SEEDS), "heldout": layout_signatures(XPLAIN_HELDOUT_SEEDS)}
    counts = dict.fromkeys(("real_exact", "real_structural", "heldout_exact", "heldout_structural"), 0)
    distinct = set()
    for k in range(5000):
        reset_layout(env, SEED_BASE["train"] + k)
        e, s = exact_signature(base), structural_signature(base)
        distinct.add(e)
        for name in ("real", "heldout"):
            counts[f"{name}_exact"] += e in exact[name]
            counts[f"{name}_structural"] += s in structural[name]
    assert counts == dict(real_exact=1, real_structural=12, heldout_exact=6, heldout_structural=135)
    assert len(distinct) == 4989


def test_filters_reject_real_heldout_goal_behind_door_and_repeats(env):
    base = env.unwrapped
    selector = LayoutSelector()
    for seeds, reason in ((REAL_SEEDS, "real"), (XPLAIN_HELDOUT_SEEDS[:100], "heldout")):
        for seed in seeds:
            reset_layout(env, seed)
            assert reason in selector.reasons(scene_from_reset(base), structural_signature(base))
    behind = 0
    for k in range(200):
        reset_layout(env, SEED_BASE["train"] + k)
        scene = scene_from_reset(base)
        if goal_behind_door(scene):
            behind += 1
            assert "goal_behind_door" in selector.reasons(scene, structural_signature(base))
    assert 5 <= behind <= 35  # about 9% of layouts
    layout = selector.take("train", 0, (0,))
    reset_layout(env, layout.seed)
    assert selector.reasons(layout.scene, structural_signature(base)) == ["duplicate"]
    with pytest.raises(ValueError):
        LayoutSelector(("real", "bogus"))


def test_selected_layouts_pass_every_filter():
    """The default pools: 40 train and 100 test layouts, each passing the filters, structurally distinct across both
    splits; candidates are taken in order, and every skipped one failed a filter."""
    cfg = Config()
    selector = LayoutSelector(cfg.layout_filters)
    pools = select_layouts(cfg, selector)
    assert [len(pools[s]) for s in SPLITS] == [40, 100]
    kept = pools["train"] + pools["test"]
    assert len({layout.structural for layout in kept}) == len(kept)
    excluded = layout_signatures(REAL_SEEDS) | layout_signatures(XPLAIN_HELDOUT_SEEDS)
    assert not any(goal_behind_door(layout.scene) or layout.structural in excluded for layout in kept)
    for split in SPLITS:
        candidates = [layout.candidate for layout in pools[split]]
        assert candidates == sorted(candidates) and all(l.seed == SEED_BASE[split] + l.candidate for l in pools[split])
        assert selector.next_candidate[split] == candidates[-1] + 1
        assert sum(selector.skipped[split].values()) == candidates[-1] + 1 - len(candidates)
        assert selector.skipped[split]["goal_behind_door"] > 0


def test_filters_can_be_disabled():
    """Without filters, candidates are handed out in order; only repeats are skipped (none among the first 30)."""
    selector = LayoutSelector(())
    taken = [selector.take("train", i, (0,)) for i in range(30)]
    assert [layout.candidate for layout in taken] == list(range(30))
    assert any(goal_behind_door(layout.scene) for layout in taken)


def test_selection_is_deterministic_and_assigns_memory_seeds(tmp_path):
    cfg = Config.from_preset("quick", group_root=str(tmp_path))
    first, second = select_layouts(cfg), select_layouts(cfg)
    assert first == second and [len(first[s]) for s in SPLITS] == [2, 2]
    cfg = Config(memory_seeds=(3, 5, 7), train_layouts_per_seed=2, test_layouts_per_seed=1)
    pools = select_layouts(cfg)
    assert [(l.index, l.memory_seed, l.seed_index) for l in pools["train"]] == \
        [(0, 3, 0), (1, 5, 0), (2, 7, 0), (3, 3, 1), (4, 5, 1), (5, 7, 1)]
    assert [(l.index, l.memory_seed, l.seed_index) for l in pools["test"]] == [(0, 3, 0), (1, 5, 0), (2, 7, 0)]
    # The pools don't depend on the memory seeds
    assert [l.seed for l in pools["train"]] == [l.seed for l in select_layouts(Config())["train"][:6]]


def test_replacement_takes_the_next_candidate():
    selector = LayoutSelector()
    a = selector.take("train", 0, (0, 1))
    b = selector.take("train", 0, (0, 1))  # layout 0's family failed: the next candidate takes its place
    assert (a.index, b.index) == (0, 0) and b.candidate > a.candidate and b.memory_seed == a.memory_seed == 0
