"""Anchors: seed splits, episode caps, reproducibility, sampling and caching."""
import dataclasses
import pickle

import numpy as np
import pytest

from tools.xplain_rm.semantic_ablation.anchors import (
    build_anchors, build_episodes, heldout_seeds, load_cached_episode, rm_train_seeds, rollout_episode, sample_anchors)


def test_heldout_seeds_never_collide_with_trajectory_generation_scheme():
    heldout = heldout_seeds(5000)
    assert len(set(heldout)) == len(heldout)
    assert all(s % 100 >= 50 for s in heldout)       # scheme seeds are congruent to trial (< 50) mod 100
    scheme = {run * 1000 + env_id * 100 + trial for run in range(10) for env_id in range(1000) for trial in range(10)}
    assert not scheme & set(heldout)


def test_rm_train_seeds_follow_the_scheme():
    assert rm_train_seeds(4, run_id=0) == [0, 100, 200, 300]
    assert rm_train_seeds(3, run_id=2) == [2000, 2100, 2200]


def test_seed_split_column(episodes, anchors, rm_train):
    assert {e.seed_split for e in episodes.values()} == {"heldout", rm_train[1]}
    assert rm_train[1] in ("rm_train", "rm_train_unverified")
    for a in anchors:
        assert a.seed_split == episodes[a.episode_key].seed_split
        assert (a.seed in heldout_seeds(10_000)) == (a.seed_split == "heldout")


def test_no_episode_exceeds_100_steps(episodes, cfg):
    assert max(e.n_steps for e in episodes.values()) <= 100
    assert all(e.n_steps == 100 or e.terminated for e in episodes.values())
    with pytest.raises(ValueError):
        dataclasses.replace(cfg, max_episode_steps=101)


def test_same_seed_gives_identical_episodes_and_anchors(env, model, cfg, loaded):
    for split, seed in (("heldout", heldout_seeds(1)[0]), ("rm_train", rm_train_seeds(1, 0)[0])):
        a = rollout_episode(env, model, seed, split, cfg, loaded[3]["policy"])
        b = rollout_episode(env, model, seed, split, cfg, loaded[3]["policy"])
        assert np.array_equal(a.actions, b.actions)
        assert np.array_equal(a.model_obs, b.model_obs)
        assert np.array_equal(a.policy_mem_in, b.policy_mem_in)
        assert a.phases == b.phases
        assert sample_anchors(a, 2, 0) == sample_anchors(b, 2, 0)


def test_anchor_sampling(episodes, anchors, cfg):
    assert anchors == build_anchors(cfg, episodes)
    per = {}
    for a in anchors:
        per.setdefault((a.episode_key, a.phase), []).append(a)
        assert episodes[a.episode_key].phases[a.step] == a.phase
        assert episodes[a.episode_key].actions[a.step] == a.action_taken
    assert all(len(v) <= cfg.anchors_per_phase_per_episode for v in per.values())
    for key, episode in episodes.items():    # every phase an episode visits yields an anchor
        assert {p for (k, p) in per if k == key} == set(episode.phases)


def test_disk_cache_round_trip(env, model, cfg, loaded, tmp_path):
    cached = dataclasses.replace(cfg, output_dir=str(tmp_path), use_cache=True, n_heldout_episodes=2, n_rm_train_episodes=1)
    first = build_episodes(cached, env, model, loaded[3]["policy"])
    second = build_episodes(cached, env, model, loaded[3]["policy"])
    assert list(first) == list(second)
    for key in first:
        assert np.array_equal(first[key].actions, second[key].actions)
        assert np.array_equal(first[key].policy_mem_in, second[key].policy_mem_in)
        assert first[key].phases == second[key].phases


def test_episode_cached_before_the_move_under_tools_loads(episodes, tmp_path):
    """Caches written while the package was the top-level xplain_rm name its modules by that path."""
    episode = next(iter(episodes.values()))
    new = pickle.dumps(episode, protocol=2)   # protocol 2 writes module names as plain lines, so they can be renamed
    old = new.replace(b"ctools.xplain_rm.", b"cxplain_rm.")
    assert old != new and b"tools.xplain_rm." not in old
    path = tmp_path / "old.pkl"
    path.write_bytes(old)
    with pytest.raises(ModuleNotFoundError):
        pickle.loads(old)
    loaded = load_cached_episode(str(path))
    assert type(loaded) is type(episode) and loaded.key == episode.key and loaded.phases == episode.phases
    assert np.array_equal(loaded.actions, episode.actions)
