"""Memory providers and modes: stale replay, zero memory, retro recomputation and retro validity."""
import types

import numpy as np
import pytest
import torch as th

from tools.xplain_rm.common.env_utils import find_object_by_id, free_floor_cells, obs_img_to_model_input, restore_state
from tools.xplain_rm.semantic_ablation.edits import ChannelKnockout, MoveObject
from tools.xplain_rm.semantic_ablation.memory import (
    RMMemoryProvider, make_memory_provider, policy_memory_step, retro_prefix_obs, retro_skip_reason)


def test_stale_replay_matches_recorded_memory(anchors, episodes, provider, cfg):
    worst = 0.0
    for a in anchors:
        episode = episodes[a.episode_key]
        stale = provider.memory_before(episode.model_obs[:a.step])
        worst = max(worst, float(np.abs(stale[0].cpu().numpy() - episode.policy_mem_in[a.step]).max()))
        provider.check_stale(a.anchor_id, stale, episode.policy_mem_in[a.step])
    print(f"\nmax |stale replay - recorded| over {len(anchors)} anchors: {worst:.3g}")
    assert worst <= cfg.stale_replay_atol


def test_stale_check_rejects_a_mismatch(provider):
    recorded = np.ones(provider.memory_shape, dtype=np.float32)
    with pytest.raises(AssertionError):
        provider.check_stale("not-a-real-anchor", provider.zero(1), recorded)


def test_zero_memory_shape(provider, model):
    layers, dim = model.policy.gru_layers, model.policy.dim_policy_features
    assert tuple(provider.zero(1).shape) == (1, layers, dim)
    assert tuple(provider.zero(5).shape) == (5, layers, dim)
    assert not provider.zero(1).any()
    assert th.equal(provider.memory_before(np.zeros((0, 3, 7, 7), dtype=np.uint8)), provider.zero(1))


def _manual_replay(model, frames, batch):
    h = th.zeros((1, model.policy.gru_layers, model.policy.dim_policy_features), device=model.device)
    for s in range(len(frames)):
        h = policy_memory_step(model, frames[s:s + 1], h, batch)
    return h


def test_retro_recomputes_memory_from_the_edited_prefix_tensor_edit(anchors, episodes, base_env, provider, model, cfg):
    anchor = next(a for a in anchors if a.step >= 3)
    episode, t = episodes[anchor.episode_key], anchor.step
    edit = ChannelKnockout(channel="type", variant="constant", scope="view")
    assert retro_skip_reason(edit, episode, t, base_env) is None
    frames, reason = retro_prefix_obs(edit, episode, t, base_env, episode.scene)
    assert reason is None

    manual = episode.model_obs[:t].copy()
    for s in range(t):
        visible = manual[s, 0] != 0
        manual[s, 0][visible] = np.bincount(manual[s, 0][visible]).argmax()
    assert np.array_equal(frames, manual)

    retro = provider.memory_before(frames)
    assert th.equal(retro, _manual_replay(model, manual, cfg.policy_batch))
    assert not th.equal(retro, provider.memory_before(episode.model_obs[:t]))


def test_retro_recomputes_memory_from_the_edited_prefix_world_edit(anchors, episodes, base_env, provider):
    for anchor in (a for a in anchors if a.step >= 3):
        episode, t, scene = episodes[anchor.episode_key], anchor.step, episodes[anchor.episode_key].scene
        restore_state(base_env, episode.snapshots[t])
        for cell in free_floor_cells(base_env):
            edit = MoveObject(obj_id=scene.goal_id, target=cell)
            if retro_skip_reason(edit, episode, t, base_env) is not None:
                continue
            frames, _ = retro_prefix_obs(edit, episode, t, base_env, scene)
            if np.array_equal(frames, episode.model_obs[:t]):
                continue    # the goal and the target cell were never visible in the prefix
            manual = []
            for s in range(t):
                restore_state(base_env, episode.snapshots[s])
                goal, pos = find_object_by_id(base_env, scene.goal_id)
                base_env.grid.set(*pos, None)
                base_env.grid.set(*cell, goal)
                manual.append(obs_img_to_model_input(base_env.gen_obs()["image"])[0])
            restore_state(base_env, episode.snapshots[t])
            assert np.array_equal(frames, np.stack(manual))
            assert not th.equal(provider.memory_before(frames), provider.memory_before(episode.model_obs[:t]))
            return
    pytest.skip("no anchor where a retro-valid goal move is visible in the prefix")


def test_retro_rejects_a_target_the_agent_stood_on(anchors, episodes, base_env):
    for anchor in (a for a in anchors if a.step >= 2):
        episode, t, scene = episodes[anchor.episode_key], anchor.step, episodes[anchor.episode_key].scene
        restore_state(base_env, episode.snapshots[t])
        free = set(free_floor_cells(base_env))
        visited = {tuple(episode.snapshots[s]["agent_pos"]) for s in range(t)}
        occupied_ever = {(x, y) for s in range(t) for x in range(base_env.width) for y in range(base_env.height)
                         if episode.snapshots[s]["grid"].get(x, y) is not None}
        for cell in sorted((free & visited) - occupied_ever):
            reason = retro_skip_reason(MoveObject(obj_id=scene.goal_id, target=cell), episode, t, base_env)
            assert reason == "retro_target_had_agent"
            return
    pytest.skip("no anchor with a free cell the agent visited earlier")


def test_retro_rejects_a_target_another_object_occupied(anchors, episodes, base_env):
    for anchor in anchors:
        episode, t, scene = episodes[anchor.episode_key], anchor.step, episodes[anchor.episode_key].scene
        restore_state(base_env, episode.snapshots[t])
        if t == 0 or scene.blocking_cell not in free_floor_cells(base_env):
            continue
        # the ball sat on the blocking cell at step 0, so any edit writing there is invalid retroactively
        assert retro_skip_reason(MoveObject(obj_id=scene.goal_id, target=scene.blocking_cell),
                                 episode, t, base_env) == "retro_target_occupied"
        # and the ball itself moved during the prefix, so no retro edit of the ball is valid
        assert retro_skip_reason(MoveObject(obj_id=scene.ball_id, target=scene.blocking_cell),
                                 episode, t, base_env) == "retro_object_changed"
        return
    pytest.skip("no anchor with the blocking cell free")


def test_providers_match_the_reward_model_memories(model, r_model):
    # Each RM is analysed with the memories it was trained with (the fixture RM reads the agent's memories)
    cfg = types.SimpleNamespace(policy_batch=8, stale_replay_atol=1e-5)
    with pytest.raises(ValueError, match="memory_provider='policy'"):
        make_memory_provider("rm", model, r_model, cfg)


def test_rm_memory_provider_runs_the_rm_gru_over_the_prefix():
    from tests.test_pipeline import make_reward_trainer
    trainer = make_reward_trainer(own_memories=True)
    try:
        trainer.policy.eval()
        provider = make_memory_provider("rm", None, trainer, types.SimpleNamespace(policy_batch=8, stale_replay_atol=0))
        assert isinstance(provider, RMMemoryProvider)
        prefixes = np.random.default_rng(0).integers(0, 10, (3, 4, 3, 7, 7)).astype(np.uint8)
        memories = provider.memory_before_batch(prefixes)
        assert memories.shape == (3, *provider.memory_shape)
        # As a reward model with its own memories steps through an episode
        for i in range(3):
            h = trainer.policy.init_memories(1, trainer.device)
            for s in range(4):
                obs = th.as_tensor(prefixes[i, s:s + 1], dtype=th.float32, device=trainer.device)
                with th.no_grad():
                    h = trainer.policy.next_memories(obs, h)
            th.testing.assert_close(memories[i:i + 1], h)
        th.testing.assert_close(provider.memory_before(prefixes[0, :0]), provider.zero())
    finally:
        trainer.env.close()
