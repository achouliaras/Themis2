"""The preference buffer keeps image observations in uint8: the same values in a quarter of float32's memory. The
labelled clips of a frame-stacked env are kept without the frames that each step repeats from the step before."""
import numpy as np
import pytest
import torch as th
from gymnasium import spaces

from src.algo.buffers import preference_buffer
from src.algo.buffers.preference_buffer import CompactFrameStacks, PairBlocks, PreferenceBuffer, mean_observation, \
    preference_buffer_bytes, stored_obs_dtype

IMAGES = spaces.Box(0, 255, (3, 5, 5), dtype=np.uint8)
VECTORS = spaces.Box(-1.0, 1.0, (4,), dtype=np.float32)
ACTIONS = spaces.Discrete(3)
N_ENVS, STEPS = 2, 6


def make_buffer(observation_space, **kwargs):
    return PreferenceBuffer(STEPS, observation_space, ACTIONS, device="cpu", n_envs=N_ENVS, dim_policy_traj=2, **kwargs)


def fill(buffer, observations):
    """One episode of STEPS steps per env; the next observation of a step is the step's own plus 1."""
    for step, obs in enumerate(observations):
        done = np.full(N_ENVS, step == STEPS - 1)
        buffer.add(obs, obs + 1, th.zeros(N_ENVS, 1, 2), None, np.zeros((N_ENVS, 1)), np.ones(N_ENVS),
                   np.zeros(N_ENVS), np.full(N_ENVS, step == 0), done, None, None, None)


def image_steps(rng, dtype=np.uint8):
    return rng.integers(0, 255, size=(STEPS, N_ENVS) + IMAGES.shape).astype(dtype)


def test_image_spaces_are_stored_in_uint8_and_the_others_in_float32():
    assert stored_obs_dtype(IMAGES) == np.uint8 and stored_obs_dtype(VECTORS) == np.float32
    assert stored_obs_dtype(spaces.Discrete(5)) == np.float32
    assert make_buffer(IMAGES).observations.dtype == make_buffer(IMAGES).new_observations.dtype == np.uint8
    assert make_buffer(VECTORS).observations.dtype == np.float32


def test_the_size_estimate_counts_one_byte_per_image_value():
    values = 2 * int(np.prod(IMAGES.shape))
    other = 4 * (2 + 1 + 4) + 1  # memories, action, four float columns, next_valid
    assert preference_buffer_bytes(10, IMAGES, ACTIONS, n_envs=2, dim_policy_traj=2) == 10 * 2 * (values + other)
    float_images = spaces.Box(0, 1, IMAGES.shape, dtype=np.float32)
    assert preference_buffer_bytes(10, float_images, ACTIONS, n_envs=2, dim_policy_traj=2) \
        == 10 * 2 * (4 * values + other)


def test_uint8_images_reach_the_reward_model_as_the_same_float32_values():
    observations = image_steps(np.random.default_rng(0))
    buffer = make_buffer(IMAGES, with_next_obs=True)
    fill(buffer, observations)
    assert buffer.observations.dtype == np.uint8
    np.testing.assert_array_equal(buffer.observations, observations)
    buffer.separate_episodes()
    slices = [(0, STEPS, 0), (1, 4, 1)]
    arrays = buffer._episode_arrays(slices)
    assert arrays["obs"].dtype == arrays["next_obs"].dtype == np.uint8
    data = buffer.slice_data(slices)
    assert data.curr_obs.dtype == data.next_obs.dtype == th.float32
    np.testing.assert_array_equal(data.curr_obs[0].numpy(), observations[:, 0].astype(np.float32))
    np.testing.assert_array_equal(data.curr_obs[1, :3].numpy(), observations[1:4, 1].astype(np.float32))
    assert (data.curr_obs[1, 3:] == 0).all()  # (the padding of the shorter slice)
    np.testing.assert_array_equal(data.next_obs[0].numpy(), observations[:, 0].astype(np.float32) + 1)


@pytest.mark.parametrize("kind", ["mean", "states"])
def test_the_kcenter_features_do_not_depend_on_the_storage_type(kind):
    """As when every observation was kept in float32: the same features from a uint8 and a float32 store."""
    observations = image_steps(np.random.default_rng(1))
    features = {}
    for dtype in (np.uint8, np.float32):
        buffer = make_buffer(IMAGES)
        fill(buffer, observations.astype(dtype))
        assert buffer.observations.dtype == dtype
        buffer.separate_episodes()
        slices = [(0, STEPS, 0), (1, 4, 1)]
        features[dtype] = buffer.slice_features(slices, kind=kind, length=STEPS)
        assert features[dtype].dtype == np.float32
    np.testing.assert_array_equal(features[np.uint8], features[np.float32])
    assert features[np.uint8].max() > 100  # (values that a sum in uint8 would wrap around)


def test_the_mean_observation_is_taken_in_float32():
    obs = np.full((4, 2, 2), 250, dtype=np.uint8)
    assert mean_observation(obs).dtype == np.float32
    np.testing.assert_array_equal(mean_observation(obs), np.full(4, 250, dtype=np.float32))
    np.testing.assert_array_equal(mean_observation(obs), mean_observation(obs.astype(np.float32)))


def test_other_observations_of_an_image_space_are_kept_in_float32():
    """Noisy MiniGrid images and the floats of a recorded clip are not rounded to uint8."""
    observations = image_steps(np.random.default_rng(2), dtype=np.float32) + 0.25
    buffer = make_buffer(IMAGES)
    fill(buffer, observations)
    assert buffer.observations.dtype == buffer.new_observations.dtype == np.float32
    np.testing.assert_array_equal(buffer.observations, observations)
    # Also when they arrive after uint8 ones: what is stored is kept
    rng = np.random.default_rng(3)
    first, rest = image_steps(rng), image_steps(rng, dtype=np.float32) + 0.5
    buffer = make_buffer(IMAGES)
    fill(buffer, list(first[:2]) + list(rest[2:]))
    assert buffer.observations.dtype == np.float32
    np.testing.assert_array_equal(buffer.observations[:2], first[:2].astype(np.float32))
    np.testing.assert_array_equal(buffer.observations[2:], rest[2:])
    # A reset goes back to uint8 for the next round's images
    buffer.reset()
    assert buffer.observations.dtype == np.uint8


def test_the_pairs_of_several_rounds_keep_uint8():
    buffer = make_buffer(IMAGES)
    teacher = dict(beta=-1, gamma=1.0, eps_mistake=0.0, thres_skip=0.0, thres_equal=0.0, tie="equal")
    for seed in (0, 1):
        buffer.reset()
        fill(buffer, image_steps(np.random.default_rng(seed)))
        buffer.separate_episodes()
        queries = np.array([[(0, STEPS, 0), (0, 3, 1)]])
        buffer.prepare_pair_data(queries=queries, teacher=teacher, accumulate=True)
    assert buffer.num_pairs == 2
    assert buffer.obs1_array.dtype == buffer.obs2_array.dtype == np.uint8
    batch = next(iter(buffer.get(batch_size=2, shuffle=False)))
    assert th.is_tensor(batch[0].curr_obs) and batch[0].curr_obs.dtype == th.float32


# ----------------------------------------------------------------------------------------------------
# Clips of a frame-stacked env
# ----------------------------------------------------------------------------------------------------

STACKS = spaces.Box(0, 255, (4, 6, 5), dtype=np.uint8)
TEACHER = dict(beta=-1, gamma=1.0, eps_mistake=0.0, thres_skip=0.0, thres_equal=0.0, tie="equal")


def stacked_steps(rng, steps=STEPS, n_envs=N_ENVS):
    """Observations as VecFrameStack gives them from an episode's start: zeros, then one new frame per step."""
    frames = rng.integers(1, 255, size=(steps, n_envs) + STACKS.shape[1:]).astype(np.uint8)
    stacks = np.zeros((steps, n_envs) + STACKS.shape, dtype=np.uint8)
    for step in range(steps):
        if step:
            stacks[step, :, :-1] = stacks[step - 1, :, 1:]
        stacks[step, :, -1] = frames[step]
    return stacks


def padded_clips(rng, lengths, steps):
    clips = np.zeros((len(lengths), steps) + STACKS.shape, dtype=np.uint8)
    for clip, length in enumerate(lengths):
        start = rng.integers(0, 3)  # (clips also start in the middle of an episode)
        clips[clip, :length] = stacked_steps(rng, steps=start + length, n_envs=1)[start:, 0]
    return clips


def test_compact_frame_stacks_rebuild_the_padded_clips_exactly():
    rng = np.random.default_rng(0)
    lengths = np.array([7, 1, 4, 7, 2])
    clips = padded_clips(rng, lengths, steps=7)
    compact = CompactFrameStacks.from_padded(clips, lengths)
    assert compact is not None and compact.shape == clips.shape and compact.dtype == np.uint8 and len(compact) == 5
    assert compact.frames.shape == (5, 4 + 7 - 1, 6, 5) and compact.nbytes < clips.nbytes / 2
    np.testing.assert_array_equal(compact.full(), clips)
    for index in (2, slice(1, 4), np.array([4, 0, 0, 3]), rng.permutation(5), np.array([], dtype=int),
                  np.array([True, False, True, False, False])):
        rows = compact[index]
        assert rows.dtype == np.uint8 and rows.shape == clips[index].shape
        np.testing.assert_array_equal(rows, clips[index])


def test_other_clips_are_not_kept_compact():
    rng = np.random.default_rng(1)
    lengths = np.array([5, 3])
    clips = padded_clips(rng, lengths, steps=5)
    assert CompactFrameStacks.from_padded(clips, lengths) is not None
    broken = clips.copy()
    broken[1, 2, 0, 0, 0] ^= 1  # (one pixel of one repeated frame)
    assert CompactFrameStacks.from_padded(broken, lengths) is None
    assert CompactFrameStacks.from_padded(clips.astype(np.float32), lengths) is None
    assert CompactFrameStacks.from_padded(clips[:, :, 0], lengths) is None  # (no stack: clips, steps, height, width)
    assert CompactFrameStacks.from_padded(clips[:, :, :1], lengths) is None  # (a stack of one frame)
    images = rng.integers(0, 255, size=(2, 5) + IMAGES.shape).astype(np.uint8)  # (MiniGrid-like images)
    assert CompactFrameStacks.from_padded(images, lengths) is None


def test_compact_clips_join_at_different_lengths_and_with_whole_ones():
    rng = np.random.default_rng(2)
    short, long = padded_clips(rng, [3, 2], steps=3), padded_clips(rng, [6, 1, 4], steps=6)
    a, b = CompactFrameStacks.from_padded(short, [3, 2]), CompactFrameStacks.from_padded(long, [6, 1, 4])
    whole = np.concatenate([np.concatenate([short, np.zeros((2, 3) + STACKS.shape, dtype=np.uint8)], axis=1), long])
    joined = preference_buffer._concat_padded(a, b)
    # (each round's clips stay a block of their own: nothing labelled before is copied)
    assert isinstance(joined, PairBlocks) and joined.blocks[0] is a and joined.blocks[1] is b
    assert joined.shape == whole.shape and joined.dtype == np.uint8 and joined.nbytes == a.nbytes + b.nbytes
    np.testing.assert_array_equal(joined.full(), whole)
    np.testing.assert_array_equal(preference_buffer._concat_padded(b, a).full(), np.concatenate([whole[2:], whole[:2]]))
    for mixed in (preference_buffer._concat_padded(a, long), preference_buffer._concat_padded(short, b)):
        assert isinstance(mixed, PairBlocks) and mixed.dtype == np.uint8
        np.testing.assert_array_equal(mixed.full(), whole)
    for index in (3, slice(1, 4), np.array([4, 0, 0, 3]), rng.permutation(5), np.array([], dtype=int),
                  np.array([True, False, True, False, True])):
        rows = joined[index]
        assert rows.dtype == np.uint8 and rows.shape == whole[index].shape
        np.testing.assert_array_equal(rows, whole[index])
    # A third round adds a block
    third = preference_buffer._concat_padded(joined, a)
    assert len(third.blocks) == 3 and len(joined.blocks) == 2
    np.testing.assert_array_equal(third.full(), np.concatenate([whole, whole[:2]]))


def test_clips_kept_compact_from_the_clips_or_the_padded_array_are_the_same():
    rng = np.random.default_rng(4)
    lengths = np.array([7, 1, 4, 7, 2])
    clips = padded_clips(rng, lengths, steps=7)
    from_clips = CompactFrameStacks.from_clips([clip[:length] for clip, length in zip(clips, lengths)])
    from_padded = CompactFrameStacks.from_padded(clips, lengths)
    np.testing.assert_array_equal(from_clips.frames, from_padded.frames)
    np.testing.assert_array_equal(from_clips.lengths, from_padded.lengths)
    broken = clips[1, :3].copy()
    broken[2, 0, 0, 0] ^= 1
    assert CompactFrameStacks.from_clips([clips[0], broken]) is None
    assert CompactFrameStacks.from_clips([clips[0].astype(np.float32)]) is None
    assert CompactFrameStacks.from_clips([]) is None


def stacked_rounds(monkeypatch=None, kind=None):
    """Two rounds of labelled clips of a frame-stacked env, of different lengths. With monkeypatch, kept whole."""
    if monkeypatch is not None:
        monkeypatch.setattr(CompactFrameStacks, "from_clips", classmethod(lambda cls, clips: None))
    buffer = make_buffer(STACKS)
    for seed, queries in ((0, [[(0, STEPS, 0), (1, 4, 1)], [(2, 5, 1), (0, 2, 0)]]), (1, [[(0, 3, 1), (3, STEPS, 0)]])):
        buffer.reset()
        fill(buffer, stacked_steps(np.random.default_rng(seed)))
        buffer.separate_episodes()
        buffer.prepare_pair_data(queries=np.array(queries), teacher=TEACHER, accumulate=True)
    features = None if kind is None else buffer.pair_features(kind=kind, length=STEPS)
    batches = [(batch.data1.curr_obs.clone(), batch.data2.curr_obs.clone(), batch.data1.mask.clone())
               for batch in buffer.get(batch_size=2, shuffle=False)]
    return buffer, batches, features


@pytest.mark.parametrize("kind", ["mean", "states"])
def test_the_labelled_clips_of_a_frame_stacked_env_are_kept_compact_with_the_same_batches(monkeypatch, kind):
    buffer, batches, features = stacked_rounds(kind=kind)
    for obs in (buffer.obs1_array, buffer.obs2_array):
        assert isinstance(obs, PairBlocks) and all(isinstance(block, CompactFrameStacks) for block in obs.blocks)
    assert buffer.num_pairs == 3 and buffer.obs1_array.shape == (3, STEPS) + STACKS.shape
    whole, whole_batches, whole_features = stacked_rounds(monkeypatch, kind=kind)
    assert all(isinstance(block, np.ndarray) for block in whole.obs1_array.blocks)
    assert buffer.obs1_array.nbytes < whole.obs1_array.nbytes / 2
    np.testing.assert_array_equal(buffer.obs1_array.full(), whole.obs1_array.full())
    np.testing.assert_array_equal(buffer.obs2_array.full(), whole.obs2_array.full())
    assert len(batches) == len(whole_batches) == 2
    for batch, whole_batch in zip(batches, whole_batches):
        assert batch[0].dtype == th.float32 and all(th.equal(x, y) for x, y in zip(batch, whole_batch))
    np.testing.assert_array_equal(features, whole_features)
    ram, _ = buffer.print_memory_footprint()
    assert ram < whole.print_memory_footprint()[0]


def test_images_without_a_frame_stack_stay_whole_arrays():
    buffer = make_buffer(IMAGES)
    fill(buffer, image_steps(np.random.default_rng(0)))
    buffer.separate_episodes()
    buffer.prepare_pair_data(queries=np.array([[(0, STEPS, 0), (0, 3, 1)]]), teacher=TEACHER, accumulate=True)
    assert isinstance(buffer.obs1_array, np.ndarray) and isinstance(buffer.obs2_array, np.ndarray)
