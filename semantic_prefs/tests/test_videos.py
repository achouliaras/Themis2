"""Videos: one mp4 per clip as in the existing group C videos (352x192 at 2 fps, h264); frame t is the render after
action t, T frames, and the last frame is black on a success."""
import numpy as np
import pytest

from semantic_prefs.behaviours import generate_family
from semantic_prefs.config import Config
from semantic_prefs.env import make_env, reset_layout
from semantic_prefs.videos import FRAME_SHAPE, clip_frames, count_frames, read_frames, write_video
from semantic_prefs.writer import replay_clip

CFG = Config(variants=("full", "stop0"))


def mad(a, b):
    return float(np.abs(a.astype(np.float32) - b.astype(np.float32)).mean())


@pytest.fixture(scope="module")
def clips(layouts):
    return generate_family(layouts[0], CFG).by_variant


@pytest.mark.parametrize("variant", ["full", "stop0"])
def test_frames_are_the_renders_after_each_action(clips, variant, tmp_path):
    clip, env = clips[variant], make_env()
    rep = replay_clip(env, clip.env_seed, clip.actions, CFG.points, render=True)
    assert len(rep.frames) == clip.length and all(f.shape == FRAME_SHAPE for f in rep.frames)
    reset_layout(env, clip.env_seed)
    before = [env.render()]  # the render before each action
    for action in clip.actions[:-1]:
        env.step(action)
        before.append(env.render())

    path = str(tmp_path / f"{clip.stem}.mp4")
    write_video(path, clip_frames(rep.frames, clip.success), CFG.fps)
    frames = read_frames(path)
    assert count_frames(path) == len(frames) == clip.length and frames[0].shape == FRAME_SHAPE
    n = clip.length - clip.success  # the frames showing a render
    after = [mad(f, r) for f, r in zip(frames[:n], rep.frames[:n])]
    assert max(after) < 2.0 and np.mean(after) < np.mean([mad(f, r) for f, r in zip(frames[:n], before[:n])])
    if clip.success:
        assert frames[-1].mean() < 1.0
    else:
        assert frames[-1].mean() > 10 and mad(frames[-1], rep.frames[-1]) < 2.0


def test_clip_frames_blacken_the_last_frame_of_a_success_only():
    renders = [np.full(FRAME_SHAPE, 100 + i, dtype=np.uint8) for i in range(3)]
    success, failure = clip_frames(renders, True), clip_frames(renders, False)
    assert not success[-1].any() and renders[-1].all()  # the renders are left untouched
    assert all(np.array_equal(a, b) for a, b in zip(success[:-1] + failure, renders[:-1] + renders))
    with pytest.raises(AssertionError):
        clip_frames([np.zeros((7, 7, 3), np.uint8)], False)
