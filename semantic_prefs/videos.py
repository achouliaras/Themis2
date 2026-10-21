"""One mp4 per clip, like the existing group C videos (SPEC.md, Videos): imageio with libx264 at quality 8 and the
config's fps (2), of the full-grid env.render() (352x192). Frame t is the render after action t, so a clip of T steps
has T frames, and on a success the last frame is black (the real videos' termination frame)."""
import imageio
import imageio_ffmpeg
import numpy as np

CODEC = "libx264"
QUALITY = 8
FRAME_SHAPE = (192, 352, 3)  # env.render() of the 11x6 grid, 32-pixel tiles


def clip_frames(renders, success):
    """The frames of a clip from the renders after each action: the last one black on a success."""
    frames = list(renders)
    assert frames and all(f.shape == FRAME_SHAPE and f.dtype == np.uint8 for f in frames)
    if success:
        frames[-1] = np.zeros_like(frames[-1])
    return frames


def write_video(path, frames, fps):
    writer = imageio.get_writer(path, fps=fps, codec=CODEC, quality=QUALITY)
    try:
        for frame in frames:
            writer.append_data(frame)
    finally:
        writer.close()


def count_frames(path):
    """Frames in the video (ffmpeg counts them without decoding)."""
    return imageio_ffmpeg.count_frames_and_secs(path)[0]


def read_frames(path):
    """The decoded frames (H, W, 3) uint8."""
    reader = imageio.get_reader(path, format="ffmpeg")
    try:
        return [np.asarray(frame) for frame in reader]
    finally:
        reader.close()
