"""Headless frame capture & video display.

`env.render()` under `render_mode="rgb_array"` just returns an array silently — nothing pops up
on a headless server. These helpers grab frames explicitly, encode them to mp4 with imageio, and
embed the video directly in the notebook output (no window needed).
"""
import os
import tempfile

import imageio
import matplotlib.pyplot as plt
from IPython.display import Video, display

_video_dir = tempfile.mkdtemp(prefix="rm_analysis_")  # outside the repo; videos are embedded (base64) in cell outputs, not saved into the project


def show_frame(frame, title=None, figsize=(4, 4)):
    plt.figure(figsize=figsize)
    plt.imshow(frame)
    plt.axis('off')
    if title:
        plt.title(title, fontsize=9)
    plt.show()


def frames_to_video(frames, name, fps=5):
    path = os.path.join(_video_dir, f"{name}.mp4")
    writer = imageio.get_writer(path, fps=fps, codec="libx264", quality=8)
    for f in frames:
        writer.append_data(f)
    writer.close()
    return path


def show_video(path, width=352):
    display(Video(path, embed=True, width=width))
