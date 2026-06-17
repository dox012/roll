"""Extract frames from a video file at configurable time intervals."""

from __future__ import annotations

from collections.abc import Iterator

import av
import numpy as np


def extract_frames(
    video_path: str,
    sample_interval: float = 0.5,
    crop_rect: tuple[int, int, int, int] | None = None,
) -> Iterator[tuple[float, np.ndarray]]:
    """Yield (timestamp_sec, rgb_ndarray) sampled at *sample_interval* seconds.

    Parameters
    ----------
    video_path : str
        Path to the video file.
    sample_interval : float
        Time in seconds between sampled frames.
    crop_rect : tuple, optional
        (x, y, width, height) – crop each frame to this region
        to exclude UI chrome (sidebar, toolbar, etc.).
    """
    container = av.open(video_path)
    stream = container.streams.video[0]

    fps = float(stream.average_rate or stream.rate or 30)
    frame_step = max(1, int(fps * sample_interval))

    frame_index = 0
    for frame in container.decode(stream):
        if frame_index % frame_step != 0:
            frame_index += 1
            continue

        rgb = frame.to_ndarray(format="rgb24")

        if crop_rect is not None:
            x, y, w, h = crop_rect
            fh, fw = rgb.shape[:2]
            x, y = max(0, min(x, fw)), max(0, min(y, fh))
            w, h = min(w, fw - x), min(h, fh - y)
            if w > 0 and h > 0:
                rgb = rgb[y : y + h, x : x + w]

        timestamp = float(frame.time) if frame.time is not None else frame_index / fps
        yield timestamp, rgb
        frame_index += 1

    container.close()
