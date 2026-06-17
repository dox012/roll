"""Filter out duplicate frames using SSIM (Structural Similarity)."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
from skimage.metrics import structural_similarity as ssim
from skimage.transform import resize


def select_frames(
    frames: Iterator[tuple[float, np.ndarray]],
    ssim_threshold: float = 0.97,
    downscale_factor: int = 4,
) -> Iterator[tuple[float, np.ndarray]]:
    """Yield only frames whose content has changed from the previous one.

    Consecutive frames with SSIM >= *ssim_threshold* are treated as
    duplicates (no scroll happened) and skipped.
    """
    prev_gray_small: np.ndarray | None = None

    for timestamp, frame in frames:
        gray = np.mean(frame, axis=2)  # RGB -> grayscale

        h, w = gray.shape
        small_h, small_w = max(1, h // downscale_factor), max(1, w // downscale_factor)
        gray_small = resize(gray, (small_h, small_w), anti_aliasing=True)

        if prev_gray_small is not None:
            score = ssim(prev_gray_small, gray_small, data_range=1.0)
            if score >= ssim_threshold:
                continue  # too similar – skip

        prev_gray_small = gray_small
        yield timestamp, frame
