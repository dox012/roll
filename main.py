"""Extract text content from a Feishu document screen-scrolling video."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

from frame_selector import select_frames
from ocr_engine import OcrEngine
from video_reader import extract_frames

# Load .env from the project root (next to this file) so API config can live
# in a file instead of being exported manually each session.
load_dotenv(Path(__file__).with_name(".env"))


def parse_crop(value: str) -> tuple[int, int, int, int]:
    """Parse 'x,y,w,h' into a 4-int tuple."""
    parts = value.split(",")
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("crop must be x,y,w,h (4 integers)")
    try:
        return tuple(int(p) for p in parts)  # type: ignore[return-value]
    except ValueError:
        raise argparse.ArgumentTypeError("crop values must be integers")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Extract text from a Feishu document screen-scrolling video."
    )
    p.add_argument("-i", "--input", required=True, help="Path to video file")
    p.add_argument(
        "-o", "--output", default=None, help="Output markdown path (default: <input>.md)"
    )
    p.add_argument(
        "--interval",
        type=float,
        default=1.0,
        help="Frame sampling interval in seconds (default: 1.0)",
    )
    p.add_argument(
        "--ssim-threshold",
        type=float,
        default=0.97,
        help="SSIM threshold for frame dedup (default: 0.97)",
    )
    p.add_argument(
        "--crop",
        type=parse_crop,
        default=None,
        help="Crop region x,y,w,h to exclude UI chrome",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=5,
        help="Frames per Claude API call (default: 5)",
    )
    p.add_argument("-v", "--verbose", action="store_true", help="Show progress details")
    return p


def main() -> None:
    args = build_parser().parse_args()

    video_path = args.input
    if not Path(video_path).exists():
        print(f"Error: video file not found: {video_path}", file=sys.stderr)
        sys.exit(1)

    output_path = args.output or str(Path(video_path).with_suffix(".md"))

    # 1. Init OCR
    engine = OcrEngine()
    print(f"OCR engine ready: provider={engine.provider}, model={engine.model}")

    # 2. Extract & filter frames
    print(f"Reading video: {video_path}")
    frames_iter = extract_frames(
        video_path, sample_interval=args.interval, crop_rect=args.crop
    )
    unique_frames = select_frames(frames_iter, ssim_threshold=args.ssim_threshold)

    # Collect all unique frames
    all_frames = []
    for timestamp, frame in unique_frames:
        all_frames.append((timestamp, frame))
        if args.verbose:
            print(f"  Selected frame @ {timestamp:.1f}s")

    print(f"Total unique frames: {len(all_frames)}")

    if not all_frames:
        print("Warning: no frames extracted.", file=sys.stderr)
        sys.exit(0)

    # 3. Process in batches (with 1-frame overlap between batches for continuity)
    batch_size = args.batch_size
    step = max(1, batch_size - 1)  # overlap last frame of prev batch
    accumulated_text = ""

    batches = []
    for i in range(0, len(all_frames), step):
        batches.append(all_frames[i : i + batch_size])

    for batch_idx, batch in enumerate(batches):
        batch_frames = [f for _, f in batch]
        print(f"Processing batch {batch_idx + 1}/{len(batches)} ({len(batch_frames)} frames) ...")

        prev_context = accumulated_text[-1500:] if accumulated_text else ""
        batch_text = engine.ocr_batch(batch_frames, previous_text=prev_context)

        if accumulated_text:
            accumulated_text += "\n\n" + batch_text
        else:
            accumulated_text = batch_text

    if not accumulated_text.strip():
        print("Warning: no text was detected.", file=sys.stderr)
        sys.exit(0)

    # 4. Write output
    Path(output_path).write_text(accumulated_text.strip() + "\n", encoding="utf-8")
    print(f"Output saved to: {output_path}")


if __name__ == "__main__":
    main()
