"""Sample the subtitle band of a video as grayscale frames.

Frames stream straight out of an ffmpeg rawvideo pipe - nothing lands on
disk. The detection pass reads a downscaled band; OCR re-extracts single
frames at native resolution.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# The subtitle band: bottom 30% of the frame.
DEFAULT_BAND_TOP = 0.70
DEFAULT_FPS = 4.0
DEFAULT_OUT_WIDTH = 640
# Hard stops so a stuck or corrupt file fails instead of hanging a run.
PROBE_TIMEOUT_S = 60
FRAME_TIMEOUT_S = 120


@dataclass(frozen=True)
class Band:
    """A region of the frame, as fractions of its height and width."""

    top: float
    bottom: float = 1.0
    left: float = 0.0
    right: float = 1.0


# Some channels (Star Plus on Anupamaa) lift the subtitle to the top of the
# frame while a lower-third graphic - credits, a promo, the disclaimer - holds
# the bottom. The top band is the upper quarter without its corners, where the
# channel logo and the show's name tag sit.
TOP_BAND = Band(top=0.0, bottom=0.25, left=0.15, right=0.85)


def _as_band(band: float | Band) -> Band:
    """A bare float is the top edge of a full-width band reaching the bottom."""
    return band if isinstance(band, Band) else Band(top=band)


def band_rect(width: int, height: int, band: float | Band) -> tuple[int, int, int, int]:
    """(crop width, crop height, x, y) of a band, its height even-sized for codecs."""
    b = _as_band(band)
    if b.bottom >= 1.0:
        crop_h, y = band_crop(height, b.top)
    else:
        crop_h = int(height * (b.bottom - b.top))
        crop_h -= crop_h % 2
        y = int(height * b.top)
    if b.left <= 0.0 and b.right >= 1.0:
        return width, crop_h, 0, y
    crop_w = int(width * (b.right - b.left))
    crop_w -= crop_w % 2
    return crop_w, crop_h, int(width * b.left), y


@dataclass
class VideoInfo:
    width: int
    height: int
    duration: float


def probe(video: Path) -> VideoInfo:
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height:format=duration",
            "-of",
            "json",
            str(video),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
        timeout=PROBE_TIMEOUT_S,
    )
    data = json.loads(proc.stdout)
    stream = data["streams"][0]
    return VideoInfo(
        width=int(stream["width"]),
        height=int(stream["height"]),
        duration=float(data["format"]["duration"]),
    )


def scaled_band_size(
    width: int, height: int, band: float | Band, out_width: int = DEFAULT_OUT_WIDTH
) -> tuple[int, int]:
    """(width, height) of a band at detection scale, where the full frame is
    ``out_width`` wide. Both even-sized for codecs."""
    crop_w, crop_h, _, _ = band_rect(width, height, band)
    out_w = int(crop_w * out_width / width)
    out_h = int(crop_h * out_width / width)
    return out_w - out_w % 2, out_h - out_h % 2


def band_crop(height: int, band_top: float) -> tuple[int, int]:
    """(crop height, y offset) for the subtitle band, even-sized for codecs."""
    crop_h = int(height * (1.0 - band_top))
    crop_h -= crop_h % 2
    return crop_h, height - crop_h


def iter_band_frames(
    video: Path,
    fps: float = DEFAULT_FPS,
    band_top: float | Band = DEFAULT_BAND_TOP,
    out_width: int = DEFAULT_OUT_WIDTH,
) -> Iterator[tuple[float, np.ndarray]]:
    """Yield (timestamp, grayscale band) at ``fps`` for the whole video.

    ``out_width`` is the scaled width of the full frame, so a narrower band
    comes out narrower at the same scale and text keeps the same pixel size.
    """
    info = probe(video)
    crop_w, crop_h, x, y = band_rect(info.width, info.height, band_top)
    out_w, out_h = scaled_band_size(info.width, info.height, band_top, out_width)
    # neighbor scaling keeps text pixels at full brightness; bilinear would
    # average thin anti-aliased strokes down below the binarize threshold
    vf = f"crop={crop_w}:{crop_h}:{x}:{y},fps={fps},scale={out_w}:{out_h}:flags=neighbor"
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(video),
        "-vf",
        vf,
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    assert proc.stdout is not None
    frame_bytes = out_w * out_h
    index = 0
    try:
        while True:
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            frame = np.frombuffer(buf, dtype=np.uint8).reshape(out_h, out_w)
            yield index / fps, frame
            index += 1
    finally:
        proc.stdout.close()
        proc.wait()


def extract_band_frame(
    video: Path, t: float, band_top: float | Band = DEFAULT_BAND_TOP
) -> np.ndarray:
    """Native-resolution grayscale band at time ``t`` (for OCR)."""
    info = probe(video)
    crop_w, crop_h, x, y = band_rect(info.width, info.height, band_top)
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-ss",
        f"{t:.3f}",
        "-i",
        str(video),
        "-frames:v",
        "1",
        "-vf",
        f"crop={crop_w}:{crop_h}:{x}:{y}",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "-",
    ]
    out = subprocess.run(
        cmd, capture_output=True, check=True, timeout=FRAME_TIMEOUT_S
    ).stdout
    if len(out) < crop_h * crop_w:
        raise ValueError(f"no frame at {t:.3f}s in {video}")
    return np.frombuffer(out[: crop_h * crop_w], dtype=np.uint8).reshape(crop_h, crop_w)
