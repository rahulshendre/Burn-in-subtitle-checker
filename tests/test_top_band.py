"""Subtitles placed at the top of the frame (Stage 1 top band)."""

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from subtitle_checker.artifacts import SubtitleEvent
from subtitle_checker.evaluation.burn import burn_subtitles
from subtitle_checker.subtitles.reconstruct import _is_top_caption, reconstruct_subtitles

# A 90-row top band (1080p at detection scale): a caption sits inside it.
ROWS = 90


def test_caption_inside_the_band_counts() -> None:
    assert _is_top_caption((42, 68, 150, 297), ROWS)
    assert _is_top_caption((42, 68, 150, 297), ROWS, "मेरी तरफ़ देखिए।")


def test_scenery_cut_by_the_band_edge_is_dropped() -> None:
    assert not _is_top_caption((45, 90, 1, 447), ROWS)  # runs off the bottom
    assert not _is_top_caption((42, 85, 9, 292), ROWS)  # too close to it
    assert not _is_top_caption(None, ROWS)


def test_caption_box_stretched_to_the_frame_top_still_counts() -> None:
    # a stray bright line at the very top of the frame joined the caption's box
    assert _is_top_caption((1, 69, 148, 299), ROWS)


def test_top_read_needs_two_words() -> None:
    assert not _is_top_caption((42, 68, 150, 297), ROWS, "")
    assert not _is_top_caption((42, 68, 150, 297), ROWS, "दंगल")


class _FixedOcr:
    def __init__(self, text: str) -> None:
        self.text = text

    def read(self, band: np.ndarray) -> tuple[str, float]:
        return self.text, 0.99


BOTTOM = [SubtitleEvent(start=1.0, end=3.0, text="BOTTOM LINE ONE")]
TOP = [
    SubtitleEvent(start=4.5, end=6.5, text="TOP LINE TWO"),
    SubtitleEvent(start=8.0, end=10.0, text="TOP LINE THREE"),
]


@pytest.fixture(scope="module")
def both_bands(tmp_path_factory: pytest.TempPathFactory) -> Path:
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("ffmpeg/ffprobe not installed")
    tmp = tmp_path_factory.mktemp("topband")
    base = tmp / "base.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=black:s=640x360:d=12",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", str(base)],
        check=True,
    )
    bottom = burn_subtitles(base, BOTTOM, tmp / "bottom.mp4", font="DejaVu Sans")
    return burn_subtitles(bottom, TOP, tmp / "both.mp4", font="DejaVu Sans", alignment=8)


def test_reads_top_and_bottom_captions(both_bands: Path) -> None:
    events = reconstruct_subtitles(both_bands, engine=_FixedOcr("two words"))
    starts = [e.start for e in events]
    assert len(events) == 3
    for truth, got in zip(BOTTOM + TOP, starts):
        assert got == pytest.approx(truth.start, abs=0.3)


def test_bottom_band_alone_when_top_band_is_off(both_bands: Path) -> None:
    events = reconstruct_subtitles(both_bands, engine=_FixedOcr("two words"), top_band=None)
    assert len(events) == 1


def test_one_word_top_reads_are_dropped_bottom_kept(both_bands: Path) -> None:
    # An empty bottom read stays ("something was there"); a top one does not.
    events = reconstruct_subtitles(both_bands, engine=_FixedOcr(""))
    assert len(events) == 1
    assert events[0].start == pytest.approx(1.0, abs=0.3)
