"""Unit tests for band geometry; streaming is covered by the integration test."""

from subtitle_checker.subtitles.sampler import band_crop


def test_band_crop_is_even_and_bottom_anchored() -> None:
    crop_h, y = band_crop(720, band_top=0.70)
    assert crop_h % 2 == 0
    assert crop_h + y == 720
    assert crop_h == 216  # 30% of 720 = 216, already even


def test_band_crop_rounds_odd_heights_down() -> None:
    crop_h, y = band_crop(715, band_top=0.70)
    assert crop_h % 2 == 0
    assert crop_h + y == 715


def test_full_width_band_rect_matches_band_crop() -> None:
    from subtitle_checker.subtitles.sampler import band_rect

    crop_h, y = band_crop(1080, band_top=0.70)
    assert band_rect(1920, 1080, 0.70) == (1920, crop_h, 0, y)


def test_top_band_skips_the_corners() -> None:
    from subtitle_checker.subtitles.sampler import TOP_BAND, band_rect, scaled_band_size

    # upper quarter, without the 15% corners where logos and show tags sit
    assert band_rect(1920, 1080, TOP_BAND) == (1344, 270, 288, 0)
    # same detection scale as the full-width band: the frame is 640 wide
    assert scaled_band_size(1920, 1080, TOP_BAND) == (448, 90)
    assert scaled_band_size(1920, 1080, 0.70) == (640, 108)
