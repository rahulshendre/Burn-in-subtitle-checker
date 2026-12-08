"""Credits, promos and sound captions are not checked against the speech.

The lines are real Sarvam Vision reads from the 2026-12-08 test videos
(Anupamaa, Lakshmi Nivas, Abeer Gulal).
"""

from __future__ import annotations

import numpy as np

from subtitle_checker.artifacts import AudioKind, AudioRegion, SubtitleEvent
from subtitle_checker.match.asr import skipped_lines, transcribe_lines
from subtitle_checker.match.structural import check_structural
from subtitle_checker.subtitles.compliance import check_compliance
from subtitle_checker.subtitles.legibility import video_legibility
from subtitle_checker.subtitles.nondialogue import (
    ON_SCREEN_TEXT,
    SOUND_CAPTION,
    is_subtitle_line,
    non_dialogue_reason,
)

CREDITS = "क्रिएटिव प्रोड्यूसर [गंभीर पाश्च संगात] निर्देशक रश्मि शर्मा पवन कुमार मारुत"
MARATHI_CREDITS = "राहुल भास्कर कोलते, आनंद झा कलादिग्दर्शक तृप्ती मिनार ताम्हाणे"
PROMO = "ससुराल गेंदा फूल आज 10:30 ऐसे... ऐसे बनेंगे आप मेरे बुढ़ापे की लाठी?"
SOUND = "[थप्पड़ मारने की आवाज़]"
DIALOGUE = "मुझे तुमसे ये उम्मीद बिल्कुल नहीं थी।"


def test_credits_and_promos_are_on_screen_text() -> None:
    assert non_dialogue_reason(CREDITS) == ON_SCREEN_TEXT
    assert non_dialogue_reason(MARATHI_CREDITS) == ON_SCREEN_TEXT
    assert non_dialogue_reason(PROMO) == ON_SCREEN_TEXT
    assert non_dialogue_reason("अस्वीकरण") == ON_SCREEN_TEXT


def test_bracketed_sounds_are_sound_captions() -> None:
    assert non_dialogue_reason(SOUND) == SOUND_CAPTION
    assert non_dialogue_reason("[गंभीर पार्श्व संगीत]") == SOUND_CAPTION
    # OCR dropped the opening bracket
    assert non_dialogue_reason("चकित करणारी पार्श्व संगीत)") == SOUND_CAPTION


def test_dialogue_is_left_alone() -> None:
    assert non_dialogue_reason(DIALOGUE) is None
    assert non_dialogue_reason("[हँसते हुए] अरे वाह!") is None  # words outside
    assert non_dialogue_reason("जो इनसे शुरुआत हुईँ है]") is None  # stray bracket
    assert non_dialogue_reason("") is None


def test_only_on_screen_text_leaves_the_graded_subtitles() -> None:
    assert is_subtitle_line(DIALOGUE)
    assert is_subtitle_line(SOUND)
    assert not is_subtitle_line(CREDITS)
    assert not is_subtitle_line("  ")


SPEECH = [AudioRegion(0.0, 20.0, AudioKind.SPEECH)]
MUSIC = [AudioRegion(0.0, 20.0, AudioKind.MUSIC)]
SILENCE = [AudioRegion(0.0, 20.0, AudioKind.SILENCE)]
AUDIO = np.zeros(16_000 * 21, dtype=np.float32)


class _NeverCalled:
    def transcribe(self, audio: np.ndarray) -> str:
        raise AssertionError("a non-dialogue line was sent to the ASR")


def test_structural_raises_no_flag_for_sound_or_credits() -> None:
    events = [SubtitleEvent(1.0, 3.0, SOUND, 0.99), SubtitleEvent(5.0, 7.0, CREDITS, 0.99)]
    assert check_structural(events, MUSIC) == []  # was UNCHECKABLE
    assert check_structural(events, SILENCE) == []  # was ORPHAN


def test_asr_skips_them_and_the_report_says_why() -> None:
    events = [SubtitleEvent(1.0, 4.0, CREDITS, 0.99), SubtitleEvent(5.0, 8.0, SOUND, 0.99)]
    assert transcribe_lines(events, AUDIO, SPEECH, _NeverCalled()) == []
    reasons = [reason for _, reason in skipped_lines(events, [], SPEECH)]
    assert reasons == [ON_SCREEN_TEXT, SOUND_CAPTION]


def test_credits_are_not_graded_for_legibility_or_compliance() -> None:
    events = [
        SubtitleEvent(1.0, 3.0, DIALOGUE, 0.99, legibility=0.9),
        SubtitleEvent(4.0, 6.0, CREDITS, 0.99, legibility=0.2),
    ]
    assert check_compliance(events).graded == 1
    assert video_legibility(events).line_count == 1
