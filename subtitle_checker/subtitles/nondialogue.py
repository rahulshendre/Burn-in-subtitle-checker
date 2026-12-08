"""Subtitle lines that carry no dialogue: on-screen text and sound captions.

Neither can be checked against the speech. Credits, a disclaimer or a promo
for another show are graphics that share the bottom of the screen with the
subtitle, and OCR reads them as part of the line (`क्रिएटिव प्रोड्यूसर ...
निर्देशक ...`), so the audio never matches it. A sound caption names a sound,
not words (`[गंभीर पार्श्व संगीत]`, `[थप्पड़ मारने की आवाज़]`), so there is no speech
to compare it with and none is expected under it. The audio checks skip both,
and the report lists them with the reason.
"""

from __future__ import annotations

import re

ON_SCREEN_TEXT = "On-screen text (credits or a promo), not dialogue"
SOUND_CAPTION = "Describes a sound, not speech"

# Role words from the credit cards of Hindi and Marathi serials. Each is a word
# a line of dialogue almost never contains: common words that also name a
# credit (निर्माता, संवाद, निर्मिती) are left out. Stems, so that inflections and
# spellings match (प्रोड्यूसर्स, क्रिएटिव्ह, कलादिग्दर्शक).
_CREDIT_WORDS = (
    "प्रोड्यू",  # producer
    "प्रोड्यु",  # producer, Marathi spelling
    "प्रोडक्शन",  # production
    "क्रिएटिव",  # creative
    "निर्देशक",  # director
    "दिग्दर्शक",  # director, Marathi
    "पटकथा",  # screenplay
    "स्क्रीनप्ले",  # screenplay
    "कथानक",  # story
    "गीतकार",  # lyricist
    "शीर्षक गीत",  # title song
    "संपादक",  # editor
    "संकलन",  # editing, Marathi
    "एपिसोडिक",  # episodic (story)
    "डी.ओ.पी",  # director of photography
    "छायांकन",  # cinematography
    "डिज़ाइनर",  # designer
    "डिजाइनर",
    "कास्टिंग",  # casting
    "अस्वीकरण",  # disclaimer
)
# A promo gives the slot it airs in (`आज 10:30`); a subtitle spells a time out.
_AIR_TIME = re.compile(r"(?<![0-9०-९])[0-9०-९]{1,2}:[0-9०-९]{2}(?![0-9०-९])")
# A bracketed or parenthesised stretch of a caption.
_BRACKETED = re.compile(r"\[[^\[\]]*\]|\([^()]*\)")
# Words a sound caption names its sound with (music, sound, noise), in Hindi
# and Marathi. Stems: आवाज covers आवाज़.
_SOUND_WORDS = ("संगीत", "आवाज", "ध्वनि", "शोर")


def _is_sound_caption(text: str) -> bool:
    """True when the whole line is a bracketed description of a sound.

    A line that also has words outside the brackets (`[हँसते हुए] अरे वाह!`) is
    dialogue. OCR sometimes drops one bracket of the pair (`चकित करणारी पार्श्व
    संगीत)`), so a line that opens or closes on a lone bracket counts too, but
    only when it names a sound: a garbled read can end on a stray bracket
    (`जो इनसे शुरुआत हुईँ है]`).
    """
    line = text.strip()
    if not line:
        return False
    if _BRACKETED.search(line):
        return not any(ch.isalpha() for ch in _BRACKETED.sub("", line))
    lone_bracket = line[0] in "[(" or line[-1] in "])"
    return lone_bracket and any(word in line for word in _SOUND_WORDS)


def is_subtitle_line(text: str) -> bool:
    """True for a readable line that is a subtitle, not on-screen text.

    Legibility and guideline compliance grade subtitles, so credits and promos
    stay out of both; a sound caption is a subtitle and stays in.
    """
    return bool(text.strip()) and non_dialogue_reason(text) != ON_SCREEN_TEXT


def non_dialogue_reason(text: str) -> str | None:
    """Why a subtitle line holds no dialogue to check, or None if it does."""
    if any(word in text for word in _CREDIT_WORDS) or _AIR_TIME.search(text):
        return ON_SCREEN_TEXT
    if _is_sound_caption(text):
        return SOUND_CAPTION
    return None
