"""
Subtitle text post-processing shared by the STT and translation stages.

- collapse_repetitions: shortens runaway repeats that Whisper emits for long vocalizations
  ("아아아아…" x2000, "하지 마 하지 마 …", "응, 응, 응, …") so a single subtitle never floods the screen.
- normalize_kana_residue / contains_kana: cleans or detects Japanese kana left in Korean output.
- cap_length: final safety net against overlong subtitle text.
"""
import re
from collections import Counter

# Characters treated as separators between repeated units (never the start of a unit).
_SEP_CHARS = r"\s,、，。.!！?？~～…ーｰ\-"

# Total occurrences at which a repeat is considered runaway, and how many to keep.
_TRIGGER_OCCURRENCES = 6
_KEEP_SINGLE_CHAR = 4
_KEEP_MULTI_CHAR = 3

_REPEAT_RE = re.compile(
    rf"(?P<unit>[^{_SEP_CHARS}][^\n]{{0,11}}?)"
    rf"(?:[{_SEP_CHARS}]*(?P=unit)){{{_TRIGGER_OCCURRENCES - 1},}}"
    rf"(?P<trail>[{_SEP_CHARS}]*)"
)
_LETTER_RE = re.compile(r"[^\W\d_]")
_ELLIPSIS_RUN_RE = re.compile(r"…[.…]*")

# Hiragana, katakana (excluding the long-vowel mark ー and middle dot ・), half-width katakana.
_KANA_RE = re.compile(r"[ぁ-ゟ゠-ヺヽ-ヿｦ-ｯｱ-ﾝ]")
_LONG_VOWEL_RE = re.compile(r"[ーｰ]+")

DEFAULT_MAX_CHARS = 80


def collapse_repetitions(text: str) -> str:
    """Collapses a unit (1-12 chars) repeated 6+ times in a row down to 3-4 occurrences plus '…'."""
    if not text or len(text) < _TRIGGER_OCCURRENCES:
        return text

    def _collapse(m: re.Match) -> str:
        unit = m.group("unit")
        # Leave pure numbers/symbols alone (e.g. "1000000").
        if not _LETTER_RE.search(unit):
            return m.group(0)
        body = m.group(0)[: len(m.group(0)) - len(m.group("trail"))]
        # Use the most common separator between occurrences (e.g. ", " in "응, 응, 응").
        seps = body.split(unit)[1:-1]
        sep = Counter(seps).most_common(1)[0][0] if seps else ""
        keep = _KEEP_SINGLE_CHAR if len(unit) == 1 else _KEEP_MULTI_CHAR
        return unit + (sep + unit) * (keep - 1) + "…" + (" " if m.group("trail").endswith(" ") else "")

    out = _REPEAT_RE.sub(_collapse, text)
    if out != text:
        out = _ELLIPSIS_RUN_RE.sub("…", out).strip()
    return out


def normalize_kana_residue(text: str) -> str:
    """Replaces the Japanese long-vowel mark left in Korean text (e.g. '아ー' -> '아~')."""
    if not text:
        return text
    return _LONG_VOWEL_RE.sub("~", text)


def contains_kana(text: str) -> bool:
    """True if hiragana/katakana remain (Korean output should contain none)."""
    return bool(text) and bool(_KANA_RE.search(text))


def cap_length(text: str, max_chars: int = DEFAULT_MAX_CHARS) -> str:
    """Truncates text longer than max_chars at the last natural break, appending '…'."""
    if not text or len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    brk = max(cut.rfind(ch) for ch in (" ", ",", ".", "?", "!", "\n"))
    if brk >= max_chars // 2:
        cut = cut[:brk]
    return cut.rstrip(" ,\n") + "…"


def finalize_korean_text(text: str, max_chars: int = DEFAULT_MAX_CHARS) -> str:
    """Full cleanup for translated Korean subtitle text."""
    return cap_length(collapse_repetitions(normalize_kana_residue(text)), max_chars)
