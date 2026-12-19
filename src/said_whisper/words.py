"""Timed words: the unit every said-whisper step reads and returns."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class TimedWord:
    text: str
    start: float
    end: float
    confidence: float | None = None


def _bare(text: str) -> str:
    return re.sub(r"[^\w']", "", text.lower())


def drop_echoed_words(words: list[TimedWord], max_gap: float = 0.05, short: float = 0.2,
                      unsure: float = 0.5) -> list[TimedWord]:
    """Remove a word Whisper repeats at the seam between two stretches of audio ("again Again,",
    "complete. complete."). The echo starts exactly where the first copy ends and is either
    almost instant or one Whisper itself doubts. Real repeats ("I, I recall", "in, in, in") have
    a pause between them and are kept. Saved benchmark output, 2026-12-13: WER 4.61% -> 4.40% on
    the trusted clips, 3.96% -> 3.76% on all 25 (10 and 23 words removed)."""
    out: list[TimedWord] = []
    for w in words:
        prev = out[-1] if out else None
        if (prev and _bare(w.text) and _bare(w.text) == _bare(prev.text) and w.start - prev.end < max_gap
                and (w.end - w.start <= short or (w.confidence is not None and w.confidence < unsure))):
            continue
        out.append(w)
    return out


_NUMBER_PIECE = re.compile(r"^(?:[.,]\d|%)")


def join_number_pieces(words: list[TimedWord]) -> list[TimedWord]:
    out: list[TimedWord] = []
    for w in words:
        prev = out[-1] if out else None
        if prev and prev.text[-1:].isdigit() and _NUMBER_PIECE.match(w.text):
            confs = [c for c in (prev.confidence, w.confidence) if c is not None]
            conf = min(confs) if confs else None  # the pair is only as sure as its weaker half
            out[-1] = TimedWord(prev.text + w.text, prev.start, w.end, conf)
        else:
            out.append(w)
    return out
