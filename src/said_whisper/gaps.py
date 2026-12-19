"""Recover speech Whisper skipped, in the recording's main language only."""

from __future__ import annotations

import numpy as np

from .language import RATE
from .words import TimedWord, drop_echoed_words, join_number_pieces


def find_gaps(words: list[TimedWord], duration: float, min_gap: float = 1.5) -> list[tuple[float, float]]:
    """Stretches of at least min_gap seconds with no transcribed word, including the start and end."""
    edges = [0.0] + [x for w in words for x in (w.start, w.end)] + [duration]
    return [(a, b) for a, b in zip(edges[::2], edges[1::2]) if b - a >= min_gap]


def words_inside(found: list[TimedWord], gap: tuple[float, float], min_prob: float = 0.4,
                 margin: float = 0.1) -> list[TimedWord]:
    """The re-read words that belong in the gap: centred inside it, and ones Whisper is reasonably sure of."""
    a, b = gap
    return [w for w in found if a + margin < (w.start + w.end) / 2 < b - margin
            and (w.confidence is None or w.confidence >= min_prob)]


_FILLER_SEGMENTS = {"thank you.", "thanks for watching!", "thank you for watching.", "you", "bye."}


def recover_gaps(audio: np.ndarray, words: list[TimedWord], m, language: str | None,
                 vocabulary: list[str] | None = None, min_gap: float = 1.5, pad: float = 1.0,
                 min_speech: float = 0.6) -> list[TimedWord]:
    """Re-read stretches Whisper skipped and add the speech it finds there.

    Whisper sometimes drops whole stretches (radio chatter, a second speaker, a question from the floor).
    For each gap of min_gap seconds or more: if Silero VAD hears at least min_speech seconds of speech and
    that speech is in the recording's main language, transcribe just that window (VAD off) and keep the
    words centred inside the gap. Speech in another language is left out, not guessed: we only caption
    languages we support. Benchmark, 24 checked NASA clips (2026-12-19 experiment): word accuracy
    96.7% -> 98.1%; without the language check, Russian speech in nasa-20 came back as English nonsense."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    duration = len(audio) / RATE
    added: list[TimedWord] = []
    for a, b in find_gaps(words, duration, min_gap):
        inner = audio[int(a * RATE):int(b * RATE)]
        speech = sum(t["end"] - t["start"] for t in get_speech_timestamps(
            inner, VadOptions(threshold=0.25, min_speech_duration_ms=300))) / RATE
        if speech < min_speech:
            continue
        lo, hi = max(0.0, a - pad), min(duration, b + pad)
        chunk = audio[int(lo * RATE):int(hi * RATE)]
        if language:
            lang, prob, _ = m.detect_language(audio=chunk)
            if lang != language or prob < 0.5:
                continue
        segments, _ = m.transcribe(chunk, language=language, word_timestamps=True, vad_filter=False,
                                   condition_on_previous_text=False,
                                   hotwords=", ".join(vocabulary) if vocabulary else None)
        found = [TimedWord(w.word.strip(), lo + w.start, lo + w.end, w.probability)
                 for s in segments if s.text.strip().lower() not in _FILLER_SEGMENTS and s.no_speech_prob <= 0.6
                 for w in (s.words or []) if w.word.strip()]
        added += words_inside(found, (a, b))
    if not added:
        return words
    return drop_echoed_words(join_number_pieces(sorted(words + added, key=lambda w: w.start)))
