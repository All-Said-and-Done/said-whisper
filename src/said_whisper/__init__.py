"""said-whisper: tools that make Whisper (faster-whisper) transcripts more complete and more accurate.

    from said_whisper import transcribe
    words = transcribe("meeting.mp4")          # main language detected across the whole file,
                                               # skipped speech recovered, seam echoes removed
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .gaps import find_gaps, recover_gaps, words_inside
from .language import RATE, main_language, vote_language
from .words import TimedWord, drop_echoed_words, join_number_pieces

__version__ = "0.1.0"
__all__ = ["TimedWord", "transcribe", "main_language", "vote_language", "recover_gaps", "find_gaps",
           "words_inside", "drop_echoed_words", "join_number_pieces"]


def transcribe(media, model="large-v3", language: str | None = None, vocabulary: list[str] | None = None,
               recover_skipped: bool = True, device: str = "cuda", compute_type: str = "float16") -> list[TimedWord]:
    """Transcribe a file (or 16 kHz mono samples) with faster-whisper plus the said-whisper fixes.

    `model` is a model name or an already loaded faster_whisper.WhisperModel."""
    from faster_whisper import WhisperModel, decode_audio
    m = WhisperModel(model, device=device, compute_type=compute_type) if isinstance(model, str) else model
    audio = media if isinstance(media, np.ndarray) else decode_audio(str(Path(media)), sampling_rate=RATE)
    if language is None:
        language = main_language(audio, m)[0]
    segments, _ = m.transcribe(audio, language=language, word_timestamps=True, vad_filter=True,
                               condition_on_previous_text=False,
                               hotwords=", ".join(vocabulary) if vocabulary else None)
    words = drop_echoed_words(join_number_pieces([
        TimedWord(w.word.strip(), w.start, w.end, w.probability)
        for s in segments for w in (s.words or []) if w.word.strip()]))
    if recover_skipped:
        words = recover_gaps(audio, words, m, language, vocabulary)
    return words
