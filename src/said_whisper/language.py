"""Which language a recording is mainly in, judged across the whole file."""

from __future__ import annotations

import numpy as np

RATE = 16000


def vote_language(detections: list[tuple[str, float, float]]) -> tuple[str, float]:
    """Pick the main language from per-window detections (language, probability, seconds of speech).

    Each window votes with its seconds of speech times the model's confidence, so a long stretch of
    English outweighs a short greeting in another language. Returns (language, share of the votes)."""
    votes: dict[str, float] = {}
    for lang, prob, seconds in detections:
        votes[lang] = votes.get(lang, 0.0) + prob * seconds
    if not votes:
        return "en", 0.0
    best = max(votes, key=votes.get)
    return best, votes[best] / max(sum(votes.values()), 1e-9)


def main_language(audio: np.ndarray, m, windows: int = 8, window_s: float = 30.0) -> tuple[str, float]:
    """The language spoken most in the recording, from up to `windows` evenly spaced 30 s windows.

    Whisper on its own guesses from the first 30 seconds only; in an interview where the guest speaks
    first and a translator follows, that picks the guest's language for the whole file."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    n = int(window_s * RATE)
    starts = [0] if len(audio) <= n else np.linspace(0, len(audio) - n, min(windows, len(audio) // n + 1)).astype(int)
    detections = []
    for s in starts:
        chunk = audio[s:s + n]
        speech = sum(t["end"] - t["start"] for t in get_speech_timestamps(chunk, VadOptions(threshold=0.25))) / RATE
        if speech < 2.0:
            continue
        lang, prob, _ = m.detect_language(audio=chunk)
        detections.append((lang, prob, speech))
    return vote_language(detections)
