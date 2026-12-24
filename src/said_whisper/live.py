"""Live (streaming) captions with faster-whisper: show words once two passes agree, without the
repeats and invented lines that streaming windows produce.

    from said_whisper.live import LiveCaptioner
    cap = LiveCaptioner(model)               # a loaded faster_whisper.WhisperModel
    for chunk in microphone_chunks():        # 16 kHz mono float32, any length
        for w in cap.feed(chunk):            # words newly agreed on, ready to show
            print(w.text, end=" ", flush=True)
    for w in cap.finish():
        print(w.text, end=" ")

Each pass re-reads the recent audio (LocalAgreement: a word is shown once two passes agree).
Two fixes on top, measured on 22-23 public-domain NASA recordings (live replay, 1 s steps):

- **Seam echoes** (`drop_echo`): where one pass's audio meets the next, Whisper hears the end of
  the last shown word again ("nutshell shell", "things things", "in the in the").
- **Invented lines** (`is_invented`): "Thank you.", subtitle credits ("Subtitles by the Amara.org
  community", "Transcript Emily Beynon") that Whisper writes over silence or a sliver of audio.

Together: live-style accuracy 96.26% -> 96.40%, extra words 129 -> 123 (2026-12-21 run).
"""

from __future__ import annotations

import re

import numpy as np

from .words import TimedWord, _bare

RATE = 16000

# Lines Whisper invents over silence: subtitle-file credits learned in training ("... of" is real speech).
CREDITS = re.compile(r"^\W*(transcript(ion)?|subtitles?|captions?)\b(?! of)|amara\.org|©", re.I)
# Whole lines Whisper writes from silence; dropped only when Whisper also doubts there is speech.
FILLER_LINES = {"thank you.", "thanks for watching!", "thank you for watching.", "you", "bye."}


def is_invented(text: str, no_speech_prob: float, avg_logprob: float) -> bool:
    """True for a segment Whisper most likely made up. Thresholds from the 2026-12-21 live run:
    every invented "Thank you." scored no-speech >= 0.58, every real one <= 0.35. The offline rule
    (no-speech > 0.6 alone) cut real radio speech on short live windows (one clip 1.0% -> 23.5%
    WER), so the general case also needs low word confidence, as in Whisper's own test."""
    text = text.strip()
    return ((text.lower() in FILLER_LINES and no_speech_prob > 0.5) or bool(CREDITS.search(text))
            or (no_speech_prob > 0.6 and avg_logprob < -1.0))


def drop_echo(shown: list[TimedWord], new: list[TimedWord]) -> tuple[list[TimedWord], int]:
    """Drop words at the start of `new` that echo the end of `shown`. Returns (kept, number dropped).

    An echo starts right where the shown word ends; real repeats ("Good morning. Good morning.",
    "thousands and thousands") usually don't, or are whole phrases:
    - a repeated phrase (2-3 words) only when it overlaps the shown words in time;
    - the same word within 0.1 s;
    - a word tail of 3+ letters starting within 0.05 s ("nutshell" -> "shell"; "on" after "motion" is real)."""
    if not shown or not new:
        return new, 0
    gap = new[0].start - shown[-1].end
    tail = [_bare(w.text) for w in shown[-3:]]
    head = [_bare(w.text) for w in new[:3]]
    last, first = tail[-1], head[0]
    for k in range(min(3, len(tail), len(head)), 1, -1):
        if all(tail[-k:]) and head[:k] == tail[-k:] and gap < 0:
            return new[k:], k
    if first.isalpha() and first == last and gap <= 0.1:
        return new[1:], 1
    if len(first) >= 3 and len(last) > len(first) and last.endswith(first) and gap <= 0.05:
        return new[1:], 1
    return new, 0


class LiveCaptioner:
    """Streaming captions over a loaded faster-whisper model. Feed audio, get agreed words back."""

    def __init__(self, model, language: str = "en", step: float = 1.0, max_buffer: float = 20.0,
                 trim_after: float = 8.0, beam_size: int = 5, dedupe: bool = True):
        self.model, self.language, self.step = model, language, step
        self.max_buffer, self.trim_after, self.beam_size, self.dedupe = max_buffer, trim_after, beam_size, dedupe
        self.shown: list[TimedWord] = []
        self.hypothesis: list[TimedWord] = []
        self.audio = np.zeros(0, dtype=np.float32)
        self.buffer_start = 0.0  # stream time (s) of self.audio[0]
        self.read_until = 0.0    # stream time of the end of the last pass
        self.dropped: list[tuple[float, str]] = []  # (time, text) of invented lines left out
        self.echoes: list[tuple[float, str]] = []   # (time, words) dropped as seam echoes

    @property
    def now(self) -> float:
        return self.buffer_start + len(self.audio) / RATE

    def feed(self, chunk: np.ndarray) -> list[TimedWord]:
        """Add audio; once at least `step` seconds are new, run one pass over everything heard so far.
        A slow pass doesn't build a backlog: the next pass simply reads up to the newest audio (as in the
        benchmark replay, where a slow pass delays the next one). Returns newly shown words."""
        self.audio = np.concatenate([self.audio, np.asarray(chunk, dtype=np.float32)])
        if self.now - self.read_until < self.step:
            return []
        self.read_until = self.now
        return self._pass(final=False)

    def finish(self) -> list[TimedWord]:
        """End of stream: show everything the last pass heard."""
        self.read_until = self.now
        return self._pass(final=True)

    def _transcribe(self, audio: np.ndarray) -> list[TimedWord]:
        segs, _ = self.model.transcribe(audio, language=self.language, word_timestamps=True, vad_filter=False,
                                        condition_on_previous_text=False, beam_size=self.beam_size)
        out: list[TimedWord] = []
        try:
            for s in segs:
                if is_invented(s.text, s.no_speech_prob, s.avg_logprob):
                    self.dropped.append((round(self.buffer_start + s.start, 2), s.text.strip()))
                    continue
                out += [TimedWord(w.word.strip(), self.buffer_start + w.start, self.buffer_start + w.end, w.probability)
                        for w in (s.words or []) if w.word.strip()]
        except IndexError:
            # faster-whisper's word alignment can fail on a pass with almost no audio; treat it as
            # a pass that heard nothing (the next pass re-reads the same audio plus one step).
            return []
        return out

    def _after_shown(self, words: list[TimedWord]) -> list[TimedWord]:
        """Words of a new pass that come after what is already shown: find the last shown words in
        the pass by text (timestamps drift by seconds between passes), else fall back to time."""
        if not self.shown:
            return words
        last_end = self.shown[-1].end
        cand = [w for w in words if w.end > last_end - 3.0]
        keys = [_bare(w.text) for w in cand]
        tail = [_bare(w.text) for w in self.shown[-6:]]
        for k in range(min(6, len(tail)), 0, -1):
            for s in range(0, min(15, len(cand) - k + 1)):
                if (k >= 2 or s == 0) and keys[s:s + k] == tail[-k:]:
                    return cand[s + k:]
        return [w for w in cand if (w.start + w.end) / 2 > last_end - 0.1]

    def _pass(self, final: bool) -> list[TimedWord]:
        end = int((self.read_until - self.buffer_start) * RATE)
        new = self._after_shown(self._transcribe(self.audio[:end]))
        if self.dedupe and self.shown and new:
            new, k = drop_echo(self.shown, new)
            if k:
                self.echoes.append((round(new[0].start if new else self.shown[-1].end, 2), f"{k} word(s)"))
        n = len(new) if final else 0
        if not final:  # show the longest prefix the previous pass agreed on
            while n < min(len(new), len(self.hypothesis)) and _bare(new[n].text) == _bare(self.hypothesis[n].text):
                n += 1
        agreed, self.hypothesis = new[:n], new[n:]
        self.shown += agreed
        self._trim()
        return agreed

    def _trim(self) -> None:
        """Keep the buffer short: drop audio before a shown sentence end once the buffer is long."""
        if not self.shown:
            return
        last = self.shown[-1]
        ends_sentence = last.text.rstrip().endswith((".", "?", "!"))
        if (ends_sentence and last.end - self.buffer_start > self.trim_after) or self.now - self.buffer_start > self.max_buffer:
            cut = max(self.buffer_start, min(last.end, self.read_until))
            drop = int((cut - self.buffer_start) * RATE)
            self.audio = self.audio[drop:]
            self.buffer_start += drop / RATE
