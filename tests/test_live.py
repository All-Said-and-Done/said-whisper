"""Live mode: seam echoes dropped, real repeats kept, invented lines recognised, streaming loop works."""

from types import SimpleNamespace

import numpy as np

from said_whisper.live import RATE, LiveCaptioner, drop_echo, is_invented
from said_whisper.words import TimedWord


def tw(*items):
    return [TimedWord(w, s, e) for w, s, e in items]


def kept(shown, new):
    return [w.text for w in drop_echo(tw(*shown), tw(*new))[0]]


def test_word_tail_echo_at_join_is_dropped():
    assert kept([("in", 21.9, 22.0), ("a", 22.0, 22.1), ("nutshell.", 22.1, 22.58)],
                [("shell.", 22.58, 22.8), ("Here's", 23.0, 23.2)]) == ["Here's"]


def test_short_real_word_after_a_longer_one_is_kept():
    assert kept([("some", 1.0, 1.2), ("motion", 1.2, 1.6)], [("on", 1.62, 1.84), ("your", 1.9, 2.0)]) == ["on", "your"]


def test_same_word_right_at_the_join_is_dropped_but_not_after_a_pause():
    assert kept([("different", 1.0, 1.5), ("things,", 1.5, 2.0)], [("things", 2.06, 2.8), ("that", 2.9, 3.0)]) == ["that"]
    assert kept([("Good", 1.0, 1.2), ("morning.", 1.2, 1.6)],
                [("Good", 1.84, 2.0), ("morning.", 2.0, 2.3)]) == ["Good", "morning."]


def test_repeated_phrase_dropped_only_when_it_overlaps_in_time():
    assert kept([("satellites", 1.0, 1.5), ("in", 1.5, 1.6), ("the", 1.6, 1.7)],
                [("in", 1.66, 1.7), ("the", 1.7, 1.8), ("70s", 1.8, 2.2)]) == ["70s"]
    assert kept([("thousands", 1.0, 1.5), ("and", 1.5, 1.6), ("thousands", 1.6, 2.0)],
                [("and", 2.0, 2.2), ("thousands", 2.2, 2.6)]) == ["and", "thousands"]


def test_number_pieces_are_not_echoes():
    assert kept([("second", 1.0, 1.4), ("6", 1.5, 1.6)], [(".6", 1.68, 2.2)]) == [".6"]


def test_invented_lines():
    assert is_invented("Transcript Emily Beynon The End", 0.1, -0.2)
    assert is_invented("Subtitles by the Amara.org community", 0.1, -0.2)
    assert is_invented("© transcript Emily Beynon", 0.1, -0.2)
    assert not is_invented("Transcript of the briefing is online", 0.1, -0.2)
    assert not is_invented("We read the transcript.", 0.1, -0.2)
    assert is_invented("Thank you.", 0.58, -0.3)        # invented over silence
    assert not is_invented("Thank you.", 0.35, -0.3)    # said by a real speaker
    assert not is_invented("Roger, copy that.", 0.8, -0.5)  # radio speech: no-speech high, words confident
    assert is_invented("mm hmm", 0.8, -1.4)


class FakeModel:
    """Says the script's words that fall inside the audio it is given (like a perfect Whisper),
    with one seam echo and one invented line to remove."""

    def __init__(self, script):
        self.script = script  # (word, start, end) in stream time, from 0

    def transcribe(self, audio, **_):
        dur = len(audio) / RATE
        words = [SimpleNamespace(word=" " + w, start=s, end=e, probability=0.9)
                 for w, s, e in self.script if e <= dur + 1e-6]
        segs = [SimpleNamespace(text=" ".join(w.word for w in words), words=words, start=0.0, no_speech_prob=0.1, avg_logprob=-0.2)]
        if dur > 5.5:
            segs.append(SimpleNamespace(text="Subtitles by the Amara.org community", words=[], start=dur - 0.5, no_speech_prob=0.7,
                                        avg_logprob=-1.2))
        return iter(segs), None


def test_streaming_shows_each_word_once_in_order():
    script = [("we", 0.2, 0.5), ("have", 0.6, 0.9), ("liftoff.", 1.0, 1.6), ("The", 2.2, 2.4), ("crew", 2.5, 2.9),
              ("is", 3.0, 3.1), ("safe.", 3.2, 3.8), ("Over.", 4.5, 5.0)]
    cap = LiveCaptioner(FakeModel(script))
    audio = np.zeros(int(6.2 * RATE), dtype=np.float32)
    shown = []
    for i in range(0, len(audio), RATE // 2):
        shown += cap.feed(audio[i:i + RATE // 2])
    shown += cap.finish()
    assert [w.text for w in shown] == [w for w, _, _ in script]
    assert any("Amara" in t for _, t in cap.dropped)
