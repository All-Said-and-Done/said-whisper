import numpy as np

from said_whisper import RATE, TimedWord, find_gaps, recover_gaps, vote_language, words_inside


def w(text, start, end, conf=0.9):
    return TimedWord(text, start, end, conf)


def test_find_gaps_includes_edges_and_skips_short_pauses():
    words = [w("hello", 2.0, 2.5), w("there", 2.6, 3.0), w("again", 6.0, 6.4)]
    assert find_gaps(words, 10.0) == [(0.0, 2.0), (3.0, 6.0), (6.4, 10.0)]
    assert find_gaps(words, 7.0, min_gap=1.5) == [(0.0, 2.0), (3.0, 6.0)]


def test_find_gaps_with_no_words_is_the_whole_clip():
    assert find_gaps([], 5.0) == [(0.0, 5.0)]


def test_words_inside_keeps_centred_sure_words_only():
    found = [w("edge", 2.8, 3.1), w("inside", 3.5, 3.9), w("doubtful", 4.0, 4.3, conf=0.2), w("after", 6.1, 6.5)]
    assert [x.text for x in words_inside(found, (3.0, 6.0))] == ["inside"]


def test_vote_language_weights_by_speech_time():
    # a short opening in Urdu, then long stretches of English translation
    detections = [("ur", 0.95, 10.0), ("en", 0.9, 25.0), ("en", 0.8, 28.0)]
    lang, share = vote_language(detections)
    assert lang == "en" and share > 0.7


def test_vote_language_defaults_to_english_without_speech():
    assert vote_language([]) == ("en", 0.0)


class _NoCallModel:
    def transcribe(self, *a, **k):
        raise AssertionError("no gap is long enough, so nothing should be re-read")

    def detect_language(self, *a, **k):
        raise AssertionError("not needed")


def test_recover_gaps_leaves_a_fully_covered_clip_alone():
    words = [w("one", 0.0, 0.5), w("two", 0.6, 1.0), w("three", 1.1, 1.9)]
    audio = np.zeros(2 * RATE, dtype=np.float32)
    assert recover_gaps(audio, words, _NoCallModel(), "en") == words
