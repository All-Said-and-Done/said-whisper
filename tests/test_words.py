from said_whisper import TimedWord, join_number_pieces


def texts(words):
    return [w.text for w in join_number_pieces([TimedWord(t, i, i + 0.5, 0.9) for i, t in enumerate(words)])]


def test_decimal_pieces_are_joined():
    # Whisper's real output on nasa-06: "altitude of about 9 .5 kilometers"
    assert texts(["about", "9", ".5", "kilometers"]) == ["about", "9.5", "kilometers"]


def test_thousands_and_percent_are_joined():
    assert texts(["1", ",000", "people"]) == ["1,000", "people"]
    assert texts(["50", "%"]) == ["50%"]


def test_ordinary_words_and_punctuation_are_left_alone():
    assert texts(["second.", "6", "kilometers"]) == ["second.", "6", "kilometers"]
    assert texts(["Apollo", ".5"]) == ["Apollo", ".5"]  # only after a number


def test_joined_word_spans_both_pieces_with_the_lower_confidence():
    a, b = TimedWord("9", 1.0, 1.2, 0.95), TimedWord(".5", 1.2, 1.5, 0.6)
    (w,) = join_number_pieces([a, b])
    assert (w.text, w.start, w.end, w.confidence) == ("9.5", 1.0, 1.5, 0.6)


# ---- echoed words at segment seams (drop_echoed_words)
from said_whisper import drop_echoed_words  # noqa: E402


def W(t, s, e, p=0.95):
    return TimedWord(t, s, e, p)


def test_seam_echo_is_dropped():
    # nasa-10, 83 s: "at you guys again Again, the hydrogen"
    words = [W("again", 82.97, 83.33, 1.0), W("Again,", 83.33, 83.53, 0.3), W("the", 83.6, 83.7)]
    assert [w.text for w in drop_echoed_words(words)] == ["again", "the"]


def test_instant_echo_is_dropped_even_when_confident():
    words = [W("you've", 26.74, 27.02, 1.0), W("You've", 27.02, 27.02, 0.89)]
    assert [w.text for w in drop_echoed_words(words)] == ["you've"]


def test_real_repeats_with_a_pause_are_kept():
    # nasa-21: "I, I recall" and nasa-17: "really, really hard"
    assert len(drop_echoed_words([W("I,", 8.79, 8.93, 1.0), W("I", 9.11, 9.31, 1.0)])) == 2
    assert len(drop_echoed_words([W("really,", 49.78, 50.08, 1.0), W("really", 50.16, 50.30, 1.0)])) == 2


def test_confident_long_repeat_without_gap_is_kept():
    assert len(drop_echoed_words([W("very", 1.0, 1.3, 0.99), W("very", 1.3, 1.7, 0.98)])) == 2
