# said-whisper

Tools that make [Whisper](https://github.com/openai/whisper) transcripts (via [faster-whisper](https://github.com/SYSTRAN/faster-whisper)) more complete and more accurate. Built and measured for captioning at [All Said and Done](https://allsaidanddone.org); each fix is small, tested, and usable on its own.

```python
from said_whisper import transcribe

words = transcribe("meeting.mp4")   # list of TimedWord(text, start, end, confidence)
```

## What it fixes

| Fix | Problem in plain Whisper | What said-whisper does |
|---|---|---|
| `main_language` | Whisper guesses the language from the first 30 seconds. An interview where the guest speaks first and an interpreter follows gets transcribed in the wrong language. | Samples speech across the whole file and votes, weighted by seconds of speech and confidence. |
| `recover_gaps` | Whisper sometimes drops whole stretches: radio chatter, a second speaker, a question from the floor. Nothing in the output says so. | Finds gaps where a voice detector hears speech, re-reads just that window, and adds the words, **only if the speech is in the main language**. Other languages are left out, not guessed. |
| `drop_echoed_words` | A word repeated at the seam between two chunks ("complete. complete."). | Removes the echo; keeps real repeats ("I, I recall"). |
| `join_number_pieces` | "9" + ".5", "1" + ",000" split into separate words. | Joins them back. |

## Measured

On 24 public-domain NASA recordings (about 3 minutes each, about 9,800 words) with transcripts checked word by word against the audio, `recover_gaps` + `main_language` raised word accuracy from **96.7% to 98.1%**. The biggest gains were on recordings where Whisper had skipped a stretch: 75.0% to 95.9% on a mission-control recording, 86.0% to 98.0% on a press briefing. Without the language check, Russian speech in a news conference came back as invented English. One clip (1960s cockpit radio) did not improve.

The settings were chosen on these same recordings, so expect a smaller gain on new audio until it is confirmed elsewhere. Reproduce with the benchmark in the All Said and Done captioning repository.

## Live captions

```python
from faster_whisper import WhisperModel
from said_whisper.live import LiveCaptioner

cap = LiveCaptioner(WhisperModel("large-v3", device="cuda"))
for chunk in audio_chunks():          # 16 kHz mono float32
    for w in cap.feed(chunk):         # words two passes agree on, ready to show
        print(w.text, end=" ", flush=True)
cap.finish()
```

Streaming windows add two kinds of errors plain Whisper doesn't make offline: words repeated where one window meets the next ("nutshell shell", "in the in the"), and lines invented over silence ("Thank you.", "Subtitles by the Amara.org community"). `drop_echo` and `is_invented` remove them and keep real repeats ("Good morning. Good morning."). On 16 NASA recordings replayed live (1 s steps), word accuracy 96.26% → 96.40% and extra words 129 → 123, at a median delay of about 2 s.

## Planned: dialect-aware recognition

The goal is accuracy on dialects, not a long list of languages. See [ROADMAP.md](ROADMAP.md).

## Install

```
pip install git+https://github.com/All-Said-and-Done/said-whisper
```

Needs faster-whisper 1.2+ (and a CUDA GPU for `device="cuda"`).

## License

Apache 2.0.
