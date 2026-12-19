# Roadmap

## Now (0.1)

- Whole-file main-language detection (`main_language`)
- Skipped-speech recovery in the main language (`recover_gaps`)
- Seam-echo and split-number cleanup

## Next

- **Language spans, not just a main language.** Report where each language is spoken, so captions can mark speech we don't transcribe (`[speaking Urdu]`) instead of silently leaving it out.
- **Live (streaming) mode:** the same fixes for real-time captions, including removing words repeated where streaming windows overlap.
- Upstream: offer the pieces that fit faster-whisper as pull requests, after checking their open issues and contribution rules.

## Dialects (the main goal)

Languages planned, with the focus on dialect accuracy:

| Language | Dialects / varieties to recognize and measure separately |
|---|---|
| **Arabic** | Modern Standard, Gulf, Levantine, Egyptian, Maghrebi (Moroccan, Algerian, Tunisian), Iraqi; accurate translation from dialect, not only from Modern Standard |
| **Urdu** | Standard Urdu; code-switching with English; Hindustani overlap |
| **Spanish** | Mexican, Caribbean, Rioplatense, Andean, Castilian |
| **Italian** | Standard Italian; regional varieties (e.g. Neapolitan, Sicilian, Venetian) where speakers mix them in |

Steps for each:

1. **Dialect identification:** tell which dialect is spoken (per file and per stretch), since Whisper's language detector only says "ar" or "es".
2. **A checked benchmark per dialect:** public-domain or licensed recordings with transcripts checked by native speakers, scored the same way as the English benchmark (word accuracy, plus a meaning-weighted score for translation).
3. **Measure plain Whisper first,** per dialect, so every improvement is against a recorded baseline.
4. **Improve where the numbers say:** dialect-specific prompts and vocabularies, then fine-tuning on consented data only.
5. **Translation from dialect** (e.g. Egyptian or Gulf Arabic to English) as its own measured task, never assumed from same-language accuracy.

No dialect is called supported until its benchmark says so.
