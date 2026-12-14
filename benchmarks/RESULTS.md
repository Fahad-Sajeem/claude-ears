# Benchmark results

Claude Ears 0.1.0 · 2026-12-14 · NVIDIA GeForce GTX 1650 Ti · produced by `uv run python benchmarks/run.py` (see that file for exactly how each case is built).

## Conversations (real voices)
10 conversations (13.2 min) built from LibriSpeech test-clean recordings of different people, 2–4 per conversation, taking turns with short gaps.

| Measure | Result |
|---|---|
| Word error rate (Whisper large-v3-turbo; case, punctuation and number format ignored) | 1.9% of 1998 words |
| Number of speakers right | 6/10 (60%) (by size: 2 people 3/4, 3 people 2/4, 4 people 1/2) |
| Words given to the right speaker | 83.4% |
| Time to transcribe + identify speakers (first run, median) | 20 s per minute of audio |

## Voiceover checks: real voices, planted mistakes
12 clips of one LibriSpeech reader each (18–35 s, levelled to −14 LUFS). Each clip is checked three ways: against its true text (anything serious flagged here is a false alarm), against a script with one planted change, and as audio with one planted defect.

| Planted mistake | Caught | Severity given |
|---|---|---|
| script: missing word | 3/3 (100%) | should |
| script: extra word | 3/3 (100%) | should |
| script: changed word | 3/3 (100%) | should |
| script: missing not | 3/3 (100%) | must |
| audio: clipping | 2/2 (100%) | should |
| audio: clicks | 3/4 (75%) | should |
| audio: dropout | 1/2 (50%) | should |
| audio: noise | 2/2 (100%) | should |
| audio: phone | 2/2 (100%) | should |
| audio: too quiet | 1/1 (100%) | should |
| audio: too loud | 1/1 (100%) | should |

False alarms on the true text and clean audio: **5 should/must-fix flags over 12 clips** (23 nice-to-fix notes, mostly “slightly dull”: LibriSpeech is 16 kHz audio). Median clean score 97/100.

<details><summary>What was flagged on clean clips</summary>

- pronunciation: "Titian" sounded off: heard /ən/, expected /tɪʃən/ (/t/ missing, /ɪ/ missing, /ʃ/ missing)
- glitch: click or pop
- glitch: click or pop
- reading: eighteen thirty: could not hear eighteen thirty clearly
- pronunciation: "engenders" sounded off: heard /ɪndʒɛndɝz/, expected /ɛŋɡəndɝz/ (/ŋ/ said as /n/, /ɡ/ said as /dʒ/, /ə/ said as /ɛ/)

</details>

## Pronunciation and number readings (Windows voices, planted)
The two built-in Windows voices read 11 sentences twice: correctly, and with planted mistakes (common mispronunciations given as IPA, years read digit by digit). None of these words or sentences were used while tuning the checks.

| Planted mistake | Caught when wrong | Severity given | Flagged (should/must) when right |
|---|---|---|---|
| mispronounced word (sound check or transcript) | 11/14 (79%) | nice, should | 0/14 (0%) |
| year read digit by digit | 8/8 (100%) | should | 1/8 (12%) |

Other should/must flags on the correctly read clips: 3 (loudness: peaks reach -0.2 dBTP (keep below -1 dBTP to avoid distortion after encoding); reading: 1874: could not hear 1874 clearly; loudness: too quiet: -20.0 LUFS (youtube aims for -14 LUFS); raise it by about 6 dB).

Missed: espresso (david), library (david), library (zira).

## Singing (synthetic songs only)
16 generated songs (a synthetic singer over piano, bass and drums, 120 BPM), 4 clean and 12 with 1–3 planted mistakes. **No real songs are in this benchmark**, and the vocal and music are given as separate tracks, so voice separation isn't tested here. Treat this as a check that the logic works, not as accuracy on real music.

| Planted mistake | Caught |
|---|---|
| note 30–50 cents sharp or flat | 6/8 (75%) |
| note outside the key | 10/10 (100%) |
| line 110–130 ms late | 9/9 (100%) |

Other flags: 0 across 16 songs (0 on the 4 clean songs).

## Speed on a long real recording
JFK's Rice University speech (1962, public domain), 17.7 minutes: the full study (transcript, speakers, emotion, voice, sounds) took **5.1 minutes** the first time (17 s per minute of audio) and 0.4 s when asked again. It found 14 breaks with no words but loud sound (the crowd applauding) and 0 stretches of dead air.

## What these numbers don't say
- The voiceover benchmark plants one clear mistake at a time; real problems can be subtler or overlap.
- LibriSpeech is clean read speech. Noisy, overlapping or accented conversation is harder, especially for counting speakers.
- Emotion and tone are not benchmarked: the good labelled emotion datasets have licences that don't allow redistribution or commercial use.
- Singing is measured on generated songs only (see above).
