# Plan: Claude Ears: an MCP server that lets Claude understand and check any audio

## Context
Claude can't hear. This project gives it "ears": a local MCP server that takes any audio or video file (songs, AI voiceovers, explainer videos, podcasts, lectures, interviews, any real video) and turns it into a short, timestamped text report Claude can read.

It has two jobs:
1. **Understand & study (the core):** give Claude any real video or audio on its own, with nothing to compare against, and it learns what is said, who says it and *how*: tone, emotion, emphasis, pace, pauses, non-speech sounds and music mood. On top of that comes a **study report**: the emotional arc, key moments, how each speaker delivers (pausing, emphasis, energy changes), and the techniques that make it work, so Claude can explain, summarize or learn from the video.
2. **Validate:** check AI-generated voices (speech or singing). With a script or lyrics it catches missing or wrong words, pronunciation and number/acronym errors; without one it still checks pacing, glitches, naturalness, loudness, pitch and timing.

*Comparing a reference against an AI version moves to version 2. It reuses the same analysis, so it's easy to add later.*

**Machine:** Windows 11, GTX 1650 Ti (4 GB VRAM), Python 3.13 + `uv` + ffmpeg 8.1 installed, about 21 GB free.
**Project folder:** the repo root.

## Approach
A `uv` Python project pinned to **Python 3.11** (some audio libraries don't support 3.13 yet; the earlier `uv python install 3.11` folder error is fixed first). It uses CUDA PyTorch with automatic CPU fallback. Models are **loaded one at a time and freed** so everything fits in 4 GB of VRAM. All models are open-source and run locally; nothing is uploaded.

| Job | Tool / model | Output |
|---|---|---|
| Load any audio/video | ffmpeg → 16 kHz + 44.1 kHz WAV | mp3, wav, m4a, flac, mp4, mov… |
| Voice vs. music separation | Demucs `htdemucs` (2-stem) | clean voice for analysis + voice/music balance |
| Speech regions | Silero VAD | speech segments, pauses, dead air |
| Transcript | faster-whisper `large-v3-turbo` (int8), falls back to `medium` → `small` if GPU memory runs out; set with `AUDIO_EARS_WHISPER_MODEL` | words with timestamps, language |
| Who is speaking | SpeechBrain ECAPA voice embeddings + clustering | Speaker A/B…, voice-consistency score |
| Emotion per sentence | emotion2vec+ large (FunASR model license, free use with attribution) | happy / sad / angry / neutral / surprised… + confidence |
| Energy · positivity | estimated from emotion scores + voice vs. the speaker's normal (the non-commercial dimensional model was left out) | 0–1 scales per sentence |
| Pitch & intonation | librosa pYIN at 8 kHz, 20 ms steps | rising/falling, monotone, pitch range |
| Word emphasis | per-word pitch + loudness + duration vs. neighbours | stressed words |
| Pace | words & syllables per minute per section | too fast / too slow |
| Non-speech sounds + music mood | PANNs CNN14 tagger (2 s windows every 0.5 s) + librosa tempo/key (Krumhansl profiles)/energy | laughter, sigh, applause, music… ; "tense / upbeat" |
| Script match | normalized text diff (script vs. transcript) | missing / extra / changed words, meaning-changing errors |
| Numbers & acronyms | number/acronym normalizer + transcript check | "2026" read as "two zero two six" |
| Pronunciation | wav2vec2 phoneme model vs. expected phonemes (g2p) | per-word score, wrong sounds |
| Naturalness | UTMOS (predicts a listener's naturalness rating) | 1–5 score, robotic sections |
| Glitches | clipping, discontinuities, spectral anomalies, low-confidence regions | timestamps of artifacts |
| Loudness & noise | pyloudnorm LUFS, peak, SNR estimate | platform targets (YouTube −14 LUFS) |
| Singing extras | pitch vs. key (or a given MIDI), beat grid (librosa) | off-key notes, rushed/late lines |
| Study report | combines all of the above over time: energy/emotion curve, peaks and turning points, per-speaker delivery profile, topic sections from the transcript | emotional arc, key moments, "how they deliver it" notes |
| Visual view | spectrogram + pitch/emotion timeline PNG | an image Claude can look at |

**Caching:** results are stored per file hash and analysis step in `.cache/`, so repeated questions are instant and only missing steps run.

### Files
- `pyproject.toml`, `README.md`, `.gitignore`
- `src/audio_ears/`
  - `server.py`: FastMCP stdio server (official `mcp` SDK)
  - `cli.py`: `audio-ears-cli` for testing without Claude
  - `pipeline.py`: runs steps on demand, cache, progress, GPU memory handling
  - `io.py` (load/convert), `separate.py`, `vad.py`, `transcribe.py`, `speakers.py`
  - `tone.py` (emotion + dimensions), `prosody.py` (pitch, emphasis, pace, pauses), `events.py` (non-speech + music mood)
  - `validate.py` (script match, numbers/acronyms, levels, glitches), `pronounce.py`, `naturalness.py`, `singing.py`
  - `study.py` (emotional arc, key moments, speaker delivery profiles, sections)
  - `report.py`: short, readable, timestamped text reports (the key part for Claude), `viz.py`
- `tests/`: generated test audio + small fixtures
- `examples/`: sample reports for the README and demo

### MCP tools Claude gets
- `understand_audio(file, detail="summary"|"full")`: transcript + speakers + per-sentence tone/emotion/emphasis + sounds + music mood
- `study_audio(file)`: study report: emotional arc, key moments, how each speaker delivers, sections, what makes it effective
- `validate_audio(file, script=None, mode="speech"|"singing", target="youtube")`: score out of 100 + "must / should / nice to fix" list (script optional)
- `get_transcript(file)`, `get_tone_timeline(file)`, `separate_voice(file)`, `visualize(file, start, end)`

Large outputs are saved under `output/<name>/`; tools return a summary plus file paths so Claude's context stays small.

## Build order (each step ends with something that works)
1. ✅ **Setup:** fix Python 3.11, move the scaffold to the repo root, install dependencies, check GPU, load audio/video.
2. ✅ **Transcript + speakers + pauses:** `understand_audio` gives a basic timestamped transcript.
3. ✅ **Tone & emotion:** emotion per sentence, energy/positivity/confidence, pitch, emphasis, pace.
4. ✅ **Sounds & music:** non-speech events, voice/music separation, music mood.
5. ✅ **Study report:** `study_audio`: emotional arc, key moments, speaker delivery profiles, sections. *(Understanding is complete here and is the first usable milestone.)*
6. ✅ **Validation:** script match, numbers/acronyms, loudness/noise, glitches, naturalness → `validate_audio` with a score.
7. ✅ **Pronunciation:** phoneme-level per-word scores.
8. ✅ **Singing mode:** pitch vs. key, beat timing, style presets (MIDI comparison moved to version 2).
9. ✅ **MCP polish + register with Claude Code:** (registered at user scope) `claude mcp add audio-ears -- uv run --directory <repo> audio-ears` (I'll confirm with you before changing Claude's config).
10. ✅ **Showcase:** README, example reports (examples/), accuracy numbers (benchmarks/RESULTS.md), demo script (scripts/demo.py). The demo GIF is recorded by hand (docs/RECORDING.md).

Version 2 (later): reference vs. AI delivery comparison (`compare_delivery`), chords, melody → MIDI, comparing a song against a MIDI melody, raga/maqam scales, harmonies, parody syllable/beat map, facial expressions from video frames.

## Verification
- **Unit tests (pytest):** generated audio with known answers (tones at known pitch, silence gaps for pauses, a clipped section for glitch detection, known loudness); script-match and number-normalizer tests on fixed text.
- **Text-to-speech fixtures:** make a clip with a free local TTS from a known script, then deliberately alter the script (drop "not", change a number) and check the validator catches each change.
- **Emotion sanity check:** a few short clips with clear emotions (calm vs. excited readings); check that the labels and energy go the right way.
- **Real files:** a real video you have rights to (e.g. your own recording) and an AI voiceover you made; run `uv run audio-ears-cli understand|study|validate …` and check the report against what you hear.
- **MCP:** `claude mcp list` shows `audio-ears` connected; in a new Claude session, "check this voiceover against script.txt" calls `validate_audio` and Claude explains the fixes.
- **Performance:** a 3-minute file on the GPU in under about 2 minutes on the first run and near-instant from cache; the CPU fallback still works.

## Known limits (stated in the README)
- Emotion detection is good but not perfect; sarcasm and subtle feelings are hard (Claude combines tone with the words to judge).
- Singing is harder than speech for transcription, pronunciation and emotion.
- "Correct" pronunciation uses a reference accent (default American English, configurable); an accent isn't an error.
- English first; other languages are partly supported (Whisper and emotion models are multilingual, pronunciation checks are English-only in v1).
- Some models are licensed for non-commercial use only; they are optional and marked.
- The first run downloads about 3–4 GB of models.
