# Claude Ears

[![tests](https://github.com/Fahad-Sajeem/claude-ears/actions/workflows/tests.yml/badge.svg)](https://github.com/Fahad-Sajeem/claude-ears/actions/workflows/tests.yml) [![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**Give Claude ears.** Claude can read and see, but it can't listen. Claude Ears is a local MCP server that turns any audio or video file into a timestamped report Claude can reason about: what is said, who says it, and **how** it's said (tone, emotion, emphasis, pace, pauses, music and sounds). It also checks voiceovers and songs before you publish them.

Everything runs on your own computer. No audio is uploaded.

<!-- demo GIF: record it with docs/RECORDING.md, save as docs/demo.gif, then remove these comment marks
![Claude Code checking a voiceover with Claude Ears](docs/demo.gif)
-->

## What you can ask Claude
- **Understand:** *"What's said in this meeting recording, and how does each person come across?"* You get the transcript with speakers, the tone of every sentence, stressed words, pauses, music and sounds (laughter, applause…). Claude compares tone with words, so it can spot sarcasm.
- **Study:** *"How does JFK deliver the Moon speech? Where does the crowd react?"* You get the emotional arc, key moments, how each speaker uses pace, pauses and emphasis, and sections. [Example report](examples/jfk_study.md)
- **Check a voiceover:** *"Is my ad read ready to publish? Here's the script."* You get a score out of 100 with must / should / nice-to-fix items: a dropped "not", a changed number, a year read digit by digit, a mispronounced word, clicks, loudness for YouTube or Spotify, and how natural the voice sounds. [Example report](examples/voiceover_validate.md)
- **Check a song:** *"Is the singing in tune and on the beat?"* Held notes are checked in cents, plus wrong notes for the key, lines that drag or rush, and robotic pitch, with rules per style (pop, R&B, rap, jazz, classical…).

## Quick start
You need [uv](https://docs.astral.sh/uv/), [ffmpeg](https://ffmpeg.org/) and [Claude Code](https://claude.com/claude-code); an NVIDIA GPU with 4 GB+ is optional but much faster.
```powershell
git clone https://github.com/Fahad-Sajeem/claude-ears
cd claude-ears
uv sync
claude mcp add --scope user audio-ears -- uv run --directory "$PWD" audio-ears
```
Then start a new Claude Code session and ask about any audio or video file by its path. The first use downloads about 5 GB of models once.

## How well it works
Measured with [`benchmarks/run.py`](benchmarks/run.py) on public data (real voices from LibriSpeech, planted mistakes). Full tables and caveats are in [benchmarks/RESULTS.md](benchmarks/RESULTS.md).

| What | Result |
|---|---|
| Transcription, 10 conversations of real voices | **1.9%** word error rate |
| Planted script mistakes (missing, extra, changed words, a dropped "not") | **12/12** caught; every dropped "not" as must-fix |
| Planted audio defects (clipping, clicks, dropouts, noise, phone sound, loudness) | **12/14** caught |
| False alarms on clean real-voice clips | **5** should/must-fix flags over 12 clips (median score 97/100) |
| Years read digit by digit | **8/8** caught |
| Mispronounced words (Windows voices) | **11/14** caught, 0 false flags on the same words said right |
| Speakers counted right in 2–4 person conversations | **6/10**; 83% of words given to the right person (the weakest part) |
| Speed, GTX 1650 Ti (4 GB) | a 17.7-minute speech fully studied in **5.1 min**; asking again takes 0.4 s |

Singing checks caught 25 of 27 planted mistakes, but only on generated songs; they haven't been measured on real music yet.

## Examples
Real reports, exactly as Claude receives them, made by [`scripts/demo.py`](scripts/demo.py):
- [Study of JFK's 1962 Moon speech](examples/jfk_study.md) (public domain, 17 minutes; it also shows the limits: on this old recording the crowd is heard as "vehicle" and "train", and a few short greetings get their own speaker labels)
- [Understanding the same speech](examples/jfk_understand.md)
- [A two-host podcast intro](examples/podcast_understand.md)
- [A voiceover with planted mistakes, checked against its script](examples/voiceover_validate.md)

## Details

### Requirements
- Windows, macOS or Linux
- [uv](https://docs.astral.sh/uv/) and [ffmpeg](https://ffmpeg.org/) on your PATH
- Optional: an NVIDIA GPU (4 GB+). Without one everything runs on the CPU, more slowly.

### Setup
```powershell
uv sync
```
uv installs Python 3.11 and every dependency into `.venv`.

### Use it in Claude Code
Register the server once (user scope makes it available in every project; replace the folder with where you cloned this repo):
```powershell
claude mcp add --scope user audio-ears -- uv run --directory "D:\path\to\Claude-ears" audio-ears
```
Then check it with `claude mcp list` (it should say `✔ Connected`) and ask Claude about a file, for example:
- *"What's said in C:\Videos\talk.mp4, and how does the speaker come across?"*
- *"Study how this podcast is delivered: D:\pod\ep12.mp3"*
- *"Check my voiceover D:\vo\ad.wav against script.txt for YouTube"*
- *"Is this song in tune? D:\music\demo.mp3 (it's R&B, in A minor)"*

How the server behaves:
- **One analysis at a time.** The models share one GPU, so a second request waits for the first (and then reuses its cached results when it's the same file).
- **Progress while it works.** The first run on a file takes about 1–3 minutes; each step ("Loading Whisper…", "Tracking the sung pitch…") is sent as progress. Later questions about the same file are instant.
- **Errors come back as failed calls** with a plain message (file not found, unknown option, GPU out of memory with what to do). Unexpected errors keep their full details in the server log.
- **Read-only.** The tools only read the file you name; they write only their own cache (`.cache/`) and reports (`output/`).
- Paths can be pasted with quotes or `~`; use absolute paths.

To remove it: `claude mcp remove --scope user audio-ears`.

### Try it from a terminal
```powershell
uv run audio-ears-cli device
uv run audio-ears-cli info "demo\podcast.wav"
```
Example output:
```
File: podcast.wav (audio, 1.5 MB)
Duration: 0:36
Audio: pcm_s16le, mono, 22.05 kHz → converted OK
Level: peak -0.6 dBFS, average -22.4 dBFS
GPU: NVIDIA GeForce GTX 1650 Ti (4.0 GB) ✓
```

### Understand speech
```powershell
uv run audio-ears-cli understand "path\to\video.mp4"
uv run audio-ears-cli transcribe "path\to\video.mp4"
```
Example output:
```
English (100%) · 2 speakers · 0:27 long · 48 words · 211 words/min
Speakers: B 57% (9 s, 4 sentences) · A 43% (7 s, 3 sentences)
Pauses: 4 short (0.5–2 s), 1 long (2–4 s), 1 dead air (4 s+)
[0:00.0–0:01.3] A: Welcome back to the show.
   (pause 0.8 s)
[0:01.8–0:04.5] A: Today we are talking about how sound works.
   (pause 2.0 s)
[0:06.3–0:07.8] B: Thanks for having me.
...
```
Options: `--speakers 2` (if you know the count), `--language ur`, `--refresh` (ignore the cache), `--no-tone` (words only, faster).
Full transcripts are saved in `output/<file name>-<id>/`.

### Tone and emotion
`understand` shows the tone of every sentence; `tone` shows just the tone timeline:
```powershell
uv run audio-ears-cli tone "path\to\video.mp4"
```
```
How each speaker sounds:
  A: mostly neutral 100% · energy medium · positivity 0.52 · 100 Hz, normal · 4.1 syllables/s
  B: mostly happy 86%, neutral 14% · energy medium · positivity 0.80 · 192 Hz, normal · 4.3 syllables/s

[0:06.3–0:07.8] B: *Thanks* for having me.
   → cheerful · happy 0.98 · energy medium · positivity 0.89 · falling end
[0:14.6–0:15.7] A: The weather report says it will rain again this afternoon.
   → animated · neutral 0.68 · energy high · positivity 0.43 · faster than A's usual
```
- **Emotion** (7: angry, disgusted, fearful, happy, neutral, sad, surprised) from [emotion2vec+](https://github.com/ddlBoJack/emotion2vec), which hears the voice only, not the words.
- **Energy** (calm → intense) and **positivity** (unpleasant → pleasant), from the emotion scores plus the voice.
- **Tone words** such as excited, warm, calm, confident, frustrated, nervous, flat / bored, from simple rules combining the above.
- **Voice measurements:** pitch and pitch range (monotone / expressive), rising (question-like) or falling endings, loudness, speed in syllables per second, and *stressed* words.
- **Compared with each speaker's own normal:** louder, quieter, higher, lower, faster, slower.

Claude reads the tone together with the words, so it can catch mismatches such as sarcasm.

### Sounds and music
```powershell
uv run audio-ears-cli sounds "demo\podcast.wav"
```
```
Background: very clean (signal-to-noise about 160 dB)
Music: 0:12 in total, 38% of the speech has music under it
  0:00–0:13 · bright · C major · 110 BPM (medium) · guitar · under speech
  (voice was separated from the music, so the transcript and tone use the clean voice)
Voice vs music: voice 10 dB above the music on average (music a bit loud). Problem spots: 0:02–0:06 a bit loud (9 dB)
Sounds: nothing notable besides speech and music
```
- **Sound events** (laughter, applause, sighs, crying, coughs, whooshes, doors, phones, animals, weather…) from [PANNs CNN14](https://github.com/qiuqiangkong/audioset_tagging_cnn), trained on the 527 sounds of Google's AudioSet.
- **Music** sections with mood, key (major/minor), tempo, instruments and energy trend. Music start/end and sound events also appear inside the `understand` transcript.
- **Voice/music separation** with [Demucs](https://github.com/facebookresearch/demucs) when there is music. The transcript, speakers, pitch and loudness then use the clean voice; emotion uses the original audio, because separation artifacts confuse the emotion model.
- **Voice vs music balance** (is the music too loud under the speech?) and **background noise** (signal-to-noise estimate).

### Study a recording
`study` explains **how** a recording is delivered, to summarize it or learn from it:
```powershell
uv run audio-ears-cli study "demo\jfk_rice_1962.ogg"
```
```
Study report · English (100%) · 4 speakers · 17:40 long · 2234 words · 186 words/min

Emotional arc: energy builds up; mood grows more positive.
  energy ▄▄▅▄▄▅▅▅  (0:02 → 17:31, low ▁ … █ high)
  0:02–2:13  neutral · mostly neutral · energy 0.45 · positivity 0.55 · B, A, C
  2:13–4:25  calm · mostly neutral · energy 0.44 · positivity 0.45 · B
  4:25–6:36  cheerful · mostly neutral · energy 0.51 · positivity 0.45 · B
  6:36–8:47  confident · mostly neutral · energy 0.46 · positivity 0.47 · B
  8:47–10:58  calm · mostly neutral · energy 0.48 · positivity 0.53 · B
  10:58–13:09  confident · mostly neutral · energy 0.50 · positivity 0.60 · B
  13:09–15:20  neutral · mostly neutral · energy 0.51 · positivity 0.47 · B
  15:20–17:31  excited · mostly neutral · energy 0.58 · positivity 0.70 · B, D
  No clear turning points: the tone stays fairly even.

Key moments:
  0:15  mood shift: B neutral → happy (1.00): "scientists, distinguished guests, ladies and gentlemen, I appreciate…"
  0:29  strong emotion: B clearly happy (1.00): "I am delighted to be here, and I'm particularly delighted to be here…"
  3:54  sound break: 9.4 s with no words but loud sound (applause, laughter, music or noise?) before "This country was conquered by those who move forward, and so will spa…"
  5:37  mood shift: B neutral → angry (0.99): "for the eyes of the world now look into space to the moon and to the…"
  6:18  sound break: 7.3 s with no words but loud sound (applause, laughter, music or noise?) before "In short, our leadership in science and industry, our hopes for peace…"
  8:42  sound break: 6.2 s with no words but loud sound (applause, laughter, music or noise?) before "We choose to go to the moon in this decade and do the other things, n…"
  9:13  sound break: 7.5 s with no words but loud sound (applause, laughter, music or noise?) before "It is for these reasons that I regard the decision last year to shift…"
  9:42  mood shift: B neutral → happy (1.00): "for the greatest and most complex exploration in man's history we hav…"
  15:23  mood shift: B sad → happy (1.00): "together with a precision better than the finest watch, carrying all…"
  15:53  strong emotion: B clearly happy (1.00): "and do all this, and do all this, and do it right, and do it first, b…"
  16:40  mood shift: B disgusted → sad (0.99): "And it will be done before the end of this decade."
  17:25  mood shift: B neutral → happy (1.00): "on the most hazardous and dangerous and greatest adventure on which m…"

How each speaker delivers:
  B (100% of talk): 151 words/min, some variation pace · 271 pauses while talking (18.4/min, average 0.8 s, longest 1.7 s)
     stresses 5.2 words per 100; pauses before 30 of 77 stressed lines · normal pitch (208 Hz) · energy medium, dynamic (0.20–0.85)
     50% falling (sure) / 4% rising (question-like) endings · 20 words per sentence · mostly neutral 57%, happy 26%, angry 9%
...
```
- **Emotional arc:** the speech split into equal stretches, each with its tone, main emotion, energy and positivity; a small energy chart; the overall shape (builds up, winds down, rises then falls…) and turning points.
- **Key moments:** energy peak, calmest point, mood shifts and unusual emotions (judged against each speaker's own normal), lines where the voice lifts, long pauses, sound events and music entrances. Their number is capped by length, and a flat recording gets none rather than invented ones.
- **How each speaker delivers:** words per minute and how steady the pace is, pauses while talking (a gap where the speaker changes is turn-taking, not counted), stressed words per 100, pausing before stressed lines, pitch style, energy range, sure (falling) vs question-like (rising) endings, main emotions.
- **Sections** split at long pauses, music, a new speaker taking over, or a lasting change in energy. Claude names the topics from the transcript.
- **Techniques and weak spots** that can be measured, with counts and times (for example "pauses before 4 of 6 stressed lines", dead air, monotone stretches, music too loud).

It needs no extra models: it is built from the same analysis as `understand`, so on a file already analysed it is instant. The full report is saved as `study.txt` and `study.json` in `output/<file name>-<id>/`.

### Check a voiceover
`validate` scores a recording out of 100 and lists what to fix, sorted into **must**, **should** and **nice to fix**. The script is optional:
```powershell
uv run audio-ears-cli validate "voiceover.wav" --script "script.txt" --target youtube
```
Example: a Windows voice checked against a script that differs from what it read (no "not", 15% instead of 12%, an extra "new"). The voice also reads "2027" digit by digit:
```
Validation: 50/100 · needs fixes before publishing · English (100%) · 1 speaker · 0:15 long · 33 words · 163 words/min
Script match: 91% of 33 script words (3 differences)
Naturalness: 3.96 of 5 (natural) · Loudness: -20.0 LUFS, peak -3.6 dBTP (target youtube: -14 LUFS) · Background: very clean
Numbers and acronyms as spoken: 2026 → "In twenty twenty six the team"; NASA → "the team at NASA did not launch."; 15% → "grew by twelve percent"; $450 million → "to four hundred and fifty million dollars"; NASA → "NASAC"; 2027 → "opens in two zero two seven"

Must fix (2):
  - 0:02.4  [script] extra: "not" (a negation (not/no/never…) differs, which can flip the meaning)
      script: "…team at NASA did launch the new probe.…"
  - 0:05.2–0:05.5  [script] "15%" was said as "12" (a number differs)
      script: "…The budget grew by 15% to $450 million.…"

Should fix (4):
  - [loudness] too quiet: -20.0 LUFS (youtube aims for -14 LUFS); raise it by about 6 dB
  - 0:03.1  [script] missing: "new" (a word differs)
      script: "…NASA did launch the new probe. The budget grew…"
  - 0:08.7–0:09.3  [reading] NASA: heard as "NASAC"; could not find NASA in it
  - 0:11.3–0:12.3  [reading] 2027: read digit by digit ("two zero two seven"), a year is usually said like "twenty twenty-seven"
```
- **Script match** (with a script or lyrics): missing, extra and changed words. A dropped or added "not", a changed number or 3+ wrong words in a row are must-fix; filler words and spelling-only differences are nice-to-fix. Contractions, "12%" vs "twelve percent", and "$450 million" vs "four hundred and fifty million dollars" count as the same.
- **Numbers and acronyms:** each one in the script is listened to again with Whisper's digits switched off, so you see how it was actually spoken. It catches a wrong value, a year or amount read digit by digit, a missing "percent", and an acronym read two different ways (English only).
- **Loudness:** integrated LUFS and true peak against the platform: `youtube`, `spotify`, `tiktok`, `instagram` (−14 LUFS), `podcast`, `apple` (−16), `audiobook` (−20), `broadcast` (−23).
- **Noise and glitches:** background noise, clipping, clicks and pops, dropouts (digital silence inside speech), and dull or phone-like sound (missing high frequencies). A click quieter than the voice itself (usually a mouth click) is only a nice-to-fix.
- **Unclear words** (without a script): stretches the transcriber wasn't sure about, often mumbled or garbled audio.
- **Naturalness:** [UTMOS](https://github.com/sarulab-speech/UTMOS22) predicts the 1–5 rating listeners would give the voice, overall and per piece, and flags robotic stretches.
- **Pronunciation** (English): a phoneme recognizer writes down the sounds actually spoken, which are lined up against each word's sounds in the [CMU Pronouncing Dictionary](https://github.com/cmusphinx/cmudict) (American English). Each word gets a score; words that sounded off are listed with the wrong, missing or extra sounds in IPA, e.g. `"Wednesday" sounded off: heard /wɛdnɛsdeɪ/, expected /wɛnzdeɪ/`. This catches what the transcriber can't: it writes the right word even when the voice said it wrong. Accents are accepted (flapped t, dropped r, cot/caught, relaxed unstressed vowels). With a script only words that matched it are checked; numbers and acronyms are left to the reading check, and names not in the dictionary are listed as not checked.

Example: the same Windows voice made to say "Wednesday" with the d sounded and "comfor-TAY-ble". The transcriber still writes both words correctly, so the script matches 100%; the sound check catches them:
```
Pronunciation: 94% word score over 11 words (American English reference, accents accepted) · 2 words sounded off

Should fix (1):
  - 0:00.3  [pronunciation] "Wednesday" sounded off: heard /wɛdnɛsdeɪ/, expected /wɛnzdeɪ/ (extra /d/, extra /ɛ/, /z/ said as /s/)

Nice to fix (2):
  - [loudness] a bit quiet: -19.6 LUFS (youtube aims for -14 LUFS)
  - 0:01.0–0:01.4  [pronunciation] "comfortable" sounded off: heard /kʌmfɔɹɾeɪbəl/, expected /kʌmfɝtəbəl/ (extra /ɔ/, /ə/ said as /eɪ/)
```

Each must-fix costs 15 points, should-fix 5 and nice-to-fix 1, and one kind of check can cost at most 40. The full report is saved as `validation.txt` and `validation.json` in `output/<file name>-<id>/`.

### Check a song
`--mode singing` checks a song (sung by a person or generated). The voice is separated from the music first; lyrics are optional and checked like a script:
```powershell
uv run audio-ears-cli validate "song.mp3" --mode singing --script "lyrics.txt"
uv run audio-ears-cli validate "song.mp3" --mode singing --style rnb --key "A minor"
```
Example: a generated song (a synthetic singer over piano, bass and drums in C major) with three planted mistakes: an F# held over a C chord, a B sung 35 cents sharp, and three notes sung 130 ms late:
```
Singing: treated as pop / ballad (auto: sung (80% held notes)) · key C major (from the music)
96% of 24 held notes in tune · Timing: 118 BPM, voice 36 ms ahead of the beat on average, 1 stretch off the beat · vocal 4 dB above the music

Should fix (1):
  - 0:08.5–0:09.0  [key] held F#4 is outside C major and the music isn't playing it (sounds like a wrong note)

Nice to fix (3):
  - [loudness] a bit quiet: -17.2 LUFS (youtube aims for -14 LUFS)
  - 0:02.5–0:03.0  [pitch] held B4 sharp by 39 cents
  - 0:12.1–0:13.1  [timing] 3 notes in a row come in late by about 118 ms against the beat
```
- **Tuning:** each held note is measured in cents (100 cents = a semitone) against the song's own tuning, so a whole song tuned a little low isn't called flat. Notes about 28+ cents off are worth a look, 40+ should be fixed; a whole performance leaning sharp or flat is also reported.
- **Key:** a held note outside the key is flagged only when the music isn't playing that note at the same moment. A note borrowed from the chord the band is playing is fine. The key is read from the music, or from the voice for a cappella, or you can give it with `--key`.
- **Timing:** note starts are compared with the beat of the backing track. What counts is a stretch of 3+ notes sitting off the singer's **usual** placement, so a laid-back singer who is always a little behind isn't flagged, but a line that drags or rushes is.
- **Voice quality:** pitch snapped to exact notes with no natural movement (robotic or hard autotune), pitch that garbles inside a note (a common AI artifact), very wide vibrato, and a vocal buried under the music or sitting far above it.
- **Lyrics:** missing, extra and changed words, one severity milder than for speech, because sung words are harder to transcribe. Naturalness, pronunciation and number readings are skipped for singing.

**Styles change the rules.** `--style auto` (the default) guesses from the audio and says what it chose ("treated as pop / ballad (auto: sung …)"):

| Style | What's different |
|---|---|
| `pop` | strict tuning and timing (the default for sung music) |
| `rnb` | only notes held 0.4 s+ are judged (runs and riffs aren't), blue notes (♭3, ♭5, ♭7) allowed, looser timing |
| `rock` | a little looser tuning; a vocal sitting lower in the mix is normal |
| `rap` | pitch not judged; syllable timing on a sixteenth-note grid |
| `jazz` | blue notes allowed, swung eighths, loose timing |
| `classical` | wide vibrato allowed, no beat grid (free tempo) |
| `autotune` | strict tuning, robotic pitch is the style and isn't flagged |

Auto picks `rap` when few notes are held, `autotune` when the pitch is snapped, `classical` when there's no steady beat and the vibrato is wide, and `pop` otherwise. For R&B, rock and jazz, say the style.

### Speed and downloads
The first run downloads about 5 GB of models (Whisper turbo 1.6 GB, emotion2vec+ 1.2 GB, phoneme model 1.2 GB, UTMOS 410 MB, PANNs 330 MB, Demucs 80 MB, speaker model 80 MB, pronouncing dictionary 3.5 MB). On a GTX 1650 Ti a fresh 3-minute file takes 1–3 minutes (model loading is most of that; longer with music, because of separation), and a 17.7-minute speech is fully studied in about 5 minutes ([measured](benchmarks/RESULTS.md)). Repeat questions about the same file are instant.
Model start-up can be slower when antivirus software scans the model files as they load.

### MCP tools
| Tool | What Claude gets |
|---|---|
| `media_info` | file type, duration, audio format, loudness, clipping |
| `understand_audio` | language, speakers, talk share, speaking rate, pauses, how each speaker sounds, timed transcript with tone per sentence |
| `study_audio` | emotional arc, key moments, how each speaker delivers, sections, measured techniques and weak spots |
| `validate_audio` | score out of 100 and must / should / nice to fix. Speech: script match, number and acronym readings, pronunciation, naturalness. Singing: lyrics, tuning, key, timing, voice quality, vocal level. Both: loudness, noise, glitches |
| `get_transcript` | transcript with speaker labels, with or without timestamps |
| `get_tone_timeline` | speaker profiles + emotion/tone of every sentence (compact) |
| `get_sounds` | music sections and mood, sound events, background noise, voice/music balance |

### Credits
The code here is MIT licensed (see [LICENSE](LICENSE)). The models are downloaded on first use and keep their own licenses, listed below; in particular the emotion model is under the FunASR Model License, so check it before using this commercially.
- Speech recognition: [Whisper](https://github.com/openai/whisper) via [faster-whisper](https://github.com/SYSTRAN/faster-whisper)
- Speech detection: [Silero VAD](https://github.com/snakers4/silero-vad)
- Speaker fingerprints: [SpeechBrain ECAPA-TDNN](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb)
- Emotion: [emotion2vec+](https://github.com/ddlBoJack/emotion2vec) (Alibaba DAMO Academy), used under the [FunASR Model License](https://github.com/modelscope/FunASR/blob/main/MODEL_LICENSE)
- Sound events: [PANNs CNN14](https://github.com/qiuqiangkong/audioset_tagging_cnn) (MIT; weights CC BY 4.0), labels from [AudioSet](https://research.google.com/audioset/) (CC BY 4.0)
- Voice/music separation: [Demucs htdemucs](https://github.com/facebookresearch/demucs) (MIT)
- Naturalness: [UTMOS22](https://github.com/sarulab-speech/UTMOS22) (SaruLab, University of Tokyo, MIT), TorchScript export [balacoon/utmos](https://huggingface.co/balacoon/utmos) (MIT)
- Phonemes: [wav2vec2-lv-60-espeak-cv-ft](https://huggingface.co/facebook/wav2vec2-lv-60-espeak-cv-ft) (Meta AI, Apache-2.0), run with torchaudio's wav2vec2; expected sounds from the [CMU Pronouncing Dictionary](https://github.com/cmusphinx/cmudict) (BSD-2-Clause)

### Known limits
- Counting speakers is the hardest part. In benchmark conversations of 2 people the count was always right, but with 3–4 people of similar voices it is sometimes off by one (two people merged, or one person split). Telling Claude the number (`num_speakers`) fixes the count.
- Glitch checks miss some cases: a click inside a loud word (the check needs quiet on both sides of a click) and a dropout right at the start or end of a word, where voice detection hasn't yet marked speech. In the benchmark 3 of 4 planted clicks and 1 of 2 dropouts were caught.
- Pauses are found by voice detection, then measured: a long break that is nearly as loud as the voice is reported as "no words but loud sound" (applause, laughter, music or noise) instead of dead air. The sound recognizer itself doesn't recognise applause on old or low-quality recordings (on the 1962 JFK speech it heard "vehicle" and "train"), so Claude is told what is certain: something loud, with no words.
- Emotion models are right most of the time on clear speech, not always. Narration and AI voices sometimes get odd labels (for example "disgusted" on an enthusiastic narrator). Treat a single sentence's label as a hint and the pattern over many sentences as more reliable.
- Very quiet sounds under loud speech or music can be missed; sound labels are AudioSet's and sometimes approximate (a glass clink may be tagged "doorbell").
- Music key and tempo need a few seconds of steady music; short stingers get mood and instruments only.
- Validation compares the script with a transcript, and the transcriber can mishear. Differences on words it wasn't sure about are marked so you can listen first. Acronyms spelled letter by letter are sometimes written oddly by Whisper ("NASAC"), which shows up as "could not find".
- Naturalness was learned from English speech; noise, music and phone-quality audio also lower it, so read it together with the noise check.
- Singing mode assumes Western 12-note music and one lead voice. Harmonies, duets and choirs confuse the pitch tracker, and raga or maqam scales (notes between Western semitones, glides) are not supported yet. Its thresholds follow common music practice and haven't been tuned on a set of real songs yet; the automated tests use generated songs (the voice separation model doesn't recognise a synthetic singer, so those tests feed it the vocal and backing directly). Timing differences of more than half a grid step (125 ms for eighths at 120 BPM) can't be told apart from being early for the next step.
- Pronunciation uses an American English reference and is checked for English only. The sound recognizer can mishear too, more often in fast casual speech or over music, so it never raises a must-fix. Words with two dictionary pronunciations (read, live, lead) are accepted either way, so a heteronym said in the wrong sense isn't caught.

## Run the tests
```powershell
uv run pytest                 # everything (about 10 minutes; the model tests take most of it)
uv run pytest -m "not models" # quick tests only, no AI models
```
The model tests create a two-person conversation with the built-in Windows voices.

## Settings (environment variables)
| Variable | Meaning |
|---|---|
| `AUDIO_EARS_DEVICE=cpu` | Don't use the GPU |
| `AUDIO_EARS_EMOTION_MODEL` | Emotion model: `emotion2vec/emotion2vec_plus_large` (default) or `emotion2vec/emotion2vec_plus_base` (smaller, faster) |
| `AUDIO_EARS_UTMOS_REPO` | Hugging Face repo of the UTMOS TorchScript model (default `balacoon/utmos`) |
| `AUDIO_EARS_PHONEME_REPO`, `AUDIO_EARS_PHONEME_REVISION` | Phoneme model repo and pinned commit (default `facebook/wav2vec2-lv-60-espeak-cv-ft` at its safetensors commit) |
| `AUDIO_EARS_WHISPER_MODEL` | Whisper model: `large-v3-turbo` (default on GPU), `medium`, `small` (default on CPU), `base`, `tiny` |
| `AUDIO_EARS_CACHE` | Where converted audio and results are cached (default `.cache/`) |
| `AUDIO_EARS_FFMPEG_DIR` | Folder with ffmpeg/ffprobe if they aren't on PATH |
