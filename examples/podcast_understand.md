# understand_audio on demo/podcast.wav

Exactly what Claude receives from the tool, made by `scripts/demo.py`.

```text
English (100%) · 2 speakers · 0:36 long · 69 words · 198 words/min
Speakers: A 59% (13 s, 6 sentences) · B 41% (9 s, 6 sentences)
Pauses: 11 short (0.5–2 s), 0 long (2–4 s), 0 dead air (4 s+); 1.1 s silence at the end

Background: very clean (signal-to-noise about 160 dB)
Music: 0:12 in total, 38% of the speech has music under it
  0:00–0:13 · bright · C major · 110 BPM (medium) · guitar · under speech
  (voice was separated from the music, so the transcript and tone use the clean voice)
Voice vs music: voice 10 dB above the music on average (music a bit loud). Problem spots: 0:02–0:06 a bit loud (9 dB)
Sounds: nothing notable besides speech and music

How each speaker sounds:
  A: mostly neutral 60%, happy 40% · energy medium · positivity 0.62 · 181 Hz, normal · 3.7 syllables/s
  B: mostly neutral 38%, happy 32%, sad 29% · energy medium · positivity 0.58 · 94 Hz, monotone · 4.1 syllables/s

Tone per sentence (from the voice only; *word* = stressed). Energy: calm→intense; positivity 0 = unpleasant, 1 = pleasant.

[0:00.0–0:01.5] A: Welcome back to signal and noise.
   → animated · neutral 1.00 · energy high · positivity 0.50 · falling end · louder, higher, faster than A's usual
   during: ♪ music starts: bright, guitar
[0:02.0–0:06.1] A: I'm so *glad* you're here because today's episode is a big one  (pause inside: 0.7 s)
   → excited · happy 1.00 · energy high · positivity 0.90 · falling end · louder than A's usual
   (pause 1.3 s)
[0:07.5–0:09.5] B: Thanks, it's great to be here.
   → cheerful · happy 1.00 · energy medium · positivity 0.90 · lower, slower than B's usual
   (pause 1.5 s)
[0:10.9–0:13.7] B: Honestly, I almost didn't make it.
   → flat / tired · sad 0.97 · energy low · positivity 0.16 · monotone pitch
   during: ♪ music ends
   (pause 0.9 s)
[0:14.4–0:16.2] B: The *trains* were a mess this morning.
   → confident · neutral 0.99 · energy medium · positivity 0.50 · expressive pitch · falling end · louder than B's usual
   (pause 1.3 s)
[0:17.5–0:18.6] A: Wait, really?
   → cheerful · happy 1.00 · energy medium · positivity 0.90 · falling end · quieter, higher than A's usual
[0:19.2–0:19.9] A: Again?  (pause inside: 0.7 s)
   → calm · neutral 1.00 (short, low confidence) · energy low · positivity 0.50 · quieter than A's usual
   (pause 1.3 s)
[0:21.3–0:22.3] B: third *time* this week
   → cheerful · happy 0.72 · energy medium · positivity 0.77 · monotone pitch
   (pause 1.9 s)
[0:24.1–0:24.8] B: Anyway,
   → calm · neutral 0.68 (short, low confidence) · energy low · positivity 0.62 · quieter than B's usual
   (pause 0.9 s)
[0:26.0–0:27.1] B: let's talk about sleep.
   → calm · neutral 1.00 · energy low · positivity 0.50 · quieter than B's usual
   (pause 1.3 s)
[0:29.2–0:29.7] A: Right.  (pause inside: 0.7 s)
   → calm · neutral 0.83 (short, low confidence) · energy low · positivity 0.44 · quieter, slower than A's usual
[0:29.7–0:35.1] A: So the *question* we got from so many of you is simple, how much *sleep* do we actually need?
   → animated · neutral 1.00 · energy high · positivity 0.50 · falling end · louder, faster than A's usual
```
