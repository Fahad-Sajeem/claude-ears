# validate_audio on demo/voiceover.wav with script demo/voiceover_script.txt

Exactly what Claude receives from the tool, made by `scripts/demo.py`.

```text
Validation: 45/100 · major problems · English (100%) · 1 speaker · 0:20 long · 42 words · 155 words/min
Script match: 95% of 43 words (2 differences)
Naturalness: 3.9 of 5 (natural) · Loudness: -20.8 LUFS, peak -2.7 dBTP (target youtube: -14 LUFS) · Background: very clean
Numbers and acronyms as spoken: $4.99 → "costs four dollars and ninety nine cents"; 30% → "month."; 3 → "and version three launches in"; 2027 → "launches in two zero two seven"; 14 → "it free for fourteen days"
Pronunciation: 98% word score over 25 words (American English reference, accents accepted) · 1 word sounded off

Must fix (2):
  - 0:03.9  [script] missing: "not" (a negation (not/no/never…) differs, which can flip the meaning)
      script: "…works offline. It does not need an internet connection.…"
  - 0:09.4–0:09.9  [script] "30%" was said as "40" (a number differs)
      script: "…$4.99 a month, 30% less than last…"

Should fix (5):
  - [loudness] too quiet: -20.8 LUFS (youtube aims for -14 LUFS); raise it by about 7 dB
  - 0:06.2  [glitch] click or pop
  - 0:09.4–0:09.9  [reading] 30%: could not hear 30% clearly
  - 0:13.7–0:14.1  [pronunciation] "Wednesday" sounded off: heard /wɛdnɛsdeɪ/, expected /wɛnzdeɪ/ (extra /d/, extra /ɛ/, /z/ said as /s/)
  - 0:16.1–0:17.2  [reading] 2027: read digit by digit ("two zero two seven"), a year is usually said like "twenty twenty-seven"

Words come from a transcriber, which can mishear: where a difference is marked as unclear audio, listen before re-recording.
Sounds are written in IPA. The sound recognizer can mishear too, and a word in the dictionary with two pronunciations (read, live) is accepted either way.
```
