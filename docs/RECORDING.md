# Recording the demo GIF

A 30–45 second screen recording of Claude Code using Claude Ears, for the top of the README and the LinkedIn post.

## Before recording
1. Run `uv run python scripts/demo.py` once. It builds the demo files in `demo/` and fills the cache, so Claude's answers come back in seconds instead of minutes on camera.
2. Open a **new** Claude Code session (the audio-ears tools only appear in sessions started after registering). Check that `/mcp` lists `audio-ears` as connected.
3. Make the window about 1280×720 with a large font (Ctrl + = a few times). Close notifications and anything personal on screen (other tabs, file names, email).
4. Tool: [ScreenToGif](https://www.screentogif.com/) (free). Record at 15 fps; for LinkedIn, export the same recording as MP4, since LinkedIn plays videos and doesn't animate GIFs.

## Take 1: understand a voiceover check (main GIF, ~40 s)
Type this prompt (replace the folder with where the repo is):

> Check my ad voiceover D:\path\to\Claude-ears\demo\voiceover.wav against the script in demo\voiceover_script.txt. Is it ready to publish?

What should happen: Claude calls `validate_audio` and answers that it is **not ready**:
- the voice says "It does need an internet connection" where the script has "does **not** need" (a must-fix that changes the meaning)
- "40%" instead of "30%"
- "2027" read digit by digit
- "Wednesday" mispronounced
- a click at about 0:06

Stop recording once the answer has finished; speed up the waiting part 2–3× in ScreenToGif's editor.

## Take 2: study a real speech (optional second GIF or LinkedIn video, ~40 s)

> Study how JFK delivers the speech in D:\path\to\Claude-ears\demo\jfk_rice_1962.ogg. Where does the crowd react, and what does he do right before?

What should happen: Claude calls `study_audio` and points at the breaks where the crowd applauds (3:54, 6:18, 8:42 …) and the lines just before them, plus his pacing and pauses before stressed lines.

## Take 3: the podcast (optional)

> Who speaks in demo\podcast.wav and how do they come across? Anything sarcastic or tense?

## Afterwards
- Save the GIF as `docs/demo.gif` (keep it under ~8 MB so GitHub shows it inline: lower the frame rate or crop if needed).
- In README.md, remove the `<!--` and `-->` lines around the `docs/demo.gif` image so it shows.
