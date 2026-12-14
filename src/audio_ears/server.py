"""MCP server: the tools Claude calls. Runs over stdio:

    uv run audio-ears
"""

from __future__ import annotations

import contextlib
import os
import sys
import threading
import traceback
from typing import Callable

import anyio
import anyio.from_thread
import anyio.to_thread
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from . import __version__
from .device import get_device
from .media import MediaError, SPEECH_SR, audio_stats, load_audio, prepare

mcp = MCPServer(
    "audio-ears",
    title="Claude Ears",
    version=__version__,
    instructions=(
        "Gives you ears: use these tools whenever the user shares an audio or video file "
        "(path on this computer) and wants it understood, studied or checked. "
        "Start with understand_audio; use study_audio to learn how a recording is "
        "delivered (emotional arc, key moments, each speaker's style, sections), and "
        "validate_audio to check a voiceover or a song (mode=\"singing\"), optionally against its script or lyrics. "
        "Pass absolute file paths. The first run on a file takes about 1–3 minutes "
        "(longer for long files or songs; progress is reported), later calls on the "
        "same file are instant. Every report ends with the path of a saved full version."
    ),
)


# Tools only read the given file; they write nothing but their own cache and report files.
READ_ONLY = ToolAnnotations(readOnlyHint=True, idempotentHint=True, openWorldHint=False)

# One analysis at a time: the models share one small GPU, and a second call on the same
# file can then reuse the first one's cached results.
_work = threading.Lock()


@contextlib.contextmanager
def _quiet_stdout():
    """Libraries sometimes print to stdout, which would corrupt the MCP stream."""
    with contextlib.redirect_stdout(sys.stderr):
        yield


def clean_path(file: str) -> str:
    """Paths as people paste them: surrounding quotes, ~, %VARS%/$VARS."""
    f = file.strip().strip('"').strip("'").strip()
    return os.path.expandvars(os.path.expanduser(f))


def error_text(exc: BaseException) -> str:
    text = str(exc).strip() or type(exc).__name__
    if "out of memory" in text.lower():
        return ("The GPU ran out of memory. Close other programs using the GPU and try again, "
                "or set AUDIO_EARS_DEVICE=cpu for the audio-ears server (slower).")
    if isinstance(exc, (MediaError, RuntimeError, OSError, ValueError)):
        return text
    traceback.print_exc(file=sys.stderr)
    return f"{type(exc).__name__}: {text} (details are in the audio-ears server log)"


async def run_tool(ctx: Context | None, work: Callable[[Callable[[str], None]], str]) -> str:
    """Run a slow analysis in a worker thread, one at a time, sending its progress
    messages to the client (Claude shows them while it waits), and turn any failure
    into a short error message instead of a crash."""
    step = [0]

    def log(msg: str) -> None:
        print(msg, file=sys.stderr, flush=True)
        step[0] += 1
        if ctx is not None:
            try:
                anyio.from_thread.run(ctx.report_progress, step[0], None, msg)
            except Exception:
                pass

    def job() -> str:
        if not _work.acquire(blocking=False):
            log("Waiting for another audio analysis to finish…")
            _work.acquire()
        try:
            with _quiet_stdout():
                return work(log)
        finally:
            _work.release()

    try:
        return await anyio.to_thread.run_sync(job)
    except BaseException as exc:  # noqa: BLE001 - every failure becomes a readable answer
        if isinstance(exc, (KeyboardInterrupt, SystemExit, anyio.get_cancelled_exc_class())):
            raise
        raise ToolError(error_text(exc)) from None  # reaches Claude as a failed call with this message


@mcp.tool(annotations=READ_ONLY)
def media_info(file: str) -> dict:
    """Open an audio or video file and report its basics: audio or video, duration,
    audio format, loudness, clipping, and whether the GPU is available.

    Args:
        file: absolute path to an audio or video file (mp3, wav, m4a, flac, mp4, mov, ...).
    """
    try:
        with _work, _quiet_stdout():
            prepared = prepare(clean_path(file))
            stats = audio_stats(load_audio(prepared.speech_wav, sr=SPEECH_SR), SPEECH_SR)
    except Exception as exc:  # noqa: BLE001
        return {"error": error_text(exc)}
    return {**prepared.to_dict(), "stats": stats, "device": get_device().to_dict()}


@mcp.tool(annotations=READ_ONLY)
async def understand_audio(file: str, num_speakers: int | None = None, language: str | None = None,
                           include_tone: bool = True, max_chars: int = 16000, ctx: Context | None = None) -> str:
    """Listen to an audio or video file and report what is said, who says it, when, and
    HOW it is said: language, speakers and their share of talk time, speaking rate,
    pauses and dead air, background music (mood, key, tempo) and sound events such as
    laughter or applause, how each speaker generally sounds, and a timestamped transcript
    where every sentence has its tone (emotion with confidence, energy, positivity,
    pitch style, rising/falling ending, louder/faster/etc. than that speaker's usual)
    and stressed words marked *like this*.

    The tone comes from the sound of the voice only. Compare it with the words yourself:
    a mismatch (e.g. positive words, annoyed tone) can mean sarcasm.

    Args:
        file: absolute path to an audio or video file.
        num_speakers: set if you know how many people speak; otherwise detected.
        language: language code such as "en" or "ur"; otherwise detected.
        include_tone: set False for a faster words-only report.
        max_chars: length limit; the full report is saved to a file.
    """
    from .pipeline import analyze_speech, analyze_tone, save_transcript_files
    from .report import understanding_report

    def work(log):
        run = analyze_tone if include_tone else analyze_speech
        a = run(clean_path(file), num_speakers=num_speakers, language=language, log=log)
        files = save_transcript_files(a)
        return understanding_report(a, max_chars=max_chars, full_path=files["timed"])

    return await run_tool(ctx, work)


@mcp.tool(annotations=READ_ONLY)
async def study_audio(file: str, num_speakers: int | None = None, language: str | None = None,
                      max_chars: int = 12000, ctx: Context | None = None) -> str:
    """Study HOW an audio or video file is delivered, to explain, summarize or learn from it:
    - emotional arc: energy and mood over time (with a small energy chart), turning points
    - key moments with times: energy peak, calmest point, mood shifts, strong emotions,
      voice lifts, long pauses, laughter/applause and other sounds, music entrances
    - how each speaker delivers: pace and how much it varies, pauses while talking,
      stressed words, pausing before stressed lines, pitch style, energy range,
      sure (falling) vs question-like (rising) endings, main emotions
    - sections split at pauses, music, a new speaker or a lasting change in energy
      (name their topics yourself from the transcript)
    - measured delivery techniques and weak spots (dead air, monotone, music too loud)

    Everything is measured from the sound; use understand_audio for the words, then
    combine both to explain what makes the delivery work.

    Args:
        file: absolute path to an audio or video file.
        num_speakers: set if you know how many people speak; otherwise detected.
        language: language code such as "en" or "ur"; otherwise detected.
        max_chars: length limit; the full report is saved to a file.
    """
    from .pipeline import analyze_study, save_study_files
    from .report import study_report

    def work(log):
        a, st = analyze_study(clean_path(file), num_speakers=num_speakers, language=language, log=log)
        files = save_study_files(a, st)
        return study_report(a, st, max_chars=max_chars, full_path=files["text"])

    return await run_tool(ctx, work)


@mcp.tool(annotations=READ_ONLY)
async def validate_audio(file: str, script: str | None = None, mode: str = "speech", target: str = "youtube",
                         num_speakers: int | None = None, language: str | None = None,
                         style: str = "auto", key: str | None = None, max_chars: int = 12000,
                         ctx: Context | None = None) -> str:
    """Check a voiceover, a song or any recording before publishing. Returns a score out of 100,
    a verdict, and a Must fix / Should fix / Nice to fix list with timestamps.

    With a script (or lyrics): missing, extra and changed words, ranked by meaning (a
    dropped "not" or a changed number is a must-fix), and how each number and acronym
    in the script was actually spoken (e.g. "2026" read digit by digit).
    Always: loudness vs the target platform (LUFS, true peak), background noise,
    clipping, clicks, dropouts, dull/phone-like sound, unclear words, naturalness
    (UTMOS, 1–5; robotic stretches) and pronunciation (English): each word's sounds vs
    an American English dictionary, listing words that sounded off with the wrong,
    missing or extra sounds in IPA. Accents are accepted; names not in the dictionary
    are listed as not checked.
    Singing (mode="singing"): the voice is separated from the music, then held notes
    are checked for tuning (cents sharp/flat against the song's own tuning), notes
    outside the key that the music isn't playing, line timing against the beat
    (compared with the singer's usual placement, so a laid-back style isn't flagged),
    robotic/garbled pitch, very wide vibrato and the vocal level against the music.
    The style changes the rules (R&B allows blue notes and runs, rap skips pitch,
    classical skips the beat grid); "auto" guesses it and the report says what it chose.
    Lyrics are checked like a script, one severity milder; naturalness and pronunciation
    are skipped for singing.

    Args:
        file: absolute path to an audio or video file.
        script: the text that should be spoken, or a path to a .txt file with it. Optional.
        mode: "speech" or "singing".
        target: loudness target: youtube, spotify, tiktok, instagram (-14 LUFS), podcast,
            apple (-16), audiobook (-20), broadcast (-23).
        num_speakers: set if you know how many people speak; otherwise detected.
        language: language code such as "en"; otherwise detected. Number and acronym
            readings and pronunciation are checked for English only.
        style: singing only: auto, pop, rnb, rock, rap, jazz, classical, autotune.
        key: singing only: the song's key if you know it, e.g. "A minor"; otherwise
            read from the music.
        max_chars: length limit; the full report is saved to a file.
    """
    from .pipeline import analyze_validation, save_validation_files
    from .report import validation_report

    def work(log):
        a, r = analyze_validation(clean_path(file), script=script, mode=mode, target=target,
                                  num_speakers=num_speakers, language=language, style=style, key=key, log=log)
        files = save_validation_files(a, r)
        return validation_report(a, r, max_chars=max_chars, full_path=files["text"])

    return await run_tool(ctx, work)


@mcp.tool(annotations=READ_ONLY)
async def get_transcript(file: str, num_speakers: int | None = None, language: str | None = None,
                         timestamps: bool = True, max_chars: int = 40000, ctx: Context | None = None) -> str:
    """Transcript of an audio or video file with speaker labels, with or without timestamps.

    Args:
        file: absolute path to an audio or video file.
        num_speakers: set if you know how many people speak; otherwise detected.
        language: language code such as "en"; otherwise detected.
        timestamps: include [start–end] times and pauses on every line.
        max_chars: length limit; the full transcript is always saved to a file.
    """
    from .pipeline import analyze_speech, save_transcript_files
    from .report import plain_transcript, transcript_text

    def work(log):
        a = analyze_speech(clean_path(file), num_speakers=num_speakers, language=language, log=log)
        files = save_transcript_files(a)
        if not a["sentences"]:
            return "No speech was detected in this file."
        if timestamps:
            text, cut = transcript_text(a, max_chars=max_chars)
        else:
            full = plain_transcript(a)
            text, cut = full[:max_chars], len(full) > max_chars
        if cut:
            text += f"\n[…shortened. Full transcript: {files['timed'] if timestamps else files['plain']}]"
        return text

    return await run_tool(ctx, work)


@mcp.tool(annotations=READ_ONLY)
async def get_tone_timeline(file: str, num_speakers: int | None = None, language: str | None = None,
                            max_chars: int = 16000, ctx: Context | None = None) -> str:
    """Emotion and tone of every sentence in an audio or video file, plus a profile of
    how each speaker generally sounds (main emotions, energy, pitch style, speed).
    Shorter than understand_audio: each sentence's text is cut to 70 characters.

    Args:
        file: absolute path to an audio or video file.
        num_speakers: set if you know how many people speak; otherwise detected.
        language: language code such as "en"; otherwise detected.
        max_chars: length limit.
    """
    from .pipeline import analyze_tone
    from .report import tone_timeline

    def work(log):
        a = analyze_tone(clean_path(file), num_speakers=num_speakers, language=language, log=log)
        return tone_timeline(a, max_chars=max_chars)

    return await run_tool(ctx, work)


@mcp.tool(annotations=READ_ONLY)
async def get_sounds(file: str, ctx: Context | None = None) -> str:
    """Everything in an audio or video file besides the words: where music plays and how
    it feels (mood, key, tempo, instruments, energy), sound events with times (laughter,
    applause, sighs, whooshes, doors, phones, …), background noise level, and whether
    music is too loud under the voice.

    Args:
        file: absolute path to an audio or video file.
    """
    from .pipeline import analyze_sounds
    from .report import sounds_lines

    def work(log):
        return "\n".join(sounds_lines(analyze_sounds(clean_path(file), log=log)))

    return await run_tool(ctx, work)


def _quiet_logs() -> None:
    """Keep the server log readable: UTF-8, and no line per model-hub HTTP request."""
    import logging
    import warnings

    for category in (FutureWarning, DeprecationWarning, UserWarning):  # library notices, not problems
        warnings.filterwarnings("ignore", category=category)
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    # Libraries set their own logger levels, so filter where lines are written instead.
    # Our own progress messages go straight to stderr and are not affected.
    for handler in logging.getLogger().handlers:
        handler.setLevel(logging.WARNING)


def main() -> None:
    _quiet_logs()
    mcp.run()


if __name__ == "__main__":
    main()
