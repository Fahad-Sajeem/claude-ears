from __future__ import annotations

import asyncio
import json

from audio_ears.server import mcp

from .conftest import needs_ffmpeg


def _call(name: str, args: dict) -> dict:
    result = asyncio.run(mcp.call_tool(name, args))
    if result.structured_content is not None:
        data = result.structured_content
        return data.get("result", data)
    return json.loads(result.content[0].text)


def test_server_lists_tools():
    names = {t.name for t in asyncio.run(mcp.list_tools())}
    assert {"media_info", "understand_audio", "study_audio", "validate_audio", "get_transcript",
            "get_tone_timeline",
            "get_sounds"} <= names


@needs_ffmpeg
def test_media_info_tool_on_video(media_dir):
    data = _call("media_info", {"file": str(media_dir / "video_with_audio.mp4")})
    assert data["info"]["kind"] == "video"
    assert data["info"]["has_audio"] is True
    assert data["stats"]["is_silent"] is False


@needs_ffmpeg
def test_media_info_tool_reports_errors(media_dir):
    data = _call("media_info", {"file": str(media_dir / "nope.wav")})
    assert "not found" in data["error"]


def test_tools_are_read_only_and_hide_the_context():
    for t in asyncio.run(mcp.list_tools()):
        assert t.annotations and t.annotations.read_only_hint, t.name
        assert "ctx" not in t.input_schema["properties"], t.name


def test_clean_path_handles_pasted_paths(monkeypatch):
    from audio_ears.server import clean_path

    monkeypatch.setenv("AE_TEST_DIR", "D:/media")
    assert clean_path('  "C:/a b/song.mp3"  ') == "C:/a b/song.mp3"
    assert clean_path("'x.wav'") == "x.wav"
    assert clean_path("$AE_TEST_DIR/x.wav") == "D:/media/x.wav"
    assert not clean_path("~/x.wav").startswith("~")


def test_error_text():
    from audio_ears.server import error_text

    assert error_text(RuntimeError("bad mode")) == "bad mode"
    assert "AUDIO_EARS_DEVICE=cpu" in error_text(RuntimeError("CUDA out of memory. Tried to allocate"))
    assert error_text(KeyError("x")).startswith("KeyError") and "server log" in error_text(KeyError("x"))


def test_failed_call_is_reported_as_an_error(media_dir):
    import pytest
    from mcp.server.mcpserver.exceptions import ToolError

    with pytest.raises(ToolError, match="not found"):
        asyncio.run(mcp.call_tool("validate_audio", {"file": str(media_dir / "nope.wav")}))
    with pytest.raises(ToolError, match="unknown mode"):
        asyncio.run(mcp.call_tool("validate_audio", {"file": str(media_dir / "nope.wav"), "mode": "karaoke"}))


def test_calls_run_one_at_a_time():
    import threading
    import time

    from audio_ears.server import run_tool

    active, peak = [0], [0]
    lock = threading.Lock()

    def work(log):
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        time.sleep(0.2)
        with lock:
            active[0] -= 1
        return "ok"

    async def both():
        import anyio

        results = []
        async with anyio.create_task_group() as tg:
            for _ in range(3):
                tg.start_soon(lambda: _append(results, run_tool(None, work)))
        return results

    async def _append(results, coro):
        results.append(await coro)

    assert asyncio.run(both()) == ["ok", "ok", "ok"] and peak[0] == 1
