"""
One probe for every ffprobe reader, one runner for every ffmpeg call.

The probe reads the duration from the video stream, else from the container
(WebM and Matroska keep it on the container only), treats a ``0/0`` frame rate
as unknown, skips an embedded cover picture and names the file when no video
stream exists. The runner always captures ffmpeg's stderr and puts its tail in
the message of an :class:`video_helper.FfmpegError`, a subclass of
``ffmpeg.Error``. The test media come from ffmpeg's lavfi sources.

Usage Example
-------------
>>> #   pytest tests/test_probe_and_ffmpeg_errors.py

Author
------
Warith Harchaoui, Ph.D. -- https://linkedin.com/in/warith-harchaoui/
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import ffmpeg
import os_helper as osh
import pytest

import video_helper as vh
from video_helper import main as main_mod

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


def _encoders() -> str:
    if shutil.which("ffmpeg") is None:
        return ""
    return subprocess.run(
        ["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=30
    ).stdout


def _lavfi(out: Path, *args: str) -> str:
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", *args, str(out)], check=True, timeout=120
    )
    return str(out)


@pytest.fixture(scope="module")
def webm_clip(tmp_path_factory) -> str:
    """One second of VP9 (or VP8) in WebM: the duration sits on the container only."""
    listed = _encoders()
    codec = next((c for c in ("libvpx-vp9", "libvpx") if f" {c} " in listed), None)
    if codec is None:
        pytest.skip("this ffmpeg build has neither libvpx-vp9 nor libvpx")
    out = tmp_path_factory.mktemp("probe") / "t.webm"
    return _lavfi(
        out, "-f", "lavfi", "-i", "testsrc=s=64x48:r=10:d=1", "-c:v", codec, "-b:v", "50k"
    )


@pytest.fixture(scope="module")
def audio_only(tmp_path_factory) -> str:
    """A WAV file with one second of sine: no video stream at all."""
    if shutil.which("ffmpeg") is None:
        pytest.skip("needs ffmpeg")
    out = tmp_path_factory.mktemp("probe") / "tone.wav"
    return _lavfi(out, "-f", "lavfi", "-i", "sine=f=440:d=1")


@pytest.fixture(scope="module")
def mp3_with_cover(tmp_path_factory) -> str:
    """An MP3 whose only video stream is an embedded cover picture."""
    listed = _encoders()
    if " libmp3lame " not in listed or " mjpeg " not in listed:
        pytest.skip("this ffmpeg build lacks libmp3lame or mjpeg")
    out = tmp_path_factory.mktemp("probe") / "song.mp3"
    return _lavfi(
        out,
        "-f",
        "lavfi",
        "-i",
        "sine=f=440:d=1",
        "-f",
        "lavfi",
        "-i",
        "color=c=red:s=16x16:d=0.1",
        "-frames:v",
        "1",
        "-map",
        "0:a",
        "-map",
        "1:v",
        "-c:a",
        "libmp3lame",
        "-c:v",
        "mjpeg",
        "-disposition:v",
        "attached_pic",
    )


# --------------------------------------------------------------------------
# The probe
# --------------------------------------------------------------------------


@needs_ffmpeg
def test_webm_duration_comes_from_the_container(webm_clip) -> None:
    d = vh.video_dimensions(webm_clip)
    assert (d["width"], d["height"]) == (64, 48)
    assert d["duration"] == pytest.approx(1.0, abs=0.15)
    assert d["frame_rate"] == pytest.approx(10.0)
    assert vh.video_duration(webm_clip) == pytest.approx(1.0, abs=0.15)


def _fake_probe(monkeypatch, tmp_path, video_stream: dict) -> str:
    path = tmp_path / "fake.mp4"
    path.write_bytes(b"\0")
    probe = {
        "streams": [
            {"codec_type": "video", "width": 32, "height": 24, "duration": "2.5", **video_stream}
        ],
        "format": {"duration": "2.5"},
    }
    monkeypatch.setattr(main_mod.ffmpeg, "probe", lambda *_a, **_k: probe)
    return str(path)


def test_zero_over_zero_rate_falls_back_on_avg_frame_rate(monkeypatch, tmp_path) -> None:
    path = _fake_probe(monkeypatch, tmp_path, {"r_frame_rate": "0/0", "avg_frame_rate": "25/1"})
    d = vh.video_dimensions(path)
    assert d["frame_rate"] == pytest.approx(25.0)
    assert d["duration"] == pytest.approx(2.5)


def test_unknown_frame_rate_raises_a_clear_error(monkeypatch, tmp_path) -> None:
    path = _fake_probe(monkeypatch, tmp_path, {"r_frame_rate": "0/0", "avg_frame_rate": "0/0"})
    with pytest.raises(ValueError, match="frame rate") as info:
        vh.video_dimensions(path)
    assert path in str(info.value)


@needs_ffmpeg
def test_shrink_probe_names_the_file_without_a_video_stream(audio_only) -> None:
    with pytest.raises(ValueError) as info:
        main_mod._shrink_probe(audio_only)
    assert audio_only in str(info.value)


@needs_ffmpeg
def test_a_cover_picture_is_not_a_video_stream(mp3_with_cover) -> None:
    with pytest.raises(ValueError, match="audio-only") as info:
        vh.video_dimensions(mp3_with_cover)
    assert mp3_with_cover in str(info.value)
    assert vh.is_valid_video_file(mp3_with_cover) is False


# --------------------------------------------------------------------------
# The runner
# --------------------------------------------------------------------------


@needs_ffmpeg
@pytest.mark.parametrize("level", [0, 1])
def test_ffmpeg_failure_carries_its_stderr(audio_only, tmp_path, level) -> None:
    """The message holds ffmpeg's own reason, whether the call ran quiet or not."""
    previous = osh.verbosity()
    osh.verbosity(level)
    try:
        with pytest.raises(ffmpeg.Error) as info:
            vh.black_video(0.2, 32, 24, str(tmp_path / "no-such-dir" / "out.mp4"))
    finally:
        osh.verbosity(previous)
    assert "see stderr output" not in str(info.value)
    assert "No such file or directory" in str(info.value)
    assert isinstance(info.value, vh.FfmpegError)
    assert info.value.stderr  # the attribute ffmpeg.Error callers read is still filled


@needs_ffmpeg
def test_api_returns_ffmpeg_reason(tmp_path) -> None:
    """A bad encoder name reaches ffmpeg, whose refusal reaches the HTTP client."""
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from video_helper.api import app

    clip = _lavfi(
        tmp_path / "talk.mp4",
        "-f",
        "lavfi",
        "-i",
        "testsrc=s=64x48:r=10:d=1",
        "-f",
        "lavfi",
        "-i",
        "sine=f=440:d=1",
        "-pix_fmt",
        "yuv420p",
    )
    with TestClient(app, raise_server_exceptions=False) as client, open(clip, "rb") as fh:
        r = client.post(
            "/extract-audio",
            files={"file": ("talk.mp4", fh, "video/mp4")},
            data={"encoding": "no_such_encoder"},
        )
    assert r.status_code == 502
    detail = r.json()["detail"]
    assert "see stderr output" not in detail
    assert "no_such_encoder" in detail


# --------------------------------------------------------------------------
# The cached reading of the build
# --------------------------------------------------------------------------


def test_build_listings_spawn_ffmpeg_once_with_a_timeout(monkeypatch) -> None:
    calls: list[tuple] = []
    listing = " V....D hevc_videotoolbox  VideoToolbox H.265\n videotoolbox\n libvmaf\n"

    def fake_system(cmd, **kwargs):
        calls.append((tuple(cmd), kwargs.get("timeout"), kwargs.get("log")))
        return {"out": listing, "err": "", "code": 0}

    monkeypatch.setattr(main_mod.osh, "which", lambda name: name)
    monkeypatch.setattr(main_mod.osh, "system", fake_system)
    main_mod._ffmpeg_listing.cache_clear()
    try:
        for _ in range(3):
            main_mod.has_libvmaf()
            main_mod._resolve_hwaccel("auto")
            main_mod.hw_vcodec("libx265", "hevc_videotoolbox")
    finally:
        main_mod._ffmpeg_listing.cache_clear()
    flags = sorted(cmd[-1] for cmd, _, _ in calls)
    assert flags in (["-filters", "-hwaccels"], ["-encoders", "-filters", "-hwaccels"])
    assert all(t is not None and t > 0 for _, t, _ in calls)
    # The probe repeats per flag and per process: it stays out of the log.
    assert all(log is False for _, _, log in calls)
