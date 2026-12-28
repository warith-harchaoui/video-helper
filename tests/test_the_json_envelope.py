"""
Every JSON the CLI prints is one envelope, and ``validate`` answers like grep.

The suite settled the contract on 2026-12-28 (see
:mod:`video_helper.envelope`). ``dimensions``, ``shrink`` and
``extract-frames`` print ``{"ok", "data", "error"}``. ``validate`` exits 0
for a readable video, 1 for one that is not and 2 when the probe itself
failed: an agent used to read "not a video" and "ffprobe is missing" from the
same exit 1. Nothing here runs ffmpeg.
"""

from __future__ import annotations

import json

import pytest
from click.testing import CliRunner

import video_helper.cli as cli_module
from video_helper.cli import cli


def _returning(value):
    return lambda *_args, **_kwargs: value


def _raising(exc: BaseException):
    def call(*_args, **_kwargs):
        raise exc

    return call


def test_dimensions_is_wrapped(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"")
    monkeypatch.setattr(cli_module, "video_dimensions", _returning({"width": 640}))
    result = CliRunner().invoke(cli, ["dimensions", str(clip)])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {"ok": True, "data": {"width": 640}, "error": None}


def test_a_failure_is_a_failed_envelope(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"")
    monkeypatch.setattr(cli_module, "video_dimensions", _raising(RuntimeError("ffprobe failed")))
    result = CliRunner().invoke(cli, ["dimensions", str(clip)])
    assert result.exit_code == 1
    assert json.loads(result.stdout) == {
        "ok": False,
        "data": None,
        "error": {"type": "RuntimeError", "message": "ffprobe failed"},
    }


@pytest.mark.parametrize(("answer", "code", "said"), [(True, 0, "true"), (False, 1, "false")])
def test_validate_says_yes_or_no(
    monkeypatch: pytest.MonkeyPatch, tmp_path, answer: bool, code: int, said: str
) -> None:
    monkeypatch.setattr(cli_module, "is_valid_video_file", _returning(answer))
    result = CliRunner().invoke(cli, ["validate", str(tmp_path / "clip.mp4")])
    assert (result.exit_code, result.stdout.strip()) == (code, said)


def test_a_failed_probe_exits_2(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setattr(cli_module, "is_valid_video_file", _raising(OSError("no ffprobe")))
    result = CliRunner().invoke(cli, ["validate", str(tmp_path / "clip.mp4")])
    assert result.exit_code == 2
    assert result.stdout == ""
