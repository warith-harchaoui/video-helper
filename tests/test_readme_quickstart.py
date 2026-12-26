"""Run the README / LISEZMOI quick start, as a newcomer pasting it would.

The DX review of 2026-12-21 pasted the quick start into an empty folder: there
was no ``example.mp4`` to read, then the conversion died on a ``video_tests/``
folder nobody had created. This test replays every block of the section in
order, shell blocks through ``bash``, Python blocks in one namespace, inside a
fresh directory, so a step that only works on the author's machine fails here.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parent.parent
_SECTIONS = {"README.md": "## Quick start", "LISEZMOI.md": "## Prise en main rapide"}

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


def _blocks(name: str) -> list[tuple[str, str]]:
    text = (_ROOT / name).read_text(encoding="utf-8")
    start = text.index(_SECTIONS[name])
    end = text.index("\n## ", start + 1)
    return re.findall(r"```(bash|python)\n(.*?)```", text[start:end], flags=re.S)


@pytest.mark.parametrize("name", sorted(_SECTIONS))
def test_quickstart_runs_in_an_empty_folder(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    blocks = _blocks(name)
    assert [lang for lang, _ in blocks].count("bash") >= 2, f"{name}: setup blocks missing"
    monkeypatch.chdir(tmp_path)
    namespace: dict[str, object] = {"__name__": "quickstart"}
    for lang, code in blocks:
        if lang == "bash":
            subprocess.run(["bash", "-euc", code], check=True, timeout=300)
        else:
            exec(compile(code, name, "exec"), namespace)
    assert namespace["details"] == {
        "width": 1920,
        "height": 1080,
        "duration": 10.0,
        "frame_rate": 30.0,
        "has_sound": True,
    }
    assert (tmp_path / "video_tests" / "example_converted.mp4").is_file()
    assert "#ffcc00" in (tmp_path / "subtitles.css").read_text(encoding="utf-8").lower()
