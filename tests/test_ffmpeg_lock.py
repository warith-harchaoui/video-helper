"""
The system-wide encode lock comes from ``osh.file_lock`` and needs no ``fcntl``.

``video_helper.main`` imported ``fcntl`` at its top, a POSIX-only module, so
the first use of the library on Windows raised ``ModuleNotFoundError`` while
the package claims "OS Independent". ``osh.file_lock`` takes ``flock`` on
POSIX and ``msvcrt.locking`` on Windows.

Author
------
Warith Harchaoui, Ph.D. — https://linkedin.com/in/warith-harchaoui/
"""

from __future__ import annotations

import subprocess
import sys

import os_helper as osh

import video_helper.main as main_mod

_WITHOUT_FCNTL = """
import sys
sys.modules["fcntl"] = None  # what Windows looks like to an import
import video_helper.main
"""


def test_main_imports_where_fcntl_does_not_exist() -> None:
    """The module loads on a system without ``fcntl``, as on Windows."""
    proc = subprocess.run(
        [sys.executable, "-c", _WITHOUT_FCNTL], capture_output=True, text=True, timeout=300
    )
    assert proc.returncode == 0, proc.stderr


def test_the_encode_lock_excludes_another_holder(tmp_path, monkeypatch) -> None:
    """While one pass holds the lock, a second open of the same file is refused."""
    lock = str(tmp_path / "locks" / "encode.lock")
    monkeypatch.setattr(main_mod, "_FFMPEG_LOCK_PATH", lock)
    with main_mod._ffmpeg_serialize():
        with osh.file_lock(lock) as held:
            assert held is False
    with osh.file_lock(lock) as held:
        assert held is True
