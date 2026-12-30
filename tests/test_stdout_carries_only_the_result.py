"""
``main()`` sends library warnings to stderr and leaves stdout to the result.

No entry point configured logging, so a library warning fell to Python's
last-resort handler, or vanished under a host's handlers, without the name of
the module that raised it. ``main()`` now calls ``osh.init_logging`` at
WARNING on stderr: stdout keeps the JSON a script reads, INFO progress stays
quiet.

Author
------
Warith Harchaoui, Ph.D. — https://linkedin.com/in/warith-harchaoui/
"""

from __future__ import annotations

import logging
import sys

import click
import pytest

import video_helper.cli as cli_module


def test_main_logs_warnings_on_stderr_and_keeps_stdout_clean(monkeypatch, capsys):
    """A warning reaches stderr with its logger name; INFO and stdout stay clean."""

    @click.command()
    def fake() -> None:
        log = logging.getLogger("video_helper.main")
        log.info("progress line")
        log.warning("something odd")
        click.echo('{"ok": true}')

    monkeypatch.setattr(cli_module, "cli", fake)
    monkeypatch.setattr(sys, "argv", ["video-helper"])
    with pytest.raises(SystemExit) as exc:
        cli_module.main()
    assert exc.value.code == 0
    out, err = capsys.readouterr()
    assert out == '{"ok": true}\n'
    assert "video_helper.main" in err
    assert "something odd" in err
    assert "progress line" not in err
