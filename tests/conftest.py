"""
Shared test fixtures.

``main()`` configures the root logger through ``osh.init_logging``, and that
handler stays bound to the stream pytest captured for one test. The fixture
below puts the root logger back after every test, so a later test never
writes to a closed capture stream.

Author
------
Warith Harchaoui, Ph.D. — https://linkedin.com/in/warith-harchaoui/
"""

from __future__ import annotations

import logging
from collections.abc import Iterator

import pytest


@pytest.fixture(autouse=True)
def _restore_root_logging() -> Iterator[None]:
    """Give back the root logger's handlers and level after each test."""
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    yield
    root.handlers[:] = handlers
    root.setLevel(level)
    logging.captureWarnings(False)
