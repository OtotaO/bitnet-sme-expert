"""Gate for the eval tests: they call a real model."""

from __future__ import annotations

import os

import pytest


def pytest_collection_modifyitems(config, items) -> None:
    """Skip eval tests unless ``RUN_EVAL=1`` is set (they require an LM)."""
    if os.environ.get("RUN_EVAL") == "1":
        return
    skip = pytest.mark.skip(reason="Eval tests require an LM; set RUN_EVAL=1 to run.")
    for item in items:
        if "tests/eval/" in str(item.fspath):
            item.add_marker(skip)
