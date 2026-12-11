"""Shared pytest setup: no test ever writes to the real logs/ folder.

Every test gets its own temporary event-log folder and empty run metadata,
and both are restored afterwards, so test events cannot leak into
logs/tool_events.jsonl or into another test's run identity.
"""

import pytest

from env import event_logger


@pytest.fixture(autouse=True)
def isolated_event_log(tmp_path, monkeypatch):
    monkeypatch.setattr(event_logger, "LOG_DIR", tmp_path / "event_log")
    monkeypatch.setattr(event_logger, "RUN_METADATA", {
        "run_id": None, "provider": None, "model": None, "repetition": None,
    })
    yield tmp_path / "event_log"
