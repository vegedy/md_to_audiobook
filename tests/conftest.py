"""Keep cloud usage accounting isolated from each developer's real database."""

import pytest

from md_to_audiobook import usage


@pytest.fixture(autouse=True)
def usage_path(tmp_path, monkeypatch):
    path = tmp_path / "state" / "usage.sqlite3"
    monkeypatch.setattr(usage, "default_usage_path", lambda: path)
    return path
