"""Atomic checkpoint records for completed audiobook chapters."""

import hashlib
import json
import tempfile
from pathlib import Path

MANIFEST_NAME = ".md2audio-manifest.json"
VERSION = 1


def file_digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def fingerprint(settings: dict) -> str:
    encoded = json.dumps(settings, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class Manifest:
    def __init__(self, directory: Path, *, resume: bool) -> None:
        self.path = directory / MANIFEST_NAME
        self.entries: dict = {}
        if resume:
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                if (
                    isinstance(data, dict)
                    and data.get("version") == VERSION
                    and isinstance(data.get("chapters"), dict)
                ):
                    self.entries = data["chapters"]
            except (FileNotFoundError, UnicodeError, json.JSONDecodeError):
                # Missing or corrupt checkpoints must never cause a skip.
                pass
        else:
            self._save()

    def matches(self, path: Path, key: str) -> bool:
        entry = self.entries.get(path.name)
        if not isinstance(entry, dict) or entry.get("fingerprint") != key:
            return False
        try:
            return (
                path.is_file()
                and path.stat().st_size > 0
                and file_digest(path) == entry.get("sha256")
            )
        except OSError:
            return False

    def record(self, path: Path, key: str) -> None:
        self.entries[path.name] = {"fingerprint": key, "sha256": file_digest(path)}
        self._save()

    def _save(self) -> None:
        with tempfile.TemporaryDirectory(
            prefix=".md-to-audiobook-", dir=self.path.parent
        ) as directory:
            temporary = Path(directory) / self.path.name
            temporary.write_text(
                json.dumps(
                    {"version": VERSION, "chapters": self.entries},
                    indent=2,
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )
            temporary.replace(self.path)
