"""Keep the original uploaded files on disk, named by content hash."""

import hashlib
import os
import tempfile
from pathlib import Path

from app.services.errors import IngestionError


class FileStore:
    """Original files in one folder, readable only by the owner."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def _path(self, content_hash: str) -> Path:
        return self.root / content_hash

    def save(self, content_hash: str, data: bytes) -> None:
        """Write atomically, so a half-written file is never left behind."""
        self.root.mkdir(parents=True, exist_ok=True)
        handle, temporary = tempfile.mkstemp(dir=self.root, suffix=".tmp")
        try:
            with os.fdopen(handle, "wb") as file:
                file.write(data)
            os.replace(temporary, self._path(content_hash))
        finally:
            Path(temporary).unlink(missing_ok=True)

    def read(self, content_hash: str) -> bytes | None:
        """Return the file, or None when it is missing."""
        try:
            data = self._path(content_hash).read_bytes()
        except FileNotFoundError:
            return None
        if hashlib.sha256(data).hexdigest() != content_hash:
            raise IngestionError("The stored file is damaged.")
        return data

    def delete(self, content_hash: str) -> None:
        """Remove the file if it exists."""
        self._path(content_hash).unlink(missing_ok=True)
