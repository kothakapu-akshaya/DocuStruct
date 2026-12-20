"""Bounded upload reading so oversized multipart files are not loaded whole."""

from __future__ import annotations

from typing import Protocol

from app.services.ingestion.limits import UPLOAD_READ_CHUNK_BYTES
from app.services.ingestion.types import DocumentError


class _ReadableUpload(Protocol):
    async def read(self, size: int = ...) -> bytes: ...


async def read_upload_bounded(
    upload: _ReadableUpload, *, max_bytes: int, chunk_size: int = UPLOAD_READ_CHUNK_BYTES
) -> bytes:
    """Read an upload in chunks, failing once ``max_bytes`` would be exceeded.

    Raises :class:`DocumentError` before buffering more than ``max_bytes`` of
    request body in memory.
    """

    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(chunk_size)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise DocumentError(
                f"file size exceeds limit of {max_bytes} bytes"
            )
        chunks.append(chunk)
    return b"".join(chunks)


__all__ = ["read_upload_bounded"]
