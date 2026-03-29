"""In-memory document chunk storage.

Provides a dictionary-backed chunk store for development and demonstration.
In production, replace with a persistent store (PostgreSQL, Redis, etc.).

All operations are thread-safe for read access. Write operations should be
serialized by the caller in concurrent environments.
"""

from typing import Any


class ChunkStore:
    """In-memory store for document chunks.

    Uses a dictionary keyed by chunk ID for O(1) lookups. Supports
    basic metadata filtering for secondary access patterns.

    Attributes:
        _chunks: Internal dictionary mapping chunk IDs to chunk data.

    Complexity:
        - store_chunk: O(1) amortized insertion.
        - get_chunk_by_id: O(1) lookup.
        - get_chunks_by_metadata: O(n) scan where n = total chunks.
        - get_all_chunks: O(n) copy.
    """

    def __init__(self) -> None:
        """Initialize an empty chunk store.

        Complexity:
            O(1) — creates an empty dictionary.
        """
        self._chunks: dict[str, dict[str, Any]] = {}

    def store_chunk(
        self,
        chunk_id: str,
        text: str,
        metadata: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Store a document chunk in the store.

        If a chunk with the same ID already exists, it is overwritten.

        Args:
            chunk_id: Unique identifier for the chunk.
            text: The text content of the chunk.
            metadata: Optional key-value metadata (source file, page, etc.).

        Returns:
            The stored chunk data dictionary.

        Raises:
            ValueError: If chunk_id or text is empty.

        Complexity:
            O(1) amortized dictionary insertion.
        """
        if not chunk_id.strip():
            raise ValueError("chunk_id must be a non-empty string.")
        if not text.strip():
            raise ValueError("text must be a non-empty string.")

        chunk_data: dict[str, Any] = {
            "id": chunk_id,
            "text": text,
            "metadata": metadata or {},
        }
        self._chunks[chunk_id] = chunk_data
        return dict(chunk_data)

    def get_chunk_by_id(self, chunk_id: str) -> dict[str, Any] | None:
        """Retrieve a chunk by its unique identifier.

        Args:
            chunk_id: The chunk ID to look up.

        Returns:
            A copy of the chunk data dictionary, or None if not found.

        Raises:
            ValueError: If chunk_id is empty.

        Complexity:
            O(1) dictionary lookup.
        """
        if not chunk_id.strip():
            raise ValueError("chunk_id must be a non-empty string.")

        chunk = self._chunks.get(chunk_id)
        if chunk is None:
            return None
        return dict(chunk)

    def get_chunks_by_metadata(
        self, key: str, value: str
    ) -> list[dict[str, Any]]:
        """Retrieve all chunks matching a metadata key-value pair.

        Scans all stored chunks and returns those where metadata[key] == value.

        Args:
            key: The metadata key to filter on.
            value: The metadata value to match.

        Returns:
            A list of matching chunk data dictionaries (copies).

        Raises:
            ValueError: If key or value is empty.

        Complexity:
            O(n) where n = total number of stored chunks.
        """
        if not key.strip():
            raise ValueError("Metadata key must be a non-empty string.")
        if not value.strip():
            raise ValueError("Metadata value must be a non-empty string.")

        return [
            dict(chunk)
            for chunk in self._chunks.values()
            if chunk.get("metadata", {}).get(key) == value
        ]

    def get_all_chunks(self) -> list[dict[str, Any]]:
        """Retrieve all stored chunks.

        Returns:
            A list of all chunk data dictionaries (copies).

        Complexity:
            O(n) where n = total number of stored chunks.
        """
        return [dict(chunk) for chunk in self._chunks.values()]

    def count(self) -> int:
        """Return the number of stored chunks.

        Returns:
            The total number of chunks in the store.

        Complexity:
            O(1) — dictionary length.
        """
        return len(self._chunks)

    def clear(self) -> None:
        """Remove all chunks from the store.

        Complexity:
            O(n) where n = total number of stored chunks.
        """
        self._chunks.clear()
