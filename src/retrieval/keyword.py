"""BM25 keyword search engine.

Implements Okapi BM25 ranking using the rank_bm25 library. Documents are
tokenized on whitespace with basic normalization. The index is rebuilt
from the chunk store on each instantiation (suitable for small corpora;
for production, use an incremental index).
"""

import re
from typing import Any

from rank_bm25 import BM25Okapi

from src.retrieval.chunk_store import ChunkStore


class BM25SearchEngine:
    """BM25-based keyword search engine.

    Builds an in-memory BM25 index from the chunk store and supports
    ranked retrieval by keyword relevance.

    Attributes:
        _chunk_store: Reference to the backing chunk store.
        _index: The BM25Okapi index (lazily built on first search).
        _indexed_chunks: Ordered list of chunks matching the index.

    Complexity:
        - Index build: O(n * m) where n = docs, m = avg tokens per doc.
        - Search: O(n log n) scoring + O(n) tokenization.
    """

    def __init__(self, chunk_store: ChunkStore) -> None:
        """Initialize the BM25 engine with a chunk store.

        The index is lazily built on the first search call.

        Args:
            chunk_store: The chunk store containing documents to index.

        Complexity:
            O(1) — deferred index construction.
        """
        self._chunk_store = chunk_store
        self._index: BM25Okapi | None = None
        self._indexed_chunks: list[dict[str, Any]] = []

    def _build_index(self) -> None:
        """Build the BM25 index from the current chunk store contents.

        Tokenizes all stored chunks and constructs the BM25Okapi index.
        Called lazily on the first search, and can be called manually
        to refresh the index after new chunks are added.

        Complexity:
            O(n * m) where n = number of chunks, m = avg tokens per chunk.
        """
        self._indexed_chunks = self._chunk_store.get_all_chunks()
        tokenized_corpus = [
            _tokenize(chunk["text"]) for chunk in self._indexed_chunks
        ]

        if tokenized_corpus:
            self._index = BM25Okapi(tokenized_corpus)
        else:
            self._index = None

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Search the BM25 index for keyword matches.

        Tokenizes the query and scores all indexed documents using
        the Okapi BM25 ranking function.

        Args:
            query: The search query string.
            top_k: Maximum number of results to return. Defaults to 5.

        Returns:
            A list of result dictionaries with keys: id, text, metadata, score.
            Sorted by descending BM25 score. Returns empty list if no index.

        Raises:
            ValueError: If query is empty or top_k is not positive.

        Complexity:
            O(n log n) for BM25 scoring where n = indexed documents.
            O(q) for query tokenization where q = query token count.
        """
        if not query.strip():
            raise ValueError("Query must be a non-empty string.")
        if top_k < 1:
            raise ValueError(f"top_k must be positive, got {top_k}.")

        if self._index is None:
            self._build_index()

        if self._index is None or not self._indexed_chunks:
            return []

        tokenized_query = _tokenize(query)
        scores = self._index.get_scores(tokenized_query)

        scored_results: list[tuple[float, dict[str, Any]]] = [
            (float(score), chunk)
            for score, chunk in zip(scores, self._indexed_chunks, strict=True)
            if score > 0.0
        ]

        scored_results.sort(key=lambda pair: pair[0], reverse=True)
        top_results = scored_results[:top_k]

        max_score = top_results[0][0] if top_results else 1.0
        normalizer = max_score if max_score > 0.0 else 1.0

        return [
            {
                "id": chunk["id"],
                "text": chunk["text"],
                "metadata": chunk.get("metadata", {}),
                "score": round(score / normalizer, 4),
            }
            for score, chunk in top_results
        ]

    def refresh_index(self) -> None:
        """Rebuild the BM25 index from the current chunk store.

        Call this after adding new chunks to the store.

        Complexity:
            O(n * m) where n = chunks, m = avg tokens per chunk.
        """
        self._build_index()


def _tokenize(text: str) -> list[str]:
    """Tokenize text into lowercase alphanumeric tokens.

    Splits on non-alphanumeric characters and lowercases all tokens.
    Filters out tokens shorter than 2 characters.

    Args:
        text: The input text to tokenize.

    Returns:
        A list of lowercase string tokens.

    Complexity:
        O(n) where n = length of the input text.
    """
    tokens = re.findall(r"[a-zA-Z0-9]+", text.lower())
    return [token for token in tokens if len(token) >= 2]
