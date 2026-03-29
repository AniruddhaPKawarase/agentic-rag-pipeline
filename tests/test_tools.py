"""Tests for the retrieval tools.

Covers KeywordSearchTool, SemanticSearchTool (mocked), ChunkReadTool,
and the underlying BM25SearchEngine and ChunkStore.
"""

import pytest

from src.agent.models import Chunk
from src.agent.tools import ChunkReadTool, KeywordSearchTool
from src.retrieval.chunk_store import ChunkStore
from src.retrieval.keyword import BM25SearchEngine


class TestChunkStore:
    """Test suite for the ChunkStore class."""

    def test_store_and_retrieve_chunk(self) -> None:
        """Storing a chunk and retrieving it by ID returns the same data.

        Complexity:
            O(1) — single store + single lookup.
        """
        store = ChunkStore()
        store.store_chunk(
            chunk_id="test-1",
            text="Sample text content.",
            metadata={"source": "test.pdf"},
        )

        result = store.get_chunk_by_id("test-1")
        assert result is not None
        assert result["id"] == "test-1"
        assert result["text"] == "Sample text content."
        assert result["metadata"]["source"] == "test.pdf"

    def test_get_nonexistent_chunk_returns_none(self) -> None:
        """Looking up a missing chunk ID returns None.

        Complexity:
            O(1) — single dictionary lookup.
        """
        store = ChunkStore()
        assert store.get_chunk_by_id("nonexistent") is None

    def test_store_chunk_empty_id_raises(self) -> None:
        """Storing a chunk with an empty ID raises ValueError.

        Complexity:
            O(1) — immediate validation.
        """
        store = ChunkStore()
        with pytest.raises(ValueError, match="chunk_id"):
            store.store_chunk(chunk_id="", text="Some text.")

    def test_store_chunk_empty_text_raises(self) -> None:
        """Storing a chunk with empty text raises ValueError.

        Complexity:
            O(1) — immediate validation.
        """
        store = ChunkStore()
        with pytest.raises(ValueError, match="text"):
            store.store_chunk(chunk_id="test-1", text="")

    def test_get_chunks_by_metadata(self, chunk_store: ChunkStore) -> None:
        """Metadata filtering returns matching chunks only.

        Args:
            chunk_store: Fixture providing a pre-populated store.

        Complexity:
            O(n) — scans all chunks.
        """
        results = chunk_store.get_chunks_by_metadata(
            key="source", value="ml-textbook.pdf"
        )
        assert len(results) == 2
        assert all(
            r["metadata"]["source"] == "ml-textbook.pdf" for r in results
        )

    def test_count(self, chunk_store: ChunkStore) -> None:
        """Count returns the correct number of stored chunks.

        Args:
            chunk_store: Fixture providing a pre-populated store.

        Complexity:
            O(1) — dictionary length.
        """
        assert chunk_store.count() == 5

    def test_clear(self) -> None:
        """Clear removes all chunks from the store.

        Complexity:
            O(n) — clears dictionary.
        """
        store = ChunkStore()
        store.store_chunk(chunk_id="c1", text="Content.")
        store.clear()
        assert store.count() == 0

    def test_get_chunk_returns_copy(self) -> None:
        """Retrieved chunk is a copy, not a reference to internal state.

        Complexity:
            O(1) — single lookup + copy.
        """
        store = ChunkStore()
        store.store_chunk(chunk_id="c1", text="Original.")
        result = store.get_chunk_by_id("c1")
        assert result is not None
        result["text"] = "Modified!"
        original = store.get_chunk_by_id("c1")
        assert original is not None
        assert original["text"] == "Original."


class TestBM25SearchEngine:
    """Test suite for the BM25SearchEngine class."""

    def test_search_returns_ranked_results(
        self, bm25_engine: BM25SearchEngine
    ) -> None:
        """BM25 search returns results ranked by relevance.

        Args:
            bm25_engine: Fixture providing a pre-indexed BM25 engine.

        Complexity:
            O(n log n) — BM25 scoring.
        """
        results = bm25_engine.search(query="attention mechanism", top_k=3)
        assert len(results) > 0
        assert results[0]["score"] >= results[-1]["score"]

    def test_search_empty_query_raises(
        self, bm25_engine: BM25SearchEngine
    ) -> None:
        """Empty query raises ValueError.

        Args:
            bm25_engine: Fixture providing a pre-indexed BM25 engine.

        Complexity:
            O(1) — immediate validation.
        """
        with pytest.raises(ValueError, match="non-empty"):
            bm25_engine.search(query="")

    def test_search_invalid_top_k_raises(
        self, bm25_engine: BM25SearchEngine
    ) -> None:
        """Non-positive top_k raises ValueError.

        Args:
            bm25_engine: Fixture providing a pre-indexed BM25 engine.

        Complexity:
            O(1) — immediate validation.
        """
        with pytest.raises(ValueError, match="top_k"):
            bm25_engine.search(query="test", top_k=0)

    def test_search_empty_index_returns_empty(self) -> None:
        """Searching an empty index returns an empty list.

        Complexity:
            O(1) — no documents to score.
        """
        store = ChunkStore()
        engine = BM25SearchEngine(chunk_store=store)
        results = engine.search(query="anything")
        assert results == []

    def test_scores_are_normalized(
        self, bm25_engine: BM25SearchEngine
    ) -> None:
        """BM25 scores are normalized to [0.0, 1.0] range.

        Args:
            bm25_engine: Fixture providing a pre-indexed BM25 engine.

        Complexity:
            O(n log n) — scoring + normalization.
        """
        results = bm25_engine.search(query="BM25 ranking function", top_k=5)
        for result in results:
            assert 0.0 <= result["score"] <= 1.0


class TestKeywordSearchTool:
    """Test suite for the KeywordSearchTool class."""

    @pytest.mark.asyncio
    async def test_search_returns_chunks(
        self, keyword_tool: KeywordSearchTool
    ) -> None:
        """KeywordSearchTool returns Chunk objects.

        Args:
            keyword_tool: Fixture providing a keyword search tool.

        Complexity:
            O(n log n) — BM25 search.
        """
        results = await keyword_tool.search(query="transformers attention")
        assert len(results) > 0
        assert all(isinstance(r, Chunk) for r in results)

    @pytest.mark.asyncio
    async def test_search_sets_source(
        self, keyword_tool: KeywordSearchTool
    ) -> None:
        """Returned chunks have source set to 'keyword_search'.

        Args:
            keyword_tool: Fixture providing a keyword search tool.

        Complexity:
            O(n log n) — BM25 search.
        """
        results = await keyword_tool.search(query="BM25")
        for chunk in results:
            assert chunk.source == "keyword_search"

    @pytest.mark.asyncio
    async def test_search_empty_query_raises(
        self, keyword_tool: KeywordSearchTool
    ) -> None:
        """Empty query raises ValueError.

        Args:
            keyword_tool: Fixture providing a keyword search tool.

        Complexity:
            O(1) — immediate validation.
        """
        with pytest.raises(ValueError, match="non-empty"):
            await keyword_tool.search(query="")


class TestChunkReadTool:
    """Test suite for the ChunkReadTool class."""

    @pytest.mark.asyncio
    async def test_read_existing_chunk(
        self, chunk_read_tool: ChunkReadTool
    ) -> None:
        """Reading an existing chunk ID returns it.

        Args:
            chunk_read_tool: Fixture providing a chunk read tool.

        Complexity:
            O(1) — dictionary lookup.
        """
        results = await chunk_read_tool.search(query="doc-1-chunk-1")
        assert len(results) == 1
        assert results[0].id == "doc-1-chunk-1"
        assert results[0].score == 1.0
        assert results[0].source == "chunk_read"

    @pytest.mark.asyncio
    async def test_read_nonexistent_chunk(
        self, chunk_read_tool: ChunkReadTool
    ) -> None:
        """Reading a nonexistent chunk ID returns empty list.

        Args:
            chunk_read_tool: Fixture providing a chunk read tool.

        Complexity:
            O(1) — dictionary lookup miss.
        """
        results = await chunk_read_tool.search(query="nonexistent-id")
        assert results == []

    @pytest.mark.asyncio
    async def test_read_empty_id_raises(
        self, chunk_read_tool: ChunkReadTool
    ) -> None:
        """Empty chunk ID raises ValueError.

        Args:
            chunk_read_tool: Fixture providing a chunk read tool.

        Complexity:
            O(1) — immediate validation.
        """
        with pytest.raises(ValueError, match="non-empty"):
            await chunk_read_tool.search(query="")
