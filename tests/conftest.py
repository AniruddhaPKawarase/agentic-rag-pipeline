"""Shared pytest fixtures for the Agentic RAG Pipeline test suite.

Provides reusable fixtures for chunk stores, search engines, tools,
and mock OpenAI clients. All fixtures create fresh instances to ensure
test isolation.
"""

from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.agent.controller import AgenticRAGController
from src.agent.tools import ChunkReadTool, KeywordSearchTool, SemanticSearchTool
from src.retrieval.chunk_store import ChunkStore
from src.retrieval.keyword import BM25SearchEngine


@pytest.fixture
def chunk_store() -> ChunkStore:
    """Create a ChunkStore pre-populated with sample documents.

    Returns:
        A ChunkStore containing 5 sample chunks for testing.

    Complexity:
        O(1) — stores a fixed number of test chunks.
    """
    store = ChunkStore()
    sample_docs = [
        {
            "id": "doc-1-chunk-1",
            "text": (
                "Transformers use self-attention mechanisms to process "
                "input sequences in parallel, unlike RNNs which process "
                "tokens sequentially."
            ),
            "metadata": {"source": "ml-textbook.pdf", "page": "42"},
        },
        {
            "id": "doc-1-chunk-2",
            "text": (
                "The attention mechanism computes query, key, and value "
                "matrices to determine token relevance weights."
            ),
            "metadata": {"source": "ml-textbook.pdf", "page": "43"},
        },
        {
            "id": "doc-2-chunk-1",
            "text": (
                "Retrieval-augmented generation combines a retriever "
                "with a generator to ground LLM outputs in factual data."
            ),
            "metadata": {"source": "rag-paper.pdf", "page": "1"},
        },
        {
            "id": "doc-2-chunk-2",
            "text": (
                "Vector databases like Pinecone use HNSW graphs for "
                "approximate nearest neighbor search with O(log n) complexity."
            ),
            "metadata": {"source": "rag-paper.pdf", "page": "5"},
        },
        {
            "id": "doc-3-chunk-1",
            "text": (
                "BM25 is a probabilistic ranking function based on term "
                "frequency and inverse document frequency."
            ),
            "metadata": {"source": "ir-handbook.pdf", "page": "12"},
        },
    ]

    for doc in sample_docs:
        store.store_chunk(
            chunk_id=doc["id"],
            text=doc["text"],
            metadata=doc["metadata"],
        )

    return store


@pytest.fixture
def bm25_engine(chunk_store: ChunkStore) -> BM25SearchEngine:
    """Create a BM25SearchEngine backed by the sample chunk store.

    Args:
        chunk_store: Fixture providing a pre-populated chunk store.

    Returns:
        A BM25SearchEngine ready for search queries.

    Complexity:
        O(n * m) — builds the BM25 index on construction.
    """
    engine = BM25SearchEngine(chunk_store=chunk_store)
    engine.refresh_index()
    return engine


@pytest.fixture
def keyword_tool(bm25_engine: BM25SearchEngine) -> KeywordSearchTool:
    """Create a KeywordSearchTool backed by the sample BM25 engine.

    Args:
        bm25_engine: Fixture providing a pre-configured BM25 engine.

    Returns:
        A KeywordSearchTool ready for search queries.

    Complexity:
        O(1) — wraps the existing engine.
    """
    return KeywordSearchTool(engine=bm25_engine)


@pytest.fixture
def chunk_read_tool(chunk_store: ChunkStore) -> ChunkReadTool:
    """Create a ChunkReadTool backed by the sample chunk store.

    Args:
        chunk_store: Fixture providing a pre-populated chunk store.

    Returns:
        A ChunkReadTool ready for ID lookups.

    Complexity:
        O(1) — wraps the existing store.
    """
    return ChunkReadTool(store=chunk_store)


@pytest.fixture
def mock_openai_client() -> AsyncMock:
    """Create a mock AsyncOpenAI client for testing without API calls.

    Returns:
        An AsyncMock configured to return plausible LLM responses.

    Complexity:
        O(1) — mock construction.
    """
    client = AsyncMock()

    # Mock chat completions
    mock_choice = MagicMock()
    mock_choice.message.content = (
        '{"tool_name": "keyword_search", '
        '"reasoning": "Query contains specific terms.", '
        '"confidence": 0.85}'
    )
    mock_response = MagicMock()
    mock_response.choices = [mock_choice]
    client.chat.completions.create.return_value = mock_response

    return client


@pytest.fixture
def mock_sufficient_client() -> AsyncMock:
    """Create a mock client that reports context as sufficient.

    Returns:
        An AsyncMock that alternates between tool selection and sufficiency.

    Complexity:
        O(1) — mock construction.
    """
    client = AsyncMock()

    tool_choice = MagicMock()
    tool_choice.message.content = (
        '{"tool_name": "keyword_search", '
        '"reasoning": "Keyword match needed.", '
        '"confidence": 0.9}'
    )

    sufficient_choice = MagicMock()
    sufficient_choice.message.content = '{"sufficient": true, "reasoning": "Context covers the question."}'

    answer_choice = MagicMock()
    answer_choice.message.content = "Transformers use self-attention [doc-1-chunk-1]."

    tool_response = MagicMock()
    tool_response.choices = [tool_choice]

    sufficient_response = MagicMock()
    sufficient_response.choices = [sufficient_choice]

    answer_response = MagicMock()
    answer_response.choices = [answer_choice]

    client.chat.completions.create.side_effect = [
        tool_response,       # _select_tool (iteration 1)
        sufficient_response,  # _assess_context (iteration 1)
        answer_response,      # _generate_answer
    ]

    return client


@pytest.fixture
def controller_with_mocks(
    keyword_tool: KeywordSearchTool,
    chunk_read_tool: ChunkReadTool,
    mock_sufficient_client: AsyncMock,
) -> AgenticRAGController:
    """Create a fully mocked AgenticRAGController for integration tests.

    Args:
        keyword_tool: Fixture providing a keyword search tool.
        chunk_read_tool: Fixture providing a chunk read tool.
        mock_sufficient_client: Fixture providing a mock OpenAI client.

    Returns:
        An AgenticRAGController with mock LLM and real retrieval tools.

    Complexity:
        O(1) — assembles existing fixtures.
    """
    return AgenticRAGController(
        tools=[keyword_tool, chunk_read_tool],
        max_iterations=3,
        openai_client=mock_sufficient_client,
    )
