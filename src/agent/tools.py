"""Retrieval tools for the Agentic RAG Pipeline.

Each tool implements a different retrieval strategy. The agent controller
selects the most appropriate tool based on query characteristics.

Tool Registry:
    - KeywordSearchTool: BM25-based exact match retrieval.
    - SemanticSearchTool: Vector similarity via Pinecone ANN.
    - ChunkReadTool: Direct chunk fetch by ID from the chunk store.
"""

from abc import ABC, abstractmethod

from src.agent.models import Chunk
from src.retrieval.chunk_store import ChunkStore
from src.retrieval.keyword import BM25SearchEngine
from src.retrieval.semantic import PineconeSearchEngine


class BaseRetrievalTool(ABC):
    """Abstract base class for all retrieval tools.

    Defines the interface that every retrieval tool must implement.
    The agent controller depends on this interface, not concrete implementations.

    Attributes:
        name: Human-readable tool identifier.
        description: Brief description for the agent's tool selection prompt.

    Complexity:
        O(1) — interface definition only.
    """

    name: str
    description: str

    @abstractmethod
    async def search(self, query: str, top_k: int = 5) -> list[Chunk]:
        """Execute a retrieval search.

        Args:
            query: The search query string.
            top_k: Maximum number of results to return.

        Returns:
            A list of Chunk objects ranked by relevance.

        Raises:
            NotImplementedError: If the subclass does not implement this method.

        Complexity:
            Defined by each concrete implementation.
        """


class KeywordSearchTool(BaseRetrievalTool):
    """BM25-based keyword search tool.

    Uses the Okapi BM25 ranking function for exact-match retrieval.
    Best suited for queries containing specific terms, acronyms,
    or technical identifiers that benefit from lexical matching.

    Attributes:
        name: "keyword_search"
        description: Tool description for agent selection prompts.

    Complexity:
        O(n log n) for scoring across n documents, O(n) for tokenization.
    """

    name: str = "keyword_search"
    description: str = (
        "BM25 keyword search — best for exact terms, acronyms, "
        "and technical identifiers. O(n log n) scoring."
    )

    def __init__(self, engine: BM25SearchEngine) -> None:
        """Initialize with a BM25 search engine.

        Args:
            engine: Pre-configured BM25 search engine instance.

        Complexity:
            O(1) — stores reference only.
        """
        self._engine = engine

    async def search(self, query: str, top_k: int = 5) -> list[Chunk]:
        """Search the BM25 index for keyword matches.

        Tokenizes the query and scores all indexed documents using
        the Okapi BM25 ranking function. Returns the top-k results
        sorted by descending score.

        Args:
            query: The search query string.
            top_k: Maximum number of results to return. Defaults to 5.

        Returns:
            A list of up to top_k Chunk objects ranked by BM25 score.

        Raises:
            ValueError: If query is empty or top_k is not positive.

        Complexity:
            O(n log n) where n = number of indexed documents.
            Tokenization is O(m) where m = query length.
        """
        if not query.strip():
            raise ValueError("Query must be a non-empty string.")
        if top_k < 1:
            raise ValueError(f"top_k must be positive, got {top_k}.")

        results = self._engine.search(query=query, top_k=top_k)
        return [
            Chunk(
                id=result["id"],
                text=result["text"],
                metadata=result.get("metadata", {}),
                score=result["score"],
                source=self.name,
            )
            for result in results
        ]


class SemanticSearchTool(BaseRetrievalTool):
    """Vector similarity search tool via Pinecone.

    Generates an embedding for the query using OpenAI's embedding model,
    then queries Pinecone's approximate nearest neighbor index.
    Best suited for conceptual and semantic queries.

    Attributes:
        name: "semantic_search"
        description: Tool description for agent selection prompts.

    Complexity:
        O(log n) for ANN search in Pinecone's HNSW index.
        O(d) for embedding generation where d = model dimension.
    """

    name: str = "semantic_search"
    description: str = (
        "Semantic vector search via Pinecone — best for conceptual "
        "queries and meaning-based retrieval. O(log n) ANN."
    )

    def __init__(self, engine: PineconeSearchEngine) -> None:
        """Initialize with a Pinecone search engine.

        Args:
            engine: Pre-configured Pinecone search engine instance.

        Complexity:
            O(1) — stores reference only.
        """
        self._engine = engine

    async def search(self, query: str, top_k: int = 5) -> list[Chunk]:
        """Search Pinecone for semantically similar chunks.

        Generates an embedding for the query, then performs ANN search
        in the configured Pinecone index. Returns the top-k most
        similar chunks.

        Args:
            query: The search query string.
            top_k: Maximum number of results to return. Defaults to 5.

        Returns:
            A list of up to top_k Chunk objects ranked by cosine similarity.

        Raises:
            ValueError: If query is empty or top_k is not positive.
            ConnectionError: If Pinecone is unreachable.

        Complexity:
            O(log n) where n = vectors in the Pinecone index.
            Embedding generation is O(d) where d = model dimension.
        """
        if not query.strip():
            raise ValueError("Query must be a non-empty string.")
        if top_k < 1:
            raise ValueError(f"top_k must be positive, got {top_k}.")

        results = await self._engine.search(query=query, top_k=top_k)
        return [
            Chunk(
                id=result["id"],
                text=result["text"],
                metadata=result.get("metadata", {}),
                score=result["score"],
                source=self.name,
            )
            for result in results
        ]


class ChunkReadTool(BaseRetrievalTool):
    """Direct chunk retrieval by ID from the chunk store.

    Fetches a specific chunk by its unique identifier. Used when the
    agent already knows which chunk it needs (e.g., following a citation
    or cross-reference from a previously retrieved chunk).

    Attributes:
        name: "chunk_read"
        description: Tool description for agent selection prompts.

    Complexity:
        O(1) dictionary lookup in the chunk store.
    """

    name: str = "chunk_read"
    description: str = (
        "Direct chunk fetch by ID — best when you know the exact "
        "chunk identifier. O(1) lookup."
    )

    def __init__(self, store: ChunkStore) -> None:
        """Initialize with a chunk store.

        Args:
            store: The chunk store to read from.

        Complexity:
            O(1) — stores reference only.
        """
        self._store = store

    async def search(self, query: str, top_k: int = 5) -> list[Chunk]:
        """Fetch a chunk by ID from the store.

        The query parameter is interpreted as a chunk ID. If the chunk
        exists, it is returned as a single-element list. If not found,
        an empty list is returned.

        Args:
            query: The chunk ID to look up.
            top_k: Ignored for direct lookup (always returns 0 or 1 result).

        Returns:
            A list containing the matching Chunk, or an empty list.

        Raises:
            ValueError: If query (chunk ID) is empty.

        Complexity:
            O(1) — dictionary lookup in the chunk store.
        """
        if not query.strip():
            raise ValueError("Chunk ID must be a non-empty string.")

        chunk_data = self._store.get_chunk_by_id(chunk_id=query.strip())
        if chunk_data is None:
            return []

        return [
            Chunk(
                id=chunk_data["id"],
                text=chunk_data["text"],
                metadata=chunk_data.get("metadata", {}),
                score=1.0,
                source=self.name,
            )
        ]
