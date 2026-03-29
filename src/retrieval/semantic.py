"""Pinecone vector search engine.

Generates embeddings via OpenAI's text-embedding-3-small model and queries
Pinecone's approximate nearest neighbor index for semantic similarity search.
"""

from typing import Any

from openai import AsyncOpenAI, OpenAIError
from pinecone import Pinecone, PineconeException

from src.config import settings

_EMBEDDING_MODEL = "text-embedding-3-small"
_EMBEDDING_DIMENSION = 1536


class PineconeSearchEngine:
    """Semantic search engine backed by Pinecone vector database.

    Generates query embeddings using OpenAI and performs ANN search
    in the configured Pinecone index.

    Attributes:
        _openai_client: Async OpenAI client for embedding generation.
        _pinecone_client: Pinecone client for vector operations.
        _index_name: Name of the Pinecone index.

    Complexity:
        - Embedding generation: O(d) where d = embedding dimension.
        - ANN search: O(log n) where n = vectors in the index.
    """

    def __init__(
        self,
        openai_client: AsyncOpenAI | None = None,
        pinecone_client: Pinecone | None = None,
    ) -> None:
        """Initialize the Pinecone search engine.

        Args:
            openai_client: Optional pre-configured async OpenAI client.
            pinecone_client: Optional pre-configured Pinecone client.

        Complexity:
            O(1) — stores client references.
        """
        self._openai_client = openai_client or AsyncOpenAI(
            api_key=settings.openai_api_key
        )
        self._pinecone_client = pinecone_client or (
            Pinecone(api_key=settings.pinecone_api_key)
            if settings.pinecone_api_key
            else None
        )
        self._index_name = settings.pinecone_index

    async def search(
        self, query: str, top_k: int = 5
    ) -> list[dict[str, Any]]:
        """Search Pinecone for semantically similar vectors.

        Generates an embedding for the query, then queries Pinecone's
        HNSW index for the top-k nearest neighbors.

        Args:
            query: The search query string.
            top_k: Maximum number of results to return. Defaults to 5.

        Returns:
            A list of result dictionaries with keys: id, text, metadata, score.
            Sorted by descending cosine similarity.

        Raises:
            ValueError: If query is empty or top_k is not positive.
            ConnectionError: If Pinecone is unreachable or not configured.
            OpenAIError: If embedding generation fails.

        Complexity:
            O(log n) for ANN search where n = vectors in the index.
            O(d) for embedding generation where d = 1536.
        """
        if not query.strip():
            raise ValueError("Query must be a non-empty string.")
        if top_k < 1:
            raise ValueError(f"top_k must be positive, got {top_k}.")

        if self._pinecone_client is None:
            raise ConnectionError(
                "Pinecone client is not configured. "
                "Set PINECONE_API_KEY in your .env file."
            )

        embedding = await self._generate_embedding(text=query)

        try:
            index = self._pinecone_client.Index(self._index_name)
            query_response = index.query(
                vector=embedding,
                top_k=top_k,
                include_metadata=True,
            )
        except PineconeException as exc:
            raise ConnectionError(
                f"Pinecone query failed: {exc}"
            ) from exc

        results: list[dict[str, Any]] = []
        for match in query_response.get("matches", []):
            metadata = match.get("metadata", {})
            results.append(
                {
                    "id": match["id"],
                    "text": metadata.get("text", ""),
                    "metadata": {
                        k: str(v)
                        for k, v in metadata.items()
                        if k != "text"
                    },
                    "score": round(float(match.get("score", 0.0)), 4),
                }
            )

        return results

    async def _generate_embedding(self, text: str) -> list[float]:
        """Generate an embedding vector for the given text.

        Uses OpenAI's text-embedding-3-small model to produce a
        1536-dimensional embedding.

        Args:
            text: The text to embed.

        Returns:
            A list of floats representing the embedding vector.

        Raises:
            OpenAIError: If the embedding API call fails.
            ValueError: If the response contains no embedding data.

        Complexity:
            O(d) where d = embedding dimension (1536).
            Network-bound; computation is on OpenAI's servers.
        """
        try:
            response = await self._openai_client.embeddings.create(
                model=_EMBEDDING_MODEL,
                input=text,
            )
        except OpenAIError as exc:
            raise OpenAIError(
                f"Embedding generation failed: {exc}"
            ) from exc

        if not response.data:
            raise ValueError("Embedding API returned no data.")

        return response.data[0].embedding
