"""Pydantic data models for the Agentic RAG Pipeline.

Defines the core data structures used across the agent, retrieval,
and API layers. All models are immutable (frozen) to prevent accidental
mutation after construction.
"""

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    """A retrieved document chunk with metadata and relevance score.

    Attributes:
        id: Unique identifier for the chunk.
        text: The raw text content of the chunk.
        metadata: Arbitrary key-value metadata (source file, page, etc.).
        score: Relevance score from the retrieval tool (0.0 to 1.0).
        source: Name of the retrieval tool that produced this chunk.

    Complexity:
        O(1) — data container, no computation.
    """

    model_config = {"frozen": True}

    id: str = Field(description="Unique chunk identifier.")
    text: str = Field(description="Raw text content of the chunk.")
    metadata: dict[str, str] = Field(
        default_factory=dict,
        description="Key-value metadata (source file, page number, etc.).",
    )
    score: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Relevance score from retrieval (0.0 to 1.0).",
    )
    source: str = Field(
        default="unknown",
        description="Name of the retrieval tool that produced this chunk.",
    )


class ToolSelection(BaseModel):
    """The agent's decision about which retrieval tool to use.

    Attributes:
        tool_name: Identifier of the selected tool.
        reasoning: The agent's explanation for choosing this tool.
        confidence: Confidence level in the selection (0.0 to 1.0).

    Complexity:
        O(1) — data container, no computation.
    """

    model_config = {"frozen": True}

    tool_name: str = Field(description="Identifier of the selected tool.")
    reasoning: str = Field(
        description="Agent's explanation for choosing this tool."
    )
    confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Confidence in the selection (0.0 to 1.0).",
    )


class AgentResponse(BaseModel):
    """Final response from the agentic RAG pipeline.

    Attributes:
        answer: The generated answer text.
        citations: List of chunks cited in the answer.
        tools_used: Names of retrieval tools invoked during the query.
        retrieval_rounds: Number of retrieval iterations performed.
        latency_ms: End-to-end latency in milliseconds.

    Complexity:
        O(1) — data container, no computation.
    """

    model_config = {"frozen": True}

    answer: str = Field(description="Generated answer text.")
    citations: list[Chunk] = Field(
        default_factory=list,
        description="Chunks cited in the answer.",
    )
    tools_used: list[str] = Field(
        default_factory=list,
        description="Names of retrieval tools invoked.",
    )
    retrieval_rounds: int = Field(
        default=0,
        ge=0,
        description="Number of retrieval iterations performed.",
    )
    latency_ms: float = Field(
        default=0.0,
        ge=0.0,
        description="End-to-end latency in milliseconds.",
    )
