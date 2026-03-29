"""FastAPI route definitions for the Agentic RAG API.

Defines the REST endpoints for querying the agentic RAG pipeline,
health checks, and tool introspection.
"""

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.agent.controller import AgenticRAGController
from src.agent.models import AgentResponse
from src.agent.tools import (
    BaseRetrievalTool,
    ChunkReadTool,
    KeywordSearchTool,
    SemanticSearchTool,
)
from src.retrieval.chunk_store import ChunkStore
from src.retrieval.keyword import BM25SearchEngine
from src.retrieval.semantic import PineconeSearchEngine

router = APIRouter()


class QueryRequest(BaseModel):
    """Request body for the /query endpoint.

    Attributes:
        question: The user's natural language question.

    Complexity:
        O(1) — data container.
    """

    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="The natural language question to answer.",
    )


class HealthResponse(BaseModel):
    """Response body for the /health endpoint.

    Attributes:
        status: Service status string.
        version: Application version.

    Complexity:
        O(1) — data container.
    """

    status: str = Field(description="Service status.")
    version: str = Field(description="Application version.")


class ToolInfo(BaseModel):
    """Metadata about a single retrieval tool.

    Attributes:
        name: Tool identifier.
        description: What the tool does and when to use it.

    Complexity:
        O(1) — data container.
    """

    name: str = Field(description="Tool identifier.")
    description: str = Field(description="Tool description and use case.")


class ToolsResponse(BaseModel):
    """Response body for the /tools endpoint.

    Attributes:
        tools: List of available retrieval tools.
        count: Number of available tools.

    Complexity:
        O(1) — data container.
    """

    tools: list[ToolInfo] = Field(description="Available retrieval tools.")
    count: int = Field(description="Number of available tools.")


def _build_controller() -> AgenticRAGController:
    """Build and return a configured AgenticRAGController.

    Instantiates all retrieval engines, wraps them in tools,
    and constructs the controller.

    Returns:
        A fully configured AgenticRAGController.

    Complexity:
        O(1) — constructs objects, no data loading.
    """
    chunk_store = ChunkStore()
    bm25_engine = BM25SearchEngine(chunk_store=chunk_store)
    pinecone_engine = PineconeSearchEngine()

    tools: list[BaseRetrievalTool] = [
        KeywordSearchTool(engine=bm25_engine),
        SemanticSearchTool(engine=pinecone_engine),
        ChunkReadTool(store=chunk_store),
    ]

    return AgenticRAGController(tools=tools)


def _get_tool_registry() -> list[ToolInfo]:
    """Return metadata about all available retrieval tools.

    Returns:
        A list of ToolInfo objects describing each tool.

    Complexity:
        O(t) where t = number of tools (currently 3).
    """
    return [
        ToolInfo(
            name="keyword_search",
            description=(
                "BM25 keyword search — best for exact terms, "
                "acronyms, and technical identifiers. O(n log n) scoring."
            ),
        ),
        ToolInfo(
            name="semantic_search",
            description=(
                "Semantic vector search via Pinecone — best for "
                "conceptual queries and meaning-based retrieval. O(log n) ANN."
            ),
        ),
        ToolInfo(
            name="chunk_read",
            description=(
                "Direct chunk fetch by ID — best when you know "
                "the exact chunk identifier. O(1) lookup."
            ),
        ),
    ]


@router.post("/query", response_model=AgentResponse)
async def query_endpoint(request: QueryRequest) -> AgentResponse:
    """Submit a question for agentic retrieval and generation.

    The agent controller selects retrieval tools, performs multi-hop
    retrieval, and generates an answer with citations.

    Args:
        request: QueryRequest containing the user's question.

    Returns:
        An AgentResponse with answer, citations, tools used, and latency.

    Raises:
        HTTPException: 400 if the question is invalid, 500 on internal error.

    Complexity:
        O(m * k) where m = iterations, k = chunks per retrieval.
    """
    try:
        controller = _build_controller()
        response = await controller.query(question=request.question)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Internal error during query processing: {type(exc).__name__}",
        ) from exc
    return response


@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Check service health.

    Returns:
        A HealthResponse indicating the service is operational.

    Complexity:
        O(1) — constant-time health check.
    """
    return HealthResponse(status="healthy", version="1.0.0")


@router.get("/tools", response_model=ToolsResponse)
async def list_tools() -> ToolsResponse:
    """List all available retrieval tools.

    Returns:
        A ToolsResponse containing tool metadata and count.

    Complexity:
        O(t) where t = number of tools.
    """
    tools = _get_tool_registry()
    return ToolsResponse(tools=tools, count=len(tools))
