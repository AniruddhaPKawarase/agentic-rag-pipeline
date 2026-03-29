"""Agentic RAG API Server.

FastAPI application entry point for the Agentic RAG Pipeline.
Provides a REST API for intelligent, multi-hop retrieval-augmented generation
where an LLM agent controls the retrieval strategy.
"""

from fastapi import FastAPI

from src.api.routes import router
from src.config import settings

app = FastAPI(
    title="Agentic RAG Pipeline",
    version="1.0.0",
    description=(
        "Production-grade RAG where the LLM agent decides "
        "what, when, and how to retrieve."
    ),
)

app.include_router(router, prefix="/api/v1")


@app.on_event("startup")
async def startup_event() -> None:
    """Initialize application state on startup.

    Validates that required configuration is present and logs
    the active model and retrieval settings.

    Raises:
        RuntimeError: If critical configuration is missing.

    Complexity:
        O(1) — constant-time configuration validation.
    """
    if not settings.openai_api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is required. Set it in your .env file."
        )
