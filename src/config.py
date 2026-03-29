"""Application configuration via Pydantic Settings.

Loads configuration from environment variables and .env files.
All settings are validated at startup to fail fast on misconfiguration.
"""

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables.

    Attributes:
        openai_api_key: OpenAI API key for LLM and embedding calls.
        pinecone_api_key: Pinecone API key for vector search operations.
        pinecone_index: Name of the Pinecone index to query.
        model_name: OpenAI model identifier for generation.
        max_iterations: Maximum retrieval loop iterations before forcing generation.

    Complexity:
        O(1) — settings are loaded once at import time.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    openai_api_key: str = Field(
        default="",
        description="OpenAI API key for LLM and embedding calls.",
    )
    pinecone_api_key: str = Field(
        default="",
        description="Pinecone API key for vector search operations.",
    )
    pinecone_index: str = Field(
        default="agentic-rag",
        description="Name of the Pinecone index to query.",
    )
    model_name: str = Field(
        default="gpt-4o",
        description="OpenAI model identifier for generation.",
    )
    max_iterations: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Maximum retrieval loop iterations.",
    )

    @field_validator("max_iterations")
    @classmethod
    def validate_max_iterations(cls, value: int) -> int:
        """Ensure max_iterations is within a sane range.

        Args:
            value: The proposed max_iterations value.

        Returns:
            The validated max_iterations value.

        Raises:
            ValueError: If value is outside the allowed range [1, 20].

        Complexity:
            O(1) — single comparison.
        """
        if value < 1 or value > 20:
            raise ValueError(
                f"max_iterations must be between 1 and 20, got {value}"
            )
        return value


settings = Settings()
