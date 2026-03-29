"""Tests for the AgenticRAGController.

Covers the core agent loop: tool selection, retrieval execution,
context assessment, answer generation, and the full query pipeline.
"""

from unittest.mock import AsyncMock, MagicMock

import pytest

from src.agent.controller import AgenticRAGController, _merge_chunks, _parse_json_safe
from src.agent.models import AgentResponse, Chunk
from src.agent.tools import ChunkReadTool, KeywordSearchTool


class TestAgenticRAGController:
    """Test suite for the AgenticRAGController class."""

    def test_init_requires_tools(self) -> None:
        """Controller raises ValueError when initialized with empty tools list.

        Complexity:
            O(1) — single validation check.
        """
        with pytest.raises(ValueError, match="At least one retrieval tool"):
            AgenticRAGController(tools=[])

    @pytest.mark.asyncio
    async def test_query_empty_question_raises(
        self, controller_with_mocks: AgenticRAGController
    ) -> None:
        """Controller raises ValueError for empty question strings.

        Args:
            controller_with_mocks: Fixture providing a mocked controller.

        Complexity:
            O(1) — single validation check.
        """
        with pytest.raises(ValueError, match="non-empty string"):
            await controller_with_mocks.query(question="")

    @pytest.mark.asyncio
    async def test_query_whitespace_question_raises(
        self, controller_with_mocks: AgenticRAGController
    ) -> None:
        """Controller raises ValueError for whitespace-only questions.

        Args:
            controller_with_mocks: Fixture providing a mocked controller.

        Complexity:
            O(1) — single validation check.
        """
        with pytest.raises(ValueError, match="non-empty string"):
            await controller_with_mocks.query(question="   ")

    @pytest.mark.asyncio
    async def test_query_returns_agent_response(
        self, controller_with_mocks: AgenticRAGController
    ) -> None:
        """Full query pipeline returns a valid AgentResponse.

        Args:
            controller_with_mocks: Fixture providing a mocked controller.

        Complexity:
            O(m * k) where m = iterations, k = chunks per retrieval.
        """
        response = await controller_with_mocks.query(
            question="What are transformers?"
        )

        assert isinstance(response, AgentResponse)
        assert response.answer
        assert response.retrieval_rounds >= 1
        assert response.latency_ms > 0.0
        assert len(response.tools_used) >= 1

    @pytest.mark.asyncio
    async def test_query_includes_citations(
        self, controller_with_mocks: AgenticRAGController
    ) -> None:
        """Query response includes citation chunks from retrieval.

        Args:
            controller_with_mocks: Fixture providing a mocked controller.

        Complexity:
            O(m * k) — full query pipeline.
        """
        response = await controller_with_mocks.query(
            question="How does BM25 work?"
        )

        assert isinstance(response.citations, list)
        for citation in response.citations:
            assert isinstance(citation, Chunk)
            assert citation.id
            assert citation.text

    @pytest.mark.asyncio
    async def test_max_iterations_respected(
        self,
        keyword_tool: KeywordSearchTool,
        chunk_read_tool: ChunkReadTool,
    ) -> None:
        """Controller stops after max_iterations even if context is never sufficient.

        Args:
            keyword_tool: Fixture providing a keyword search tool.
            chunk_read_tool: Fixture providing a chunk read tool.

        Complexity:
            O(m) where m = max_iterations.
        """
        client = AsyncMock()

        tool_choice = MagicMock()
        tool_choice.message.content = (
            '{"tool_name": "keyword_search", '
            '"reasoning": "Need keywords.", '
            '"confidence": 0.8}'
        )
        tool_response = MagicMock()
        tool_response.choices = [tool_choice]

        insufficient_choice = MagicMock()
        insufficient_choice.message.content = (
            '{"sufficient": false, "reasoning": "Need more context."}'
        )
        insufficient_response = MagicMock()
        insufficient_response.choices = [insufficient_choice]

        answer_choice = MagicMock()
        answer_choice.message.content = "Best effort answer."
        answer_response = MagicMock()
        answer_response.choices = [answer_choice]

        max_iter = 2
        # 2 iterations * 2 calls (select + assess) + 1 generate
        side_effects = []
        for _ in range(max_iter):
            side_effects.append(tool_response)
            side_effects.append(insufficient_response)
        side_effects.append(answer_response)

        client.chat.completions.create.side_effect = side_effects

        controller = AgenticRAGController(
            tools=[keyword_tool, chunk_read_tool],
            max_iterations=max_iter,
            openai_client=client,
        )

        response = await controller.query(question="What is attention?")
        assert response.retrieval_rounds == max_iter


class TestMergeChunks:
    """Test suite for the _merge_chunks utility function."""

    def test_merge_empty_lists(self) -> None:
        """Merging two empty lists returns an empty list.

        Complexity:
            O(1) — no items to process.
        """
        result = _merge_chunks([], [])
        assert result == []

    def test_merge_deduplicates_by_id(self) -> None:
        """Chunks with the same ID are not duplicated.

        Complexity:
            O(e + n) — linear in total chunk count.
        """
        chunk_a = Chunk(id="c1", text="Hello", score=0.9, source="test")
        chunk_b = Chunk(id="c1", text="Hello again", score=0.8, source="test")
        chunk_c = Chunk(id="c2", text="World", score=0.7, source="test")

        result = _merge_chunks([chunk_a], [chunk_b, chunk_c])
        assert len(result) == 2
        assert result[0].id == "c1"
        assert result[1].id == "c2"

    def test_merge_preserves_existing_order(self) -> None:
        """Existing chunks maintain their original order.

        Complexity:
            O(e + n) — linear merge.
        """
        existing = [
            Chunk(id="c1", text="First", score=0.9, source="test"),
            Chunk(id="c2", text="Second", score=0.8, source="test"),
        ]
        new = [
            Chunk(id="c3", text="Third", score=0.7, source="test"),
        ]

        result = _merge_chunks(existing, new)
        assert [c.id for c in result] == ["c1", "c2", "c3"]


class TestParseJsonSafe:
    """Test suite for the _parse_json_safe utility function."""

    def test_valid_json(self) -> None:
        """Valid JSON is parsed correctly.

        Complexity:
            O(n) — linear in JSON string length.
        """
        result = _parse_json_safe('{"key": "value"}')
        assert result == {"key": "value"}

    def test_invalid_json_returns_empty_dict(self) -> None:
        """Invalid JSON returns an empty dictionary.

        Complexity:
            O(n) — attempted parse.
        """
        result = _parse_json_safe("not json at all")
        assert result == {}

    def test_empty_string_returns_empty_dict(self) -> None:
        """Empty string returns an empty dictionary.

        Complexity:
            O(1) — immediate failure.
        """
        result = _parse_json_safe("")
        assert result == {}
