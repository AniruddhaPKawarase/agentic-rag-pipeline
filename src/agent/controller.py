"""Core Agentic RAG Controller.

The controller orchestrates the retrieval-augmented generation loop.
Unlike naive RAG, the agent decides which tool to use, assesses whether
retrieved context is sufficient, and performs multi-hop retrieval when needed.

Flow:
    1. Receive user question.
    2. Select the best retrieval tool for the current context.
    3. Execute retrieval with the selected tool.
    4. Assess whether accumulated context is sufficient.
    5. If insufficient and iterations remain, go to step 2.
    6. Generate the final answer with citations.
"""

import json
import time
from typing import Any

from openai import AsyncOpenAI, OpenAIError

from src.agent.models import AgentResponse, Chunk, ToolSelection
from src.agent.tools import BaseRetrievalTool
from src.config import settings

_TOOL_SELECTION_SYSTEM_PROMPT = """You are a retrieval tool selector for a RAG system.
Given a user question and the current retrieval context, select the best tool.

Available tools:
{tools_description}

Respond with JSON only:
{{"tool_name": "<name>", "reasoning": "<why>", "confidence": <0.0-1.0>}}"""

_CONTEXT_ASSESSMENT_SYSTEM_PROMPT = """You are a context sufficiency assessor.
Given a question and retrieved context chunks, determine if there is enough
information to answer the question accurately and completely.

Respond with JSON only:
{{"sufficient": true/false, "reasoning": "<why>"}}"""

_GENERATION_SYSTEM_PROMPT = """You are a precise question-answering assistant.
Answer the question using ONLY the provided context. Cite sources using
[chunk_id] format. If the context is insufficient, say so explicitly.

Context:
{context}"""


class AgenticRAGController:
    """Orchestrates multi-hop retrieval with LLM-driven tool selection.

    The controller maintains a registry of retrieval tools and uses the LLM
    to intelligently select which tool to invoke at each iteration. It
    accumulates context across iterations and decides when enough information
    has been gathered to generate a high-quality answer.

    Attributes:
        tools: Registry of available retrieval tools.
        max_iterations: Maximum number of retrieval rounds.

    Complexity:
        O(m * k) per query where m = iterations and k = chunks per iteration.
        LLM calls are the dominant cost (network-bound, not CPU-bound).
    """

    def __init__(
        self,
        tools: list[BaseRetrievalTool],
        max_iterations: int | None = None,
        openai_client: AsyncOpenAI | None = None,
    ) -> None:
        """Initialize the agentic RAG controller.

        Args:
            tools: List of retrieval tools available to the agent.
            max_iterations: Max retrieval iterations. Defaults to settings value.
            openai_client: Optional pre-configured OpenAI async client.

        Raises:
            ValueError: If tools list is empty.

        Complexity:
            O(t) where t = number of tools (builds tool registry).
        """
        if not tools:
            raise ValueError("At least one retrieval tool is required.")

        self._tools: dict[str, BaseRetrievalTool] = {
            tool.name: tool for tool in tools
        }
        self._max_iterations: int = max_iterations or settings.max_iterations
        self._client: AsyncOpenAI = openai_client or AsyncOpenAI(
            api_key=settings.openai_api_key
        )
        self._model: str = settings.model_name

    async def query(self, question: str) -> AgentResponse:
        """Execute the full agentic RAG pipeline for a question.

        Runs the iterative loop: select tool -> retrieve -> assess context.
        Stops when context is sufficient or max_iterations is reached.

        Args:
            question: The user's question string.

        Returns:
            An AgentResponse containing the answer, citations, and metadata.

        Raises:
            ValueError: If question is empty.
            OpenAIError: If LLM calls fail after the retrieval loop.

        Complexity:
            O(m * k) where m = iterations, k = chunks per retrieval.
            Each iteration involves 1-2 LLM calls (selection + assessment).
        """
        if not question.strip():
            raise ValueError("Question must be a non-empty string.")

        start_time = time.perf_counter()
        accumulated_chunks: list[Chunk] = []
        tools_used: list[str] = []
        iteration = 0

        for iteration in range(1, self._max_iterations + 1):
            tool_selection = await self._select_tool(
                question=question, context=accumulated_chunks
            )
            tools_used.append(tool_selection.tool_name)

            new_chunks = await self._execute_retrieval(
                tool_name=tool_selection.tool_name, query=question
            )
            accumulated_chunks = _merge_chunks(accumulated_chunks, new_chunks)

            if await self._assess_context(
                chunks=accumulated_chunks, question=question
            ):
                break

        answer = await self._generate_answer(
            question=question, context=accumulated_chunks
        )

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        unique_tools = list(dict.fromkeys(tools_used))

        return AgentResponse(
            answer=answer,
            citations=accumulated_chunks,
            tools_used=unique_tools,
            retrieval_rounds=iteration,
            latency_ms=round(elapsed_ms, 1),
        )

    async def _select_tool(
        self, question: str, context: list[Chunk]
    ) -> ToolSelection:
        """Use the LLM to select the best retrieval tool.

        Presents the available tools and current context to the LLM,
        which returns a structured tool selection with reasoning.

        Args:
            question: The user's question.
            context: Chunks accumulated so far (may be empty on first iteration).

        Returns:
            A ToolSelection indicating which tool to use and why.

        Raises:
            OpenAIError: If the LLM call fails.
            KeyError: If the LLM selects a tool not in the registry.

        Complexity:
            O(1) — single LLM call with bounded prompt size.
        """
        tools_desc = "\n".join(
            f"- {name}: {tool.description}"
            for name, tool in self._tools.items()
        )
        context_summary = (
            f"Already retrieved {len(context)} chunks."
            if context
            else "No context retrieved yet."
        )

        system_prompt = _TOOL_SELECTION_SYSTEM_PROMPT.format(
            tools_description=tools_desc
        )

        try:
            response = await self._client.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": (
                            f"Question: {question}\n"
                            f"Current state: {context_summary}"
                        ),
                    },
                ],
                temperature=0.0,
                response_format={"type": "json_object"},
            )
        except OpenAIError as exc:
            raise OpenAIError(
                f"Tool selection LLM call failed: {exc}"
            ) from exc

        content = response.choices[0].message.content or "{}"
        parsed = _parse_json_safe(content)

        tool_name = parsed.get("tool_name", list(self._tools.keys())[0])
        if tool_name not in self._tools:
            tool_name = list(self._tools.keys())[0]

        return ToolSelection(
            tool_name=tool_name,
            reasoning=parsed.get("reasoning", "Fallback selection."),
            confidence=min(1.0, max(0.0, parsed.get("confidence", 0.5))),
        )

    async def _execute_retrieval(
        self, tool_name: str, query: str
    ) -> list[Chunk]:
        """Run the selected retrieval tool.

        Args:
            tool_name: Name of the tool to execute.
            query: The search query to pass to the tool.

        Returns:
            A list of Chunk objects from the retrieval tool.

        Raises:
            KeyError: If tool_name is not in the tool registry.
            ValueError: If the tool raises a validation error.

        Complexity:
            Depends on the selected tool:
            - keyword_search: O(n log n)
            - semantic_search: O(log n)
            - chunk_read: O(1)
        """
        if tool_name not in self._tools:
            raise KeyError(
                f"Tool '{tool_name}' not found. "
                f"Available: {list(self._tools.keys())}"
            )

        tool = self._tools[tool_name]
        return await tool.search(query=query, top_k=5)

    async def _assess_context(
        self, chunks: list[Chunk], question: str
    ) -> bool:
        """Use the LLM to assess whether accumulated context is sufficient.

        Args:
            chunks: All chunks accumulated across retrieval iterations.
            question: The original user question.

        Returns:
            True if context is sufficient to answer, False otherwise.

        Raises:
            OpenAIError: If the LLM call fails.

        Complexity:
            O(1) — single LLM call with bounded context window.
        """
        if not chunks:
            return False

        context_text = "\n\n".join(
            f"[{chunk.id}] {chunk.text}" for chunk in chunks
        )

        try:
            response = await self._client.chat.completions.create(
                model=self._model,
                messages=[
                    {
                        "role": "system",
                        "content": _CONTEXT_ASSESSMENT_SYSTEM_PROMPT,
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Question: {question}\n\n"
                            f"Retrieved context:\n{context_text}"
                        ),
                    },
                ],
                temperature=0.0,
                response_format={"type": "json_object"},
            )
        except OpenAIError:
            return False

        content = response.choices[0].message.content or "{}"
        parsed = _parse_json_safe(content)
        return bool(parsed.get("sufficient", False))

    async def _generate_answer(
        self, question: str, context: list[Chunk]
    ) -> str:
        """Generate the final answer using accumulated context.

        Args:
            question: The original user question.
            context: All accumulated chunks from retrieval iterations.

        Returns:
            The generated answer string with inline citations.

        Raises:
            OpenAIError: If the generation LLM call fails.

        Complexity:
            O(1) — single LLM call. Cost scales with context token count.
        """
        if not context:
            return (
                "I could not retrieve sufficient context to answer "
                "this question. Please try rephrasing or providing "
                "more specific terms."
            )

        context_text = "\n\n".join(
            f"[{chunk.id}] {chunk.text}" for chunk in context
        )
        system_prompt = _GENERATION_SYSTEM_PROMPT.format(context=context_text)

        try:
            response = await self._client.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": question},
                ],
                temperature=0.2,
            )
        except OpenAIError as exc:
            raise OpenAIError(
                f"Answer generation failed: {exc}"
            ) from exc

        return response.choices[0].message.content or ""


def _merge_chunks(
    existing: list[Chunk], new: list[Chunk]
) -> list[Chunk]:
    """Merge new chunks into the existing list, deduplicating by ID.

    Preserves the order of existing chunks and appends genuinely new ones.

    Args:
        existing: Previously accumulated chunks.
        new: Newly retrieved chunks to merge in.

    Returns:
        A new list containing all unique chunks.

    Complexity:
        O(e + n) where e = len(existing), n = len(new).
    """
    seen_ids: set[str] = {chunk.id for chunk in existing}
    merged = list(existing)
    for chunk in new:
        if chunk.id not in seen_ids:
            seen_ids.add(chunk.id)
            merged.append(chunk)
    return merged


def _parse_json_safe(text: str) -> dict[str, Any]:
    """Parse a JSON string, returning an empty dict on failure.

    Args:
        text: The JSON string to parse.

    Returns:
        Parsed dictionary, or empty dict if parsing fails.

    Complexity:
        O(n) where n = length of the text.
    """
    try:
        return dict(json.loads(text))
    except (json.JSONDecodeError, TypeError, ValueError):
        return {}
