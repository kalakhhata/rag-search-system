"""
RAG (Retrieval-Augmented Generation) pipeline.

Assembles a context string from retrieved chunks and calls the OpenAI
Chat Completions API to generate a grounded answer.
"""

from __future__ import annotations

import logging

from openai import AsyncOpenAI

from shared.config import settings
from shared.models import SearchResult

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the user's question based only on "
    "the provided context. If the answer is not present in the context, "
    "respond with: \"I don't have enough information in the provided documents "
    "to answer that question.\" Do not make up facts."
)


class RAGPipeline:
    """
    Constructs a prompt from retrieved source chunks and queries the LLM.

    The context window is capped at settings.top_k_rerank sources to keep
    prompt size predictable and latency low.
    """

    def __init__(self) -> None:
        self._client = AsyncOpenAI(api_key=settings.openai_api_key)

    async def answer(self, query: str, sources: list[SearchResult]) -> str:
        """
        Generate an answer for *query* using *sources* as context.

        Args:
            query:   The user's question.
            sources: Reranked list of SearchResult objects used as context.

        Returns:
            Answer string from the LLM.
        """
        if not sources:
            return (
                "No relevant documents were found. Please upload documents "
                "before querying."
            )

        context_blocks = []
        for i, src in enumerate(sources, 1):
            context_blocks.append(
                f"[Source {i} | file: {src.filename} | chunk: {src.chunk_id}]\n"
                f"{src.content}"
            )
        context = "\n\n---\n\n".join(context_blocks)
        user_message = f"Context:\n{context}\n\nQuestion: {query}"

        logger.debug(
            "RAG call — model=%s sources=%d query_len=%d",
            settings.llm_model,
            len(sources),
            len(query),
        )

        response = await self._client.chat.completions.create(
            model=settings.llm_model,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            max_tokens=500,
            temperature=0.1,
        )
        return response.choices[0].message.content or "No answer generated."
