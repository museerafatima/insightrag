"""Follow-up question rewriter using bounded conversation memory."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Sequence

from backend.generation.llm_client import LLMClientError, OpenAICompatibleClient, TokenUsage
from backend.generation.prompts import build_rewrite_messages, sanitize_untrusted_text

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class RewriteResult:
    """Result of rewriting a user question in light of conversation history."""

    original_query: str
    rewritten_query: str
    was_rewritten: bool
    latency_ms: float
    usage: TokenUsage


class QueryRewriter:
    """Rewrites follow-up questions into standalone retrieval queries when history exists."""

    def __init__(
        self,
        llm_client: OpenAICompatibleClient,
        domain_name: str,
        rewrite_model: str | None = None,
        enabled: bool = True,
        max_history_turns: int = 6,
    ) -> None:
        self._llm = llm_client
        self._domain_name = domain_name
        self._rewrite_model = rewrite_model
        self._enabled = enabled
        self._max_history_turns = max_history_turns

    def _trim_history(self, history: Sequence[tuple[str, str]]) -> list[tuple[str, str]]:
        if self._max_history_turns <= 0 or not history:
            return []
        max_messages = self._max_history_turns * 2
        return list(history[-max_messages:])

    async def rewrite(
        self,
        question: str,
        history: Sequence[tuple[str, str]],
    ) -> RewriteResult:
        """Return a standalone query; falls back safely to the sanitized original question."""
        cleaned_question = sanitize_untrusted_text(question)
        trimmed_history = self._trim_history(history)

        if not self._enabled or not trimmed_history:
            return RewriteResult(
                original_query=cleaned_question,
                rewritten_query=cleaned_question,
                was_rewritten=False,
                latency_ms=0.0,
                usage=TokenUsage(),
            )

        messages = build_rewrite_messages(
            question=cleaned_question,
            history=trimmed_history,
            domain_name=self._domain_name,
        )

        try:
            rewritten, usage, latency_ms = await self._llm.complete(
                messages=messages,
                model_override=self._rewrite_model,
                temperature_override=0.0,
                max_tokens_override=128,
            )
            normalized = rewritten.strip().strip('"').strip("'").strip()
            if not normalized:
                return RewriteResult(
                    original_query=cleaned_question,
                    rewritten_query=cleaned_question,
                    was_rewritten=False,
                    latency_ms=latency_ms,
                    usage=usage,
                )

            return RewriteResult(
                original_query=cleaned_question,
                rewritten_query=normalized,
                was_rewritten=(normalized.lower() != cleaned_question.lower()),
                latency_ms=latency_ms,
                usage=usage,
            )
        except LLMClientError as exc:
            logger.warning("Query rewrite failed, falling back to original question: %s", exc)
            return RewriteResult(
                original_query=cleaned_question,
                rewritten_query=cleaned_question,
                was_rewritten=False,
                latency_ms=0.0,
                usage=TokenUsage(),
            )