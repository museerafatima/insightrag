"""Generation orchestration combining query rewriting, hybrid retrieval, gating, and streaming."""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

from backend.generation.llm_client import LLMClientError, OpenAICompatibleClient, TokenUsage
from backend.generation.prompts import build_generation_messages
from backend.generation.rewriter import QueryRewriter
from backend.retrieval.service import RetrievalService

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class ChatTurn:
    """Single conversation turn stored in session memory."""

    role: Literal["user", "assistant"]
    content: str


@dataclass(slots=True)
class GenerationStreamEvent:
    """Structured event emitted during answer generation and streaming."""

    event_type: Literal["metadata", "token", "refusal", "done", "error"]
    data: dict[str, Any] = field(default_factory=dict)


class GenerationService:
    """Coordinates query rewriting, retrieval, evidence gating, and LLM streaming/completion."""

    def __init__(
        self,
        retrieval_service: RetrievalService,
        rewriter: QueryRewriter,
        llm_client: OpenAICompatibleClient,
        domain_assistant_role: str,
        refusal_message: str,
        max_history_turns: int = 6,
    ) -> None:
        self._retrieval = retrieval_service
        self._rewriter = rewriter
        self._llm = llm_client
        self._domain_assistant_role = domain_assistant_role
        self._refusal_message = refusal_message
        self._max_history_turns = max_history_turns

    def _recent_history_pairs(self, history: Sequence[ChatTurn]) -> list[tuple[str, str]]:
        if self._max_history_turns <= 0 or not history:
            return []
        max_msgs = self._max_history_turns * 2
        return [(turn.role, turn.content) for turn in history[-max_msgs:]]

    def _build_inspector_payload(
        self,
        original_query: str,
        rewritten_query: str,
        was_rewritten: bool,
        rewrite_ms: float,
        retrieval_result: Any,
        generation_ms: float,
        token_usage: TokenUsage,
        refused: bool,
        refusal_reason: str | None,
    ) -> dict[str, Any]:
        diag = retrieval_result.diagnostics
        gate = retrieval_result.evidence_gate
        total_ms = round(rewrite_ms + diag.total_retrieval_ms + generation_ms, 2)

        return {
            "original_query": original_query,
            "rewritten_query": rewritten_query,
            "was_rewritten": was_rewritten,
            "refused": refused,
            "refusal_reason": refusal_reason,
            "evidence_gate": {
                "is_sufficient": gate.is_sufficient,
                "reason": gate.reason,
                "top_rerank_score": gate.top_rerank_score,
                "top_dense_score": gate.top_dense_score,
            },
            "chunks": [c.to_inspector_dict() for c in retrieval_result.all_reranked_candidates],
            "cited_chunks": [c.to_inspector_dict() for c in retrieval_result.chunks],
            "latencies_ms": {
                "query_rewrite": round(rewrite_ms, 2),
                "dense_search": diag.dense_search_ms,
                "bm25_search": diag.bm25_search_ms,
                "rrf_fusion": diag.fusion_ms,
                "cross_encoder_rerank": diag.rerank_ms,
                "retrieval_total": diag.total_retrieval_ms,
                "llm_generation": round(generation_ms, 2),
                "end_to_end": total_ms,
            },
            "candidate_counts": {
                "dense_hits": diag.dense_hits_count,
                "bm25_hits": diag.bm25_hits_count,
                "fused_candidates": diag.fused_candidates_count,
                "reranked_candidates": diag.reranked_count,
            },
            "token_usage": token_usage.to_dict(),
        }

    async def stream_answer(
        self,
        question: str,
        history: Sequence[ChatTurn],
    ) -> AsyncIterator[GenerationStreamEvent]:
        """Run rewrite -> hybrid retrieval -> evidence gate -> streaming LLM generation."""
        history_pairs = self._recent_history_pairs(history)

        rewrite_res = await self._rewriter.rewrite(question=question, history=history_pairs)
        retrieval_res = await self._retrieval.retrieve(query=rewrite_res.rewritten_query)

        total_usage = TokenUsage()
        total_usage.add(rewrite_res.usage)

        if not retrieval_res.evidence_gate.is_sufficient:
            inspector = self._build_inspector_payload(
                original_query=rewrite_res.original_query,
                rewritten_query=rewrite_res.rewritten_query,
                was_rewritten=rewrite_res.was_rewritten,
                rewrite_ms=rewrite_res.latency_ms,
                retrieval_result=retrieval_res,
                generation_ms=0.0,
                token_usage=total_usage,
                refused=True,
                refusal_reason=retrieval_res.evidence_gate.reason,
            )
            yield GenerationStreamEvent(
                event_type="metadata",
                data={"inspector": inspector},
            )
            yield GenerationStreamEvent(
                event_type="refusal",
                data={
                    "answer": self._refusal_message,
                    "reason": retrieval_res.evidence_gate.reason,
                },
            )
            yield GenerationStreamEvent(
                event_type="done",
                data={
                    "answer": self._refusal_message,
                    "refused": True,
                    "inspector": inspector,
                },
            )
            return

        messages = build_generation_messages(
            question=rewrite_res.rewritten_query,
            chunks=retrieval_res.chunks,
            history=history_pairs,
            domain_assistant_role=self._domain_assistant_role,
            refusal_message=self._refusal_message,
        )

        initial_inspector = self._build_inspector_payload(
            original_query=rewrite_res.original_query,
            rewritten_query=rewrite_res.rewritten_query,
            was_rewritten=rewrite_res.was_rewritten,
            rewrite_ms=rewrite_res.latency_ms,
            retrieval_result=retrieval_res,
            generation_ms=0.0,
            token_usage=total_usage,
            refused=False,
            refusal_reason=None,
        )
        yield GenerationStreamEvent(
            event_type="metadata",
            data={"inspector": initial_inspector},
        )

        gen_start = time.perf_counter()
        answer_chunks: list[str] = []
        stream_usage = TokenUsage()
        reported_gen_ms: float | None = None

        try:
            async for delta, u, ms in self._llm.stream_complete(messages=messages):
                if delta:
                    answer_chunks.append(delta)
                    yield GenerationStreamEvent(event_type="token", data={"token": delta})
                if u is not None:
                    stream_usage = u
                if ms is not None:
                    reported_gen_ms = ms
        except LLMClientError as exc:
            logger.error("Answer generation failed: %s", exc)
            yield GenerationStreamEvent(
                event_type="error",
                data={"message": str(exc)},
            )
            return

        gen_ms = reported_gen_ms if reported_gen_ms is not None else (time.perf_counter() - gen_start) * 1000.0
        total_usage.add(stream_usage)
        full_answer = "".join(answer_chunks).strip() or self._refusal_message

        final_inspector = self._build_inspector_payload(
            original_query=rewrite_res.original_query,
            rewritten_query=rewrite_res.rewritten_query,
            was_rewritten=rewrite_res.was_rewritten,
            rewrite_ms=rewrite_res.latency_ms,
            retrieval_result=retrieval_res,
            generation_ms=gen_ms,
            token_usage=total_usage,
            refused=False,
            refusal_reason=None,
        )

        yield GenerationStreamEvent(
            event_type="done",
            data={
                "answer": full_answer,
                "refused": False,
                "inspector": final_inspector,
            },
        )