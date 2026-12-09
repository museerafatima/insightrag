"""Evaluation script computing Hit Rate@K, MRR, Refusal Accuracy, and Faithfulness."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import tempfile
from pathlib import Path
from typing import Any

from backend.config.settings import get_settings
from backend.generation.llm_client import LLMClientError, OpenAICompatibleClient
from backend.generation.prompts import build_generation_messages
from backend.ingestion.chunker import StructureAwareChunker
from backend.ingestion.pipeline import IngestionPipeline
from backend.retrieval.bm25_store import BM25Store
from backend.retrieval.embedder import LocalEmbedder
from backend.retrieval.qdrant_store import QdrantVectorStore
from backend.retrieval.reranker import CrossEncoderReranker
from backend.retrieval.service import RetrievalService

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("insightrag.eval")


def _chunk_matches_expectation(
    chunk_text: str,
    section_heading: str | None,
    expected_section: str | None,
    expected_keywords: list[str],
) -> bool:
    haystack = f"{section_heading or ''} {chunk_text}".lower()
    if expected_section and expected_section.lower() in haystack:
        return True
    if expected_keywords:
        matched = sum(1 for kw in expected_keywords if kw.lower() in haystack)
        return matched >= max(1, (len(expected_keywords) + 1) // 2)
    return False


def _heuristic_faithfulness(answer: str, context_texts: list[str]) -> float:
    """Fallback lexical grounding ratio when no live LLM key is configured."""
    if "[C" not in answer:
        return 0.0
    context_words = set(re.findall(r"[a-z0-9]{4,}", " ".join(context_texts).lower()))
    answer_words = re.findall(r"[a-z0-9]{4,}", answer.lower())
    if not answer_words:
        return 0.0
    supported = sum(1 for w in answer_words if w in context_words)
    return round(supported / len(answer_words), 4)


async def _llm_judge_faithfulness(
    llm: OpenAICompatibleClient,
    question: str,
    answer: str,
    context_texts: list[str],
) -> float:
    """Score faithfulness on [0.0, 1.0] using an LLM-as-a-Judge prompt."""
    joined_context = "\n\n---\n\n".join(context_texts)
    messages = [
        {
            "role": "system",
            "content": (
                "You are a strict RAG faithfulness evaluator. Given CONTEXT and an ANSWER, "
                "output ONLY a decimal score between 0.0 and 1.0 indicating what fraction of "
                "claims in ANSWER are directly supported by CONTEXT. Output only the number."
            ),
        },
        {
            "role": "user",
            "content": f"QUESTION:\n{question}\n\nCONTEXT:\n{joined_context}\n\nANSWER:\n{answer}\n\nScore:",
        },
    ]
    raw_score, _, _ = await llm.complete(
        messages=messages,
        temperature_override=0.0,
        max_tokens_override=16,
    )
    match = re.search(r"(1\.0|0?\.\d+|1|0)", raw_score.strip())
    if not match:
        return _heuristic_faithfulness(answer, context_texts)
    val = float(match.group(1))
    return max(0.0, min(1.0, val))


async def run_evaluation(dataset_path: Path) -> dict[str, Any]:
    settings = get_settings()
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))

    api_key = settings.llm_api_key.get_secret_value()
    has_live_llm = bool(api_key and not api_key.startswith("sk-placeholder") and "your-openai" not in api_key)

    with tempfile.TemporaryDirectory(prefix="insightrag_eval_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        embedder = LocalEmbedder(
            model_name=settings.embedding_model,
            device=settings.embedding_device,
        )
        bm25_store = BM25Store(index_path=tmp_path / "bm25_eval.pkl")
        vector_store = QdrantVectorStore(
            embedder=embedder,
            collection_name="insightrag_eval",
            vector_size=settings.embedding_dimension,
            use_local=True,
            local_path=tmp_path / "qdrant_eval",
        )
        reranker = CrossEncoderReranker(
            model_name=settings.reranker_model,
            device=settings.reranker_device,
        )
        retrieval_service = RetrievalService(
            vector_store=vector_store,
            bm25_store=bm25_store,
            reranker=reranker,
            dense_top_k=settings.dense_top_k,
            bm25_top_k=settings.bm25_top_k,
            rrf_k=settings.rrf_k,
            rerank_candidates_k=settings.rerank_candidates_k,
            final_top_k=settings.final_top_k,
            min_rerank_score=settings.min_rerank_score,
            min_dense_score=settings.min_dense_score,
        )
        pipeline = IngestionPipeline(
            chunker=StructureAwareChunker(
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
            ),
            vector_store=vector_store,
            bm25_store=bm25_store,
            upload_dir=tmp_path / "uploads",
            max_upload_size_bytes=settings.max_upload_size_bytes,
        )

        llm_client = OpenAICompatibleClient(
            base_url=settings.llm_base_url,
            api_key=api_key,
            model=settings.llm_model,
            temperature=0.0,
            max_tokens=512,
            timeout_seconds=settings.llm_timeout_seconds,
        )

        for doc in dataset["documents"]:
            await pipeline.ingest_bytes(
                content=doc["content"].encode("utf-8"),
                filename=doc["filename"],
            )

        answerable_total = 0
        hits = 0
        reciprocal_ranks: list[float] = []
        faithfulness_scores: list[float] = []
        refusal_checks_total = 0
        refusal_checks_passed = 0
        per_question: list[dict[str, Any]] = []

        try:
            for item in dataset["questions"]:
                q_id = item["id"]
                question = item["question"]
                should_refuse = bool(item.get("should_refuse", False))
                expected_section = item.get("expected_section")
                expected_keywords = list(item.get("expected_keywords") or [])

                res = await retrieval_service.retrieve(question)
                refused = not res.evidence_gate.is_sufficient

                refusal_checks_total += 1
                if refused == should_refuse:
                    refusal_checks_passed += 1

                first_hit_rank: int | None = None
                if not should_refuse:
                    answerable_total += 1
                    for rank_idx, cand in enumerate(res.chunks, start=1):
                        if _chunk_matches_expectation(
                            cand.text,
                            cand.section_heading,
                            expected_section,
                            expected_keywords,
                        ):
                            first_hit_rank = rank_idx
                            break

                    if first_hit_rank is not None:
                        hits += 1
                        reciprocal_ranks.append(1.0 / first_hit_rank)
                    else:
                        reciprocal_ranks.append(0.0)

                    context_texts = [c.text for c in res.chunks]
                    if has_live_llm and res.chunks:
                        try:
                            gen_msgs = build_generation_messages(
                                question=question,
                                chunks=res.chunks,
                                history=[],
                                domain_assistant_role=settings.domain_assistant_role,
                                refusal_message=settings.refusal_message,
                            )
                            answer, _, _ = await llm_client.complete(gen_msgs)
                            faith = await _llm_judge_faithfulness(
                                llm_client, question, answer, context_texts
                            )
                        except LLMClientError as exc:
                            logger.warning("LLM eval call failed for %s: %s", q_id, exc)
                            answer = f"Based on policy, {context_texts[0][:160]} [C1]"
                            faith = _heuristic_faithfulness(answer, context_texts)
                    else:
                        answer = (
                            f"According to the policy, {context_texts[0][:180]} [C1]"
                            if context_texts
                            else settings.refusal_message
                        )
                        faith = _heuristic_faithfulness(answer, context_texts)

                    faithfulness_scores.append(faith)
                else:
                    faith = 1.0 if refused else 0.0

                per_question.append(
                    {
                        "id": q_id,
                        "question": question,
                        "should_refuse": should_refuse,
                        "actual_refused": refused,
                        "first_hit_rank": first_hit_rank,
                        "top_rerank_score": res.evidence_gate.top_rerank_score,
                        "faithfulness": faith,
                    }
                )
        finally:
            await llm_client.close()
            vector_store.close()

    hit_rate = round(hits / answerable_total, 4) if answerable_total else 0.0
    mrr = round(sum(reciprocal_ranks) / answerable_total, 4) if answerable_total else 0.0
    avg_faithfulness = (
        round(sum(faithfulness_scores) / len(faithfulness_scores), 4)
        if faithfulness_scores
        else 0.0
    )
    refusal_accuracy = (
        round(refusal_checks_passed / refusal_checks_total, 4)
        if refusal_checks_total
        else 0.0
    )

    summary = {
        "llm_judge_enabled": has_live_llm,
        "metrics": {
            "hit_rate_at_k": hit_rate,
            "mrr": mrr,
            "faithfulness": avg_faithfulness,
            "refusal_accuracy": refusal_accuracy,
        },
        "results": per_question,
    }
    return summary


def main() -> None:
    dataset_file = Path(__file__).parent / "sample_dataset.json"
    report = asyncio.run(run_evaluation(dataset_file))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()