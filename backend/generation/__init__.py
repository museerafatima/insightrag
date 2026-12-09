"""Generation, follow-up query rewriting, prompt assembly, and streaming service."""

from backend.generation.llm_client import LLMClientError, OpenAICompatibleClient, TokenUsage
from backend.generation.prompts import (
    build_generation_messages,
    build_rewrite_messages,
    sanitize_untrusted_text,
)
from backend.generation.rewriter import QueryRewriter, RewriteResult
from backend.generation.service import (
    ChatTurn,
    GenerationService,
    GenerationStreamEvent,
)

__all__ = [
    "ChatTurn",
    "GenerationService",
    "GenerationStreamEvent",
    "LLMClientError",
    "OpenAICompatibleClient",
    "QueryRewriter",
    "RewriteResult",
    "TokenUsage",
    "build_generation_messages",
    "build_rewrite_messages",
    "sanitize_untrusted_text",
]