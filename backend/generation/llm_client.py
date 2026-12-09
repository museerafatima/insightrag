"""Async OpenAI-compatible LLM client supporting streaming, non-streaming, and token usage."""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import tiktoken
from openai import APIError, APITimeoutError, AsyncOpenAI

logger = logging.getLogger(__name__)


class LLMClientError(RuntimeError):
    """Raised when an OpenAI-compatible LLM request fails or times out."""


@dataclass(slots=True)
class TokenUsage:
    """Prompt, completion, and total token counts for an LLM call."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated: bool = False

    def add(self, other: "TokenUsage") -> None:
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.total_tokens += other.total_tokens
        if other.estimated:
            self.estimated = True

    def to_dict(self) -> dict[str, int | bool]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "estimated": self.estimated,
        }


def estimate_messages_tokens(messages: list[dict[str, str]], model_name: str = "gpt-4o-mini") -> int:
    """Estimate token count for chat messages using tiktoken with character fallback."""
    try:
        encoding = tiktoken.encoding_for_model(model_name)
    except KeyError:
        encoding = tiktoken.get_encoding("cl100k_base")

    total = 0
    for msg in messages:
        total += 4
        for val in msg.values():
            total += len(encoding.encode(val))
    total += 2
    return total


def estimate_text_tokens(text: str, model_name: str = "gpt-4o-mini") -> int:
    """Estimate token count for a single completion string."""
    if not text:
        return 0
    try:
        encoding = tiktoken.encoding_for_model(model_name)
    except KeyError:
        encoding = tiktoken.get_encoding("cl100k_base")
    return len(encoding.encode(text))


class OpenAICompatibleClient:
    """Async client targeting any OpenAI-compatible Chat Completions endpoint."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        temperature: float = 0.1,
        max_tokens: int = 1024,
        timeout_seconds: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_seconds = timeout_seconds
        self._client = AsyncOpenAI(
            base_url=self.base_url,
            api_key=api_key,
            timeout=self.timeout_seconds,
        )

    async def complete(
        self,
        messages: list[dict[str, str]],
        model_override: str | None = None,
        temperature_override: float | None = None,
        max_tokens_override: int | None = None,
    ) -> tuple[str, TokenUsage, float]:
        """Execute a non-streaming chat completion and return (text, usage, latency_ms)."""
        target_model = model_override or self.model
        temp = self.temperature if temperature_override is None else temperature_override
        max_tok = self.max_tokens if max_tokens_override is None else max_tokens_override

        start = time.perf_counter()
        try:
            response = await self._client.chat.completions.create(
                model=target_model,
                messages=messages,  # type: ignore[arg-type]
                temperature=temp,
                max_tokens=max_tok,
                stream=False,
            )
        except APITimeoutError as exc:
            raise LLMClientError(f"LLM request timed out after {self.timeout_seconds}s") from exc
        except APIError as exc:
            raise LLMClientError(f"LLM API error ({exc.status_code}): {exc.message}") from exc
        except Exception as exc:
            raise LLMClientError(f"Unexpected LLM client error: {exc}") from exc

        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        content = ""
        if response.choices and response.choices[0].message:
            content = (response.choices[0].message.content or "").strip()

        usage = TokenUsage()
        if response.usage:
            usage = TokenUsage(
                prompt_tokens=int(response.usage.prompt_tokens or 0),
                completion_tokens=int(response.usage.completion_tokens or 0),
                total_tokens=int(response.usage.total_tokens or 0),
                estimated=False,
            )
        else:
            prompt_est = estimate_messages_tokens(messages, target_model)
            comp_est = estimate_text_tokens(content, target_model)
            usage = TokenUsage(
                prompt_tokens=prompt_est,
                completion_tokens=comp_est,
                total_tokens=prompt_est + comp_est,
                estimated=True,
            )

        return content, usage, latency_ms

    async def stream_complete(
        self,
        messages: list[dict[str, str]],
        model_override: str | None = None,
        temperature_override: float | None = None,
        max_tokens_override: int | None = None,
    ) -> AsyncIterator[tuple[str, TokenUsage | None, float | None]]:
        """Yield (delta_text, final_usage_or_none, final_latency_ms_or_none) chunks."""
        target_model = model_override or self.model
        temp = self.temperature if temperature_override is None else temperature_override
        max_tok = self.max_tokens if max_tokens_override is None else max_tokens_override

        start = time.perf_counter()
        collected_parts: list[str] = []
        reported_usage: TokenUsage | None = None

        create_kwargs: dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "temperature": temp,
            "max_tokens": max_tok,
            "stream": True,
            "stream_options": {"include_usage": True},
        }

        try:
            stream = await self._client.chat.completions.create(**create_kwargs)
            async for chunk in stream:
                if getattr(chunk, "usage", None):
                    u = chunk.usage
                    reported_usage = TokenUsage(
                        prompt_tokens=int(getattr(u, "prompt_tokens", 0) or 0),
                        completion_tokens=int(getattr(u, "completion_tokens", 0) or 0),
                        total_tokens=int(getattr(u, "total_tokens", 0) or 0),
                        estimated=False,
                    )

                choices = getattr(chunk, "choices", None) or []
                if not choices:
                    continue
                delta = getattr(choices[0], "delta", None)
                delta_text = getattr(delta, "content", None) if delta else None
                if delta_text:
                    collected_parts.append(delta_text)
                    yield delta_text, None, None
        except APITimeoutError as exc:
            raise LLMClientError(f"LLM streaming timed out after {self.timeout_seconds}s") from exc
        except APIError as exc:
            raise LLMClientError(f"LLM streaming API error ({exc.status_code}): {exc.message}") from exc
        except Exception as exc:
            raise LLMClientError(f"Unexpected LLM streaming error: {exc}") from exc

        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        full_answer = "".join(collected_parts)

        if reported_usage is None:
            prompt_est = estimate_messages_tokens(messages, target_model)
            comp_est = estimate_text_tokens(full_answer, target_model)
            reported_usage = TokenUsage(
                prompt_tokens=prompt_est,
                completion_tokens=comp_est,
                total_tokens=prompt_est + comp_est,
                estimated=True,
            )

        yield "", reported_usage, latency_ms

    async def close(self) -> None:
        """Close underlying async HTTP client."""
        await self._client.close()