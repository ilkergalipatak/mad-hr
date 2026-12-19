"""Asynchronous client for OpenAI-compatible LLM servers (e.g. vLLM), httpx + Bearer auth.

- chat(): streaming generation with retry and timeout
- chat_json(): JSON-mode call with optional pydantic validation
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import sys
from typing import TypeVar

import httpx
from pydantic import BaseModel

from config.settings import settings

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)
_THINK_CLOSE_RE = re.compile(r"</think\s*>", re.IGNORECASE)
# Untagged reasoning trace: Qwen3 models may start plain-text output with a
# block such as "Here's a thinking process:".
_THINK_PLAIN_RE = re.compile(
    r"^\s*(here'?s\s+(a|my)\s+thinking\s+process|thinking\s+process\s*:|"
    r"let'?s\s+think\s+step\s+by\s+step)",
    re.IGNORECASE,
)


def strip_thinking(raw: str) -> str:
    """Remove the model's reasoning trace from generated text.

    Without this, plain-text generations can contain the reasoning trace,
    which distorts every answer-quality metric.
    """
    if not raw:
        return ""
    text = raw
    # Most reliable boundary: everything after the last </think> tag.
    closings = list(_THINK_CLOSE_RE.finditer(text))
    if closings:
        text = text[closings[-1].end():]
        return text.strip()
    # No tag but the text starts with a reasoning pattern: keep what follows
    # the last "(Output Generation)"-like marker.
    if _THINK_PLAIN_RE.match(text):
        for marker in ("*(Output Generation)*", "(Output Generation)", "*Output Generation*"):
            if marker in text:
                return text.split(marker)[-1].strip()
    return text.strip()


def _strip_safely(raw: str) -> str:
    """strip_thinking, falling back to the raw text if the result is empty.

    If the model produced only a reasoning trace, stripping would silently
    return an empty answer; an empty answer is worse than an unclean one.
    """
    stripped = strip_thinking(raw)
    if stripped:
        return stripped
    if raw and raw.strip():
        logger.warning("strip_thinking returned an empty result; falling back to raw text (length=%d)", len(raw))
        return raw.strip()
    return ""


def parse_json(raw: str) -> dict:
    """Safely extract a JSON object from LLM output."""
    text = raw

    # Ignore <think> blocks (Qwen and similar models).
    if "</think>" in text:
        text = text.split("</think>")[-1]

    fence = _FENCE_RE.search(text)
    if fence:
        text = fence.group(1)

    object_start = text.find("{")
    array_start = text.find("[")
    starts = [pos for pos in (object_start, array_start) if pos >= 0]
    if not starts:
        raise ValueError(f"No JSON found in LLM output: {raw[:200]!r}")
    start = min(starts)

    try:
        decoder = json.JSONDecoder(strict=False)
        obj, _ = decoder.raw_decode(text[start:])
        if not isinstance(obj, dict):
            raise ValueError(f"LLM output must be a JSON object; got {type(obj).__name__}")
        return obj
    except json.JSONDecodeError as exc:
        raise ValueError(f"Could not parse JSON from LLM output: {exc}")


class VLLMClient:
    """Asynchronous OpenAI-compatible LLM client.

    CONCURRENCY: the semaphore is shared at CLASS level. The pipeline creates
    several clients (router, advocate, opponent, judge); a per-instance
    semaphore would not bound the total load. The class-level semaphore limits
    concurrent requests of all clients to `settings.max_concurrent_requests`.
    """

    _semaphore: "asyncio.Semaphore | None" = None
    _semaphore_limit: int = 0

    @classmethod
    def _get_semaphore(cls) -> "asyncio.Semaphore":
        limit = max(1, settings.max_concurrent_requests)
        # Rebuild the semaphore if the setting changes at runtime.
        if cls._semaphore is None or cls._semaphore_limit != limit:
            cls._semaphore = asyncio.Semaphore(limit)
            cls._semaphore_limit = limit
        return cls._semaphore

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        # None -> settings.stream_echo (off by default; parallel streams would interleave on stdout).
        show_stream_output: bool | None = None,
    ):
        self.base_url = (base_url or settings.llm_base_url).rstrip("/")
        self.model = model or settings.llm_model
        self.api_key = api_key or settings.llm_api_key
        self.show_stream_output = (
            settings.stream_echo if show_stream_output is None else show_stream_output
        )

        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            headers=headers,
            timeout=httpx.Timeout(settings.llm_timeout, connect=30.0),
        )

    async def chat(
        self,
        system: str,
        user: str,
        *,
        json_mode: bool = False,
        temperature: float | None = None,
        enable_thinking: bool | None = None,
    ) -> str:
        """Plain-text generation.

        enable_thinking:
            None  -> settings.enable_thinking_generation (default False).
            False -> reasoning disabled on the server AND stripped from the text.
            True  -> reasoning left on (debugging only).
        """
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

        payload: dict = {
            "model": self.model,
            "messages": messages,
            "stream": True,  # streaming avoids gateway timeouts on long generations
            "temperature": settings.llm_temperature if temperature is None else temperature,
            "max_tokens": 8192,  # avoid truncating long answers
        }

        if enable_thinking is None:
            enable_thinking = settings.enable_thinking_generation

        if json_mode:
            # vLLM's OpenAI-compatible server supports the JSON-object response
            # format. Disabling thinking also keeps Qwen3 models from spending
            # the token budget on reasoning before the final JSON.
            payload["response_format"] = {"type": "json_object"}
            enable_thinking = False

        if not enable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}

        last_err: Exception | None = None
        for attempt in range(settings.llm_max_retries):
            try:
                full_content = ""
                # The semaphore bounds concurrent requests; waiting happens on
                # the client side instead of overloading the server.
                async with self._get_semaphore():
                    async with self._client.stream("POST", "/chat/completions", json=payload) as resp:
                        resp.raise_for_status()
                        async for line in resp.aiter_lines():
                            if not line.strip():
                                continue
                            # Server-Sent Events format
                            if line.startswith("data: "):
                                data_str = line[6:].strip()
                                if data_str == "[DONE]":
                                    break
                                try:
                                    data = json.loads(data_str)
                                    choices = data.get("choices", [])
                                    if choices:
                                        chunk = choices[0].get("delta", {}).get("content", "")
                                        if chunk:
                                            full_content += chunk
                                        if chunk and self.show_stream_output:
                                            try:
                                                sys.stdout.write(chunk)
                                                sys.stdout.flush()
                                            except Exception:
                                                pass
                                except json.JSONDecodeError:
                                    pass

                if self.show_stream_output:
                    sys.stdout.write("\n")
                    sys.stdout.flush()

                # An empty response counts as a failure so that the retry loop
                # kicks in (overloaded servers sometimes return empty streams).
                if not full_content.strip():
                    raise RuntimeError("LLM returned an empty response (stream produced no content)")

                # In JSON mode the trace is removed in parse_json; for plain text
                # it is removed here. Server flag and client-side stripping are
                # combined because some server versions ignore the flag.
                if json_mode or enable_thinking:
                    return full_content.strip()
                return _strip_safely(full_content)

            except Exception as exc:  # noqa: BLE001
                last_err = exc
                wait = 2**attempt
                logger.warning(
                    "LLM chat error (attempt %d/%d): [%s] %s; retrying in %ss",
                    attempt + 1,
                    settings.llm_max_retries,
                    type(exc).__name__,
                    str(exc) or "(empty message)",
                    wait,
                )
                await asyncio.sleep(wait)

        raise RuntimeError(f"LLM chat failed after {settings.llm_max_retries} attempts: {last_err}")

    async def chat_json(
        self,
        system: str,
        user: str,
        schema: type[T] | None = None,
    ) -> T | dict:
        """JSON-mode call. If `schema` is given, the result is validated with pydantic."""
        last_err: Exception | None = None
        for attempt in range(settings.llm_max_retries):
            raw = await self.chat(system, user, json_mode=True)
            try:
                data = parse_json(raw)
                return schema.model_validate(data) if schema else data
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                logger.warning(
                    "JSON parsing error (attempt %d/%d): %s",
                    attempt + 1,
                    settings.llm_max_retries,
                    exc,
                )
        raise RuntimeError(f"Could not obtain valid JSON: {last_err}")

    async def close(self) -> None:
        """Close the HTTP client."""
        await self._client.aclose()
