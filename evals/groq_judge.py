"""Custom DeepEval LLM judge backed by Groq's OpenAI-compatible API."""

from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path

from deepeval.models import DeepEvalBaseLLM
from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    OpenAI,
    RateLimitError,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_MODEL = "openai/gpt-oss-20b"
DEFAULT_TIMEOUT = 30.0
DEFAULT_MAX_RETRIES = 3
RETRY_DELAYS = (5.0, 10.0, 15.0)


def _compute_backoff(attempt: int) -> float:
    """Return a short, bounded retry delay (5s, 10s, 15s)."""
    if attempt < len(RETRY_DELAYS):
        return RETRY_DELAYS[attempt]
    return RETRY_DELAYS[-1]


def _is_retryable(exc: Exception) -> bool:
    """Return True for rate-limit (429) and transient server/network errors."""
    if isinstance(exc, (RateLimitError, APIConnectionError, APITimeoutError)):
        return True
    if isinstance(exc, APIStatusError) and exc.status_code in (429, 500, 502, 503, 504):
        return True
    return False


class GroqJudge(DeepEvalBaseLLM):
    """DeepEval judge wrapper using Groq via the OpenAI Python SDK."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        temperature: float = 0.0,
        timeout: float = DEFAULT_TIMEOUT,
        max_retries: int = DEFAULT_MAX_RETRIES,
    ) -> None:
        load_dotenv(dotenv_path=ENV_PATH)
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError(
                "GROQ_API_KEY is not set. Add it to .env or your environment."
            )

        self.api_key = api_key
        self.base_url = GROQ_BASE_URL
        self.temperature = temperature
        self.timeout = timeout
        self.max_retries = max_retries
        super().__init__(model=model)

    def load_model(self) -> OpenAI:
        """Initialize and return the synchronous OpenAI-compatible Groq client."""
        # Disable the SDK's hidden retry loop so our explicit cap is enforced strictly.
        return OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=self.timeout,
            max_retries=0,
        )

    def _build_kwargs(self, prompt: str) -> dict:
        kwargs: dict = {
            "model": self.name,
            "temperature": self.temperature,
            "messages": [{"role": "user", "content": prompt}],
        }
        # DeepEval metrics instruct the judge to emit JSON; enforce JSON mode when requested.
        if "json" in prompt.lower():
            kwargs["response_format"] = {"type": "json_object"}
        return kwargs

    def generate(self, prompt: str) -> str:
        """Synchronously generate a judge completion with bounded retry/backoff on 429s."""
        kwargs = self._build_kwargs(prompt)
        last_exc: Exception | None = None

        for attempt in range(self.max_retries + 1):
            try:
                response = self.model.chat.completions.create(**kwargs)
                return (response.choices[0].message.content or "").strip()
            except Exception as exc:
                last_exc = exc
                if attempt >= self.max_retries or not _is_retryable(exc):
                    raise
                time.sleep(_compute_backoff(attempt))

        raise RuntimeError("GroqJudge.generate failed after retries") from last_exc

    async def a_generate(self, prompt: str) -> str:
        """Asynchronously generate a judge completion with bounded retry/backoff on 429s."""
        kwargs = self._build_kwargs(prompt)
        last_exc: Exception | None = None

        # Use a scoped client per call so DeepEval loop transitions stay clean on Windows.
        async with AsyncOpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=self.timeout,
            max_retries=0,
        ) as client:
            for attempt in range(self.max_retries + 1):
                try:
                    response = await client.chat.completions.create(**kwargs)
                    return (response.choices[0].message.content or "").strip()
                except Exception as exc:
                    last_exc = exc
                    if attempt >= self.max_retries or not _is_retryable(exc):
                        raise
                    await asyncio.sleep(_compute_backoff(attempt))

        raise RuntimeError("GroqJudge.a_generate failed after retries") from last_exc

    def get_model_name(self) -> str:
        """Return the Groq model identifier."""
        return self.name
