"""
gemini_assistant/client.py
==========================
Secure internal Google Gemini client using the official `google-genai` SDK.
Supports timeout, retry with exponential backoff, rate-limit handling,
safe logging (never logs API keys), and graceful unavailability reporting.
"""

from __future__ import annotations

import concurrent.futures
import logging
import os
import time
from dataclasses import dataclass
from typing import Optional

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

logger = logging.getLogger("MedicalAI.AssistantClient")


@dataclass
class GeminiResponse:
    """Internal response container from the LLM assistance service."""
    success: bool
    text: str = ""
    error: Optional[str] = None
    attempts: int = 0
    latency_ms: float = 0.0
    fallback_used: bool = False


class GeminiClient:
    """
    Wrapper around `google.genai.Client` with timeout, retry, and safe logging.
    Never exposes API keys or raw internal errors to end users.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout_seconds: Optional[float] = None,
        max_retries: Optional[int] = None,
    ) -> None:
        self._api_key = (api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")).strip()
        self.model = (model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")).strip() or "gemini-2.5-flash"
        self.timeout_seconds = float(
            timeout_seconds if timeout_seconds is not None else os.getenv("GEMINI_TIMEOUT_SECONDS", "25")
        )
        self.max_retries = int(
            max_retries if max_retries is not None else os.getenv("GEMINI_MAX_RETRIES", "2")
        )
        self._client = None

    @property
    def is_configured(self) -> bool:
        """True if a non-empty API key is configured."""
        return bool(self._api_key)

    def _sanitize_error(self, msg: str) -> str:
        """Ensure API key never leaks into logs or error strings."""
        if self._api_key and self._api_key in msg:
            return msg.replace(self._api_key, "***REDACTED***")
        return msg

    def _get_sdk_client(self):
        if self._client is not None:
            return self._client
        from google import genai
        self._client = genai.Client(api_key=self._api_key)
        return self._client

    def generate_text(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.2,
    ) -> GeminiResponse:
        """
        Execute a text generation request with timeout, retry, and rate-limit backoff.
        Never raises an unhandled exception; returns GeminiResponse(success=False) on failure.
        """
        if not self.is_configured:
            return GeminiResponse(
                success=False,
                error="AI assistance service is not configured (missing API key).",
                attempts=0,
                fallback_used=True,
            )

        t_start = time.perf_counter()
        last_error = "Unknown error"

        for attempt in range(1, self.max_retries + 2):
            try:
                client = self._get_sdk_client()
                from google.genai import types

                config = types.GenerateContentConfig(
                    temperature=temperature,
                    system_instruction=system_instruction,
                )

                def _call():
                    return client.models.generate_content(
                        model=self.model,
                        contents=prompt,
                        config=config,
                    )

                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                    fut = pool.submit(_call)
                    resp = fut.result(timeout=self.timeout_seconds)

                text = getattr(resp, "text", None) or ""
                if not text.strip():
                    raise ValueError("Empty response returned by AI service.")

                latency = round((time.perf_counter() - t_start) * 1000.0, 2)
                return GeminiResponse(
                    success=True,
                    text=text.strip(),
                    attempts=attempt,
                    latency_ms=latency,
                )

            except concurrent.futures.TimeoutError:
                last_error = f"Request timed out after {self.timeout_seconds}s."
                logger.warning(f"Assistant request timeout on attempt {attempt}/{self.max_retries + 1}")
            except Exception as exc:
                safe_msg = self._sanitize_error(str(exc))
                last_error = safe_msg
                lower = safe_msg.lower()
                is_rate_limit = ("429" in lower) or ("quota" in lower) or ("rate" in lower) or ("503" in lower)
                logger.warning(
                    f"Assistant request failed on attempt {attempt}/{self.max_retries + 1}: {safe_msg}"
                )
                if attempt <= self.max_retries:
                    backoff = (1.5 ** attempt) if is_rate_limit else (0.5 * attempt)
                    time.sleep(min(backoff, 4.0))
                    continue
                break

            if attempt <= self.max_retries:
                time.sleep(min(0.5 * attempt, 2.0))

        latency = round((time.perf_counter() - t_start) * 1000.0, 2)
        return GeminiResponse(
            success=False,
            error=last_error,
            attempts=self.max_retries + 1,
            latency_ms=latency,
            fallback_used=True,
        )
