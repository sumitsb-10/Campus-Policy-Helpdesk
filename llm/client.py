"""Optional LLM client (OpenAI or Ollama) with graceful offline fallback.

The helpdesk is fully functional without an LLM: the Policy Agent can compose
extractive, citation-grounded answers. When a provider is configured and
reachable, the LLM drafts a more fluent answer which the Review Agent then
verifies sentence-by-sentence against the retrieved evidence.
"""

from __future__ import annotations

import logging
import os

import httpx

from config import settings

logger = logging.getLogger(__name__)


class LLMClient:
    """Small provider-agnostic chat completion helper."""

    def __init__(self) -> None:
        self.provider = (settings.LLM_PROVIDER or "offline").lower()
        self.model = (
            os.getenv("OPENAI_MODEL", "gpt-4o-mini")
            if self.provider == "openai"
            else settings.OLLAMA_MODEL
        )
        self.available = self._probe()

    # ------------------------------------------------------------------ probing
    def _probe(self) -> bool:
        if self.provider == "openai":
            return bool(settings.OPENAI_API_KEY)
        if self.provider == "ollama":
            try:
                response = httpx.get(
                    f"{settings.OLLAMA_BASE_URL.rstrip('/')}/api/tags",
                    timeout=1.5,
                )
                return response.status_code == 200
            except Exception:
                return False
        return False

    # ------------------------------------------------------------------ generate
    def complete(self, system: str, prompt: str, max_tokens: int = 450) -> str | None:
        """Return a completion, or None when no provider is available/fails."""
        if not self.available:
            return None
        try:
            if self.provider == "openai":
                return self._openai(system, prompt, max_tokens)
            if self.provider == "ollama":
                return self._ollama(system, prompt, max_tokens)
        except Exception as exc:  # pragma: no cover - network dependent
            logger.warning("LLM provider %s failed: %s", self.provider, exc)
        return None

    def _openai(self, system: str, prompt: str, max_tokens: int) -> str | None:
        from openai import OpenAI

        client = OpenAI(api_key=settings.OPENAI_API_KEY)
        response = client.chat.completions.create(
            model=self.model,
            temperature=0.1,
            max_tokens=max_tokens,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
        )
        if not response.choices:
            return None
        return (response.choices[0].message.content or "").strip() or None

    def _ollama(self, system: str, prompt: str, max_tokens: int) -> str | None:
        response = httpx.post(
            f"{settings.OLLAMA_BASE_URL.rstrip('/')}/api/chat",
            json={
                "model": self.model,
                "stream": False,
                "options": {"temperature": 0.1, "num_predict": max_tokens},
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
            },
            timeout=45.0,
        )
        response.raise_for_status()
        payload = response.json()
        content = (payload.get("message") or {}).get("content", "")
        return content.strip() or None

    @property
    def label(self) -> str:
        if not self.available:
            return "offline extractive (no LLM)"
        return f"{self.provider}:{self.model}"
