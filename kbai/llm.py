"""Minimal raw OpenAI-compatible chat client (no LangChain / SDK required)."""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request


class LLMError(RuntimeError):
    """Raised when the model call fails or returns an empty reply."""


def chat(
    system: str,
    user: str,
    *,
    model: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    temperature: float = 0.0,
) -> str:
    """
    Call a chat-completions endpoint and return the assistant text.

    Env defaults:
      OPENAI_API_KEY / KBAI_API_KEY
      OPENAI_BASE_URL / KBAI_BASE_URL  (default https://api.openai.com/v1)
      KBAI_MODEL / OPENAI_MODEL        (default gpt-4o-mini)
    """
    key = api_key or os.environ.get("KBAI_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not key:
        raise LLMError(
            "Missing API key. Set OPENAI_API_KEY (or KBAI_API_KEY) before running the router."
        )

    root = (base_url or os.environ.get("KBAI_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or "https://api.openai.com/v1").rstrip("/")
    chosen = (model or os.environ.get("KBAI_MODEL")
              or os.environ.get("OPENAI_MODEL")
              or "gpt-4o-mini")

    payload = {
        "model": chosen,
        "temperature": temperature,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "response_format": {"type": "json_object"},
    }
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        f"{root}/chat/completions",
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise LLMError(f"LLM HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise LLMError(f"LLM request failed: {exc}") from exc

    try:
        text = body["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMError(f"Unexpected LLM response shape: {body!r}") from exc
    if not isinstance(text, str) or not text.strip():
        raise LLMError("LLM returned an empty message")
    return text.strip()
