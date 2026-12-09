"""Minimal raw LLM clients (no LangChain / SDK required).

Supports:
  - Google Gemini (free AI Studio key) via generateContent
  - OpenAI-compatible chat.completions (optional)
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request


class LLMError(RuntimeError):
    """Raised when the model call fails or returns an empty reply."""


def _http_json(url: str, payload: dict, headers: dict | None = None) -> dict:
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", **(headers or {})},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise LLMError(f"LLM HTTP {exc.code}: {detail}") from exc
    except TimeoutError as exc:
        raise LLMError(f"LLM request timed out: {exc}") from exc
    except urllib.error.URLError as exc:
        raise LLMError(f"LLM request failed: {exc}") from exc


def _provider() -> str:
    explicit = (os.environ.get("KBAI_PROVIDER") or "").strip().lower()
    if explicit in {"gemini", "google", "openai"}:
        return "gemini" if explicit in {"gemini", "google"} else "openai"
    if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
        return "gemini"
    if os.environ.get("OPENAI_API_KEY") or os.environ.get("KBAI_API_KEY"):
        return "openai"
    return "gemini"


# Prefer stable free aliases first; heavy preview names often 503/404.
_GEMINI_FALLBACKS = (
    "gemini-flash-lite-latest",
    "gemini-flash-latest",
    "gemini-3.1-flash-lite",
    "gemini-3.8-flash",
)


def _gemini_model_candidates(model: str | None) -> list[str]:
    preferred = (model
                 or os.environ.get("KBAI_MODEL")
                 or os.environ.get("GEMINI_MODEL")
                 or _GEMINI_FALLBACKS[0])
    ordered = [preferred, *_GEMINI_FALLBACKS]
    seen: set[str] = set()
    out: list[str] = []
    for name in ordered:
        if name and name not in seen:
            seen.add(name)
            out.append(name)
    return out


def _chat_gemini(system: str, user: str, *, model: str | None, api_key: str | None,
                 temperature: float, allow_fallback: bool = True) -> str:
    key = (api_key
           or os.environ.get("GEMINI_API_KEY")
           or os.environ.get("GOOGLE_API_KEY")
           or os.environ.get("KBAI_API_KEY")
           or "")
    key = key.strip()
    if not key:
        raise LLMError(
            "Missing Gemini key. Get a free key at https://aistudio.google.com/apikey "
            "then: export GEMINI_API_KEY='...'"
        )

    payload = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": user}]}],
        "generationConfig": {
            "temperature": temperature,
            "responseMimeType": "application/json",
        },
    }

    errors: list[str] = []
    candidates = _gemini_model_candidates(model)
    for chosen in candidates if allow_fallback else candidates[:1]:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{chosen}:generateContent?key={urllib.parse.quote(key, safe='')}"
        )
        try:
            body = _http_json(url, payload)
        except LLMError as exc:
            message = str(exc)
            # Skip retired / overloaded / slow models and try the next fallback.
            if (
                "HTTP 404" in message
                or "HTTP 503" in message
                or "timed out" in message.lower()
            ):
                errors.append(f"{chosen}: {message}")
                continue
            raise

        try:
            parts = body["candidates"][0]["content"]["parts"]
            text = "".join(part.get("text", "") for part in parts)
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"Unexpected Gemini response shape: {body!r}") from exc
        if not text.strip():
            raise LLMError("Gemini returned an empty message")
        return text.strip()

    raise LLMError(
        "All Gemini model attempts failed. Last errors:\n" + "\n".join(errors[-3:])
    )


def _chat_openai(system: str, user: str, *, model: str | None, api_key: str | None,
                 base_url: str | None, temperature: float) -> str:
    key = api_key or os.environ.get("KBAI_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not key:
        raise LLMError(
            "Missing OpenAI-compatible key. Set OPENAI_API_KEY or use Gemini via GEMINI_API_KEY."
        )

    root = (base_url or os.environ.get("KBAI_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or "https://api.openai.com/v1").rstrip("/")
    chosen = (model or os.environ.get("KBAI_MODEL")
              or os.environ.get("OPENAI_MODEL")
              or "gpt-4o-mini")

    body = _http_json(
        f"{root}/chat/completions",
        {
            "model": chosen,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "response_format": {"type": "json_object"},
        },
        headers={"Authorization": f"Bearer {key}"},
    )
    try:
        text = body["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMError(f"Unexpected OpenAI response shape: {body!r}") from exc
    if not isinstance(text, str) or not text.strip():
        raise LLMError("LLM returned an empty message")
    return text.strip()


def configured_model() -> tuple[str, str]:
    provider = _provider()
    if provider == "gemini":
        return provider, _gemini_model_candidates(None)[0]
    return provider, os.environ.get("KBAI_MODEL") or os.environ.get("OPENAI_MODEL") or "gpt-4o-mini"


def chat(
    system: str,
    user: str,
    *,
    model: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    temperature: float = 0.0,
    provider: str | None = None,
    allow_fallback: bool = True,
) -> str:
    """
    Call the configured provider and return assistant text (expected JSON).

    Preferred free setup:
      export GEMINI_API_KEY='...'
      # optional: export KBAI_MODEL=gemini-flash-lite-latest

    Or OpenAI-compatible:
      export OPENAI_API_KEY='...'
      export KBAI_PROVIDER=openai
    """
    chosen = (provider or _provider()).lower()
    if chosen in {"gemini", "google"}:
        return _chat_gemini(
            system, user, model=model, api_key=api_key, temperature=temperature,
            allow_fallback=allow_fallback
        )
    if chosen in {"openai"}:
        return _chat_openai(
            system, user, model=model, api_key=api_key, base_url=base_url,
            temperature=temperature,
        )
    raise LLMError(f"Unknown provider {chosen!r}. Use gemini or openai.")
