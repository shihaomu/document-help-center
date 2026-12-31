"""
OpenAI-compatible LLM client using only the Python standard library.

Supports /chat/completions with or without a trailing slash or /v1 suffix,
non-streaming JSON responses, and SSE token streaming.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Callable, Iterable, Optional


DEFAULT_API_MODEL = "deepseek-chat"
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_API_MAX_TOKENS = 4096


def _repo_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_dotenv(paths: Optional[Iterable[str]] = None) -> Optional[str]:
    """Load KEY=VALUE pairs from the first existing .env file. Does not override existing env vars."""
    candidates = list(paths) if paths is not None else [
        os.path.join(os.getcwd(), ".env"),
        os.path.join(_repo_root(), ".env"),
    ]
    seen = set()
    for path in candidates:
        path = os.path.abspath(path)
        if path in seen or not os.path.isfile(path):
            continue
        seen.add(path)
        with open(path, "r", encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                if line.startswith("export "):
                    line = line[len("export "):].strip()
                key, value = line.split("=", 1)
                key = key.strip()
                value = value.strip()
                if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
                    value = value[1:-1]
                if key and key not in os.environ:
                    os.environ[key] = value
        return path
    return None


def _first_nonempty(*values: Optional[str]) -> str:
    for value in values:
        if value is None:
            continue
        text = str(value).strip()
        if text:
            return text
    return ""


def resolve_llm_config(
    backend: str = "auto",
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    load_env_file: bool = True,
) -> dict:
    """
    Resolve backend and API settings.

    Order: CLI args > env vars > defaults.
    auto: use api when base_url or api_key is provided via CLI/env; otherwise local.
    Empty API keys are allowed for local Ollama / intranet vLLM.
    """
    if load_env_file:
        load_dotenv()

    resolved_base_url = _first_nonempty(
        base_url,
        os.environ.get("LLM_BASE_URL"),
        os.environ.get("OPENAI_BASE_URL"),
    )
    resolved_api_key = _first_nonempty(
        api_key,
        os.environ.get("LLM_API_KEY"),
        os.environ.get("OPENAI_API_KEY"),
    )
    resolved_model = _first_nonempty(
        model,
        os.environ.get("LLM_MODEL"),
        os.environ.get("OPENAI_MODEL"),
        DEFAULT_API_MODEL,
    )

    requested = (backend or "auto").strip().lower()
    if requested not in {"auto", "api", "local", "evidence"}:
        raise ValueError(f"Unsupported backend: {backend}. Use auto, api, local or evidence.")

    if requested == "auto":
        resolved_backend = "api" if (resolved_base_url or resolved_api_key) else "local"
    else:
        resolved_backend = requested

    if resolved_backend == "api" and not resolved_base_url:
        if resolved_api_key:
            resolved_base_url = DEFAULT_OPENAI_BASE_URL
        else:
            raise ValueError(
                "API backend requires --base-url or LLM_BASE_URL / OPENAI_BASE_URL "
                "(API key may be empty for local Ollama / vLLM)."
            )

    return {
        "backend": resolved_backend,
        "requested_backend": requested,
        "base_url": resolved_base_url,
        "api_key": resolved_api_key,
        "model": resolved_model,
    }


def chat_completions_url(base_url: str) -> str:
    """Normalize base_url to a /chat/completions endpoint."""
    url = (base_url or "").strip().rstrip("/")
    if not url:
        raise ValueError("base_url is required for the API backend")
    if url.endswith("/chat/completions"):
        return url
    if url.endswith("/v1"):
        return url + "/chat/completions"
    return url + "/v1/chat/completions"


def completion_parameters(model: str, max_tokens: int, temperature: float) -> dict:
    # MiniMax M4 fixes sampling and counts reasoning tokens in the completion limit.
    if model == "MiniMax-M4":
        return {"max_completion_tokens": max_tokens}
    return {"max_tokens": max_tokens, "temperature": temperature}


class OpenAICompatClient:
    def __init__(
        self,
        base_url: str,
        api_key: str = "",
        model: str = DEFAULT_API_MODEL,
        timeout: float = 120.0,
    ):
        self.base_url = base_url
        self.api_key = api_key or ""
        self.model = model
        self.timeout = timeout
        self.endpoint = chat_completions_url(base_url)

    def _headers(self) -> dict:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def chat(
        self,
        messages: list[dict],
        max_tokens: int = DEFAULT_API_MAX_TOKENS,
        temperature: float = 0.0,
        stream: bool = False,
        on_token: Optional[Callable[[str], None]] = None,
    ) -> dict:
        payload = {
            "model": self.model,
            "messages": messages,
            **completion_parameters(self.model, max_tokens, temperature),
            "stream": bool(stream),
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self.endpoint,
            data=body,
            headers=self._headers(),
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                if stream:
                    return self._read_sse(resp, on_token=on_token)
                raw = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"LLM API HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"LLM API request failed: {exc}") from exc

        data = json.loads(raw)
        content = (
            data.get("choices", [{}])[0]
            .get("message", {})
            .get("content", "")
        )
        if content is None:
            content = ""
        return {
            "content": str(content).strip(),
            "usage": data.get("usage") or {},
            "raw": data,
        }

    def _read_sse(self, resp, on_token: Optional[Callable[[str], None]] = None) -> dict:
        pieces: list[str] = []
        usage: dict = {}
        while True:
            line = resp.readline()
            if not line:
                break
            text = line.decode("utf-8", errors="replace").strip()
            if not text:
                continue
            if text.startswith(":"):
                continue
            if not text.startswith("data:"):
                continue
            data_str = text[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                event = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            if event.get("usage"):
                usage = event["usage"]
            choices = event.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            token = delta.get("content")
            if token is None:
                message = choices[0].get("message") or {}
                token = message.get("content")
            if not token:
                continue
            pieces.append(token)
            if on_token is not None:
                on_token(token)
        return {
            "content": "".join(pieces).strip(),
            "usage": usage,
            "raw": None,
        }
