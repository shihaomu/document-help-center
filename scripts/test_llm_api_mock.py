#!/usr/bin/env python3
"""Mock OpenAI-compatible /v1/chat/completions tests for streaming, citation_guard, and backend selection."""
from __future__ import annotations

import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.citation_guard import validate_and_fix_citations
from src.llm_api import OpenAICompatClient, chat_completions_url, resolve_llm_config
from src.semantic_cache import SemanticQueryCache
import numpy as np


MOCK_ANSWER = "合同中心汇总了采购合同与销售合同。[CARD-0001][CARD-9999]"
STREAM_TOKENS = ["合同中心", "汇总了采购合同", "与销售合同。", "[CARD-0001]", "[CARD-9999]"]


class MockHandler(BaseHTTPRequestHandler):
    last_payload = None
    last_auth = None

    def log_message(self, format, *args):
        return

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        payload = json.loads(raw.decode("utf-8"))
        MockHandler.last_payload = payload
        MockHandler.last_auth = self.headers.get("Authorization")

        if self.path not in {"/v1/chat/completions", "/chat/completions"}:
            self.send_response(404)
            self.end_headers()
            return

        if payload.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for token in STREAM_TOKENS:
                event = {"choices": [{"delta": {"content": token}}]}
                self.wfile.write(f"data: {json.dumps(event, ensure_ascii=False)}\n\n".encode("utf-8"))
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return

        body = {
            "choices": [{"message": {"role": "assistant", "content": MOCK_ANSWER}}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 18},
        }
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def _start_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    return server, f"http://{host}:{port}"


def _assert(cond, msg):
    if not cond:
        raise AssertionError(msg)


def test_url_normalization():
    _assert(
        chat_completions_url("http://127.0.0.1:8000") == "http://127.0.0.1:8000/v1/chat/completions",
        "bare host should append /v1/chat/completions",
    )
    _assert(
        chat_completions_url("http://127.0.0.1:8000/") == "http://127.0.0.1:8000/v1/chat/completions",
        "trailing slash should be ignored",
    )
    _assert(
        chat_completions_url("http://127.0.0.1:8000/v1") == "http://127.0.0.1:8000/v1/chat/completions",
        "/v1 suffix should only append /chat/completions",
    )
    _assert(
        chat_completions_url("http://127.0.0.1:8000/v1/") == "http://127.0.0.1:8000/v1/chat/completions",
        "/v1/ suffix should be normalized",
    )


def test_backend_selection():
    env_keys = [
        "LLM_BASE_URL",
        "OPENAI_BASE_URL",
        "LLM_API_KEY",
        "OPENAI_API_KEY",
        "LLM_MODEL",
        "OPENAI_MODEL",
    ]
    saved = {k: os.environ.get(k) for k in env_keys}
    try:
        for k in env_keys:
            os.environ.pop(k, None)

        auto_local = resolve_llm_config(backend="auto", load_env_file=False)
        _assert(auto_local["backend"] == "local", "auto without API config should fall back to local")

        auto_api = resolve_llm_config(
            backend="auto",
            base_url="http://127.0.0.1:11434/v1",
            load_env_file=False,
        )
        _assert(auto_api["backend"] == "api", "auto with base_url should select api")

        forced_api = resolve_llm_config(
            backend="api",
            base_url="http://127.0.0.1:8000",
            api_key="",
            model="qwen2.5",
            load_env_file=False,
        )
        _assert(forced_api["backend"] == "api", "explicit api backend should stay api")
        _assert(forced_api["api_key"] == "", "empty API key must be allowed")

        os.environ["OPENAI_API_KEY"] = "sk-test"
        auto_key = resolve_llm_config(backend="auto", load_env_file=False)
        _assert(auto_key["backend"] == "api", "auto with api_key env should select api")
        _assert(auto_key["base_url"] == "https://api.openai.com/v1", "api_key without base_url should default to OpenAI")

        cli_wins = resolve_llm_config(
            backend="api",
            base_url="http://cli.example/v1",
            api_key="cli-key",
            model="cli-model",
            load_env_file=False,
        )
        _assert(cli_wins["base_url"] == "http://cli.example/v1", "CLI base_url should override env")
        _assert(cli_wins["api_key"] == "cli-key", "CLI api_key should override env")
        _assert(cli_wins["model"] == "cli-model", "CLI model should override env")
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_ask_import_does_not_require_llama_cpp():
    sys.modules.pop("llama_cpp", None)
    import ask  # noqa: F401

    _assert("llama_cpp" not in sys.modules, "importing ask.py must not import llama_cpp")
    cfg = resolve_llm_config(
        backend="api",
        base_url="http://127.0.0.1:9/v1",
        api_key="",
        load_env_file=False,
    )
    _assert(cfg["backend"] == "api", "api backend resolution failed")
    _assert("llama_cpp" not in sys.modules, "resolving api backend must not import llama_cpp")


def test_non_streaming_and_citation_guard(base_url: str):
    client = OpenAICompatClient(base_url=base_url, api_key="", model="mock-model")
    out = client.chat(
        messages=[{"role": "user", "content": "合同中心汇总了哪些来源？"}],
        stream=False,
    )
    _assert(out["content"] == MOCK_ANSWER, f"unexpected non-stream content: {out['content']}")
    _assert(MockHandler.last_payload["stream"] is False, "non-stream request should set stream=false")
    _assert(MockHandler.last_auth is None, "empty API key should omit Authorization header")

    guard = validate_and_fix_citations(
        out["content"],
        valid_ids={"CARD-0001"},
        primary_ids=["CARD-0001"],
    )
    _assert("CARD-9999" not in guard["answer"], "citation_guard should strip hallucinated IDs")
    _assert("CARD-0001" in guard["final_cites"], "citation_guard should keep retrieved IDs")
    _assert(guard["removed_cites"] == ["CARD-9999"], "citation_guard should report removed IDs")
    return guard["answer"]


def test_streaming_and_cache(base_url: str):
    client = OpenAICompatClient(base_url=base_url + "/v1", api_key="ollama", model="mock-model")
    seen = []
    out = client.chat(
        messages=[{"role": "user", "content": "合同中心汇总了哪些来源？"}],
        stream=True,
        on_token=seen.append,
    )
    _assert(seen == STREAM_TOKENS, f"stream tokens mismatch: {seen}")
    _assert(out["content"] == "".join(STREAM_TOKENS), f"unexpected stream content: {out['content']}")
    _assert(MockHandler.last_payload["stream"] is True, "stream request should set stream=true")
    _assert(MockHandler.last_auth == "Bearer ollama", "non-empty API key should be sent")

    guard = validate_and_fix_citations(
        out["content"],
        valid_ids={"CARD-0001"},
        primary_ids=["CARD-0001"],
    )
    cache = SemanticQueryCache(cache_path=None, threshold=0.96)
    vec = np.ones(8, dtype=np.float32)
    cache.put(
        query="合同中心汇总了哪些来源？",
        query_vec=vec,
        kb_hash="testhash",
        payload={"answer": guard["answer"], "citations": guard["final_cites"], "tier": "api", "refused": False},
    )
    hit = cache.lookup(vec, "testhash")
    _assert(hit is not None, "semantic cache should hit the stored grounded answer")
    _assert(hit["payload"]["answer"] == guard["answer"], "cache must store the citation_guard answer")
    _assert("CARD-9999" not in hit["payload"]["answer"], "cached answer must already be citation-guarded")


def main():
    test_url_normalization()
    test_backend_selection()
    test_ask_import_does_not_require_llama_cpp()

    server, base_url = _start_server()
    try:
        test_non_streaming_and_citation_guard(base_url)
        test_streaming_and_cache(base_url)
        # Also accept a trailing slash on the mock root URL.
        test_non_streaming_and_citation_guard(base_url + "/")
    finally:
        server.shutdown()
        server.server_close()

    print("ALL_MOCK_LLM_API_TESTS_PASSED")


if __name__ == "__main__":
    main()
