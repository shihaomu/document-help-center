"""Exercise the HTTP adapter without binding to a local port."""
from io import BytesIO
import json
import unittest
from unittest.mock import patch

from src.llm_api import OpenAICompatClient
from scripts.test_llm_api_mock import (
    test_backend_selection as check_backend_selection,
    test_url_normalization as check_urls,
)


class Transport(unittest.TestCase):
    def test_backend_and_urls(self):
        check_backend_selection()
        check_urls()

    def test_json_and_stream(self):
        client = OpenAICompatClient("https://example.invalid/v1", model="mock")
        for stream in (True, False):
            with self.subTest(stream=stream):
                content = "用印申请[CARD-0082]"
                if stream:
                    data = {"choices": [{"delta": {"content": content}}]}
                    wire = "data: " + json.dumps(data) + "\n\ndata: [DONE]\n\n"
                else:
                    data = {"choices": [{"message": {"content": content}}]}
                    wire = json.dumps(data)
                seen = []
                with patch("urllib.request.urlopen", return_value=BytesIO(wire.encode())) as send:
                    response = client.chat([{"role": "user", "content": "用印申请"}],
                                           stream=stream, on_token=seen.append)
                    req = send.call_args.args[0]
                    self.assertEqual(json.loads(req.data)["stream"], stream)
                    self.assertNotIn("Authorization", req.headers)
                    self.assertEqual(req.full_url, "https://example.invalid/v1/chat/completions")
                self.assertEqual(response["content"], content)
                self.assertEqual(seen, [content] if stream else [])

    def test_m4_completion_limit_and_fixed_sampling(self):
        for model in ("MiniMax-M4", "mock"):
            client = OpenAICompatClient("https://example.invalid/v1", model=model)
            with self.subTest(model=model), patch(
                "urllib.request.urlopen", return_value=BytesIO(b'{"choices":[{"message":{"content":"OK"}}]}')
            ) as send:
                client.chat([{"role":"user","content":"test"}], max_tokens=512, temperature=0)
                payload = json.loads(send.call_args.args[0].data)
                if model == "MiniMax-M4":
                    self.assertNotIn("temperature", payload)
                    self.assertNotIn("max_tokens", payload)
                    self.assertEqual(payload["max_completion_tokens"], 512)
                else:
                    self.assertEqual(payload["temperature"], 0)
                    self.assertEqual(payload["max_tokens"], 512)
                    self.assertNotIn("max_completion_tokens", payload)
