"""No credentials or GPU needed. Run the full server tests with requirements-test.txt."""
import importlib.util
import secrets
import unittest
from unittest.mock import patch

import httpx
from langchain_core.prompt_values import StringPromptValue
from engines import TutorError
from kaggle_client import KaggleClient, base_url

URL = "https://class-test.ngrok-free.dev"
KEY = secrets.token_urlsafe(32)


class ClientChecks(unittest.TestCase):
    def test_https_origin(self):
        self.assertEqual(base_url(URL + "/generate"), URL)
        self.assertEqual(base_url("https://test.ngrok-free.app/"), "https://test.ngrok-free.app")
        for invalid in ["", "http://localhost", "http://test.ngrok.app", URL + ".invalid",
                        URL + "/?key=x", "https://x@test.ngrok.app", URL + "/anything"]:
            with self.assertRaises(TutorError):
                base_url(invalid)

    def test_weak_key(self):
        with self.assertRaises(TutorError):
            KaggleClient(URL, "short")
        self.assertNotIn(KEY, str(vars(KaggleClient(URL, KEY))))

    def test_no_redirect_or_html(self):
        for response in [httpx.Response(302, headers={"location": "https://example.org"}),
                         httpx.Response(200, text="<html>offline</html>"),
                         httpx.Response(401), httpx.Response(429), httpx.Response(502)]:
            with patch("kaggle_client.httpx.request", return_value=response) as send:
                with self.assertRaises(TutorError):
                    KaggleClient(URL, KEY).health()
                self.assertFalse(send.call_args.kwargs["follow_redirects"])
                self.assertEqual(send.call_count, 1)

    def test_timeout(self):
        with patch("kaggle_client.httpx.request", side_effect=httpx.ReadTimeout("test")):
            with self.assertRaisesRegex(TutorError, "timed out"):
                KaggleClient(URL, KEY).health()

    def test_bad_embeddings(self):
        with patch("kaggle_client.httpx.request", return_value=httpx.Response(200, json={"vectors": [[1]]})):
            with self.assertRaises(TutorError):
                KaggleClient(URL, KEY).embed_query("question")

    def test_433_chunk_lecture(self):
        calls, progress = [], []
        def send(method, url, **kw):
            self.assertEqual(url, URL + "/embed")
            self.assertEqual(kw["headers"]["Authorization"], "Bearer " + KEY)
            n = len(kw["json"]["texts"])
            calls.append(n)
            return httpx.Response(200, json={"vectors": [[0.5] * 384] * n})
        remote = KaggleClient(URL, KEY)
        remote.progress = lambda done, total: progress.append((done, total))
        with patch("kaggle_client.httpx.request", side_effect=send):
            matrix = remote.embed_documents(["Example"] * 433)
        self.assertEqual(calls, [32] * 13 + [17])
        self.assertEqual(matrix.shape, (433, 384))
        self.assertEqual(progress[-1], (433, 433))


class TinyModels:
    gpu = "test-device"
    chat_id = "test-chat"
    encoder_id = "test-encoder"
    dimension = 384

    def generate_text(self, prompt, max_length):
        return "Tutor response"

    def embed(self, texts):
        return [[1.] * self.dimension for t in texts]


@unittest.skipUnless(importlib.util.find_spec("fastapi") and importlib.util.find_spec("uvicorn"),
                     "Install requirements-test.txt to exercise the server")
class InterfaceChecks(unittest.TestCase):
    def setUp(self):
        from gpu_server import create_api
        from fastapi.testclient import TestClient
        self.local = TestClient(create_api(TinyModels(), KEY))
        self.addCleanup(self.local.close)
        self.headers = {"Authorization": "Bearer " + KEY}

    def test_all_routes_require_auth(self):
        for path in ["/health", "/embed", "/generate", "/docs"]:
            self.assertEqual(self.local.get(path).status_code, 401)
        self.assertEqual(self.local.get("/docs", headers=self.headers).status_code, 404)

    def test_limits_and_redaction(self):
        for path, payload in [("/generate", {"prompt": "test-private-value", "max_length": 5000}),
                              ("/embed", {"texts": ["test-private-value"] * 33})]:
            r = self.local.post(path, headers=self.headers, json=payload)
            self.assertEqual(r.status_code, 422)
            self.assertNotIn("test-private-value", r.text)

    def test_actual_protocol(self):
        def dispatch(method, url, **kw):
            return self.local.request(method, url.removeprefix(URL),
                                      headers=kw["headers"], json=kw["json"])
        client = KaggleClient(URL, KEY)
        with patch("kaggle_client.httpx.request", side_effect=dispatch):
            self.assertEqual(client.health()["gpu"], "test-device")
            self.assertEqual(client.embed_query("Question").shape, (384,))
            response = client.engine().llm.invoke(StringPromptValue(text="Explain RAG"))
            self.assertEqual(response, "Tutor response")
            self.assertIs(client.engine(self).embedding, self)


if __name__ == "__main__":
    unittest.main()
