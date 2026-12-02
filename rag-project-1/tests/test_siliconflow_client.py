"""Tests for the Secure Vault SiliconFlow client and its driver wiring.

No network, no key: the HTTP transport is faked, and the driver
test injects a stub vault client. The real vault path is covered by
the live smoke run (--judge llm --client vault-siliconflow --limit N)
once the custom.siliconflow connection exists.
"""
import http.client
import io
import json
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import app.ragas_eval as ragas_eval
from app.generate import LLMError
from app.siliconflow_client import BROWSER_UA, DEFAULT_MODEL, SILICONFLOW_URL, VaultSiliconFlowClient


class FakeResponse:
    """Context manager whose read() returns canned JSON bytes.

    Behaves like a real HTTPResponse: the body is returned once,
    then read() returns b"" so chunked readers terminate.
    """

    def __init__(self, body):
        self._body = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self._consumed = False

    def read(self, *args):
        if self._consumed:
            return b""
        self._consumed = True
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeOpener:
    """Records the request; returns FakeResponse or raises.

    ``body`` / ``error`` may be single values or lists: a list is
    consumed one entry per open(), so a test can script a sequence
    such as [429, 429, success].
    """

    def __init__(self, body=None, error=None):
        self.body = body
        self.error = error
        self.requests = []

    def open(self, request, timeout=None):
        self.requests.append(request)
        error = self.error
        if isinstance(error, list):
            error = error.pop(0) if error else None
        if error is not None:
            raise error
        body = self.body
        if isinstance(body, list):
            body = body.pop(0) if body else None
        return FakeResponse(body)


def _client_with_fake_transport(body=None, error=None, **client_kwargs):
    """VaultSiliconFlowClient with faked opener + surrogate, delay 0."""
    opener = FakeOpener(body=body, error=error)
    surrogate_calls = []
    client = VaultSiliconFlowClient(delay=0, **client_kwargs)
    patcher_opener = mock.patch(
        "app.siliconflow_client.urllib.request.build_opener",
        return_value=opener)
    patcher_surrogate = mock.patch(
        "app.siliconflow_client.add_surrogate_to_request",
        side_effect=lambda req, name, allowed_hosts=None: surrogate_calls.append(
            (name, allowed_hosts)))
    patcher_opener.start()
    patcher_surrogate.start()
    client._patchers = (patcher_opener, patcher_surrogate)
    client._opener = opener
    client._surrogate_calls = surrogate_calls
    return client


def _http_error(code):
    return urllib.error.HTTPError(
        SILICONFLOW_URL, code, "Too Many Requests", {},
        io.BytesIO(b'{"error": {"message": "rate limited"}}'))


def _request_payload(client):
    return json.loads(client._opener.requests[0].data.decode("utf-8"))


class TestVaultSiliconFlowClient(unittest.TestCase):
    def _stop(self, client):
        for p in getattr(client, "_patchers", ()):
            p.stop()

    def test_chat_returns_content(self):
        client = _client_with_fake_transport(
            body={"choices": [{"message": {"content": "  答案文本  "}}]})
        try:
            self.assertEqual(client.chat([{"role": "user", "content": "问"}]), "答案文本")
            req = client._opener.requests[0]
            self.assertEqual(req.full_url, SILICONFLOW_URL)
            self.assertEqual(req.get_method(), "POST")
            self.assertEqual(client._surrogate_calls,
                             [("custom.siliconflow", ["api.siliconflow.cn"])])
        finally:
            self._stop(client)

    def test_chat_sends_browser_user_agent(self):
        # Same header as the Groq client: the default Python-urllib
        # User-Agent risks being treated as a bad browser signature.
        client = _client_with_fake_transport(
            body={"choices": [{"message": {"content": "答案文本"}}]})
        try:
            client.chat([{"role": "user", "content": "问"}])
            req = client._opener.requests[0]
            self.assertEqual(req.get_header("User-agent"), BROWSER_UA)
            self.assertIn("Mozilla", BROWSER_UA)
        finally:
            self._stop(client)

    def test_chat_429_raises_llm_error(self):
        err = _http_error(429)
        client = _client_with_fake_transport(error=err, backoff_base=0)
        try:
            with mock.patch("app.siliconflow_client.time.sleep") as slept:
                with self.assertRaises(LLMError) as ctx:
                    client.chat([{"role": "user", "content": "问"}])
            self.assertIn("429", str(ctx.exception))
            # 1 initial attempt + 3 retries, then it gives up.
            self.assertEqual(len(client._opener.requests), 4)
            self.assertEqual(slept.call_count, 3)
        finally:
            self._stop(client)

    def test_chat_429_retried_then_succeeds(self):
        client = _client_with_fake_transport(
            body={"choices": [{"message": {"content": "答案文本"}}]},
            error=[_http_error(429)], backoff_base=0)
        try:
            with mock.patch("app.siliconflow_client.time.sleep") as slept:
                answer = client.chat([{"role": "user", "content": "问"}])
            self.assertEqual(answer, "答案文本")
            self.assertEqual(len(client._opener.requests), 2)
            self.assertEqual(slept.call_count, 1)
        finally:
            self._stop(client)

    def test_chat_backoff_grows_exponentially(self):
        client = _client_with_fake_transport(
            body={"choices": [{"message": {"content": "答案文本"}}]},
            error=[_http_error(429), _http_error(429)], backoff_base=2.0)
        try:
            with mock.patch("app.siliconflow_client.time.sleep") as slept:
                client.chat([{"role": "user", "content": "问"}])
            # Exponential backoff: 2s then 4s (no Retry-After header).
            self.assertEqual([c.args[0] for c in slept.call_args_list], [2.0, 4.0])
        finally:
            self._stop(client)

    def test_chat_empty_content_raises_llm_error(self):
        client = _client_with_fake_transport(
            body={"choices": [{"message": {"content": ""}}]})
        try:
            with self.assertRaises(LLMError):
                client.chat([{"role": "user", "content": "问"}])
        finally:
            self._stop(client)

    def test_chat_none_content_raises_llm_error(self):
        client = _client_with_fake_transport(
            body={"choices": [{"message": {"content": None}}]})
        try:
            with self.assertRaises(LLMError):
                client.chat([{"role": "user", "content": "问"}])
        finally:
            self._stop(client)

    def test_chat_malformed_response_raises(self):
        client = _client_with_fake_transport(body={})
        try:
            with self.assertRaises(LLMError):
                client.chat([{"role": "user", "content": "问"}])
        finally:
            self._stop(client)

    def test_chat_remote_disconnected_raises_llm_error(self):
        client = _client_with_fake_transport(
            error=http.client.RemoteDisconnected(
                "Remote end closed connection without response"))
        try:
            with self.assertRaises(LLMError) as ctx:
                client.chat([{"role": "user", "content": "问"}])
            self.assertIn("连接失败", str(ctx.exception))
            self.assertEqual(len(client._opener.requests), 1)
        finally:
            self._stop(client)

    def test_reasoning_effort_low_disables_thinking(self):
        # SiliconFlow ignores the standard reasoning_effort field
        # (measured by a third party, 2026); its own switch is
        # enable_thinking, so "low" maps to thinking off -- the
        # fast, deterministic mode the judge wants.
        client = _client_with_fake_transport(
            body={"choices": [{"message": {"content": "答案文本"}}]},
            reasoning_effort="low")
        try:
            client.chat([{"role": "user", "content": "问"}])
            payload = _request_payload(client)
            self.assertEqual(payload["enable_thinking"], False)
            self.assertNotIn("reasoning_effort", payload)
        finally:
            self._stop(client)

    def test_reasoning_effort_high_enables_thinking(self):
        client = _client_with_fake_transport(
            body={"choices": [{"message": {"content": "答案文本"}}]},
            reasoning_effort="high")
        try:
            client.chat([{"role": "user", "content": "问"}])
            payload = _request_payload(client)
            self.assertEqual(payload["enable_thinking"], True)
            self.assertNotIn("reasoning_effort", payload)
        finally:
            self._stop(client)

    def test_reasoning_effort_omitted_by_default(self):
        client = _client_with_fake_transport(
            body={"choices": [{"message": {"content": "答案文本"}}]})
        try:
            client.chat([{"role": "user", "content": "问"}])
            payload = _request_payload(client)
            self.assertNotIn("reasoning_effort", payload)
            self.assertNotIn("enable_thinking", payload)
        finally:
            self._stop(client)

    def test_defaults(self):
        client = VaultSiliconFlowClient()
        self.assertEqual(client.model, DEFAULT_MODEL)
        self.assertEqual(client.model, "Qwen/Qwen3-8B")
        self.assertEqual(client.timeout, 180)
        # 2.0s: SiliconFlow free tier is reported at 30 RPM, same
        # as Groq.
        self.assertEqual(client.delay, 2.0)
        self.assertEqual(client.max_retries, 3)
        self.assertEqual(client.backoff_base, 2.0)
        self.assertEqual(client.backoff_cap, 30.0)
        self.assertIsNone(client.reasoning_effort)


def stub_embed_fn(texts):
    """Fixed 2-D vectors: texts containing RAG embed [1, 0]."""
    return [[1.0, 0.0] if "RAG" in t else [0.0, 1.0] for t in texts]


class StubVaultClient:
    """Canned vault client: plain answer for generation, JSON for judging."""

    model = "Qwen/Qwen3-8B"

    def __init__(self, reasoning_effort=None, model=None):
        # Mirrors VaultSiliconFlowClient's constructor: the driver
        # passes reasoning_effort through even when it is None, and
        # passes model only when --model is given.
        self.reasoning_effort = reasoning_effort
        if model is not None:
            self.model = model

    def chat(self, messages, temperature=0, max_tokens=1024):
        user = messages[-1]["content"]
        if "supported" in user:
            return '[{"statement": "RAG 是检索增强生成。", "supported": true}]'
        if "能回答的问题" in user:
            return '["什么是 RAG？", "RAG 有什么用？", "RAG 如何工作？"]'
        return "RAG 是检索增强生成。[01-rag-intro.md:01-rag-intro.md#0]"


class TestVaultSiliconFlowDriverWiring(unittest.TestCase):
    def test_answer_metrics_with_vault_siliconflow_client_scores_without_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "answers.json"
            with mock.patch.object(ragas_eval, "VaultSiliconFlowClient", StubVaultClient), \
                    mock.patch.object(ragas_eval, "default_embedding_function",
                                      return_value=stub_embed_fn):
                results = ragas_eval.run_answer_metrics(
                    out_path=out_path, modes=["bm25"], limit=3,
                    judge="llm", rewrite_both=False, client_source="vault-siliconflow")
            mode = results["modes"]["bm25"]
            self.assertEqual(results["judge"], "llm")
            self.assertIn("vault", results["judge_label"])
            self.assertIn("siliconflow", results["judge_label"])
            self.assertEqual(mode["errors"], 0)
            self.assertEqual(mode["n_scored"], 3)
            self.assertEqual(mode["faithfulness"], 1.0)
            self.assertTrue(out_path.exists())

    def test_model_override_reaches_client_and_label(self):
        # --model (run_answer_metrics model=) overrides the vault
        # client's default model, e.g. a stronger model on the trial
        # credits, and the judge label records it.
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "answers.json"
            with mock.patch.object(ragas_eval, "VaultSiliconFlowClient", StubVaultClient), \
                    mock.patch.object(ragas_eval, "default_embedding_function",
                                      return_value=stub_embed_fn):
                results = ragas_eval.run_answer_metrics(
                    out_path=out_path, modes=["bm25"], limit=3,
                    judge="llm", rewrite_both=False,
                    client_source="vault-siliconflow",
                    model="deepseek-ai/DeepSeek-V3")
            mode = results["modes"]["bm25"]
            self.assertIn("deepseek-ai/DeepSeek-V3", results["judge_label"])
            self.assertEqual(mode["errors"], 0)
            self.assertEqual(mode["n_scored"], 3)


if __name__ == "__main__":
    unittest.main()
