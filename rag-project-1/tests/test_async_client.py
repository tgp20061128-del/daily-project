"""Tests for app/async_client.py: AsyncChatClient / run_concurrent / achat_many (Day 10).

No network, no key: the HTTP endpoint is faked with httpx.MockTransport,
and async code runs inside sync test functions via asyncio.run() --
pytest-asyncio is not installed, and no new dependency is needed.
The real endpoint path is covered by the live smoke run
(python -m app.async_client with a configured .env).
"""
import asyncio
import json
import os
import time
import unittest
from pathlib import Path
import sys
from unittest import mock

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.async_client import AsyncChatClient, achat_many, run_concurrent
from app.generate import (
    LLMConfig,
    LLMConnectionError,
    LLMEmptyAnswerError,
    LLMHTTPError,
    LLMNotConfiguredError,
    LLMResponseFormatError,
)


def _ok_body(content="你好"):
    return {"choices": [{"message": {"content": content}}]}


class ScriptedHandler:
    """MockTransport handler scripted with a list of responses/errors.

    Each call consumes one entry; raising if the script runs out
    catches tests that retry more times than expected.
    """

    def __init__(self, script):
        self.script = list(script)
        self.requests = []

    def __call__(self, request):
        self.requests.append(request)
        if not self.script:
            raise AssertionError("handler called more times than scripted")
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def _client(handler, **kwargs):
    """AsyncChatClient with a faked endpoint; tiny backoffs, no real waits."""
    cfg = LLMConfig(api_key="test-key", base_url="https://example.com/v1", model="test-model")
    kwargs.setdefault("timeout", 5.0)
    kwargs.setdefault("max_retries", 3)
    kwargs.setdefault("backoff_base", 0.01)
    kwargs.setdefault("backoff_cap", 0.05)
    return AsyncChatClient(cfg, transport=httpx.MockTransport(handler), **kwargs)


def _msgs(text="hi"):
    return [{"role": "user", "content": text}]


class TestAsyncChatClient(unittest.TestCase):
    def test_happy_path_sends_right_request(self):
        handler = ScriptedHandler([httpx.Response(200, json=_ok_body("你好"))])
        client = _client(handler)
        result = asyncio.run(client.achat(_msgs()))
        self.assertEqual(result, "你好")
        self.assertEqual(len(handler.requests), 1)
        req = handler.requests[0]
        self.assertEqual(req.method, "POST")
        self.assertEqual(str(req.url), "https://example.com/v1/chat/completions")
        self.assertEqual(req.headers["authorization"], "Bearer test-key")
        self.assertEqual(req.headers["content-type"], "application/json")
        self.assertIn("Mozilla", req.headers["user-agent"])
        payload = json.loads(req.content)
        self.assertEqual(payload, {
            "model": "test-model",
            "messages": _msgs(),
            "temperature": 0,
            "max_tokens": 4096,
        })

    def test_429_then_success_retries(self):
        handler = ScriptedHandler([
            httpx.Response(429, json={"error": "slow down"}),
            httpx.Response(429, json={"error": "slow down"}),
            httpx.Response(200, json=_ok_body("成了")),
        ])
        client = _client(handler)
        self.assertEqual(asyncio.run(client.achat(_msgs())), "成了")
        self.assertEqual(len(handler.requests), 3)

    def test_429_exhausted_is_http_error_429(self):
        handler = ScriptedHandler([httpx.Response(429, json={"error": "slow down"})] * 4)
        client = _client(handler)
        with self.assertRaises(LLMHTTPError) as ctx:
            asyncio.run(client.achat(_msgs()))
        self.assertEqual(ctx.exception.status_code, 429)
        self.assertEqual(len(handler.requests), 4)  # 1 + 3 retries

    def test_retry_after_header_wins_over_backoff(self):
        handler = ScriptedHandler([
            httpx.Response(429, json={"error": "slow"}, headers={"Retry-After": "5"}),
            httpx.Response(200, json=_ok_body("成了")),
        ])
        client = _client(handler, backoff_cap=30.0)
        with mock.patch("asyncio.sleep", new=mock.AsyncMock()) as slept:
            self.assertEqual(asyncio.run(client.achat(_msgs())), "成了")
        slept.assert_called_once()
        self.assertEqual(slept.call_args[0][0], 5.0)

    def test_403_not_retried(self):
        handler = ScriptedHandler([httpx.Response(403, json={"error": "nope"})])
        client = _client(handler)
        with self.assertRaises(LLMHTTPError) as ctx:
            asyncio.run(client.achat(_msgs()))
        self.assertEqual(ctx.exception.status_code, 403)
        self.assertEqual(len(handler.requests), 1)

    def test_connect_error_retried_then_connection_error(self):
        handler = ScriptedHandler([
            httpx.ConnectError("boom", request=httpx.Request("POST", "https://example.com/v1/chat/completions"))
        ] * 4)
        client = _client(handler)
        with self.assertRaises(LLMConnectionError):
            asyncio.run(client.achat(_msgs()))
        self.assertEqual(len(handler.requests), 4)

    def test_read_timeout_retried_then_connection_error(self):
        handler = ScriptedHandler([
            httpx.ReadTimeout("timed out", request=httpx.Request("POST", "https://example.com/v1/chat/completions"))
        ] * 4)
        client = _client(handler)
        with self.assertRaises(LLMConnectionError):
            asyncio.run(client.achat(_msgs()))
        self.assertEqual(len(handler.requests), 4)

    def test_invalid_json_is_format_error(self):
        handler = ScriptedHandler([httpx.Response(200, content=b"not json{")])
        client = _client(handler)
        with self.assertRaises(LLMResponseFormatError):
            asyncio.run(client.achat(_msgs()))

    def test_missing_choices_is_format_error(self):
        handler = ScriptedHandler([httpx.Response(200, json={"nope": 1})])
        client = _client(handler)
        with self.assertRaises(LLMResponseFormatError):
            asyncio.run(client.achat(_msgs()))

    def test_null_content_is_empty_answer_error(self):
        handler = ScriptedHandler([httpx.Response(200, json={"choices": [{"message": {"content": None}}]})])
        client = _client(handler)
        with self.assertRaises(LLMEmptyAnswerError):
            asyncio.run(client.achat(_msgs()))

    def test_blank_content_is_empty_answer_error(self):
        handler = ScriptedHandler([httpx.Response(200, json={"choices": [{"message": {"content": "   "}}]})])
        client = _client(handler)
        with self.assertRaises(LLMEmptyAnswerError):
            asyncio.run(client.achat(_msgs()))

    def test_not_configured_raises_without_request(self):
        handler = ScriptedHandler([httpx.Response(200, json=_ok_body())])
        with mock.patch.dict(os.environ, {}, clear=True):
            client = AsyncChatClient(LLMConfig(), transport=httpx.MockTransport(handler))
        with self.assertRaises(LLMNotConfiguredError):
            asyncio.run(client.achat(_msgs()))
        self.assertEqual(len(handler.requests), 0)

    def test_async_context_manager_closes_owned_client(self):
        handler = ScriptedHandler([httpx.Response(200, json=_ok_body())])
        cfg = LLMConfig(api_key="k", base_url="https://example.com/v1", model="m")

        async def _run():
            async with AsyncChatClient(cfg, transport=httpx.MockTransport(handler)) as c:
                self.assertFalse(c._client.is_closed)
                await c.achat(_msgs())
                inner = c._client
            return inner

        inner = asyncio.run(_run())
        self.assertTrue(inner.is_closed)

    def test_async_context_manager_does_not_close_injected_client(self):
        async def _run():
            owned = httpx.AsyncClient(transport=httpx.MockTransport(
                ScriptedHandler([httpx.Response(200, json=_ok_body())])))
            cfg = LLMConfig(api_key="k", base_url="https://example.com/v1", model="m")
            async with AsyncChatClient(cfg, client=owned) as c:
                await c.achat(_msgs())
            return owned

        owned = asyncio.run(_run())
        self.assertFalse(owned.is_closed)
        asyncio.run(owned.aclose())


async def _sleeper(value, delay=0.0, fail=False):
    if delay:
        await asyncio.sleep(delay)
    if fail:
        raise ValueError(f"fail {value}")
    return value


class _Counter:
    """Counts how many tasks run at once; tracks the peak."""

    def __init__(self):
        self.current = 0
        self.max_seen = 0
        self.lock = asyncio.Lock()

    async def __call__(self, value, delay=0.05):
        async with self.lock:
            self.current += 1
            self.max_seen = max(self.max_seen, self.current)
        await asyncio.sleep(delay)
        async with self.lock:
            self.current -= 1
        return value


class TestRunConcurrent(unittest.TestCase):
    def test_results_in_input_order(self):
        coros = [_sleeper(i, delay=0.05 - i * 0.01) for i in range(5)]
        results = asyncio.run(run_concurrent(coros, limit=5))
        self.assertEqual([r.ok for r in results], [True] * 5)
        self.assertEqual([r.value for r in results], [0, 1, 2, 3, 4])

    def test_limit_is_enforced(self):
        counter = _Counter()
        coros = [counter(i) for i in range(6)]
        results = asyncio.run(run_concurrent(coros, limit=2))
        self.assertEqual(len(results), 6)
        self.assertTrue(all(r.ok for r in results))
        self.assertEqual(counter.max_seen, 2)

    def test_limit_one_runs_sequentially(self):
        counter = _Counter()
        coros = [counter(i) for i in range(3)]
        asyncio.run(run_concurrent(coros, limit=1))
        self.assertEqual(counter.max_seen, 1)

    def test_one_failure_does_not_sink_batch(self):
        coros = [_sleeper(0), _sleeper(1, fail=True), _sleeper(2)]
        results = asyncio.run(run_concurrent(coros, limit=3))
        self.assertEqual([r.ok for r in results], [True, False, True])
        self.assertEqual(results[0].value, 0)
        self.assertEqual(results[2].value, 2)
        self.assertIsInstance(results[1].error, ValueError)
        self.assertIn("fail 1", str(results[1].error))

    def test_parallel_is_faster_than_sequential(self):
        # 4 x 0.2s sequentially would take 0.8s; in parallel ~0.2s.
        coros = [_sleeper(i, delay=0.2) for i in range(4)]
        start = time.monotonic()
        results = asyncio.run(run_concurrent(coros, limit=4))
        elapsed = time.monotonic() - start
        self.assertTrue(all(r.ok for r in results))
        self.assertLess(elapsed, 0.6)

    def test_limit_one_takes_full_sequential_time(self):
        coros = [_sleeper(i, delay=0.2) for i in range(4)]
        start = time.monotonic()
        asyncio.run(run_concurrent(coros, limit=1))
        elapsed = time.monotonic() - start
        self.assertGreaterEqual(elapsed, 0.75)

    def test_empty_input_returns_empty(self):
        self.assertEqual(asyncio.run(run_concurrent([], limit=3)), [])

    def test_limit_below_one_is_value_error(self):
        with self.assertRaises(ValueError):
            asyncio.run(run_concurrent([], limit=0))


class _StubChat:
    """Fake AsyncChat: answers in call order, optionally fails one."""

    def __init__(self, fail_at=None):
        self.calls = []
        self.fail_at = fail_at

    async def achat(self, messages):
        self.calls.append(messages)
        idx = len(self.calls) - 1
        if self.fail_at is not None and idx == self.fail_at:
            raise RuntimeError("stub boom")
        return f"ans-{idx}"


class TestAchatMany(unittest.TestCase):
    def test_all_ok_in_order(self):
        stub = _StubChat()
        messages_list = [_msgs(f"q{i}") for i in range(3)]
        results = asyncio.run(achat_many(stub, messages_list, limit=3))
        self.assertEqual([r.ok for r in results], [True] * 3)
        self.assertEqual([r.value for r in results], ["ans-0", "ans-1", "ans-2"])
        self.assertEqual(len(stub.calls), 3)

    def test_one_failure_marked_in_place(self):
        stub = _StubChat(fail_at=1)
        messages_list = [_msgs(f"q{i}") for i in range(3)]
        results = asyncio.run(achat_many(stub, messages_list, limit=3))
        self.assertEqual([r.ok for r in results], [True, False, True])
        self.assertEqual(results[0].value, "ans-0")
        self.assertEqual(results[2].value, "ans-2")
        self.assertIsInstance(results[1].error, RuntimeError)


if __name__ == "__main__":
    unittest.main()
