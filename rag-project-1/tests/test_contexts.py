"""Tests for app/contexts.py (Day 11) + exception chaining.

No network, no key: temp files and env vars only. The chaining
tests pin the clients' ``raise ... from e`` contract: the original
error must stay reachable as ``__cause__``.
"""
import asyncio
import logging
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import httpx

from app.async_client import AsyncChatClient
from app.contexts import (
    TimedBlock,
    atomic_write_json_text,
    atomic_write_text,
    sanitized_no_proxy,
    temporary_env,
)
from app.generate import LLMConfig, LLMResponseFormatError, OpenAICompatibleClient


class TestAtomicWrite(unittest.TestCase):
    def test_writes_new_file_and_creates_parent(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sub" / "results.json"
            atomic_write_json_text(path, '{"a": 1}')
            self.assertEqual(path.read_text(encoding="utf-8"), '{"a": 1}')

    def test_replaces_existing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "results.json"
            path.write_text("old", encoding="utf-8")
            with atomic_write_text(path) as f:
                f.write("new")
            self.assertEqual(path.read_text(encoding="utf-8"), "new")

    def test_exception_keeps_original_and_removes_temp(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "results.json"
            path.write_text("previous good results", encoding="utf-8")
            with self.assertRaises(ValueError):
                with atomic_write_text(path) as f:
                    f.write("half-written junk")
                    raise ValueError("boom mid-write")
            # Original untouched, no temp litter left behind.
            self.assertEqual(path.read_text(encoding="utf-8"),
                             "previous good results")
            self.assertEqual(list(Path(tmp).iterdir()), [path])

    def test_exception_propagates_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "r.json"
            err = KeyError("original")
            with self.assertRaises(KeyError) as ctx:
                with atomic_write_text(path):
                    raise err
            self.assertIs(ctx.exception, err)


class TestTemporaryEnv(unittest.TestCase):
    def test_set_and_restore_existing(self):
        os.environ["DAY11_X"] = "before"
        try:
            with temporary_env(DAY11_X="inside"):
                self.assertEqual(os.environ["DAY11_X"], "inside")
            self.assertEqual(os.environ["DAY11_X"], "before")
        finally:
            os.environ.pop("DAY11_X", None)

    def test_new_var_removed_after(self):
        os.environ.pop("DAY11_NEW", None)
        with temporary_env(DAY11_NEW="1"):
            self.assertEqual(os.environ["DAY11_NEW"], "1")
        self.assertNotIn("DAY11_NEW", os.environ)

    def test_none_deletes_then_restores(self):
        os.environ["DAY11_DEL"] = "keep"
        try:
            with temporary_env(DAY11_DEL=None):
                self.assertNotIn("DAY11_DEL", os.environ)
            self.assertEqual(os.environ["DAY11_DEL"], "keep")
        finally:
            os.environ.pop("DAY11_DEL", None)

    def test_restores_on_exception(self):
        os.environ.pop("DAY11_ERR", None)
        with self.assertRaises(RuntimeError):
            with temporary_env(DAY11_ERR="1"):
                raise RuntimeError("boom")
        self.assertNotIn("DAY11_ERR", os.environ)


class TestSanitizedNoProxy(unittest.TestCase):
    def test_drops_unbracketed_ipv6_keeps_hosts(self):
        raw = "localhost,127.0.0.1,::1,[::1],fd8b:4f84::1,example.com"
        self.assertEqual(sanitized_no_proxy(raw),
                         "localhost,127.0.0.1,::1,example.com")

    def test_empty(self):
        self.assertEqual(sanitized_no_proxy(""), "")


class TestTimedBlock(unittest.TestCase):
    def test_elapsed_recorded_and_logged(self):
        with self.assertLogs("app.contexts", level="INFO") as logs:
            with TimedBlock("demo") as block:
                pass
        self.assertIsNotNone(block.elapsed)
        self.assertGreaterEqual(block.elapsed, 0)
        self.assertFalse(block.failed)
        self.assertTrue(any("demo done" in line for line in logs.output))

    def test_exception_not_suppressed_and_marked_failed(self):
        with self.assertLogs("app.contexts", level="INFO"):
            with self.assertRaises(ValueError):
                with TimedBlock("demo") as block:
                    raise ValueError("boom")
        self.assertTrue(block.failed)
        self.assertIsNotNone(block.elapsed)


class TestExceptionChaining(unittest.TestCase):
    def test_sync_client_format_error_chains_cause(self):
        client = OpenAICompatibleClient.__new__(OpenAICompatibleClient)
        with self.assertRaises(LLMResponseFormatError) as ctx:
            client._extract_content({"no_choices": True})
        # raise ... from e: the KeyError is the explicit __cause__.
        self.assertIsInstance(ctx.exception.__cause__, KeyError)
        self.assertTrue(ctx.exception.__suppress_context__)

    def test_async_client_format_error_chains_cause(self):
        client = AsyncChatClient.__new__(AsyncChatClient)
        with self.assertRaises(LLMResponseFormatError) as ctx:
            client._extract_content({"choices": []})
        self.assertIsInstance(ctx.exception.__cause__, IndexError)

    def test_async_context_manager_closes_owned_client(self):
        async def run():
            async with AsyncChatClient(
                    config=LLMConfig(api_key="k",
                                     base_url="https://example.com/v1",
                                     model="m"),
                    transport=httpx.MockTransport(
                        lambda req: httpx.Response(200))) as client:
                inner = client._client
                self.assertFalse(inner.is_closed)
            self.assertTrue(inner.is_closed)
        asyncio.run(run())


if __name__ == "__main__":
    logging.disable(logging.CRITICAL)
    unittest.main()
