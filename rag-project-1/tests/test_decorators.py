"""Tests for app/decorators.py: retry / timed / memoize (Day 8).

No network, no key: the retry tests fake failures with a counter and
mock time.sleep so no real waiting happens; the memoize tests use
pure functions with a call counter.
"""
import logging
import unittest
from pathlib import Path
import sys
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.decorators import memoize, retry, timed
from app.retrieval import rewrite_query


class TestRetry(unittest.TestCase):
    def test_success_first_try_no_sleep(self):
        calls = []

        @retry(max_retries=3)
        def ok():
            calls.append(1)
            return "done"

        with mock.patch("app.decorators.time.sleep") as slept:
            self.assertEqual(ok(), "done")
        self.assertEqual(len(calls), 1)
        slept.assert_not_called()

    def test_fails_twice_then_succeeds_with_backoff(self):
        calls = []

        @retry(max_retries=3, delay=1.0, backoff=2.0)
        def flaky():
            calls.append(1)
            if len(calls) < 3:
                raise ValueError("boom")
            return "ok"

        with mock.patch("app.decorators.time.sleep") as slept:
            self.assertEqual(flaky(), "ok")
        self.assertEqual(len(calls), 3)
        # Exponential backoff: 1s then 2s.
        self.assertEqual([c.args[0] for c in slept.call_args_list], [1.0, 2.0])

    def test_exhaustion_reraises_last_error(self):
        calls = []

        @retry(max_retries=2, delay=0.5, backoff=2.0)
        def always_fails():
            calls.append(1)
            raise RuntimeError("still broken")

        with mock.patch("app.decorators.time.sleep") as slept:
            with self.assertRaises(RuntimeError) as ctx:
                always_fails()
        self.assertEqual(str(ctx.exception), "still broken")
        # 1 initial attempt + 2 retries, then it gives up.
        self.assertEqual(len(calls), 3)
        self.assertEqual(slept.call_count, 2)
        self.assertEqual([c.args[0] for c in slept.call_args_list], [0.5, 1.0])

    def test_max_retries_zero_means_single_attempt(self):
        calls = []

        @retry(max_retries=0)
        def once():
            calls.append(1)
            raise ValueError("nope")

        with mock.patch("app.decorators.time.sleep") as slept:
            with self.assertRaises(ValueError):
                once()
        self.assertEqual(len(calls), 1)
        slept.assert_not_called()

    def test_exception_not_listed_is_not_retried(self):
        calls = []

        @retry(max_retries=3, exceptions=(ValueError,))
        def wrong_type():
            calls.append(1)
            raise TypeError("not in the list")

        with mock.patch("app.decorators.time.sleep") as slept:
            with self.assertRaises(TypeError):
                wrong_type()
        self.assertEqual(len(calls), 1)
        slept.assert_not_called()

    def test_retry_on_false_stops_immediately(self):
        calls = []

        @retry(max_retries=3, retry_on=lambda exc, attempt: False)
        def never_retry():
            calls.append(1)
            raise ValueError("vetoed")

        with mock.patch("app.decorators.time.sleep") as slept:
            with self.assertRaises(ValueError):
                never_retry()
        self.assertEqual(len(calls), 1)
        slept.assert_not_called()

    def test_retry_on_selects_by_exception(self):
        # Only 429-like errors retry; other HTTP-ish errors raise at once.
        calls = []

        class FakeHTTPError(Exception):
            def __init__(self, code):
                super().__init__(f"HTTP {code}")
                self.code = code

        @retry(max_retries=3,
               retry_on=lambda exc, attempt: getattr(exc, "code", None) == 429)
        def selective():
            calls.append(1)
            if len(calls) == 1:
                raise FakeHTTPError(429)
            raise FakeHTTPError(403)

        with mock.patch("app.decorators.time.sleep"):
            with self.assertRaises(FakeHTTPError) as ctx:
                selective()
        self.assertEqual(ctx.exception.code, 403)
        # 429 retried once, then the 403 raised immediately.
        self.assertEqual(len(calls), 2)

    def test_wait_for_overrides_backoff(self):
        calls = []

        @retry(max_retries=2, delay=100.0, wait_for=lambda exc, attempt: 0.25)
        def custom_wait():
            calls.append(1)
            if len(calls) < 3:
                raise ValueError("boom")
            return "ok"

        with mock.patch("app.decorators.time.sleep") as slept:
            self.assertEqual(custom_wait(), "ok")
        # Custom wait wins over the 100s delay: 0.25s twice.
        self.assertEqual([c.args[0] for c in slept.call_args_list], [0.25, 0.25])

    def test_backoff_capped_at_max_delay(self):
        @retry(max_retries=3, delay=10.0, backoff=10.0, max_delay=15.0)
        def capped():
            raise ValueError("boom")

        with mock.patch("app.decorators.time.sleep") as slept:
            with self.assertRaises(ValueError):
                capped()
        # 10, 100->15, 1000->15: capped at 15s.
        self.assertEqual([c.args[0] for c in slept.call_args_list], [10.0, 15.0, 15.0])

    def test_wraps_preserves_name_and_doc(self):
        @retry(max_retries=1)
        def documented():
            """Original docstring."""
            return 1

        self.assertEqual(documented.__name__, "documented")
        self.assertEqual(documented.__doc__, "Original docstring.")


class TestTimed(unittest.TestCase):
    def test_returns_value_unchanged(self):
        @timed()
        def add(a, b):
            return a + b

        self.assertEqual(add(2, 3), 5)

    def test_exception_propagates(self):
        @timed()
        def boom():
            raise ValueError("fail")

        with self.assertRaises(ValueError):
            boom()

    def test_logs_elapsed_with_function_name(self):
        @timed()
        def slowish():
            return "x"

        # Default logger is getLogger(func.__module__) == "test_decorators",
        # so assertLogs on this module's logger captures the record.
        with self.assertLogs("test_decorators", level="DEBUG") as logs:
            slowish()
        self.assertEqual(len(logs.output), 1)
        self.assertIn("slowish", logs.output[0])
        self.assertIn("耗时", logs.output[0])

    def test_logs_even_when_function_raises(self):
        logger = logging.getLogger("test_decorators")

        @timed(logger=logger)
        def boom():
            raise RuntimeError("fail")

        with self.assertLogs("test_decorators", level="DEBUG") as logs:
            with self.assertRaises(RuntimeError):
                boom()
        self.assertEqual(len(logs.output), 1)
        self.assertIn("boom", logs.output[0])


class TestMemoize(unittest.TestCase):
    def test_same_args_computed_once(self):
        calls = []

        @memoize()
        def double(n):
            calls.append(n)
            return n * 2

        self.assertEqual(double(21), 42)
        self.assertEqual(double(21), 42)
        self.assertEqual(len(calls), 1)

    def test_different_args_recomputed(self):
        calls = []

        @memoize()
        def double(n):
            calls.append(n)
            return n * 2

        self.assertEqual(double(1), 2)
        self.assertEqual(double(2), 4)
        self.assertEqual(len(calls), 2)

    def test_unhashable_list_args_work(self):
        calls = []

        @memoize()
        def join_words(words):
            calls.append(1)
            return "-".join(words)

        # Same contents, different list objects: one computation.
        self.assertEqual(join_words(["a", "b"]), "a-b")
        self.assertEqual(join_words(["a", "b"]), "a-b")
        self.assertEqual(len(calls), 1)
        # Different contents: recompute.
        self.assertEqual(join_words(["a", "c"]), "a-c")
        self.assertEqual(len(calls), 2)

    def test_unhashable_dict_kwargs_work(self):
        calls = []

        @memoize()
        def render(opts):
            calls.append(1)
            return opts.get("x", 0) + 1

        self.assertEqual(render({"x": 1}), 2)
        # Same contents, different dict object and key order: one computation.
        self.assertEqual(render({"x": 1}), 2)
        self.assertEqual(len(calls), 1)

    def test_maxsize_evicts_least_recently_used(self):
        calls = []

        @memoize(maxsize=2)
        def square(n):
            calls.append(n)
            return n * n

        square(1)
        square(2)
        square(1)  # hit: 1 is now most recently used.
        square(3)  # table full: evicts 2 (least recently used).
        self.assertEqual(len(calls), 3)
        square(2)  # 2 was evicted: recompute; evicts 1 (now least recently used).
        self.assertEqual(len(calls), 4)
        square(3)  # 3 survived: still cached.
        self.assertEqual(len(calls), 4)
        square(1)  # 1 was evicted by the square(2) insert: recompute.
        self.assertEqual(len(calls), 5)

    def test_cache_clear_and_info(self):
        @memoize(maxsize=10)
        def inc(n):
            return n + 1

        inc(1)
        inc(1)
        info = inc.cache_info()
        self.assertEqual(info["hits"], 1)
        self.assertEqual(info["misses"], 1)
        self.assertEqual(info["size"], 1)
        self.assertEqual(info["maxsize"], 10)
        inc.cache_clear()
        info = inc.cache_info()
        self.assertEqual(info["hits"], 0)
        self.assertEqual(info["misses"], 0)
        self.assertEqual(info["size"], 0)

    def test_wraps_preserves_name(self):
        @memoize()
        def documented():
            """Original docstring."""
            return 1

        self.assertEqual(documented.__name__, "documented")
        self.assertEqual(documented.__doc__, "Original docstring.")


class TestMemoizeWiringRewriteQuery(unittest.TestCase):
    """@memoize on rewrite_query: same (question, history) hits the cache."""

    def setUp(self):
        rewrite_query.cache_clear()

    def test_repeated_call_hits_cache(self):
        q = "那它和单纯向量检索比有什么优势？"
        h = ["混合检索为什么比单一检索好？"]
        first = rewrite_query(q, h)
        second = rewrite_query(q, h)
        self.assertEqual(first, second)
        info = rewrite_query.cache_info()
        self.assertEqual(info["hits"], 1)
        self.assertEqual(info["misses"], 1)

    def test_different_history_recomputes(self):
        q = "那它呢？"
        rewrite_query(q, ["混合检索为什么比单一检索好？"])
        rewrite_query(q, ["向量数据库查询快"])
        info = rewrite_query.cache_info()
        self.assertEqual(info["misses"], 2)
        self.assertEqual(info["hits"], 0)


if __name__ == "__main__":
    unittest.main()
