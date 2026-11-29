"""Tests for LLM answer generation (app.generate + /ask generate=true).

No real API key and no network: the LLM is always a fake client, and
the "not configured" case is checked with the env vars removed.
"""
import os
import unittest
from unittest import mock

from app.generate import (
    LLMConfig,
    LLMError,
    build_messages,
    generate_answer,
)


class FakeClient:
    """Records the messages it was given; returns a canned answer."""

    def __init__(self, answer="RAG 是检索增强生成。 [01-rag-intro:chunk-1]"):
        self.answer = answer
        self.seen = None

    def chat(self, messages):
        self.seen = messages
        return self.answer


PASSAGES = [
    {"doc_id": "01-rag-intro", "chunk_id": "chunk-1", "text": "RAG 是检索增强生成，先检索再生成。"},
    {"doc_id": "02-rag-evaluation", "chunk_id": "chunk-2", "text": "评测用命中率衡量检索质量。"},
]


class TestBuildMessages(unittest.TestCase):
    def test_prompt_uses_only_supplied_passages_and_cites_them(self):
        msgs = build_messages("什么是 RAG？", PASSAGES)
        system = msgs[0]["content"]
        user = msgs[1]["content"]
        self.assertIn("只根据下面提供的资料回答", system)
        self.assertIn("不要编造", system)
        self.assertIn("[doc_id:chunk_id]", system)
        self.assertIn("什么是 RAG？", user)
        self.assertIn("[01-rag-intro:chunk-1]", user)
        self.assertIn("RAG 是检索增强生成", user)
        self.assertIn("[02-rag-evaluation:chunk-2]", user)

    def test_empty_passages_produce_no_answer_and_no_call(self):
        fake = FakeClient()
        self.assertIsNone(generate_answer("什么是 RAG？", [], client=fake))
        self.assertIsNone(fake.seen)


class TestGenerateAnswer(unittest.TestCase):
    def test_fake_client_answer_returned_and_messages_recorded(self):
        fake = FakeClient()
        answer = generate_answer("什么是 RAG？", PASSAGES, client=fake)
        self.assertEqual(answer, fake.answer)
        self.assertEqual(len(fake.seen), 2)
        self.assertEqual(fake.seen[0]["role"], "system")

    def test_client_error_propagates_for_caller_to_handle(self):
        class FailingClient:
            def chat(self, messages):
                raise LLMError("LLM 接口返回 HTTP 401")

        with self.assertRaises(LLMError):
            generate_answer("什么是 RAG？", PASSAGES, client=FailingClient())

    def test_blank_answer_raises_llm_error_instead_of_returning_empty(self):
        # Reasoning tokens can eat the output budget and leave the
        # answer body blank; the caller must see an error, not "".
        with self.assertRaises(LLMError):
            generate_answer("什么是 RAG？", PASSAGES, client=FakeClient(answer="   "))

    def test_none_answer_raises_llm_error(self):
        with self.assertRaises(LLMError):
            generate_answer("什么是 RAG？", PASSAGES, client=FakeClient(answer=None))

    def test_unconfigured_llm_returns_none_without_calling(self):
        env = {k: v for k, v in os.environ.items()
               if k not in ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL")}
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertFalse(LLMConfig().configured)
            self.assertIsNone(generate_answer("什么是 RAG？", PASSAGES))

    def test_config_requires_all_three_fields(self):
        self.assertFalse(LLMConfig(api_key="k", base_url="https://x", model=None).configured)
        self.assertTrue(
            LLMConfig(api_key="k", base_url="https://x/", model="m").configured
        )
        self.assertEqual(
            LLMConfig(api_key="k", base_url="https://x/", model="m").base_url, "https://x"
        )


class TestAskGenerateFlag(unittest.TestCase):
    def test_generate_true_returns_stubbed_answer_with_citations(self):
        from app.main import AskRequest, ask

        with mock.patch("app.main.generate_answer", return_value="RAG 是检索增强生成。") as stub:
            res = ask(AskRequest(question="什么是 RAG？", generate=True))
        self.assertEqual(res["answer"], "RAG 是检索增强生成。")
        self.assertFalse(res["refused"])
        self.assertTrue(res["citations"])
        stub.assert_called_once()

    def test_generate_false_keeps_retrieval_only_behaviour(self):
        from app.main import AskRequest, ask

        res = ask(AskRequest(question="什么是 RAG？"))
        self.assertIsNone(res["answer"])
        self.assertFalse(res["refused"])
        self.assertTrue(res["citations"])

    def test_generate_true_without_llm_config_returns_citations_and_note(self):
        from app.main import AskRequest, ask

        env = {k: v for k, v in os.environ.items()
               if k not in ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL")}
        with mock.patch.dict(os.environ, env, clear=True):
            res = ask(AskRequest(question="什么是 RAG？", generate=True))
        self.assertIsNone(res["answer"])
        self.assertFalse(res["refused"])
        self.assertIn("LLM 未配置", res["note"])
        self.assertTrue(res["citations"])

    def test_refused_question_never_reaches_the_llm(self):
        from app.main import AskRequest, ask

        with mock.patch("app.main.generate_answer") as stub:
            res = ask(AskRequest(question="今天天气怎么样？", generate=True))
        self.assertTrue(res["refused"])
        self.assertIsNone(res["answer"])
        stub.assert_not_called()


if __name__ == "__main__":
    unittest.main()
