"""Tests for the answer-side RAGAS metrics (app/ragas.py formulas +
app/ragas_judge.py judges + score_answer wiring).

No real API key and no network: the LLM judge is always a stub
client, embeddings are always a stub function returning fixed
vectors. The fake judge is deterministic by design.
"""
import math
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.generate import LLMError
from app.ragas import (
    answer_relevancy,
    cosine_similarity,
    faithfulness,
    split_sentences,
)
from app.ragas_judge import (
    FakeJudge,
    LLMJudge,
    N_GENERATED_QUESTIONS,
    score_answer,
)

PASSAGES = [
    {"doc_id": "01-rag-intro", "chunk_id": "chunk-1",
     "text": "RAG 是检索增强生成，先检索再生成。"},
    {"doc_id": "02-rag-evaluation", "chunk_id": "chunk-2",
     "text": "评测用命中率衡量检索质量。"},
]


def stub_embed_fn(texts):
    """Fixed 2-D vectors keyed by text, so similarities are hand-checkable.

    Texts containing "RAG" get [1, 0]; texts containing "评测" get
    [0, 1]; anything else gets the diagonal [1, 1] (similarity
    1/sqrt(2) to both axes).
    """
    out = []
    for t in texts:
        if "RAG" in t:
            out.append([1.0, 0.0])
        elif "评测" in t:
            out.append([0.0, 1.0])
        else:
            out.append([1.0, 1.0])
    return out


class TestSplitSentences(unittest.TestCase):
    def test_splits_on_chinese_terminators_and_newlines(self):
        self.assertEqual(
            split_sentences("RAG 先检索再生成。评测用命中率。\n还有一句！"),
            ["RAG 先检索再生成", "评测用命中率", "还有一句"],
        )

    def test_citation_markers_are_stripped(self):
        self.assertEqual(
            split_sentences("RAG 是检索增强生成。 [01-rag-intro:chunk-1]"),
            ["RAG 是检索增强生成"],
        )

    def test_citation_only_text_has_no_claims(self):
        self.assertEqual(split_sentences("[01-rag-intro:chunk-1]"), [])

    def test_empty_text_has_no_claims(self):
        self.assertEqual(split_sentences(""), [])
        self.assertEqual(split_sentences(None), [])


class TestFaithfulness(unittest.TestCase):
    def test_all_supported_is_one(self):
        self.assertAlmostEqual(faithfulness([True, True, True]), 1.0)

    def test_none_supported_is_zero(self):
        self.assertAlmostEqual(faithfulness([False, False]), 0.0)

    def test_mixed_is_fraction(self):
        self.assertAlmostEqual(faithfulness([True, False, True, False]), 0.5)

    def test_no_claims_is_none_not_zero(self):
        # An answer with no claims must be excluded, not scored 0.
        self.assertIsNone(faithfulness([]))


class TestCosineAndRelevancy(unittest.TestCase):
    def test_identical_vectors_are_one(self):
        self.assertAlmostEqual(cosine_similarity([1, 0], [1, 0]), 1.0)

    def test_orthogonal_vectors_are_zero(self):
        self.assertAlmostEqual(cosine_similarity([1, 0], [0, 1]), 0.0)

    def test_opposite_vectors_are_minus_one(self):
        self.assertAlmostEqual(cosine_similarity([1, 0], [-1, 0]), -1.0)

    def test_zero_vector_is_zero_not_nan(self):
        self.assertAlmostEqual(cosine_similarity([0, 0], [1, 0]), 0.0)
        self.assertFalse(math.isnan(cosine_similarity([0, 0], [0, 0])))

    def test_cosine_uses_norms_not_dot_product(self):
        # Same direction, different lengths: dot is 2, cosine is 1.
        self.assertAlmostEqual(cosine_similarity([1, 1], [2, 2]), 1.0)

    def test_relevancy_is_mean_similarity(self):
        self.assertAlmostEqual(answer_relevancy([1.0, 0.0, 0.5]), 0.5)

    def test_relevancy_empty_is_none_not_zero(self):
        self.assertIsNone(answer_relevancy([]))


class TestFakeJudge(unittest.TestCase):
    def test_overlapping_claim_is_supported(self):
        # "RAG 是检索增强生成" shares content tokens with passage 1.
        self.assertEqual(
            FakeJudge().judge_claims("RAG 是检索增强生成。", PASSAGES), [True])

    def test_unrelated_claim_is_not_supported(self):
        self.assertEqual(
            FakeJudge().judge_claims("今天天气晴朗适合出门。", PASSAGES), [False])

    def test_mixed_claims_verdict_per_claim(self):
        verdicts = FakeJudge().judge_claims(
            "RAG 是检索增强生成。今天天气晴朗。", PASSAGES)
        self.assertEqual(verdicts, [True, False])

    def test_citation_only_answer_has_no_verdicts(self):
        self.assertEqual(
            FakeJudge().judge_claims("[01-rag-intro:chunk-1]", PASSAGES), [])

    def test_generated_questions_are_deterministic_and_capped(self):
        judge = FakeJudge()
        answer = "RAG 先检索再生成。评测用命中率。还有第三句。再补一句。"
        qs = judge.generate_questions(answer, n=N_GENERATED_QUESTIONS)
        self.assertEqual(len(qs), N_GENERATED_QUESTIONS)
        self.assertEqual(qs, judge.generate_questions(answer, n=N_GENERATED_QUESTIONS))
        self.assertTrue(all(q.startswith("关于「") for q in qs))


class StubJudgeClient:
    """Returns canned judge replies; records the prompts it was given."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []

    def chat(self, messages):
        self.seen.append(messages)
        return self.replies.pop(0)


class TestLLMJudge(unittest.TestCase):
    def test_faithfulness_parses_json_verdicts(self):
        client = StubJudgeClient([
            '[{"statement": "RAG 先检索再生成", "supported": true},'
            ' {"statement": "RAG 能预测天气", "supported": false}]',
        ])
        verdicts = LLMJudge(client=client).judge_claims(
            "RAG 先检索再生成。RAG 能预测天气。", PASSAGES)
        self.assertEqual(verdicts, [True, False])

    def test_faithfulness_accepts_fenced_json(self):
        client = StubJudgeClient([
            '```json\n[{"statement": "x", "supported": true}]\n```',
        ])
        self.assertEqual(
            LLMJudge(client=client).judge_claims("x。", PASSAGES), [True])

    def test_faithfulness_malformed_json_raises_not_fake_score(self):
        client = StubJudgeClient(["这不是 JSON"])
        with self.assertRaises(LLMError):
            LLMJudge(client=client).judge_claims("x。", PASSAGES)

    def test_faithfulness_missing_supported_field_raises(self):
        client = StubJudgeClient(['[{"statement": "x"}]'])
        with self.assertRaises(LLMError):
            LLMJudge(client=client).judge_claims("x。", PASSAGES)

    def test_relevancy_parses_json_question_list(self):
        client = StubJudgeClient([
            '["什么是 RAG？", "RAG 如何工作？", "检索起什么作用？"]',
        ])
        qs = LLMJudge(client=client).generate_questions("RAG 先检索再生成。")
        self.assertEqual(len(qs), 3)
        self.assertEqual(qs[0], "什么是 RAG？")

    def test_relevancy_caps_at_n(self):
        # Judge returns 5 questions, ask for 3.
        client = StubJudgeClient(['["q1", "q2", "q3", "q4", "q5"]'])
        self.assertEqual(
            len(LLMJudge(client=client).generate_questions("答案。", n=3)), 3)

    def test_relevancy_malformed_json_raises(self):
        client = StubJudgeClient(["不是列表"])
        with self.assertRaises(LLMError):
            LLMJudge(client=client).generate_questions("答案。")


class TestScoreAnswer(unittest.TestCase):
    def test_fake_judge_end_to_end(self):
        # Answer echoes passage 1: both claims supported; generated
        # questions embed as [1, 0] (contain "RAG"), original question
        # also embeds [1, 0] -> relevancy 1.0.
        res = score_answer(
            "什么是 RAG？",
            "RAG 是检索增强生成。RAG 先检索再生成。",
            PASSAGES, FakeJudge(), stub_embed_fn,
        )
        self.assertAlmostEqual(res["faithfulness"], 1.0)
        self.assertAlmostEqual(res["answer_relevancy"], 1.0)
        self.assertEqual(res["n_claims"], 2)
        self.assertEqual(res["n_questions"], 2)

    def test_relevancy_uses_embedding_similarity(self):
        # One generated question embeds [1, 0] (RAG), the other [0, 1]
        # (评测); original question embeds [1, 0] -> mean (1+0)/2.
        class TwoQuestionJudge(FakeJudge):
            def generate_questions(self, answer, n=3):
                return ["RAG 是什么？", "评测怎么做？"]

        res = score_answer(
            "什么是 RAG？", "RAG 是检索增强生成。",
            PASSAGES, TwoQuestionJudge(), stub_embed_fn,
        )
        self.assertAlmostEqual(res["faithfulness"], 1.0)
        self.assertAlmostEqual(res["answer_relevancy"], 0.5)

    def test_empty_answer_scores_nothing_and_never_calls_judge(self):
        class ExplodingJudge(FakeJudge):
            def judge_claims(self, answer, passages):
                raise AssertionError("judge must not be called")

            def generate_questions(self, answer, n=3):
                raise AssertionError("judge must not be called")

        res = score_answer("什么是 RAG？", "   ", PASSAGES,
                           ExplodingJudge(), stub_embed_fn)
        self.assertIsNone(res["faithfulness"])
        self.assertIsNone(res["answer_relevancy"])
        self.assertEqual(res["n_claims"], 0)

    def test_llm_judge_end_to_end_with_stub_client(self):
        client = StubJudgeClient([
            '[{"statement": "RAG 先检索再生成", "supported": true},'
            ' {"statement": "RAG 能预测天气", "supported": false}]',
            '["什么是 RAG？", "RAG 如何工作？", "检索起什么作用？"]',
        ])
        res = score_answer(
            "什么是 RAG？",
            "RAG 先检索再生成。RAG 能预测天气。",
            PASSAGES, LLMJudge(client=client), stub_embed_fn,
        )
        self.assertAlmostEqual(res["faithfulness"], 0.5)
        # Q1, Q2 contain "RAG" -> [1, 0], sim 1.0 each; Q3 contains
        # neither marker -> [1, 1], sim 1/sqrt(2). Mean:
        # (1 + 1 + 1/sqrt(2)) / 3.
        self.assertAlmostEqual(
            res["answer_relevancy"], (2 + 1 / math.sqrt(2)) / 3)
        self.assertEqual(res["n_claims"], 2)
        self.assertEqual(res["n_questions"], 3)


class TestPassageEchoClient(unittest.TestCase):
    def test_echo_builds_answer_from_passages_skipping_headings(self):
        from app.generate import build_messages
        from app.ragas_eval import PassageEchoClient

        passages = [
            {"doc_id": "01-rag-intro", "chunk_id": "chunk-1",
             "text": "# RAG 基础\nRAG 是检索增强生成，先检索再生成。"},
            {"doc_id": "02-rag-evaluation", "chunk_id": "chunk-2",
             "text": "评测用命中率衡量检索质量。"},
        ]
        answer = PassageEchoClient().chat(build_messages("什么是 RAG？", passages))
        # First non-heading sentence of each passage, with its citation.
        self.assertIn("RAG 是检索增强生成，先检索再生成", answer)
        self.assertIn("[01-rag-intro:chunk-1]", answer)
        self.assertIn("评测用命中率衡量检索质量", answer)
        self.assertIn("[02-rag-evaluation:chunk-2]", answer)
        self.assertNotIn("#", answer)

    def test_echo_is_deterministic(self):
        from app.generate import build_messages
        from app.ragas_eval import PassageEchoClient

        msgs = build_messages("什么是 RAG？", PASSAGES)
        client = PassageEchoClient()
        self.assertEqual(client.chat(msgs), client.chat(msgs))


if __name__ == "__main__":
    unittest.main()
