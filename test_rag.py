import unittest

from rag import ABSTAIN, ModelOutputError, Retriever, audit, contiguous_excerpts, load_fixture


class StubModel:
    def __init__(self):
        self.output = {}
        self.calls = []

    def embed(self, passages):
        return [[1.0, 0.0] for _ in passages]

    def generate(self, _task, _data, _schema):
        self.calls.append((_task, _data, _schema))
        if isinstance(self.output, Exception):
            raise self.output
        return self.output


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.model = StubModel()
        self.rag = Retriever(load_fixture("policies.json"), self.model)
        self.addCleanup(self.rag.close)

    def test_archived_policy_never_enters_either_index(self):
        for strategy in ("lexical", "dense", "hybrid"):
            self.assertNotIn("expenses-2023", self.rag.rank("expenses", strategy))

    def test_reranker_cannot_invent_or_duplicate_a_candidate(self):
        self.model.output = {"ids": ["expenses-2023", "expenses-current", "expenses-current"]}
        ranking = self.rag.rank("Submit business expenses", "reranked")
        self.assertEqual(ranking[0], "expenses-current")
        self.assertEqual(len(ranking), len(set(ranking)))

    def test_citation_quotes_are_filled_from_retrieved_current_policies(self):
        self.model.output = {
            "answer": "There is a 30-day deadline.",
            "citations": ["expenses-current"],
        }
        result = self.rag.answer("submit business expenses", "lexical", 3, "free-text")
        self.assertIn("within 30 calendar days", result["citations"][0]["quote"])
        self.model.output["citations"] = ["expenses-2023"]
        self.assertEqual(self.rag.answer("submit business expenses", "lexical", 3, "free-text"), ABSTAIN)

    def test_placeholder_answer_routes_to_review_even_with_a_valid_source(self):
        for placeholder in ("true", "expenses-current"):
            self.model.output = {"answer": placeholder, "citations": ["expenses-current"]}
            self.assertEqual(self.rag.answer("submit business expenses", "lexical", 3, "free-text"), ABSTAIN)

    def test_evidence_renders_exact_selected_current_excerpt(self):
        self.model.output = {"choice": "3"}
        result = self.rag.answer_from_candidates("Do I need receipts?", ["expenses-current"], "evidence")
        self.assertEqual(result, {
            "answer": "Include an itemized receipt for purchases of $25 or more.",
            "citations": [{
                "id": "expenses-current",
                "quote": "Include an itemized receipt for purchases of $25 or more.",
            }],
        })
        task, data, schema = self.model.calls[0]
        self.assertIsNone(task)
        self.assertIn('"choice"', data)
        self.assertEqual(schema["properties"]["choice"]["enum"], ["0", "1", "2", "3"])
        self.assertIn(f"3. Expense submissions: {result['answer']}", data)
        self.assertNotIn("60 calendar days", data)

    def test_evidence_abstains_on_invalid_or_explicit_zero_choice(self):
        for output in ({"choice": "0"}, {"choice": "5"}, {"choice": True}, {"choice": 1},
                       {"choice": "1", "answer": "injected"}, {}, [], ModelOutputError("bad JSON")):
            with self.subTest(output=output):
                self.model.output = output
                self.assertEqual(
                    self.rag.answer_from_candidates("Do I need receipts?", ["expenses-current"], "evidence"),
                    ABSTAIN,
                )

    def test_excerpts_keep_adjacent_scope_and_currency_precision(self):
        source = "Items cost $25.50 each.  Discounts apply on Friday. A receipt is required."
        excerpts = contiguous_excerpts(source)
        self.assertIn("Items cost $25.50 each.", excerpts)
        self.assertIn("Items cost $25.50 each.  Discounts apply on Friday.", excerpts)
        self.assertTrue(all(excerpt in source for excerpt in excerpts))

    def test_audit_passes_only_question_and_retrieved_evidence_to_model(self):
        self.model.output = {"choice": "0"}
        question = "Is there an expense deadline?"
        outputs = list(audit(self.rag, [{
            "id": "test-case", "question": question, "relevant": ["gold-only"],
            "required": ["rubric-only"],
        }], "lexical", 3, "evidence"))
        self.assertEqual(len(outputs), 1)
        self.assertEqual(outputs[0]["id"], "test-case")
        self.assertEqual(outputs[0]["question"], question)
        self.assertIn("expenses-current", outputs[0]["retrieved_ids"])
        self.assertIsNone(outputs[0]["answer"])
        self.assertGreaterEqual(outputs[0]["latency_ms"], 0)
        self.assertIn(f"Question: {question}", self.model.calls[0][1])
        self.assertNotIn("gold-only", str(self.model.calls))
        self.assertNotIn("rubric-only", str(self.model.calls))


if __name__ == "__main__":
    unittest.main()
