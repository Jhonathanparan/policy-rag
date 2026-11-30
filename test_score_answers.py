import json
import unittest

from score_answers import ROOT, render, score


class AnswerScoringTests(unittest.TestCase):
    def setUp(self):
        self.cases = json.loads((ROOT / "fixtures" / "heldout.json").read_text(encoding="utf-8"))
        self.policies = json.loads((ROOT / "fixtures" / "policies.json").read_text(encoding="utf-8"))
        self.policy_text = {policy["id"]: policy["text"] for policy in self.policies}

    def row(self, case):
        return {
            "id": case["id"],
            "question": case["question"],
            "retrieved_ids": case["relevant"],
            "answer": " ".join(case["evidence"]) if case["relevant"] else None,
            "citations": [
                {"id": source, "quote": self.policy_text[source]} for source in case["relevant"]
            ],
            "latency_ms": 1.5,
        }

    def case(self, case_id):
        return next(case for case in self.cases if case["id"] == case_id)

    def outcome(self, case, row):
        return score([case], [row], self.policies)[0]

    def test_every_gold_excerpt_passes_the_fixture_rubric(self):
        outcomes = score(self.cases, [self.row(case) for case in self.cases], self.policies)
        for case, outcome in zip(self.cases, outcomes, strict=True):
            with self.subTest(id=case["id"]):
                expected = "correct_answer" if case["relevant"] else "correct_abstention"
                self.assertEqual(outcome.verdict, expected, outcome.detail)
        self.assertIn("Correct cited answers: 16/16", render(outcomes, details=False))
        self.assertIn("Unsupported questions correctly declined: 8/8", render(outcomes, details=False))

    def test_a_valid_citation_does_not_rescue_a_wrong_deadline(self):
        case = self.case("expenses-obsolete-deadline")
        row = dict(self.row(case), answer="Submit within 60 calendar days of purchase.")
        self.assertEqual(self.outcome(case, row).verdict, "wrong_answer")

    def test_amount_threshold_cannot_match_as_a_substring(self):
        case = self.case("expenses-threshold")
        row = dict(self.row(case), answer="An itemized receipt is needed for $125 or more.")
        self.assertEqual(self.outcome(case, row).verdict, "wrong_answer")

    def test_citation_from_archived_policy_fails(self):
        case = self.case("expenses-obsolete-deadline")
        quote = self.policy_text["expenses-2023"]
        row = dict(self.row(case), retrieved_ids=["expenses-2023"],
                   citations=[{"id": "expenses-2023", "quote": quote}])
        result = self.outcome(case, row)
        self.assertFalse(result.retrieval_hit)
        self.assertEqual(result.verdict, "wrong_evidence")
        self.assertEqual(result.excluded_retrieval_ids, ("expenses-2023",))

    def test_valid_source_with_unrelated_quote_fails(self):
        case = self.case("hardware-age")
        quote = "Report damaged devices to the support desk immediately."
        row = dict(self.row(case), citations=[{"id": "hardware", "quote": quote}])
        self.assertEqual(self.outcome(case, row).verdict, "wrong_evidence")

    def test_supported_case_abstention_differs_from_unsupported_answer(self):
        supported = self.case("hardware-age")
        unsupported = self.case("unsupported-archived")
        row = dict(self.row(supported), answer=None, citations=[])
        self.assertEqual(self.outcome(supported, row).verdict, "missed_answer")
        row = dict(self.row(unsupported), answer="Yes, manager approval replaced receipts.")
        self.assertEqual(self.outcome(unsupported, row).verdict, "false_answer")

    def test_record_identity_is_checked(self):
        case = self.case("hardware-age")
        row = self.row(case)
        with self.assertRaisesRegex(ValueError, "ID mismatch"):
            score([case], [], self.policies)
        with self.assertRaisesRegex(ValueError, "duplicate ID"):
            score([case], [row, row], self.policies)
        with self.assertRaisesRegex(ValueError, "question differs"):
            self.outcome(case, dict(row, question="Other question"))


if __name__ == "__main__":
    unittest.main()
