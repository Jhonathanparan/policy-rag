"""Score Policy RAG audit JSONL against human-authored fixture facts and evidence.

Phrase checks recognize the listed alternatives. They do not establish general
semantic entailment. Review disagreements and apparently correct free-text
answers when comparing methods.
"""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from statistics import median


ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class CaseResult:
    id: str
    verdict: str
    retrieval_hit: bool | None
    latency_ms: float
    detail: str
    excluded_retrieval_ids: tuple[str, ...] = ()


def indexed(rows: list, name: str) -> dict:
    """Validate record IDs before aligning predictions, fixtures, or policies."""
    if not isinstance(rows, list):
        raise ValueError(f"{name} must contain a list of records")
    by_id = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"]:
            raise ValueError(f"{name} contains a record without a nonempty string ID")
        if row["id"] in by_id:
            raise ValueError(f"{name} contains duplicate ID {row['id']!r}")
        by_id[row["id"]] = row
    return by_id


def tokens(value: str) -> str:
    """Add boundaries around case-folded tokens for whole-phrase matching."""
    return " " + " ".join(re.findall(r"\w+", value.casefold())) + " "


def validate_record(case: dict, row: dict) -> None:
    if row.get("question") != case["question"]:
        raise ValueError(f"{case['id']}: question differs from the fixture")
    retrieved = row.get("retrieved_ids")
    if not isinstance(retrieved, list) or any(not isinstance(item, str) or not item for item in retrieved):
        raise ValueError(f"{case['id']}: retrieved_ids must be a list of nonempty strings")
    if len(set(retrieved)) != len(retrieved):
        raise ValueError(f"{case['id']}: duplicate retrieved passage IDs")
    if "answer" not in row or (row["answer"] is not None and
                               (not isinstance(row["answer"], str) or not row["answer"].strip())):
        raise ValueError(f"{case['id']}: answer must be a nonempty string or null")
    citations = row.get("citations")
    if not isinstance(citations, list):
        raise ValueError(f"{case['id']}: citations must be a list")
    for citation in citations:
        if not isinstance(citation, dict) or any(
            not isinstance(citation.get(field), str) or not citation[field].strip()
            for field in ("id", "quote")
        ):
            raise ValueError(f"{case['id']}: each citation must have a nonempty id and quote")
    if row["answer"] is None and citations:
        raise ValueError(f"{case['id']}: an abstention must have empty citations")
    duration = row.get("latency_ms")
    if type(duration) not in (int, float) or duration < 0 or not math.isfinite(duration):
        raise ValueError(f"{case['id']}: latency_ms must be a finite nonnegative number")


def evidence_problem(case: dict, row: dict, active_policies: dict) -> str | None:
    """Check cited passages for provenance and fixture-required evidence."""
    citations = row["citations"]
    if not citations:
        return "answer has no citations"
    required_source_ids = set(case["relevant"])
    cited_ids = {citation["id"] for citation in citations}
    if cited_ids != required_source_ids:
        return "citation IDs differ from the expected source IDs"
    for citation in citations:
        source = active_policies.get(citation["id"])
        if source is None:
            return f"inactive or unknown cited policy {citation['id']!r}"
        if citation["id"] not in row["retrieved_ids"]:
            return f"cited policy {citation['id']!r} was not retrieved"
        if citation["quote"] not in source["text"]:
            return f"quote is not verbatim in policy {citation['id']!r}"
    for excerpt in case["evidence"]:
        if not any(excerpt in citation["quote"] for citation in citations):
            return f"citation omits expected excerpt: {excerpt}"
    return None


def verdict(case: dict, row: dict, active_policies: dict) -> tuple[str, str]:
    answer = row["answer"]
    if not case["relevant"]:
        if answer is None:
            return "correct_abstention", case["reason"]
        return "false_answer", case["reason"]

    if answer is None:
        return "missed_answer", "answerable case was routed to review"
    problem = evidence_problem(case, row, active_policies)
    if problem:
        return "wrong_evidence", problem
    normalized = tokens(answer)
    for phrase in case.get("forbidden", []):
        if tokens(phrase) in normalized:
            return "wrong_answer", f"contradicts policy: {phrase}"
    for alternatives in case["required"]:
        if not any(tokens(phrase) in normalized for phrase in alternatives):
            return "wrong_answer", "missing fact: " + " / ".join(alternatives)
    return "correct_answer", "required facts and source evidence present"


def score(cases: list, predictions: list, policies: list) -> list[CaseResult]:
    case_index = indexed(cases, "fixtures")
    if not case_index:
        raise ValueError("fixtures contain no cases")
    prediction_index = indexed(predictions, "predictions")
    missing = case_index.keys() - prediction_index.keys()
    unexpected = prediction_index.keys() - case_index.keys()
    if missing or unexpected:
        raise ValueError(f"fixture/prediction ID mismatch: missing={sorted(missing)}, unexpected={sorted(unexpected)}")
    active = {key: policy for key, policy in indexed(policies, "policies").items() if policy["active"] is True}
    outcomes = []
    for case_id, case in case_index.items():
        row = prediction_index[case_id]
        relevant = set(case["relevant"])
        if relevant - active.keys():
            raise ValueError(f"{case_id}: fixture references a non-current policy")
        validate_record(case, row)
        retrieved = set(row["retrieved_ids"])
        status, detail = verdict(case, row, active)
        outcomes.append(CaseResult(
            id=case_id, verdict=status, detail=detail,
            retrieval_hit=relevant <= retrieved if relevant else None,
            excluded_retrieval_ids=tuple(sorted(retrieved - active.keys())),
            latency_ms=row["latency_ms"],
        ))
    return outcomes


def render(outcomes: list[CaseResult], *, details: bool) -> str:
    counts = Counter(item.verdict for item in outcomes)
    answerable = sum(case.retrieval_hit is not None for case in outcomes)
    unsupported = len(outcomes) - answerable
    retrieved = sum(item.retrieval_hit is True for item in outcomes)
    answered = len(outcomes) - counts["missed_answer"] - counts["correct_abstention"]
    excluded_retrievals = sum(bool(item.excluded_retrieval_ids) for item in outcomes)
    lines = [
        f"Cases: {len(outcomes)} ({answerable} answerable; {unsupported} unsupported)",
        f"Answerable cases with all expected passages retrieved: {retrieved}/{answerable}",
        f"Correct cited answers: {counts['correct_answer']}/{answerable}",
        f"Correct cited answers among responses: {counts['correct_answer']}/{answered}",
        f"Answerable abstentions: {counts['missed_answer']}/{answerable}",
        f"Wrong or incomplete answers: {counts['wrong_answer']}",
        f"Wrong citations or source evidence: {counts['wrong_evidence']}",
        f"Unsupported questions correctly declined: {counts['correct_abstention']}/{unsupported}",
        f"Unsupported questions answered: {counts['false_answer']}/{unsupported}",
        f"Cases retrieving archived or unknown sources: {excluded_retrievals}",
        f"Median answer latency: {median(item.latency_ms for item in outcomes):,.2f} ms",
    ]
    if details:
        for item in outcomes:
            retrieval = {True: "hit", False: "miss", None: "n/a"}[item.retrieval_hit]
            annotation = ""
            if item.excluded_retrieval_ids:
                annotation = f"; excluded IDs={', '.join(item.excluded_retrieval_ids)}"
            lines.append(f"{item.id}: {item.verdict} [retrieval={retrieval}{annotation}] — {item.detail}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, help="JSONL rows from the live answer audit")
    parser.add_argument("--cases", type=Path, default=ROOT / "fixtures" / "heldout.json")
    parser.add_argument("--policies", type=Path, default=ROOT / "fixtures" / "policies.json")
    parser.add_argument("--details", action="store_true", help="show verdict and source check for each case")
    args = parser.parse_args()
    try:
        cases = json.loads(args.cases.read_text(encoding="utf-8"))
        policies = json.loads(args.policies.read_text(encoding="utf-8"))
        predictions = [
            json.loads(line) for line in args.predictions.read_text(encoding="utf-8").splitlines() if line.strip()
        ]
        print(render(score(cases, predictions, policies), details=args.details))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Scoring failed: {error}\n")


if __name__ == "__main__":
    main()
