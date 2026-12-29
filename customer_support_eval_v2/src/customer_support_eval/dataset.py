from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


ALLOWED_REASONS = (
    None,
    "Low RAG confidence",
    "Order not found",
    "Customer is angry",
)

REASON_BY_SCENARIO = {
    "out_of_scope_low_rag_confidence": "Low RAG confidence",
    "angry_customer_escalation": "Customer is angry",
    "order_not_found": "Order not found",
}

TICKET_SCENARIOS = set(REASON_BY_SCENARIO)


class DatasetValidationError(ValueError):
    pass


def load_dataset(path: str | Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_dataset(data)
    return data


def _validate_reason(case: dict[str, Any]) -> None:
    test_id = case.get("test_id")
    scenario = case.get("scenario")
    reason = case.get("reason")
    workflow_expected = case.get("workflow_expected") or {}

    if "reason" not in case:
        raise DatasetValidationError(f"{test_id}: missing required 'reason' field.")

    if reason not in ALLOWED_REASONS:
        raise DatasetValidationError(f"{test_id}: unsupported reason {reason!r}.")

    ticket_expected = workflow_expected.get("ticket_expected")
    if not isinstance(ticket_expected, bool):
        raise DatasetValidationError(
            f"{test_id}: workflow_expected.ticket_expected must be true or false."
        )

    expected_reason = REASON_BY_SCENARIO.get(scenario)

    if scenario in TICKET_SCENARIOS:
        if ticket_expected is not True:
            raise DatasetValidationError(
                f"{test_id}: {scenario} cases must expect a ticket."
            )
        if reason != expected_reason:
            raise DatasetValidationError(
                f"{test_id}: expected reason {expected_reason!r}, got {reason!r}."
            )
        ticket_count_expected = workflow_expected.get("ticket_count_expected")
        if type(ticket_count_expected) is not int or ticket_count_expected != 1:
            raise DatasetValidationError(
                f"{test_id}: ticket scenarios must expect exactly one ticket."
            )
        return

    if ticket_expected is False and reason is not None:
        raise DatasetValidationError(
            f"{test_id}: reason must be null when no ticket is expected."
        )

    if ticket_expected is True:
        raise DatasetValidationError(
            f"{test_id}: unexpected ticket expectation for scenario {scenario!r}."
        )

    if reason is not None:
        raise DatasetValidationError(
            f"{test_id}: reason must be null when no ticket is expected."
        )


def validate_dataset(data: dict[str, Any]) -> None:
    cases = data.get("cases")
    chunks = data.get("knowledge_base_snapshot", {}).get("chunks", [])
    if not isinstance(cases, list) or not cases:
        raise DatasetValidationError("Dataset must contain a non-empty 'cases' list.")

    chunk_by_id = {c["chunk_id"]: c for c in chunks}
    if len(chunk_by_id) != len(chunks):
        raise DatasetValidationError("Duplicate chunk_id in knowledge-base snapshot.")

    for chunk in chunks:
        content = chunk.get("content")
        answer = chunk.get("answer")
        if not content or not answer:
            raise DatasetValidationError(
                f"Knowledge-base snapshot chunk {chunk.get('chunk_id')} is missing content/answer."
            )
        expected_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
        if chunk.get("content_sha256") != expected_hash:
            raise DatasetValidationError(
                f"Content hash mismatch inside dataset for chunk {chunk.get('chunk_id')}."
            )

    ids: set[str] = set()
    counts: dict[str, int] = {}
    complexity_counts = {
        "single_evidence": 0,
        "two_evidence": 0,
        "three_evidence": 0,
    }

    for case in cases:
        test_id = case.get("test_id")
        if not test_id or test_id in ids:
            raise DatasetValidationError(f"Missing or duplicate test_id: {test_id!r}")
        ids.add(test_id)

        scenario = case.get("scenario", "unknown")
        counts[scenario] = counts.get(scenario, 0) + 1
        _validate_reason(case)

        retrieval = case.get("retrieval_expected", {})
        gold = retrieval.get("gold_relevant_chunks", [])

        if scenario == "normal_answerable":
            complexity = case.get("rag_complexity")
            if complexity not in complexity_counts:
                raise DatasetValidationError(
                    f"{test_id}: invalid rag_complexity {complexity!r}"
                )

            complexity_counts[complexity] += 1
            expected_n = {
                "single_evidence": 1,
                "two_evidence": 2,
                "three_evidence": 3,
            }[complexity]
            if len(gold) != expected_n:
                raise DatasetValidationError(
                    f"{test_id}: {complexity} requires {expected_n} gold chunks, got {len(gold)}."
                )

            gold_ids = [item.get("chunk_id") for item in gold]
            if len(set(gold_ids)) != len(gold_ids):
                raise DatasetValidationError(f"{test_id}: duplicate gold chunk IDs.")

            reference_answer = case.get("generation_expected", {}).get("reference_answer")
            if not isinstance(reference_answer, str) or not reference_answer.strip():
                raise DatasetValidationError(
                    f"{test_id}: missing generation reference_answer."
                )

            for item in gold:
                chunk_id = item.get("chunk_id")
                chunk_ref = item.get("chunk_reference")
                actual = chunk_by_id.get(chunk_id)
                if not actual:
                    raise DatasetValidationError(
                        f"{test_id}: unknown gold chunk_id {chunk_id}"
                    )
                if actual["chunk_reference"] != chunk_ref:
                    raise DatasetValidationError(
                        f"{test_id}: chunk reference mismatch for {chunk_id}: "
                        f"{chunk_ref} != {actual['chunk_reference']}"
                    )
                if item.get("article_id") != actual["article_id"]:
                    raise DatasetValidationError(
                        f"{test_id}: article_id mismatch for {chunk_id}"
                    )
                if int(item.get("relevance_grade", 0)) not in (1, 2):
                    raise DatasetValidationError(
                        f"{test_id}: relevance_grade must be 1 or 2."
                    )
                if not item.get("rationale"):
                    raise DatasetValidationError(
                        f"{test_id}: missing relevance rationale for {chunk_id}."
                    )
        elif gold:
            raise DatasetValidationError(
                f"{test_id}: failure/out-of-scope cases must not declare gold chunks."
            )

    expected_counts = {
        "normal_answerable": 30,
        "angry_customer_escalation": 10,
        "out_of_scope_low_rag_confidence": 10,
        "order_not_found": 10,
    }
    if counts != expected_counts:
        raise DatasetValidationError(f"Unexpected scenario distribution: {counts}")

    expected_complexity_counts = {
        "single_evidence": 10,
        "two_evidence": 10,
        "three_evidence": 10,
    }
    if complexity_counts != expected_complexity_counts:
        raise DatasetValidationError(
            f"Unexpected RAG complexity distribution: {complexity_counts}"
        )
    _validate_order_not_found_split(cases)
    _validate_no_obsolete_workflow_fields(cases)


def dataset_summary(data: dict[str, Any]) -> dict[str, Any]:
    cases = data["cases"]
    return {
        "dataset_name": data.get("dataset_name"),
        "dataset_version": data.get("dataset_version"),
        "total_cases": len(cases),
        "scenarios": {
            name: sum(c["scenario"] == name for c in cases)
            for name in sorted({c["scenario"] for c in cases})
        },
        "rag_complexity": {
            name: sum(c.get("rag_complexity") == name for c in cases)
            for name in ("single_evidence", "two_evidence", "three_evidence")
        },
        "knowledge_base_chunks": len(data["knowledge_base_snapshot"]["chunks"]),
        "gold_chunk_reference_values": sorted(
            {
                g["chunk_reference"]
                for c in cases
                for g in c.get("retrieval_expected", {}).get("gold_relevant_chunks", [])
            },
            key=lambda ref: int(ref[1:])
            if ref.startswith("A") and ref[1:].isdigit()
            else ref,
        ),
        "normal_reference_answers_populated": sum(
            bool(c.get("generation_expected", {}).get("reference_answer", "").strip())
            for c in cases
            if c["scenario"] == "normal_answerable"
        ),
        "review_status": data.get("review_status", "unspecified"),
    }
def _validate_order_not_found_split(cases):
    order_cases = [
        c for c in cases
        if c.get("scenario") == "order_not_found"
    ]

    for case in order_cases:
        classification = case.get("classification_expected")

        if not isinstance(classification, dict) or "order_reference" not in classification:
            raise DatasetValidationError(
                f"{case.get('test_id')}: missing classification_expected.order_reference."
            )

        reference = classification["order_reference"]

        if reference is not None and (
            not isinstance(reference, str) or not reference.strip()
        ):
            raise DatasetValidationError(
                f"{case.get('test_id')}: order_reference must be null or a non-empty string."
            )

    missing = sum(
        c["classification_expected"]["order_reference"] is None
        for c in order_cases
    )

    invalid = len(order_cases) - missing

    if missing != 5 or invalid != 5:
        raise DatasetValidationError(
            "order_not_found must contain exactly 5 missing references "
            "and 5 invalid references."
        )
    
OBSOLETE_WORKFLOW_FIELDS = {
    "expected_chain",
    "candidate_chain_if_threshold_fires",
    "conditional_on_configured_confidence_threshold",
}

def _validate_no_obsolete_workflow_fields(cases):
    for case in cases:
        workflow = case.get("workflow_expected", {})

        obsolete = OBSOLETE_WORKFLOW_FIELDS.intersection(workflow)

        if obsolete:
            raise DatasetValidationError(
                f"{case.get('test_id')}: obsolete workflow-chain "
                f"fields found: {sorted(obsolete)}"
            )
