from __future__ import annotations

import re
from typing import Any

from .metrics import (
    retrieval_metrics,
    classification_report,
    binary_metrics,
    mean_metric,
    latency_summary,
    numeric_summary,
)

CLASSIFICATION_FIELDS = ("language", "intent", "queue", "sentiment")
FAILURE_SCENARIOS = {
    "angry_customer_escalation",
    "out_of_scope_low_rag_confidence",
    "order_not_found",
}
GENERATION_METRICS = (
    "faithfulness",
    "answer_correctness",
    "answer_completeness",
    "answer_relevancy",
    "contextual_precision",
    "contextual_recall",
)

_LOW_RAG_REASON = re.compile(
    r"^low rag confidence \((\d+(?:\.\d+)?)%\)\. "
    r"the available knowledge base sources do not sufficiently answer "
    r"the customer's question\. human expertise is required\.$"
)
_ANGRY_REASON = re.compile(
    r"^customer is angry(?: \(urgency score: (\d+(?:\.\d+)?)\)| \((\d+(?:\.\d+)?)%\))?$"
)


def ticket_reason_matches(expected: str, actual: Any) -> bool:
    if not isinstance(actual, str):
        return False
    expected_text = expected.strip().casefold()
    actual_text = actual.strip().casefold()

    if expected_text == "order not found":
        return actual_text == "order not found"
    if expected_text == "low rag confidence":
        match = _LOW_RAG_REASON.fullmatch(actual_text)
        if not match:
            return False
        confidence = float(match.group(1))
        return 0 <= confidence <= 100
    if expected_text == "customer is angry":
        # Accept the current workflow format, the earlier percentage format,
        # and the canonical base reason. The canonical category remains the
        # same; dynamic urgency values are not part of the golden label.
        return bool(_ANGRY_REASON.fullmatch(actual_text))
    return False


def _normalize(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, str) and value.strip().lower() in {"", "null", "none"}:
        return None
    if isinstance(value, str) and value.isdigit():
        return value
    return value


def score_case(case: dict[str, Any], actual: dict[str, Any]) -> dict[str, Any]:
    expected_cls = case.get("classification_expected", {})
    actual_cls = actual.get("classification_actual", {})

    class_checks = {
        key: {
            "expected": value,
            "actual": actual_cls.get(key),
            "pass": _normalize(value) == _normalize(actual_cls.get(key)),
        }
        for key, value in expected_cls.items()
    }

    gold = case.get("retrieval_expected", {}).get("gold_relevant_chunks", [])
    retrieved = actual.get("retrieved_chunks", [])
    retrieved_ids = [item.get("chunk_id") for item in retrieved if item.get("chunk_id")]

    rag = None
    if case.get("scenario") == "normal_answerable":
        rag = retrieval_metrics(
            retrieved_ids,
            gold,
            k=case.get("retrieval_expected", {}).get("top_k", 3),
        )

    workflow_expected = case.get("workflow_expected", {})
    tickets = actual.get("tickets", []) or []

    ticket_expected = workflow_expected.get("ticket_expected")
    ticket_count_expected = workflow_expected.get("ticket_count_expected")
    ticket_reasons = [ticket.get("reason") for ticket in tickets]

    is_failure_case = case.get("scenario") in FAILURE_SCENARIOS

    # Failure cases explicitly require a ticket.
    # Missing tickets must be evaluated as failures, not N/A.
    if is_failure_case:
        ticket_expected = True
        ticket_count_expected = 1

    workflow_checks: dict[str, Any] = {
        "ticket_count": {
            "expected": ticket_count_expected,
            "actual": len(tickets),
            "pass": (
                None
                if ticket_count_expected is None
                else len(tickets) == ticket_count_expected
            ),
        },
        "ticket_expected": {
            "expected": ticket_expected,
            "actual": bool(tickets),
            "pass": (
                None
                if ticket_expected is None
                else bool(tickets) == ticket_expected
            ),
        },
    }

    expected_reason = case.get("reason")
    if expected_reason is not None:
        workflow_checks["ticket_reason"] = {
            "expected": expected_reason,
            "actual": ticket_reasons,
            # This single check requires exactly one ticket and the correct reason.
            "pass": (
                len(tickets) == 1
                and ticket_reason_matches(expected_reason, ticket_reasons[0])
            ),
        }

    similarities = [
        float(item["similarity_score"])
        for item in retrieved
        if item.get("similarity_score") is not None
    ]

    return {
        "test_id": case["test_id"],
        "scenario": case["scenario"],
        "rag_complexity": case.get("rag_complexity"),
        "classification": class_checks,
        "retrieval": rag,
        "workflow": workflow_checks,
        "actual": {
            "conversation_status": actual.get("conversation_status"),
            "ai_response_present": bool(actual.get("ai_response")),
            "retrieved_chunk_ids": retrieved_ids,
            "retrieved_chunk_references": [
                item.get("chunk_reference") for item in retrieved
            ],
            "ticket_ids": [ticket.get("id") for ticket in tickets],
            "ticket_reasons": ticket_reasons,
            "max_retrieval_similarity": max(similarities, default=None),
        },
    }


def _generation_metric_summary(case_results: list[dict[str, Any]]) -> dict[str, Any]:
    normal_results = [
    result for result in case_results
    if result.get("scenario") == "normal_answerable"
]
    expected_cases = len(normal_results)

    summary: dict[str, Any] = {}
    for metric_name in GENERATION_METRICS:
        metric_results = [
            (result.get("generation") or {}).get(metric_name)
            for result in normal_results
        ]
        successful_scores = [
            float(item["score"])
            for item in metric_results
            if isinstance(item, dict)
            and item.get("status", "completed") == "completed"
            and item.get("score") is not None
        ]
        evaluated_cases = len(successful_scores)
        failed_cases = sum(
            isinstance(item, dict) and item.get("status") == "error"
            for item in metric_results
        )
        deferred_cases = sum(
            isinstance(item, dict) and item.get("status") == "deferred"
            for item in metric_results
        )
        summary[metric_name] = {
            "mean_score": (
                sum(successful_scores) / len(successful_scores)
                if successful_scores else None
            ),
            "expected_cases": expected_cases,
            "evaluated_cases": evaluated_cases,
            "failed_cases": failed_cases,
            "deferred_cases": deferred_cases,
            "pending_cases": expected_cases - evaluated_cases - failed_cases - deferred_cases,
            "coverage_rate": evaluated_cases / expected_cases if expected_cases else None,
            "complete": expected_cases > 0 and evaluated_cases == expected_cases,
        }
    return summary


def aggregate_report(
    case_results: list[dict[str, Any]],
    raw_results: list[dict[str, Any]],
    run_metadata: dict[str, Any],
) -> dict[str, Any]:
    # Classification: calculate each task over its full available population,
    # then expose one equal-weight average of the four field-level Macro-F1s.
    classification: dict[str, Any] = {}
    for field in CLASSIFICATION_FIELDS:
        expected: list[Any] = []
        actual: list[Any] = []
        for result in case_results:
            check = result.get("classification", {}).get(field)
            if check and check.get("expected") is not None:
                expected.append(check["expected"])
                actual.append(check.get("actual"))
        report = classification_report(expected, actual)
        # Keep aggregate reporting resilient when a test stubs a metric helper
        # or when no labels are eligible for a particular field.
        if not isinstance(report, dict):
            report = {
                "count": len(expected),
                "accuracy": None,
                "macro_f1": None,
                "per_class": {},
                "confusion_matrix": {},
            }
        classification[field] = report

    field_macro_f1 = {
        field: (classification[field].get("macro_f1") if isinstance(classification[field], dict) else None)
        for field in CLASSIFICATION_FIELDS
    }
    valid_field_scores = [
        float(value) for value in field_macro_f1.values() if value is not None
    ]
    classification["overall_macro_f1"] = {
        "score": (
            sum(valid_field_scores) / len(CLASSIFICATION_FIELDS)
            if len(valid_field_scores) == len(CLASSIFICATION_FIELDS)
            else None
        ),
        "aggregation": "unweighted_mean_of_language_intent_queue_sentiment_macro_f1",
        "evaluated_fields": len(valid_field_scores),
        "field_scores": field_macro_f1,
        "all_four_fields_available": len(valid_field_scores) == len(CLASSIFICATION_FIELDS),
    }

    # Order-reference exact match includes expected None values. This measures
    # both correct extraction and correct abstention for the five missing-ref cases.
    order_checks = [
        result.get("classification", {}).get("order_reference")
        for result in case_results
        if "order_reference" in result.get("classification", {})
    ]
    order_correct = sum(check.get("pass") is True for check in order_checks)
    classification["order_reference_exact_match"] = {
        "count": len(order_checks),
        "accuracy": order_correct / len(order_checks) if order_checks else None,
        "correct": order_correct,
    }

    # Retrieval applies only to normal answerable cases. The per-case recall
    # naturally supports one-, two- and three-chunk gold sets.
    normal = [
        result for result in case_results
        if result.get("scenario") == "normal_answerable" and result.get("retrieval")
    ]
    retrieval_metric_names = (
        "precision_at_k", "recall_at_k", "hit_at_k", "mrr_at_k", "ndcg_at_k"
    )
    retrieval = {
        name: mean_metric([result["retrieval"] for result in normal], name)
        for name in retrieval_metric_names
    }
    retrieval["evaluated_cases"] = len(normal)
    retrieval["by_complexity"] = {}
    for complexity in ("single_evidence", "two_evidence", "three_evidence"):
        subset = [
            result["retrieval"] for result in normal
            if result.get("rag_complexity") == complexity
        ]
        retrieval["by_complexity"][complexity] = {
            name: mean_metric(subset, name) for name in retrieval_metric_names
        }
        retrieval["by_complexity"][complexity]["evaluated_cases"] = len(subset)

    
    # Ticket metrics are reported separately for normal and failure cases.
    # Normal-case calculations retain their existing evaluation logic.

    normal_results = [
        result for result in case_results
        if result.get("scenario") not in FAILURE_SCENARIOS
    ]

    failure_results = [
        result for result in case_results
        if result.get("scenario") in FAILURE_SCENARIOS
    ]

    def get_check_value(check: dict[str, Any], field: str) -> Any:
        value = check.get(field)
        if value is None:
            value = check.get(f"{field}_unverified")
        return value

    def calculate_ticket_metrics(results: list[dict[str, Any]]) -> dict[str, Any]:
        expected_creation: list[bool] = []
        actual_creation: list[bool] = []
        count_checks: list[bool] = []
        reason_checks: list[bool] = []

        for result in results:
            workflow = result.get("workflow", {})

            creation = workflow.get("ticket_expected", {})
            count_check = workflow.get("ticket_count", {})
            reason_check = workflow.get("ticket_reason", {})

            expected = get_check_value(creation, "expected")
            actual = get_check_value(creation, "actual")

            if expected is not None and actual is not None:
                expected_creation.append(bool(expected))
                actual_creation.append(bool(actual))

            expected_count = get_check_value(count_check, "expected")
            actual_count = get_check_value(count_check, "actual")

            if expected_count is not None and actual_count is not None:
                count_checks.append(actual_count == expected_count)

            expected_reason = get_check_value(reason_check, "expected")
            actual_reasons = get_check_value(reason_check, "actual")

            if expected_reason is not None and isinstance(actual_reasons, list):
                reason_checks.append(
                    len(actual_reasons) == 1
                    and ticket_reason_matches(expected_reason, actual_reasons[0])
                )

        creation_metrics = binary_metrics(expected_creation, actual_creation)

        if not isinstance(creation_metrics, dict):
            creation_metrics = {
                "precision": None, "recall": None, "f1": None, "accuracy": None,
                "tp": 0, "fp": 0, "fn": 0, "tn": 0, "support": 0,
            }

        return {
            "creation": creation_metrics,
            "count_accuracy": (
                sum(count_checks) / len(count_checks) if count_checks else None
            ),
            "count_evaluated_cases": len(count_checks),
            "reason_accuracy": (
                sum(reason_checks) / len(reason_checks) if reason_checks else None
            ),
            "reason_evaluated_cases": len(reason_checks),
            "reason_correct": sum(reason_checks),
        }

    # Existing normal-case ticket metrics remain separate.
    normal_ticket_metrics = calculate_ticket_metrics(normal_results)

    # Failure-specific ticket metrics include timeout cases.
    failure_ticket_metrics = calculate_ticket_metrics(failure_results)

    ticket_metrics = {
        **normal_ticket_metrics,
        "failure": failure_ticket_metrics,
    }

    # Combined failure-handling success:
    # a failure case passes only when a ticket exists,
    # exactly one ticket exists, and its canonical reason matches.
    failure_observations: list[bool] = []

    for result in failure_results:
        workflow = result.get("workflow", {})

        creation = workflow.get("ticket_expected", {})
        count_check = workflow.get("ticket_count", {})
        reason_check = workflow.get("ticket_reason", {})

        expected_creation = get_check_value(creation, "expected")
        actual_creation = get_check_value(creation, "actual")

        expected_count = get_check_value(count_check, "expected")
        actual_count = get_check_value(count_check, "actual")

        expected_reason = get_check_value(reason_check, "expected")
        actual_reasons = get_check_value(reason_check, "actual")

        if (
            expected_creation is None
            or actual_creation is None
            or expected_count is None
            or actual_count is None
            or expected_reason is None
            or not isinstance(actual_reasons, list)
        ):
            continue

        creation_pass = bool(actual_creation) == bool(expected_creation)
        count_pass = actual_count == expected_count
        reason_pass = (
            len(actual_reasons) == 1
            and ticket_reason_matches(expected_reason, actual_reasons[0])
        )

        failure_observations.append(
            creation_pass and count_pass and reason_pass
        )

    selected_scenario_counts = run_metadata.get("selected_scenario_counts", {})
    selected_failure_cases = sum(
        int(selected_scenario_counts.get(scenario, 0))
        for scenario in FAILURE_SCENARIOS
    )

    if not selected_scenario_counts:
        selected_failure_cases = len(failure_results)

    failure_passed = sum(failure_observations)
    failure_evaluated = len(failure_observations)

    failure_handling = {
        "selected_failure_cases": selected_failure_cases,
        "evaluated_cases": failure_evaluated,
        "passed_cases": failure_passed,
        "failed_cases": failure_evaluated - failure_passed,
        "success_rate": (
            failure_passed / failure_evaluated if failure_evaluated else None
        ),
        "coverage_rate": (
            failure_evaluated / selected_failure_cases
            if selected_failure_cases else None
        ),
        "complete_coverage": failure_evaluated == selected_failure_cases,
        "pass_definition": (
            "ticket created AND exactly one ticket AND canonical reason matches"
        ),
    }
    generation_summary = _generation_metric_summary(case_results)

    # Latency uses successful, completed executions only. Failed attempts are
    # reported separately by the runner and are not mixed into response latency.
    latency_values = [
        float(item["latency_seconds"])
        for item in raw_results
        if item.get("status") == "completed"
        and item.get("completed") is True
        and item.get("latency_seconds") is not None
    ]

    similarity_by_scenario: dict[str, Any] = {}
    for scenario in sorted({result.get("scenario", "unknown") for result in case_results}):
        values = [
            result.get("actual", {}).get("max_retrieval_similarity")
            for result in case_results
            if result.get("scenario") == scenario
            and result.get("actual", {}).get("max_retrieval_similarity") is not None
        ]
        numeric_result = numeric_summary(values)
        similarity_by_scenario[scenario] = (
            numeric_result if isinstance(numeric_result, dict) else {"count": 0, "mean": None, "p50": None, "p95": None, "min": None, "max": None}
        )

    latency_result = latency_summary(latency_values)
    if not isinstance(latency_result, dict):
        latency_result = {"count": 0, "mean_seconds": None, "p50_seconds": None, "p95_seconds": None, "max_seconds": None}

    return {
        "run": run_metadata,
        "cases_executed": len(raw_results),
        "completed_cases": sum(
            item.get("status") == "completed" and item.get("completed") is True
            for item in raw_results
        ),
        "timed_out_cases": sum(item.get("status") == "timeout" for item in raw_results),
        "classification": classification,
        "retrieval": retrieval,
        "generation": generation_summary,
        "ticket_metrics": ticket_metrics,
        "failure_handling": failure_handling,
        "latency": latency_result,
        "retrieval_similarity_by_scenario": similarity_by_scenario,
        "warnings": [
            "Generation metrics are scored offline; only persisted per-case judge results are included in these aggregates."
        ],
    }